"""Live Neural Policy & BOTinok Strategic Brain wrapper for OpenFive.

Outputs a constant-size O(1) JSON brain contract every tick (<=15 ms on RTX 3060):
  - `action` / `pred` / `pos` / `target_id` / `slot` (direct control for openfive_bridge.lua)
  - `intent_scores`: calibrated BOTinok-scale [200..860] utility scores for:
      fight, initiate, retreat, defend_base, tower_defense, objective, hunt,
      map_farm, lane, ward, push
  - `macro_goal`: exact world (x, y) waypoint from `macro_waypoint` / `global_grid`
  - `move_offset`: exact world (x, y) + relative (dx, dy) with controlled temperature & inertia
      (replaces robotic deterministic lane spacing!)
  - `point_cast_hint`: sub-cell precision (x, y, slot, kind) for Spark Wraith / Hook / Blink / Wards
  - `fog_preds`: predicted (id, name, last_x, last_y, pred_x, pred_y, dt, confidence)
  - `win_prob` & `death_risk`

Features:
  - Automatic checkpoint hot-reload (watches mtime every 2.0s — drop a newer `model.pt`
    into `checkpoints/` and BOTinok's brain upgrades live with zero restart!).
  - Item buying permanently disabled (`legal[12] = False`) — delegated to OpenDota build helper.
  - Seamless checkpoint loading (`strict=False` with clear status log).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.common.config import load_config
from src.common.game_vocab import GameVocab
from src.model.openfive import (
    ABILITY_DYNAMIC_DIM,
    GLOBAL_GRID,
    GLOBAL_SCALAR_DIM,
    ITEM_DYNAMIC_DIM,
    LOCAL_GRID,
    MAP_CHANNELS,
    NUM_ABILITY_SLOTS,
    NUM_ACTION_TYPES,
    NUM_ENEMY_SLOTS,
    NUM_HERO_SLOTS,
    NUM_ITEM_SLOTS,
    NUM_OTHER_UNITS,
    UNIT_SCALAR_DIM,
    OpenFiveConfig,
    OpenFiveNet,
)
from src.training.dataset import (
    FOG_MAX_SUPERVISE_SEC,
    LOCAL_RADIUS,
    LOG_60,
    MAP_HALF,
    _item_slot_idx,
    local_grid_sub_to_xy,
)

ACTION_NAMES = (
    "NOOP", "MOVE_OFFSET", "MOVE_GLOBAL", "ATTACK_UNIT", "ATTACK_MOVE",
    "CAST_AB_NO_TARGET", "CAST_AB_TARGET", "CAST_AB_POINT",
    "USE_ITEM_NO_TARGET", "USE_ITEM_TARGET", "USE_ITEM_POINT",
    "STOP_HOLD", "PURCHASE_ITEM", "TRAIN_ABILITY",
)


def _grid_to_xy(idx: int, size: int, half: float) -> tuple[float, float]:
    gy, gx = divmod(idx, size)
    x = ((gx + 0.5) / size * 2.0 - 1.0) * half
    y = ((gy + 0.5) / size * 2.0 - 1.0) * half
    return round(x, 1), round(y, 1)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class LivePolicy:
    def __init__(
        self,
        ckpt_path: Path,
        cfg_path: Path,
        root: Path,
        device_str: str = "cuda",
        move_temperature: float = 0.30,
        move_inertia: float = 0.45,
        win_temperature: float = 1.0,
        hot_reload_interval: float = 2.0,
    ):
        self.ckpt_path = Path(ckpt_path)
        self.cfg_path = Path(cfg_path)
        self.root = Path(root)
        self.cfg = load_config(self.cfg_path)
        self.vocab = GameVocab.load(self.root / self.cfg["data"]["mappings_dir"] / "vocab_v1.npz")
        self.device = torch.device("cuda" if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
        self.move_temperature = float(move_temperature)
        self.move_inertia = float(move_inertia)
        self.win_temperature = max(0.5, float(win_temperature))
        self.hot_reload_interval = float(hot_reload_interval)
        self._last_reload_check = 0.0
        self._ckpt_mtime = 0.0
        self._smooth_offset: tuple[float, float] | None = None
        self._smooth_intents: dict[str, float] | None = None
        self._smooth_win_p: float | None = None
        self._smooth_death_p: float | None = None
        self._held_goal: tuple[float, float] | None = None
        self._cand_goal: tuple[float, float] | None = None
        self._cand_goal_streak: int = 0
        self._rng = np.random.default_rng()

        self.m_cfg = OpenFiveConfig(
            num_heroes=self.vocab.num_heroes,
            hero_feat_dim=self.vocab.hero_feat_dim,
            num_abilities=self.vocab.num_abilities,
            ability_feat_dim=self.vocab.ability_feat_dim,
            num_items=self.vocab.num_items,
            item_feat_dim=self.vocab.item_feat_dim,
            entity_emb_dim=int(self.cfg["model"]["entity_emb_dim"]),
            set_hidden_dim=int(self.cfg["model"]["set_hidden_dim"]),
            attn_layers=int(self.cfg["model"].get("attn_layers", 2)),
            attn_heads=int(self.cfg["model"].get("attn_heads", 4)),
            core_type=str(self.cfg["model"]["core_type"]),
            core_hidden_dim=int(self.cfg["model"]["core_hidden_dim"]),
            core_layers=int(self.cfg["model"]["core_layers"]),
            dropout=0.0,
        )
        self.model = OpenFiveNet(
            self.m_cfg,
            self.vocab.hero_features,
            self.vocab.ability_features,
            self.vocab.item_features,
        ).to(self.device)
        self.is_v3_ckpt = False
        self._load_weights(self.ckpt_path)

        self.hidden = None
        self.last_hero_id: int | None = None
        self.last_game_time: float = -1.0
        self.last_move_pos: tuple[float, float] | None = None
        self.step_count = 0

    def _load_weights(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        incompat = self.model.load_state_dict(state, strict=False)
        self.is_v3_ckpt = len(incompat.missing_keys) == 0
        self.model.eval()
        try:
            self._ckpt_mtime = path.stat().st_mtime
        except OSError:
            self._ckpt_mtime = 0.0
        if incompat.missing_keys:
            print(f"[live-policy] loaded partial ckpt (uninitialized heads: {len(incompat.missing_keys)} tensors)", flush=True)
        print(
            f"[live-policy] loaded {path.name} ({sum(p.numel() for p in self.model.parameters())/1e6:.2f}M) "
            f"full={self.is_v3_ckpt} on {self.device}",
            flush=True,
        )

    def maybe_hot_reload(self) -> bool:
        now = time.monotonic()
        if now - self._last_reload_check < self.hot_reload_interval:
            return False
        self._last_reload_check = now
        try:
            mt = self.ckpt_path.stat().st_mtime
        except OSError:
            return False
        if mt > self._ckpt_mtime + 1e-3:
            try:
                self._load_weights(self.ckpt_path)
                self.hidden = self.model.init_hidden(1, self.device, torch.float32)
                print(f"[live-policy] hot-reloaded updated checkpoint {self.ckpt_path.name}", flush=True)
                return True
            except Exception as exc:
                print(f"[live-policy] hot-reload failed (keeping current): {exc}", flush=True)
        return False

    def _reset_if_needed(self, self_unit: dict[str, Any], game_time: float) -> None:
        hid = self_unit.get("id")
        if hid != self.last_hero_id or game_time + 5.0 < self.last_game_time:
            self.hidden = self.model.init_hidden(1, self.device, torch.float32)
            self.last_hero_id = hid
            self.last_move_pos = None
            self._smooth_offset = None
            self._smooth_intents = None
            self._smooth_win_p = None
            self._smooth_death_p = None
            self._held_goal = None
            self._cand_goal = None
            self._cand_goal_streak = 0
            print(f"[live-policy] reset LSTM state (hero_id={hid}, t={game_time:.1f}s)", flush=True)
        self.last_game_time = game_time

    def _compute_intent_scores(
        self,
        act_probs: np.ndarray,
        win_p: float,
        death_p: float,
        gt: float,
        my_hp_frac: float,
        my_team: int,
        my_x: float,
        my_y: float,
        visible_enemies: list[dict[str, Any]],
        fog_preds: list[dict[str, Any]],
        close_threats: int,
        low_hp_enemy_near: bool,
    ) -> dict[str, float]:
        """Calibrates OpenFive policy probabilities + value/risk heads onto BOTinok's [200..860] scale."""
        p_move_loc = float(act_probs[1])
        p_move_glob = float(act_probs[2])
        p_atk = float(act_probs[3] + act_probs[4])
        p_ab = float(act_probs[5] + act_probs[6] + act_probs[7])
        p_item_pt = float(act_probs[10])
        p_aggro = _clamp(p_atk + p_ab, 0.0, 1.0)
        is_laning = gt < 600.0
        win_adv = win_p - 0.5  # [-0.5, +0.5]
        safe_f = 1.0 - death_p

        # Enemy home direction helper for push/retreat signals
        ex_h, ey_h = (6900.0, 6400.0) if my_team == 2 else (-6900.0, -6400.0)
        fx_h, fy_h = (-6900.0, -6400.0) if my_team == 2 else (6900.0, 6400.0)
        dist_own_base = math.hypot(my_x - fx_h, my_y - fy_h)
        dist_enemy_base = math.hypot(my_x - ex_h, my_y - ey_h)
        near_own_base = dist_own_base < 4200.0

        # Fight & initiate: scale smoothly by win_prob, death_risk, HP, and neural aggression!
        fight = 500.0 + 180.0 * p_aggro + 160.0 * win_adv - 190.0 * death_p
        if low_hp_enemy_near and my_hp_frac > 0.35:
            fight += 75.0
        initiate = 430.0 + 210.0 * p_ab + 190.0 * win_adv - 250.0 * death_p
        if close_threats >= 2 and my_hp_frac < 0.65:
            initiate -= 130.0
        if low_hp_enemy_near and safe_f > 0.55:
            initiate += 85.0

        # Retreat: smoothly rises with death_risk & low HP (not blind binary panic!)
        retreat = 260.0 + 420.0 * death_p + 280.0 * max(0.0, 0.55 - my_hp_frac) - 100.0 * win_adv
        if low_hp_enemy_near and my_hp_frac > 0.40 and death_p < 0.45:
            retreat -= 90.0

        # Base / Tower defense
        defend_base = 460.0 + 180.0 * (1.0 if near_own_base else 0.0) + 120.0 * p_move_glob - 80.0 * max(0.0, -win_adv)
        tower_defense = 430.0 + 120.0 * p_move_glob + 70.0 * safe_f - (90.0 if (win_p > 0.62 and len(visible_enemies) >= 2) else 0.0)

        # Objectives (Roshan / Push / Tormentor): surges when ahead & safe & post-laning
        obj_phase = 0.0 if is_laning else min(1.0, (gt - 480.0) / 900.0)
        objective = 460.0 + 160.0 * obj_phase + 170.0 * win_adv + 90.0 * p_move_glob - 140.0 * death_p
        push = 440.0 + 150.0 * obj_phase + 200.0 * win_adv + 80.0 * p_atk - 120.0 * death_p
        if dist_enemy_base < 5500.0 and win_p > 0.55:
            push += 70.0

        # Fog hunt: boosted when we have fresh fog_preds (< 6s) and low death_risk
        best_fog_conf = max((float(fp.get("confidence", 0.0)) for fp in fog_preds), default=0.0)
        hunt = 420.0 + 210.0 * best_fog_conf + 110.0 * p_aggro + 100.0 * win_adv - 180.0 * death_p
        if is_laning:
            hunt -= 100.0

        # Farm / Lane / Ward
        map_farm = 490.0 + 130.0 * p_move_glob + 60.0 * safe_f - (110.0 if low_hp_enemy_near else 0.0)
        if is_laning:
            map_farm -= 90.0
        lane = 360.0 + (150.0 if is_laning else 0.0) + 110.0 * p_move_loc - 50.0 * death_p
        ward = 340.0 + 140.0 * p_item_pt + (80.0 if (not is_laning and death_p < 0.35 and close_threats == 0) else 0.0)

        raw_intents = {
            "fight": _clamp(fight, 150.0, 820.0),
            "initiate": _clamp(initiate, 150.0, 800.0),
            "retreat": _clamp(retreat, 150.0, 860.0),
            "defend_base": _clamp(defend_base, 200.0, 815.0),
            "tower_defense": _clamp(tower_defense, 200.0, 745.0),
            "objective": _clamp(objective, 200.0, 800.0),
            "hunt": _clamp(hunt, 200.0, 765.0),
            "map_farm": _clamp(map_farm, 200.0, 690.0),
            "lane": _clamp(lane, 200.0, 620.0),
            "ward": _clamp(ward, 200.0, 600.0),
            "push": _clamp(push, 200.0, 795.0),
        }
        # Smooth frame-to-frame logit jitter so close scores do not thrash behaviors.
        alpha = 0.22
        if self._smooth_intents is None:
            self._smooth_intents = dict(raw_intents)
        else:
            for k, v in raw_intents.items():
                prev = self._smooth_intents.get(k, v)
                self._smooth_intents[k] = prev + alpha * (v - prev)
        return {k: round(v, 1) for k, v in self._smooth_intents.items()}

    def __call__(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        self.maybe_hot_reload()
        me = snapshot.get("self")
        if not me or not me.get("alive", True):
            return {"action": "noop", "reason": "dead_or_missing"}

        gt = float(snapshot.get("game_time", 0.0))
        is_night = bool(snapshot.get("is_night", (int(max(0.0, gt) // 300) % 2) == 1))
        my_team = int(snapshot.get("team", me.get("team", 2)))
        self._reset_if_needed(me, gt)

        pos_me = me.get("pos") or {}
        my_x = float(pos_me.get("x", 0.0))
        my_y = float(pos_me.get("y", 0.0))
        my_z = float(pos_me.get("z", 128.0))

        hero_ids = np.zeros(NUM_HERO_SLOTS, dtype=np.int64)
        hero_sc = np.zeros((NUM_HERO_SLOTS, UNIT_SCALAR_DIM), dtype=np.float32)
        hero_mask = np.zeros(NUM_HERO_SLOTS, dtype=bool)
        ab_ids = np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=np.int64)
        ab_dyn = np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS, ABILITY_DYNAMIC_DIM), dtype=np.float32)
        ab_mask = np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=bool)
        it_ids = np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=np.int64)
        it_dyn = np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS, ITEM_DYNAMIC_DIM), dtype=np.float32)
        it_mask = np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=bool)
        minimap = np.zeros((MAP_CHANNELS, 16, 16), dtype=np.float32)

        slot_to_ent_id: dict[int, int] = {}
        fogged_enemies: list[tuple[int, dict[str, Any], float, float, float]] = []
        my_ready_ab_slots: list[int] = []
        my_ready_it_slots: list[int] = []
        my_raw_it_slots: dict[int, int] = {}

        def fill_hero(slot: int, u: dict[str, Any], ch_map: int, is_self: bool = False, is_enemy: bool = False) -> None:
            uid = int(u.get("id", 0))
            is_vis = bool(u.get("visible", not u.get("dormant", False)))
            dt_fog = max(0.0, float(u.get("time_since_seen", 0.0)))
            is_alive = bool(u.get("alive", True))
            if is_vis:
                slot_to_ent_id[slot] = uid
            name = str(u.get("name", ""))
            hero_ids[slot] = self.vocab.hero_to_idx.get(name, 0)
            hero_mask[slot] = True
            p = u.get("pos") or {}
            hx, hy = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            hp, max_hp = float(u.get("hp", 0.0)), max(1.0, float(u.get("max_hp", 1.0)))
            mp, max_mp = float(u.get("mana", 0.0)), max(1.0, float(u.get("max_mana", 1.0)))
            t_num = int(u.get("team", my_team))
            yaw = math.radians(float(u.get("yaw", 0.0)))
            vx = float(u.get("vx", 0.0))
            vy = float(u.get("vy", 0.0))
            spd = float(u.get("move_speed", math.hypot(vx, vy)))
            mov = 1.0 if u.get("is_moving", spd > 15.0) else 0.0

            hero_sc[slot, 0] = (hp / max_hp) if is_alive else 0.0
            hero_sc[slot, 1] = mp / max_mp
            hero_sc[slot, 2] = hx / MAP_HALF
            hero_sc[slot, 3] = hy / MAP_HALF
            hero_sc[slot, 4] = max(-4.0, min(4.0, (hx - my_x) / LOCAL_RADIUS))
            hero_sc[slot, 5] = max(-4.0, min(4.0, (hy - my_y) / LOCAL_RADIUS))
            hero_sc[slot, 6] = float(u.get("level", 12)) / 30.0
            hero_sc[slot, 8] = float(u.get("attack_range", 400)) / 800.0
            hero_sc[slot, 9] = 1.0 if is_alive else 0.0
            hero_sc[slot, 10] = 1.0 if t_num == my_team else -1.0
            hero_sc[slot, 11] = math.cos(yaw)
            hero_sc[slot, 12] = math.sin(yaw)
            if is_self:
                hero_sc[slot, 14] = math.log1p(max(0.0, float(snapshot.get("gold", 0.0)))) / math.log1p(15000.0)
            hero_sc[slot, 17] = 1.0 if is_vis else 0.0
            hero_sc[slot, 18] = min(1.0, math.log1p(dt_fog) / LOG_60)
            hero_sc[slot, 19] = max(-2.0, min(2.0, vx / 600.0))
            hero_sc[slot, 20] = max(-2.0, min(2.0, vy / 600.0))
            hero_sc[slot, 21] = min(2.0, spd / 550.0)
            hero_sc[slot, 22] = mov
            hero_sc[slot, 23] = math.exp(-dt_fog / 5.0) if is_alive else 0.0

            if u.get("stunned"):
                hero_sc[slot, 24] = 1.0
            if u.get("silenced"):
                hero_sc[slot, 25] = 1.0
            if u.get("hexed"):
                hero_sc[slot, 26] = 1.0
            if u.get("rooted"):
                hero_sc[slot, 27] = 1.0
            if u.get("disarmed"):
                hero_sc[slot, 28] = 1.0
            if u.get("debuff_immune"):
                hero_sc[slot, 29] = 1.0
            if u.get("invisible"):
                hero_sc[slot, 30] = 1.0
            if u.get("invulnerable"):
                hero_sc[slot, 31] = 1.0

            mx = min(15, max(0, int((hx + MAP_HALF) / (2.0 * MAP_HALF) * 16)))
            my = min(15, max(0, int((hy + MAP_HALF) / (2.0 * MAP_HALF) * 16)))
            if is_vis:
                minimap[ch_map, my, mx] += 1.0
            elif is_enemy and is_alive and dt_fog <= FOG_MAX_SUPERVISE_SEC:
                minimap[8, my, mx] += math.exp(-dt_fog / 6.0)
                fogged_enemies.append((slot - 5, u, hx, hy, dt_fog))

            for ab in u.get("abilities") or []:
                aslot = int(ab.get("slot", -1))
                if 0 <= aslot < NUM_ABILITY_SLOTS:
                    aname = str(ab.get("name", ""))
                    aid = self.vocab.ability_to_idx.get(aname, 0)
                    alvl = float(ab.get("level", 0))
                    cd = max(0.0, float(ab.get("cd", 0.0)))
                    mc = float(ab.get("mc", 0.0))
                    ready = bool(ab.get("ready", False))
                    ab_ids[slot, aslot] = aid
                    ab_mask[slot, aslot] = aid > 0
                    ab_dyn[slot, aslot, 0] = alvl * 0.25
                    ab_dyn[slot, aslot, 1] = min(1.0, cd / 120.0)
                    ab_dyn[slot, aslot, 2] = 1.0 if (ready and alvl > 0 and mp >= mc) else 0.0
                    ab_dyn[slot, aslot, 3] = min(1.0, mc * 0.002)
                    if is_self and ready and alvl > 0 and mp >= mc:
                        my_ready_ab_slots.append(aslot)

            for it in u.get("items") or []:
                raw_slot = int(it.get("slot", -1))
                isl = _item_slot_idx(raw_slot)
                if 0 <= isl < NUM_ITEM_SLOTS:
                    iname = str(it.get("name", ""))
                    iid = self.vocab.item_to_idx.get(iname[5:] if iname.startswith("item_") else iname, 0)
                    cd = max(0.0, float(it.get("cd", 0.0)))
                    ch = float(it.get("charges", 0))
                    ready = bool(it.get("ready", False))
                    it_ids[slot, isl] = iid
                    it_mask[slot, isl] = iid > 0
                    it_dyn[slot, isl, 0] = 1.0
                    it_dyn[slot, isl, 1] = min(1.0, cd / 120.0)
                    it_dyn[slot, isl, 2] = 1.0 if ready else 0.0
                    it_dyn[slot, isl, 3] = min(1.0, ch * 0.05)
                    if is_self:
                        my_raw_it_slots[isl] = raw_slot
                        if ready:
                            my_ready_it_slots.append(isl)

        fill_hero(0, me, 0, is_self=True)
        heroes = snapshot.get("heroes") or []
        my_id = int(me.get("id", -1))
        allies = [h for h in heroes if int(h.get("team", -1)) == my_team and int(h.get("id", -2)) != my_id][:4]
        enemies = [h for h in heroes if int(h.get("team", -1)) != my_team][:5]
        visible_enemies = [h for h in enemies if bool(h.get("visible", not h.get("dormant", False)))]
        for i, ah in enumerate(allies, start=1):
            fill_hero(i, ah, 1)
        for i, eh in enumerate(enemies, start=5):
            fill_hero(i, eh, 2, is_enemy=True)

        unit_kinds = np.zeros(NUM_OTHER_UNITS, dtype=np.int64)
        unit_sc = np.zeros((NUM_OTHER_UNITS, UNIT_SCALAR_DIM), dtype=np.float32)
        unit_mask = np.zeros(NUM_OTHER_UNITS, dtype=bool)
        nearby = snapshot.get("nearby") or []
        for ui, npc in enumerate(nearby[:NUM_OTHER_UNITS]):
            nid = int(npc.get("id", 0))
            slot_to_ent_id[NUM_HERO_SLOTS + ui] = nid
            p = npc.get("pos") or {}
            ux, uy = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            hp, max_hp = float(npc.get("hp", 0.0)), max(1.0, float(npc.get("max_hp", 1.0)))
            ut = int(npc.get("team", 0))
            unit_kinds[ui] = 1
            unit_mask[ui] = True
            unit_sc[ui, 0] = hp / max_hp
            unit_sc[ui, 2] = ux / MAP_HALF
            unit_sc[ui, 3] = uy / MAP_HALF
            unit_sc[ui, 4] = max(-4.0, min(4.0, (ux - my_x) / LOCAL_RADIUS))
            unit_sc[ui, 5] = max(-4.0, min(4.0, (uy - my_y) / LOCAL_RADIUS))
            unit_sc[ui, 9] = 1.0 if npc.get("alive", True) else 0.0
            unit_sc[ui, 10] = 1.0 if ut == my_team else (-1.0 if ut in (2, 3) else 0.0)
            unit_sc[ui, 17] = 1.0
            mx = min(15, max(0, int((ux + MAP_HALF) / (2.0 * MAP_HALF) * 16)))
            my = min(15, max(0, int((uy + MAP_HALF) / (2.0 * MAP_HALF) * 16)))
            minimap[6 if ut in (2, 3) else 7, my, mx] += 1.0

        g_sc = np.zeros(GLOBAL_SCALAR_DIM, dtype=np.float32)
        g_sc[0] = math.log1p(max(0.0, gt)) / math.log1p(3600.0)
        g_sc[1] = 1.0 if my_team == 2 else -1.0
        g_sc[2] = len(allies) * 0.25
        g_sc[3] = len(enemies) * 0.2
        g_sc[7] = 1.0 if is_night else 0.0

        legal = np.zeros(NUM_ACTION_TYPES, dtype=bool)
        if me.get("stunned") or me.get("hexed"):
            legal[0] = True
        else:
            legal[1] = True
            legal[2] = True
            legal[4] = True
            legal[11] = True
            legal[12] = False  # OpenDota build helper owns item buying 100%!
            legal[13] = False  # HUD ability leveling should not skew combat/move ratios!
            if visible_enemies or nearby:
                legal[3] = True
            if my_ready_ab_slots and not me.get("silenced"):
                legal[5] = legal[6] = legal[7] = True
            if my_ready_it_slots:
                legal[8] = legal[9] = legal[10] = True

        obs_t = {
            "hero_ids": torch.from_numpy(hero_ids).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_scalars": torch.from_numpy(hero_sc).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_mask": torch.from_numpy(hero_mask).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_ab_ids": torch.from_numpy(ab_ids).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_ab_dyn": torch.from_numpy(ab_dyn).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_ab_mask": torch.from_numpy(ab_mask).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_item_ids": torch.from_numpy(it_ids).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_item_dyn": torch.from_numpy(it_dyn).unsqueeze(0).unsqueeze(0).to(self.device),
            "hero_item_mask": torch.from_numpy(it_mask).unsqueeze(0).unsqueeze(0).to(self.device),
            "unit_kinds": torch.from_numpy(unit_kinds).unsqueeze(0).unsqueeze(0).to(self.device),
            "unit_scalars": torch.from_numpy(unit_sc).unsqueeze(0).unsqueeze(0).to(self.device),
            "unit_mask": torch.from_numpy(unit_mask).unsqueeze(0).unsqueeze(0).to(self.device),
            "global_scalars": torch.from_numpy(g_sc).unsqueeze(0).unsqueeze(0).to(self.device),
            "minimap": torch.from_numpy(minimap).unsqueeze(0).unsqueeze(0).to(self.device),
        }
        legal_t = torch.from_numpy(legal).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out, self.hidden = self.model(obs_t, hidden=self.hidden, legal_action_mask=legal_t)

        act_probs = F.softmax(out["action_type"][0, 0], dim=-1).cpu().numpy()
        act_cls = int(act_probs.argmax())
        raw_win_p = float(torch.sigmoid(out["win_prob"][0, 0] / self.win_temperature).item())
        raw_death_p = float(torch.sigmoid(out["death_risk"][0, 0]).item())

        # Smooth win_prob gently so the macro trend never whipsaws 95% <-> 5%.
        if self._smooth_win_p is None:
            win_p = raw_win_p
        else:
            win_p = self._smooth_win_p + 0.16 * (raw_win_p - self._smooth_win_p)
        self._smooth_win_p = win_p

        # Asymmetric EMA on death_risk: fast rise on sudden burst danger, slower decay so we don't re-engage blindly!
        if self._smooth_death_p is None:
            death_p = raw_death_p
        else:
            a_d = 0.40 if raw_death_p > self._smooth_death_p else 0.14
            death_p = self._smooth_death_p + a_d * (raw_death_p - self._smooth_death_p)
        self._smooth_death_p = death_p

        # Local move offset with controlled sampling (for human-like lane spacing!) + sub-cell precision
        loc_logits = out["local_offset"][0, 0].clone()
        if not self.is_v3_ckpt:
            center_idx = (LOCAL_GRID // 2) * LOCAL_GRID + (LOCAL_GRID // 2)
            loc_logits[center_idx] = torch.finfo(loc_logits.dtype).min
        if self.move_temperature > 0.0:
            top_v, top_i = torch.topk(loc_logits, k=5)
            probs_5 = F.softmax(top_v / self.move_temperature, dim=-1).cpu().numpy()
            loc_idx = int(top_i[int(self._rng.choice(len(probs_5), p=probs_5))].item())
        else:
            loc_idx = int(loc_logits.argmax().item())

        if self.is_v3_ckpt and "local_sub_offset" in out:
            sub = out["local_sub_offset"][0, 0].cpu().numpy()
            raw_dx, raw_dy = local_grid_sub_to_xy(loc_idx, float(sub[0]), float(sub[1]), LOCAL_GRID)
        else:
            raw_dx, raw_dy = local_grid_sub_to_xy(loc_idx, 0.0, 0.0, LOCAL_GRID)

        # Temporal inertia smoothing so movements flow smoothly instead of jittering
        if self._smooth_offset is None or self.move_inertia <= 0.0:
            dx, dy = raw_dx, raw_dy
        else:
            a = self.move_inertia
            dx = a * self._smooth_offset[0] + (1.0 - a) * raw_dx
            dy = a * self._smooth_offset[1] + (1.0 - a) * raw_dy
        self._smooth_offset = (dx, dy)
        dx, dy = round(dx, 1), round(dy, 1)

        # Macro waypoint with spatial hysteresis (kills cross-map U-turn flip-flopping!).
        if self.is_v3_ckpt and "macro_waypoint" in out:
            wp_idx = int(out["macro_waypoint"][0, 0].argmax().item())
        else:
            wp_idx = int(out["global_grid"][0, 0].argmax().item())
        raw_wp_x, raw_wp_y = _grid_to_xy(wp_idx, GLOBAL_GRID, MAP_HALF)
        if self._held_goal is None:
            self._held_goal = (raw_wp_x, raw_wp_y)
            self._cand_goal = None
            self._cand_goal_streak = 0
        else:
            hx_g, hy_g = self._held_goal
            arrived = math.hypot(my_x - hx_g, my_y - hy_g) < 600.0
            shift = math.hypot(raw_wp_x - hx_g, raw_wp_y - hy_g)
            if arrived:
                self._held_goal = (raw_wp_x, raw_wp_y)
                self._cand_goal = None
                self._cand_goal_streak = 0
            elif shift > 1100.0:
                if self._cand_goal is not None and math.hypot(raw_wp_x - self._cand_goal[0], raw_wp_y - self._cand_goal[1]) < 900.0:
                    self._cand_goal_streak += 1
                else:
                    self._cand_goal = (raw_wp_x, raw_wp_y)
                    self._cand_goal_streak = 1
                if self._cand_goal_streak >= 3:
                    self._held_goal = (raw_wp_x, raw_wp_y)
                    self._cand_goal = None
                    self._cand_goal_streak = 0
            else:
                # Gently track small refinements to the current macro area.
                self._held_goal = (hx_g + 0.25 * (raw_wp_x - hx_g), hy_g + 0.25 * (raw_wp_y - hy_g))
                self._cand_goal = None
                self._cand_goal_streak = 0
        mx_wp, my_wp = round(self._held_goal[0], 1), round(self._held_goal[1], 1)
        glob_idx = int(out["global_grid"][0, 0].argmax().item())
        gx, gy = _grid_to_xy(glob_idx, GLOBAL_GRID, MAP_HALF)
        tg_slot = int(out["target_unit"][0, 0].argmax().item())
        tg_id = slot_to_ent_id.get(tg_slot)

        # Fog-of-war enemy intercept predictions:
        # Hybrid blend of facing/velocity extrapolation + trained neural enemy_fog_delta head!
        fog_delta_np = out["enemy_fog_delta"][0, 0].cpu().numpy() if (self.is_v3_ckpt and "enemy_fog_delta" in out) else None
        fog_preds: list[dict[str, Any]] = []
        for eslot, eh, lx, ly, dt_f in fogged_enemies:
            if not (0 <= eslot < NUM_ENEMY_SLOTS):
                continue
            yaw_rad = math.radians(float(eh.get("yaw", 0.0)))
            spd = max(0.0, float(eh.get("move_speed", 310.0)))
            evx = float(eh.get("vx", 0.0))
            evy = float(eh.get("vy", 0.0))
            lead = min(dt_f, 6.0)
            if math.hypot(evx, evy) >= 40.0:
                px_phys = lx + evx * lead
                py_phys = ly + evy * lead
            else:
                px_phys = lx + math.cos(yaw_rad) * spd * lead
                py_phys = ly + math.sin(yaw_rad) * spd * lead
            if fog_delta_np is not None and dt_f >= 1.0:
                px_nn = lx + float(fog_delta_np[eslot, 0]) * LOCAL_RADIUS
                py_nn = ly + float(fog_delta_np[eslot, 1]) * LOCAL_RADIUS
                # Trust neural belief more as time in fog grows beyond straight-line physics!
                w_nn = min(0.55, 0.15 + 0.05 * dt_f)
                px = (1.0 - w_nn) * px_phys + w_nn * px_nn
                py = (1.0 - w_nn) * py_phys + w_nn * py_nn
            else:
                px, py = px_phys, py_phys
            conf = math.exp(-dt_f / 6.0)
            short = str(eh.get("name", "enemy")).replace("npc_dota_hero_", "")
            fog_preds.append({
                "id": int(eh.get("id", 0)),
                "name": short,
                "last_x": round(lx, 1),
                "last_y": round(ly, 1),
                "pred_x": round(_clamp(px, -MAP_HALF, MAP_HALF), 1),
                "pred_y": round(_clamp(py, -MAP_HALF, MAP_HALF), 1),
                "dt": round(dt_f, 1),
                "confidence": round(conf, 2),
            })

        my_hp_frac = float(me.get("hp", 0.0)) / max(1.0, float(me.get("max_hp", 1.0)))
        close_threats = 0
        low_hp_enemy_near = False
        for eh in visible_enemies:
            if not eh.get("alive", True):
                continue
            ep = eh.get("pos") or {}
            ex, ey = float(ep.get("x", 0.0)), float(ep.get("y", 0.0))
            d2 = (ex - my_x) ** 2 + (ey - my_y) ** 2
            ehp_f = float(eh.get("hp", 0.0)) / max(1.0, float(eh.get("max_hp", 1.0)))
            if d2 < 900.0 ** 2 and ehp_f > my_hp_frac + 0.15:
                close_threats += 1
            if d2 < 1100.0 ** 2 and ehp_f < 0.30:
                low_hp_enemy_near = True

        intent_scores = self._compute_intent_scores(
            act_probs, win_p, death_p, gt, my_hp_frac, my_team, my_x, my_y,
            visible_enemies, fog_preds, close_threats, low_hp_enemy_near,
        )

        # Precision point-cast hint (e.g. Spark Wraith, Hook, Blink, Wards)
        point_cast_hint: dict[str, Any] | None = None
        if my_ready_ab_slots and not me.get("silenced"):
            ab_logits = out["ability_slot"][0, 0].cpu().numpy()
            best_ab = max(my_ready_ab_slots, key=lambda s: float(ab_logits[s]))
            point_cast_hint = {
                "x": round(_clamp(my_x + raw_dx, -MAP_HALF, MAP_HALF), 1),
                "y": round(_clamp(my_y + raw_dy, -MAP_HALF, MAP_HALF), 1),
                "slot": best_ab,
                "kind": "ability",
            }
        elif my_ready_it_slots:
            it_logits = out["item_slot"][0, 0].cpu().numpy()
            best_it = max(my_ready_it_slots, key=lambda s: float(it_logits[s]))
            point_cast_hint = {
                "x": round(_clamp(my_x + raw_dx, -MAP_HALF, MAP_HALF), 1),
                "y": round(_clamp(my_y + raw_dy, -MAP_HALF, MAP_HALF), 1),
                "slot": my_raw_it_slots.get(best_it, best_it),
                "kind": "item",
            }

        self.step_count += 1
        cmd: dict[str, Any] = {
            "action": "noop",
            "pred": ACTION_NAMES[act_cls],
            "win_prob": round(win_p, 3),
            "death_risk": round(death_p, 3),
            "is_v3": self.is_v3_ckpt,
            "intent_scores": intent_scores,
            "macro_goal": {"x": mx_wp, "y": my_wp},
            "move_offset": {
                "x": round(_clamp(my_x + dx, -MAP_HALF, MAP_HALF), 1),
                "y": round(_clamp(my_y + dy, -MAP_HALF, MAP_HALF), 1),
                "dx": dx,
                "dy": dy,
            },
        }
        if point_cast_hint is not None:
            cmd["point_cast_hint"] = point_cast_hint
        if fog_preds:
            cmd["fog_preds"] = fog_preds

        if my_hp_frac < 0.30 and close_threats > 0 and not (me.get("stunned") or me.get("hexed")):
            fx, fy = (-6900.0, -6400.0) if my_team == 2 else (6900.0, 6400.0)
            cmd.update({"action": "move_pos", "pred": "SAFETY_RETREAT", "pos": {"x": fx, "y": fy, "z": my_z}})
        elif act_cls == 1:
            tx, ty = round(my_x + dx, 1), round(my_y + dy, 1)
            if self.last_move_pos is None or (tx - self.last_move_pos[0]) ** 2 + (ty - self.last_move_pos[1]) ** 2 > 100.0 ** 2:
                self.last_move_pos = (tx, ty)
                cmd.update({"action": "move_pos", "pos": {"x": tx, "y": ty, "z": my_z}})
        elif act_cls == 2:
            fx, fy = (-6900.0, -6400.0) if my_team == 2 else (6900.0, 6400.0)
            in_own_fountain = (gx - fx) ** 2 + (gy - fy) ** 2 < 1600.0 ** 2
            if my_hp_frac > 0.80 and in_own_fountain:
                pass
            elif self.last_move_pos is None or (gx - self.last_move_pos[0]) ** 2 + (gy - self.last_move_pos[1]) ** 2 > 180.0 ** 2:
                self.last_move_pos = (gx, gy)
                cmd.update({"action": "move_pos", "pos": {"x": gx, "y": gy, "z": my_z}})
        elif act_cls == 3 and tg_id:
            cmd.update({"action": "attack_unit", "target_id": tg_id})
        elif act_cls == 4:
            cmd.update({"action": "attack_move", "pos": {"x": round(my_x + raw_dx, 1), "y": round(my_y + raw_dy, 1), "z": my_z}})
        elif act_cls in (5, 6, 7) and my_ready_ab_slots:
            ab_logits = out["ability_slot"][0, 0].cpu().numpy()
            best_ab = max(my_ready_ab_slots, key=lambda s: float(ab_logits[s]))
            cmd.update({"action": "cast_ability", "slot": best_ab})
            if act_cls == 6 and tg_id:
                cmd["target_id"] = tg_id
            elif act_cls == 7:
                cmd["pos"] = {"x": round(my_x + raw_dx, 1), "y": round(my_y + raw_dy, 1), "z": my_z}
        elif act_cls in (8, 9, 10) and my_ready_it_slots:
            it_logits = out["item_slot"][0, 0].cpu().numpy()
            best_it = max(my_ready_it_slots, key=lambda s: float(it_logits[s]))
            cmd.update({"action": "use_item", "slot": my_raw_it_slots.get(best_it, best_it)})
            if act_cls == 9 and tg_id:
                cmd["target_id"] = tg_id
            elif act_cls == 10:
                cmd["pos"] = {"x": round(my_x + raw_dx, 1), "y": round(my_y + raw_dy, 1), "z": my_z}
        elif act_cls == 11:
            cmd["action"] = "hold"

        if self.step_count % 10 == 1 or cmd["pred"] == "SAFETY_RETREAT":
            pos_str = f" ({cmd['pos']['x']:.0f},{cmd['pos']['y']:.0f})" if "pos" in cmd else ""
            fog_str = f" fog={len(fog_preds)}" if fog_preds else ""
            print(
                f"[live #{self.step_count}] pred={cmd['pred']} act={cmd['action']}{pos_str}{fog_str} "
                f"win={cmd['win_prob']*100:.1f}% dth={cmd['death_risk']*100:.1f}%",
                flush=True,
            )
        return cmd
