"""Live Neural Policy wrapper for OpenFive v2/v3 File IPC (RTX 3060 CUDA).

OpenFive v3 additions:
  - Encodes full v3 hero features: visible/dormant flag, time_since_seen, velocity (vx, vy),
    move_speed, is_moving, freshness decay, yaw, level, attack_range, is_night, and
    minimap channel 8 decaying last-seen enemy ghost!
  - Uses `local_sub_offset` to refine MOVE_OFFSET, ATTACK_MOVE, CAST_AB_POINT (Arc Warden
    Spark Wraith / Hook / Arrow / Chrono), and USE_ITEM_POINT (Blink / Wards / Force)
    to exact sub-cell world coordinates.
  - Emits `fog_preds` for every currently-fogged alive enemy hero so `openfive_bridge.lua`
    can visualize the LSTM's live chase/intercept belief state in-game!
  - Loads both v2 and v3 checkpoints cleanly (`strict=False` with clear status log).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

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


class LivePolicy:
    def __init__(self, ckpt_path: Path, cfg_path: Path, root: Path, device_str: str = "cuda"):
        self.cfg = load_config(cfg_path)
        self.vocab = GameVocab.load(root / self.cfg["data"]["mappings_dir"] / "vocab_v1.npz")
        self.device = torch.device("cuda" if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

        m_cfg = OpenFiveConfig(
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
            m_cfg,
            self.vocab.hero_features,
            self.vocab.ability_features,
            self.vocab.item_features,
        ).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        incompat = self.model.load_state_dict(state, strict=False)
        self.is_v3_ckpt = len(incompat.missing_keys) == 0
        if incompat.missing_keys:
            print(f"[live-policy] loaded legacy v2 ckpt (new v3 heads uninitialized: {len(incompat.missing_keys)} tensors)", flush=True)
        self.model.eval()

        self.hidden = None
        self.last_hero_id: int | None = None
        self.last_game_time: float = -1.0
        self.last_move_pos: tuple[float, float] | None = None
        self.step_count = 0
        print(
            f"[live-policy] loaded {ckpt_path.name} ({sum(p.numel() for p in self.model.parameters())/1e6:.2f}M) "
            f"v3={self.is_v3_ckpt} on {self.device}",
            flush=True,
        )

    def _reset_if_needed(self, self_unit: dict[str, Any], game_time: float) -> None:
        hid = self_unit.get("id")
        if hid != self.last_hero_id or game_time + 5.0 < self.last_game_time:
            self.hidden = self.model.init_hidden(1, self.device, torch.float32)
            self.last_hero_id = hid
            self.last_move_pos = None
            print(f"[live-policy] reset LSTM state (hero_id={hid}, t={game_time:.1f}s)", flush=True)
        self.last_game_time = game_time

    def __call__(self, snapshot: dict[str, Any]) -> dict[str, Any]:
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
            # OpenFive v3 fog & velocity features (slots 17..23)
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
            legal[12] = False  # build helper owns item buying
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

        act_cls = int(out["action_type"][0, 0].argmax().item())
        win_p = float(torch.sigmoid(out["win_prob"][0, 0]).item())
        death_p = float(torch.sigmoid(out["death_risk"][0, 0]).item())

        loc_logits = out["local_offset"][0, 0].clone()
        if not self.is_v3_ckpt:
            # Guard center-cell collapse only for legacy v2 ckpts
            center_idx = (LOCAL_GRID // 2) * LOCAL_GRID + (LOCAL_GRID // 2)
            loc_logits[center_idx] = torch.finfo(loc_logits.dtype).min
        loc_idx = int(loc_logits.argmax().item())
        if self.is_v3_ckpt and "local_sub_offset" in out:
            sub = out["local_sub_offset"][0, 0].cpu().numpy()
            dx, dy = local_grid_sub_to_xy(loc_idx, float(sub[0]), float(sub[1]), LOCAL_GRID)
        else:
            dx, dy = local_grid_sub_to_xy(loc_idx, 0.0, 0.0, LOCAL_GRID)
        dx, dy = round(dx, 1), round(dy, 1)

        glob_idx = int(out["global_grid"][0, 0].argmax().item())
        gx, gy = _grid_to_xy(glob_idx, GLOBAL_GRID, MAP_HALF)
        tg_slot = int(out["target_unit"][0, 0].argmax().item())
        tg_id = slot_to_ent_id.get(tg_slot)

        # Build live Fog-of-War enemy intercept predictions for overlay / chasing
        fog_preds: list[dict[str, Any]] = []
        if self.is_v3_ckpt and fogged_enemies and "enemy_fog_delta" in out:
            deltas = out["enemy_fog_delta"][0, 0].cpu().numpy()
            for eslot, eh, lx, ly, dt_f in fogged_enemies:
                if 0 <= eslot < NUM_ENEMY_SLOTS:
                    px = round(lx + float(deltas[eslot, 0]) * LOCAL_RADIUS, 1)
                    py = round(ly + float(deltas[eslot, 1]) * LOCAL_RADIUS, 1)
                    short = str(eh.get("name", "enemy")).replace("npc_dota_hero_", "")
                    fog_preds.append({
                        "name": short,
                        "last_x": round(lx, 1),
                        "last_y": round(ly, 1),
                        "pred_x": max(-MAP_HALF, min(MAP_HALF, px)),
                        "pred_y": max(-MAP_HALF, min(MAP_HALF, py)),
                        "dt": round(dt_f, 1),
                    })

        my_hp_frac = float(me.get("hp", 0.0)) / max(1.0, float(me.get("max_hp", 1.0)))
        close_threats = 0
        for eh in visible_enemies:
            ep = eh.get("pos") or {}
            ex, ey = float(ep.get("x", 0.0)), float(ep.get("y", 0.0))
            if (ex - my_x) ** 2 + (ey - my_y) ** 2 < 900.0 ** 2 and eh.get("alive", True):
                ehp_f = float(eh.get("hp", 0.0)) / max(1.0, float(eh.get("max_hp", 1.0)))
                if ehp_f > my_hp_frac + 0.15:
                    close_threats += 1

        self.step_count += 1
        cmd: dict[str, Any] = {
            "action": "noop",
            "pred": ACTION_NAMES[act_cls],
            "win_prob": round(win_p, 3),
            "death_risk": round(death_p, 3),
        }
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
            cmd.update({"action": "attack_move", "pos": {"x": round(my_x + dx, 1), "y": round(my_y + dy, 1), "z": my_z}})
        elif act_cls in (5, 6, 7) and my_ready_ab_slots:
            ab_logits = out["ability_slot"][0, 0].cpu().numpy()
            best_ab = max(my_ready_ab_slots, key=lambda s: float(ab_logits[s]))
            cmd.update({"action": "cast_ability", "slot": best_ab})
            if act_cls == 6 and tg_id:
                cmd["target_id"] = tg_id
            elif act_cls == 7:
                cmd["pos"] = {"x": round(my_x + dx, 1), "y": round(my_y + dy, 1), "z": my_z}
        elif act_cls in (8, 9, 10) and my_ready_it_slots:
            it_logits = out["item_slot"][0, 0].cpu().numpy()
            best_it = max(my_ready_it_slots, key=lambda s: float(it_logits[s]))
            cmd.update({"action": "use_item", "slot": my_raw_it_slots.get(best_it, best_it)})
            if act_cls == 9 and tg_id:
                cmd["target_id"] = tg_id
            elif act_cls == 10:
                cmd["pos"] = {"x": round(my_x + dx, 1), "y": round(my_y + dy, 1), "z": my_z}
        elif act_cls == 11:
            cmd["action"] = "hold"

        if self.step_count % 10 == 1 or cmd["pred"] == "SAFETY_RETREAT":
            pos_str = f" ({cmd['pos']['x']:.0f},{cmd['pos']['y']:.0f})" if "pos" in cmd else ""
            fog_str = f" fog={len(fog_preds)}" if fog_preds else ""
            print(f"[live #{self.step_count}] pred={cmd['pred']} act={cmd['action']}{pos_str}{fog_str} win={cmd['win_prob']*100:.1f}%", flush=True)
        return cmd
