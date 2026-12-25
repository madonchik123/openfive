"""Streaming Behavioral Cloning Dataset for OpenFive (supports BOTH schema v1 and v2).

For v2 shards (`extract-v2`), gives the model FULL OpenAI Five-grade context & exact labels:
  - 10 real heroes (pos, facing cos/sin, HP/MP, lvl, networth, gold, buyback CD, respawn,
    16 key unit_state64 flags: stun/silence/hex/root/disarm/muted/BKB/invis/invuln/smoke/...)
  - Full ability sets (slots 0..7: ID, level, cooldown_rem, mana_cost, charges, ready)
  - Full item sets (slots 0..10 incl. backpack, TP, neutral item: ID, cooldown_rem, charges)
  - Map entities: lane creeps, neutral jungle camps, towers/barracks/fort, wards, runes, roshan
  - Global context: game time, side, roshan alive, glyph CDs, team networth delta
  - EXACT 14-class factorized action labels resolved from CDotaUserMsgSpectatorPlayerUnitOrders:
      0=NOOP, 1=MOVE_OFFSET, 2=MOVE_GLOBAL, 3=ATTACK_UNIT, 4=ATTACK_MOVE,
      5=CAST_AB_NO_TARGET, 6=CAST_AB_TARGET, 7=CAST_AB_POINT,
      8=USE_ITEM_NO_TARGET, 9=USE_ITEM_TARGET, 10=USE_ITEM_POINT,
      11=STOP_HOLD, 12=PURCHASE_ITEM, 13=TRAIN_ABILITY
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

try:
    import orjson  # type: ignore

    def _loads(line: str | bytes):
        return orjson.loads(line)
except ImportError:
    def _loads(line: str | bytes):
        return json.loads(line)

import numpy as np
import torch
from torch.utils.data import IterableDataset
import zstandard as zstd

from src.common.game_vocab import GameVocab
from src.model.openfive import (
    ABILITY_DYNAMIC_DIM,
    GLOBAL_GRID,
    GLOBAL_SCALAR_DIM,
    ITEM_DYNAMIC_DIM,
    LOCAL_GRID,
    MAP_CHANNELS,
    NUM_ABILITY_SLOTS,
    NUM_HERO_SLOTS,
    NUM_ITEM_SLOTS,
    NUM_OTHER_UNITS,
    UNIT_SCALAR_DIM,
)

MAP_HALF = 8200.0
LOCAL_RADIUS = 1600.0

# Key DOTA_UNIT_STATE_* bits extracted into hero_scalars[24..40]
STATE_BITS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15, 22, 24, 30)


def _xy_to_grid(x: float, y: float, size: int, half: float = MAP_HALF) -> int:
    gx = int(np.clip((x + half) / (2.0 * half) * size, 0, size - 1))
    gy = int(np.clip((y + half) / (2.0 * half) * size, 0, size - 1))
    return gy * size + gx


def _local_xy_to_grid(dx: float, dy: float, size: int = LOCAL_GRID, radius: float = LOCAL_RADIUS) -> int:
    gx = int(np.clip((dx + radius) / (2.0 * radius) * size, 0, size - 1))
    gy = int(np.clip((dy + radius) / (2.0 * radius) * size, 0, size - 1))
    return gy * size + gx


def _item_slot_idx(raw_slot: int) -> int:
    if 0 <= raw_slot <= 8:
        return raw_slot
    if raw_slot == 15:
        return 9   # TP slot
    if raw_slot == 16:
        return 10  # neutral item slot
    return -1


def _parse_v1_item_slot(token: str) -> tuple[int, str]:
    slot_str, _, name = token.partition(":")
    try:
        return _item_slot_idx(int(slot_str)), name
    except ValueError:
        return -1, name


def _resolve_order_v2(
    o_type: int,
    ord_row: dict,
    my_x: float,
    my_y: float,
    ab_eid_to_slot: dict[int, int],
    it_eid_to_slot: dict[int, int],
) -> tuple[int, int, int]:
    """Returns (action_type_14, ability_slot_or_-100, item_slot_or_-100)."""
    ab_eid = int(ord_row.get("a", -1))
    xy = ord_row.get("xy")
    far = False
    if xy and len(xy) >= 2:
        dx, dy = float(xy[0]) - my_x, float(xy[1]) - my_y
        far = (dx * dx + dy * dy) > (LOCAL_RADIUS * 0.9) ** 2

    if o_type == 1:  # MOVE_TO_POSITION
        return (2 if far else 1), -100, -100
    if o_type in (2, 4):  # MOVE_TO_TARGET / ATTACK_TARGET
        return 3, -100, -100
    if o_type == 3:  # ATTACK_MOVE
        return 4, -100, -100
    if o_type in (10, 21):  # HOLD / STOP
        return 11, -100, -100
    if o_type == 16:  # PURCHASE_ITEM
        return 12, -100, -100
    if o_type == 11:  # TRAIN_ABILITY
        return 13, ab_eid_to_slot.get(ab_eid, -100), -100
    if o_type in (5, 6, 7, 8, 9):  # CAST_*
        if ab_eid in it_eid_to_slot:
            islot = it_eid_to_slot[ab_eid]
            if o_type in (8, 9):
                return 8, -100, islot
            if o_type in (6, 7):
                return 9, -100, islot
            return 10, -100, islot
        aslot = ab_eid_to_slot.get(ab_eid, -100)
        if o_type in (8, 9):
            return 5, aslot, -100
        if o_type in (6, 7):
            return 6, aslot, -100
        return 7, aslot, -100
    return -1, -100, -100


def _map_order_v1(o_type: int, ord_row: dict, my_x: float, my_y: float) -> int:
    xy = ord_row.get("xy")
    far = False
    if xy and len(xy) >= 2:
        dx, dy = float(xy[0]) - my_x, float(xy[1]) - my_y
        far = (dx * dx + dy * dy) > (LOCAL_RADIUS * 0.9) ** 2
    return {
        0: 0,
        1: 2 if far else 1,
        2: 3,
        3: 4,
        4: 3,
        5: 7,
        6: 6,
        7: 6,
        8: 5,
        9: 5,
        10: 11,
        11: 13,
        16: 12,
        21: 11,
    }.get(o_type, -1)


def load_shard_records(path: Path, vocab: GameVocab, winning_only: bool = False) -> list[dict]:
    with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
        raw = reader.read()
    lines = raw.splitlines()
    if not lines:
        return []
    header = _loads(lines[0])
    is_v2 = header.get("schema_version") == "v2"
    winner = int(header.get("winner", 0))
    hero_names_by_eid = {int(k): str(v) for k, v in (header.get("heroes") or {}).items()}

    samples: list[dict] = []
    for line in lines[1:]:
        if not line:
            continue
        frame = _loads(line)
        orders = frame.get("ord") or []
        heroes = frame.get("h") or []
        if not orders or not heroes:
            continue
        gt = float(frame.get("gt", 0.0))
        g_info = frame.get("g") or [0, 0.0, 0.0]
        raw_units = frame.get("u") if is_v2 else frame.get("tw")
        raw_units = raw_units or []
        hero_by_eid = {int(h[0]): h for h in heroes}

        for ord_row in orders:
            units = ord_row.get("u") or []
            if not units:
                continue
            eid = int(units[0])
            me = hero_by_eid.get(eid)
            if me is None:
                continue
            my_team = int(me[2] if is_v2 else me[1])
            if winning_only and winner in (2, 3) and my_team != winner:
                continue
            o_type = int(ord_row.get("o", -1))
            my_x = float(me[10] if is_v2 else me[9])
            my_y = float(me[11] if is_v2 else me[10])

            ab_eid_to_slot: dict[int, int] = {}
            it_eid_to_slot: dict[int, int] = {}
            if is_v2:
                for ab in me[18] or []:
                    ab_eid_to_slot[int(ab[1])] = int(ab[0])
                for it in me[19] or []:
                    isl = _item_slot_idx(int(it[0]))
                    if isl >= 0:
                        it_eid_to_slot[int(it[1])] = isl
                act_cls, y_ab_slot, y_it_slot = _resolve_order_v2(
                    o_type, ord_row, my_x, my_y, ab_eid_to_slot, it_eid_to_slot
                )
            else:
                act_cls = _map_order_v1(o_type, ord_row, my_x, my_y)
                y_ab_slot, y_it_slot = -100, -100

            if act_cls < 0:
                continue

            hero_ids = np.zeros((NUM_HERO_SLOTS,), dtype=np.int64)
            hero_sc = np.zeros((NUM_HERO_SLOTS, UNIT_SCALAR_DIM), dtype=np.float32)
            hero_mask = np.zeros((NUM_HERO_SLOTS,), dtype=bool)
            ab_ids = np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=np.int64)
            ab_dyn = np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS, ABILITY_DYNAMIC_DIM), dtype=np.float32)
            ab_mask = np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=bool)
            it_ids = np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=np.int64)
            it_dyn = np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS, ITEM_DYNAMIC_DIM), dtype=np.float32)
            it_mask = np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=bool)
            minimap = np.zeros((MAP_CHANNELS, 16, 16), dtype=np.float32)

            team_pos = 2 if is_v2 else 1
            allies = [h for h in heroes if int(h[team_pos]) == my_team and int(h[0]) != eid][:4]
            enemies = [h for h in heroes if int(h[team_pos]) != my_team][:5]
            slot_eids: dict[int, int] = {}

            def fill_hero(slot: int, h: list, ch_map: int) -> None:
                h_eid = int(h[0])
                slot_eids[h_eid] = slot
                short = hero_names_by_eid.get(h_eid, "")
                hero_ids[slot] = vocab.hero_to_idx.get(f"npc_dota_hero_{short.lower()}", 0)
                hero_mask[slot] = True
                if is_v2:
                    t_num = int(h[2])
                    hp, max_hp = float(h[3]), max(1.0, float(h[4]))
                    mp, max_mp = float(h[5]), max(1.0, float(h[6]))
                    lvl, ab_pts, atk_r = float(h[7]), float(h[8]), float(h[9])
                    hx, hy, yaw = float(h[10]), float(h[11]), math.radians(float(h[12]))
                    ustate = int(h[13])
                    nw, gold, respawn, bb_cd = float(h[14]), float(h[15]), float(h[16]), float(h[17])
                    hero_sc[slot, 11] = math.cos(yaw)
                    hero_sc[slot, 12] = math.sin(yaw)
                    hero_sc[slot, 13] = math.log1p(max(0.0, nw)) / math.log1p(50000.0)
                    hero_sc[slot, 14] = math.log1p(max(0.0, gold)) / math.log1p(15000.0)
                    hero_sc[slot, 15] = min(1.0, max(0.0, respawn) / 120.0)
                    hero_sc[slot, 16] = min(1.0, max(0.0, bb_cd) / 480.0)
                    for bi, bit in enumerate(STATE_BITS):
                        hero_sc[slot, 24 + bi] = 1.0 if ((ustate >> bit) & 1) else 0.0
                    for ab in h[18] or []:
                        aslot, aname, alvl, cd_rem, mc, ch = int(ab[0]), str(ab[2]), float(ab[3]), float(ab[4]), float(ab[5]), float(ab[6])
                        if 0 <= aslot < NUM_ABILITY_SLOTS:
                            aid = vocab.ability_to_idx.get(aname, 0)
                            ab_ids[slot, aslot] = aid
                            ab_mask[slot, aslot] = aid > 0
                            ab_dyn[slot, aslot, 0] = alvl / 4.0
                            ab_dyn[slot, aslot, 1] = min(1.0, cd_rem / 120.0)
                            ab_dyn[slot, aslot, 2] = 1.0 if (alvl > 0 and cd_rem <= 0.0 and mp >= mc) else 0.0
                            ab_dyn[slot, aslot, 3] = min(1.0, mc / 500.0)
                            ab_dyn[slot, aslot, 4] = min(1.0, ch / 10.0)
                    for it in h[19] or []:
                        isl, iname, cd_rem, ch = _item_slot_idx(int(it[0])), str(it[2]), float(it[3]), float(it[4])
                        if 0 <= isl < NUM_ITEM_SLOTS:
                            iid = vocab.item_to_idx.get(iname.replace("item_", ""), vocab.item_to_idx.get(iname, 0))
                            it_ids[slot, isl] = iid
                            it_mask[slot, isl] = iid > 0
                            it_dyn[slot, isl, 0] = 1.0
                            it_dyn[slot, isl, 1] = min(1.0, cd_rem / 120.0)
                            it_dyn[slot, isl, 2] = 1.0 if cd_rem <= 0.0 else 0.0
                            it_dyn[slot, isl, 3] = min(1.0, ch / 20.0)
                else:
                    t_num = int(h[1])
                    hp, max_hp = float(h[2]), max(1.0, float(h[3]))
                    mp, max_mp = float(h[4]), max(1.0, float(h[5]))
                    lvl, ab_pts, atk_r = float(h[6]), float(h[7]), float(h[8])
                    hx, hy = float(h[9]), float(h[10])
                    for tok in h[11] or []:
                        isl, iname = _parse_v1_item_slot(str(tok))
                        if 0 <= isl < NUM_ITEM_SLOTS:
                            iid = vocab.item_to_idx.get(iname.replace("item_", ""), vocab.item_to_idx.get(iname, 0))
                            it_ids[slot, isl] = iid
                            it_mask[slot, isl] = iid > 0
                            it_dyn[slot, isl, 0] = 1.0

                hero_sc[slot, 0] = hp / max_hp
                hero_sc[slot, 1] = mp / max_mp
                hero_sc[slot, 2] = hx / MAP_HALF
                hero_sc[slot, 3] = hy / MAP_HALF
                hero_sc[slot, 4] = np.clip((hx - my_x) / LOCAL_RADIUS, -4.0, 4.0)
                hero_sc[slot, 5] = np.clip((hy - my_y) / LOCAL_RADIUS, -4.0, 4.0)
                hero_sc[slot, 6] = lvl / 30.0
                hero_sc[slot, 7] = ab_pts / 5.0
                hero_sc[slot, 8] = atk_r / 800.0
                hero_sc[slot, 9] = 1.0 if hp > 0 else 0.0
                hero_sc[slot, 10] = 1.0 if t_num == my_team else -1.0
                mx = int(np.clip((hx + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                my = int(np.clip((hy + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                minimap[ch_map, my, mx] += 1.0

            fill_hero(0, me, 0)
            for i, ah in enumerate(allies, start=1):
                fill_hero(i, ah, 1)
            for i, eh in enumerate(enemies, start=5):
                fill_hero(i, eh, 2)

            # Prioritize nearest non-hero entities (creeps, neutrals, towers, wards, runes, roshan)
            scored_units = []
            for u in raw_units:
                ux = float(u[5] if is_v2 else u[4])
                uy = float(u[6] if is_v2 else u[5])
                d2 = (ux - my_x) ** 2 + (uy - my_y) ** 2
                ukind = int(u[2])
                # Always keep towers/forts/roshan high priority alongside nearby creeps/neutrals
                pri = 0.0 if (is_v2 and ukind in (2, 3, 4, 8)) else d2
                scored_units.append((pri, u))
            scored_units.sort(key=lambda x: x[0])

            unit_kinds = np.zeros((NUM_OTHER_UNITS,), dtype=np.int64)
            unit_sc = np.zeros((NUM_OTHER_UNITS, UNIT_SCALAR_DIM), dtype=np.float32)
            unit_mask = np.zeros((NUM_OTHER_UNITS,), dtype=bool)
            for ui, (_, u) in enumerate(scored_units[:NUM_OTHER_UNITS]):
                u_eid, u_team, u_kind = int(u[0]), int(u[1]), int(u[2])
                if is_v2:
                    u_hp, u_max_hp, ux, uy = float(u[3]), max(1.0, float(u[4])), float(u[5]), float(u[6])
                else:
                    u_hp, u_max_hp, ux, uy = float(u[3]), 2500.0, float(u[4]), float(u[5])
                slot_eids[u_eid] = NUM_HERO_SLOTS + ui
                unit_kinds[ui] = 1 + min(14, max(0, u_kind))
                unit_mask[ui] = True
                unit_sc[ui, 0] = u_hp / u_max_hp
                unit_sc[ui, 2] = ux / MAP_HALF
                unit_sc[ui, 3] = uy / MAP_HALF
                unit_sc[ui, 4] = np.clip((ux - my_x) / LOCAL_RADIUS, -4.0, 4.0)
                unit_sc[ui, 5] = np.clip((uy - my_y) / LOCAL_RADIUS, -4.0, 4.0)
                unit_sc[ui, 9] = 1.0
                unit_sc[ui, 10] = 1.0 if u_team == my_team else (-1.0 if u_team in (2, 3) else 0.0)
                mx = int(np.clip((ux + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                my = int(np.clip((uy + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                ch = 3 if u_team == my_team else (4 if u_team in (2, 3) else 5)
                if is_v2 and u_kind in (0, 1):
                    ch = 6 if u_kind == 0 else 7
                minimap[ch, my, mx] += 1.0

            g_sc = np.zeros((GLOBAL_SCALAR_DIM,), dtype=np.float32)
            g_sc[0] = math.log1p(max(0.0, gt)) / math.log1p(3600.0)
            g_sc[1] = 1.0 if my_team == 2 else -1.0
            g_sc[2] = float(len(allies)) / 4.0
            g_sc[3] = float(len(enemies)) / 5.0
            if is_v2:
                g_sc[4] = float(g_info[0])
                g_sc[5] = min(1.0, float(g_info[1]) / 300.0)
                g_sc[6] = min(1.0, float(g_info[2]) / 300.0)

            xy = ord_row.get("xy")
            if xy and len(xy) >= 2:
                tx, ty = float(xy[0]), float(xy[1])
                local_lbl = _local_xy_to_grid(tx - my_x, ty - my_y)
                global_lbl = _xy_to_grid(tx, ty, GLOBAL_GRID)
            else:
                local_lbl = _local_xy_to_grid(0.0, 0.0)
                global_lbl = _xy_to_grid(my_x, my_y, GLOBAL_GRID)

            tg_eid = int(ord_row.get("tg", 0))
            target_lbl = slot_eids.get(tg_eid, -100)
            buy_lbl = vocab.item_id_to_idx.get(int(ord_row.get("a", 0)), -100) if act_cls == 12 else -100

            samples.append({
                "obs": {
                    "hero_ids": hero_ids,
                    "hero_scalars": hero_sc,
                    "hero_mask": hero_mask,
                    "hero_ab_ids": ab_ids,
                    "hero_ab_dyn": ab_dyn,
                    "hero_ab_mask": ab_mask,
                    "hero_item_ids": it_ids,
                    "hero_item_dyn": it_dyn,
                    "hero_item_mask": it_mask,
                    "unit_kinds": unit_kinds,
                    "unit_scalars": unit_sc,
                    "unit_mask": unit_mask,
                    "global_scalars": g_sc,
                    "minimap": minimap,
                },
                "y_action": act_cls,
                "y_ab_slot": y_ab_slot,
                "y_item_slot": y_it_slot,
                "y_target": target_lbl,
                "y_local": local_lbl,
                "y_global": global_lbl,
                "y_buy": buy_lbl,
                "y_win": 1.0 if my_team == winner else 0.0,
            })
    return samples


class ReplaySequenceDataset(IterableDataset):
    """Yields fixed T-step sequences from a directory of `.jsonl.zst` shards."""

    def __init__(
        self,
        shard_paths: list[Path],
        vocab: GameVocab,
        seq_len: int = 16,
        winning_only: bool = False,
        shuffle: bool = True,
        start_shard: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.vocab = vocab
        self.seq_len = seq_len
        self.winning_only = winning_only
        self.shuffle = shuffle
        self.start_shard = start_shard
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, object]]:
        worker_info = torch.utils.data.get_worker_info()
        paths = self.shard_paths[self.start_shard:]
        if worker_info is not None:
            paths = paths[worker_info.id :: worker_info.num_workers]
            rng = random.Random(self.seed + worker_info.id * 9973)
        else:
            rng = random.Random(self.seed)
        if self.shuffle:
            paths = list(paths)
            rng.shuffle(paths)
        for p in paths:
            t0 = time.monotonic()
            try:
                recs = load_shard_records(p, self.vocab, winning_only=self.winning_only)
            except Exception as exc:
                print(f"[data] skipping unreadable shard {p.name}: {exc}", flush=True)
                continue
            n_seq = len(recs) // self.seq_len
            print(f"[data] loaded {p.name}: {len(recs)} steps ({n_seq} seqs) in {time.monotonic() - t0:.1f}s", flush=True)
            idxs = list(range(n_seq))
            if self.shuffle:
                rng.shuffle(idxs)
            for s in idxs:
                chunk = recs[s * self.seq_len : (s + 1) * self.seq_len]
                obs = {
                    k: torch.from_numpy(np.stack([c["obs"][k] for c in chunk], axis=0))
                    for k in chunk[0]["obs"].keys()
                }
                yield {
                    "obs": obs,
                    "y_action": torch.tensor([c["y_action"] for c in chunk], dtype=torch.long),
                    "y_ab_slot": torch.tensor([c["y_ab_slot"] for c in chunk], dtype=torch.long),
                    "y_item_slot": torch.tensor([c["y_item_slot"] for c in chunk], dtype=torch.long),
                    "y_target": torch.tensor([c["y_target"] for c in chunk], dtype=torch.long),
                    "y_local": torch.tensor([c["y_local"] for c in chunk], dtype=torch.long),
                    "y_global": torch.tensor([c["y_global"] for c in chunk], dtype=torch.long),
                    "y_buy": torch.tensor([c["y_buy"] for c in chunk], dtype=torch.long),
                    "y_win": torch.tensor([c["y_win"] for c in chunk], dtype=torch.float32),
                }
