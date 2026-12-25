"""Streaming Behavioral Cloning Dataset for OpenFive `.jsonl.zst` replay shards.

Reads the compact shards produced by `parser/target/release/openfive_replay extract`:
  - Pairs every hero's live state with the EXACT ground-truth player unit order
    issued for that hero (CDotaUserMsgSpectatorPlayerUnitOrders)!
  - Encodes heroes, items, towers, positions (normalized to [-1, 1] over Dota's map
    bounds ~[-8200, 8200]), and 16x16 minimap density channels.
  - Maps Dota 2 UnitOrder integers into OpenFive's factorized action heads:
      * action_type (11 classes)
      * local_offset (17x17 relative grid around hero)
      * global_grid (32x32 map grid)
      * target_unit (matched entity slot index when target_index is a hero/tower)
      * buy_item (item vocab index for PURCHASE_ITEM orders)
      * win_target (1.0 if hero's team won, 0.0 if lost — used for win-prob & AWR!)
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterator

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

# Dota 2 Enum.UnitOrder -> OpenFive action_type index
ORDER_TO_ACTION = {
    0: 0,   # NONE -> noop
    1: 1,   # MOVE_TO_POSITION -> move_offset
    2: 2,   # MOVE_TO_TARGET -> attack_unit / follow
    3: 3,   # ATTACK_MOVE -> attack_move
    4: 2,   # ATTACK_TARGET -> attack_unit
    5: 4,   # CAST_POSITION -> cast_ability
    6: 4,   # CAST_TARGET -> cast_ability
    7: 4,   # CAST_TARGET_TREE -> cast_ability
    8: 4,   # CAST_NO_TARGET -> cast_ability
    9: 4,   # CAST_TOGGLE -> cast_ability
    10: 7,  # HOLD_POSITION -> stop_hold
    11: 9,  # TRAIN_ABILITY -> level_ability
    15: 10, # PICKUP_RUNE -> pickup_rune
    16: 8,  # PURCHASE_ITEM -> buy_item
    21: 7,  # STOP -> stop_hold
}


def _xy_to_grid(x: float, y: float, size: int, half: float = MAP_HALF) -> int:
    gx = int(np.clip((x + half) / (2.0 * half) * size, 0, size - 1))
    gy = int(np.clip((y + half) / (2.0 * half) * size, 0, size - 1))
    return gy * size + gx


def _local_xy_to_grid(dx: float, dy: float, size: int = LOCAL_GRID, radius: float = LOCAL_RADIUS) -> int:
    gx = int(np.clip((dx + radius) / (2.0 * radius) * size, 0, size - 1))
    gy = int(np.clip((dy + radius) / (2.0 * radius) * size, 0, size - 1))
    return gy * size + gx


def _parse_item_slot(token: str) -> tuple[int, str]:
    slot_str, _, name = token.partition(":")
    try:
        slot = int(slot_str)
    except ValueError:
        slot = -1
    if 0 <= slot <= 8:
        return slot, name
    if slot == 15:
        return 9, name   # TP slot
    if slot == 16:
        return 10, name  # neutral slot
    return -1, name


def load_shard_records(path: Path, vocab: GameVocab, winning_only: bool = False) -> list[dict]:
    """Converts one .jsonl.zst replay shard into hero-centric (obs, label) step dicts."""
    raw = zstd.ZstdDecompressor().decompress(path.read_bytes())
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    if not lines:
        return []
    header = json.loads(lines[0])
    winner = int(header.get("winner", 0))
    hero_names_by_eid = {int(k): str(v) for k, v in (header.get("heroes") or {}).items()}

    samples: list[dict] = []
    for line in lines[1:]:
        if not line:
            continue
        frame = json.loads(line)
        orders = frame.get("ord") or []
        if not orders:
            continue
        heroes = frame.get("h") or []
        if not heroes:
            continue
        towers = frame.get("tw") or []
        gt = float(frame.get("gt", 0.0))

        # Index heroes by entity id: [eid, team, hp, max_hp, mana, max_mana, lvl, ab_pts, atk_r, x, y, items]
        hero_by_eid = {int(h[0]): h for h in heroes}
        for ord_row in orders:
            units = ord_row.get("u") or []
            if not units:
                continue
            eid = int(units[0])
            me = hero_by_eid.get(eid)
            if me is None:
                continue
            my_team = int(me[1])
            if winning_only and winner in (2, 3) and my_team != winner:
                continue
            o_type = int(ord_row.get("o", 0))
            if o_type not in ORDER_TO_ACTION:
                continue
            act_cls = ORDER_TO_ACTION[o_type]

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

            allies = [h for h in heroes if int(h[1]) == my_team and int(h[0]) != eid][:4]
            enemies = [h for h in heroes if int(h[1]) != my_team][:5]
            my_x, my_y = float(me[9]), float(me[10])
            slot_eids: dict[int, int] = {}

            def fill_hero(slot: int, h: list, ch_map: int) -> None:
                h_eid = int(h[0])
                slot_eids[h_eid] = slot
                short = hero_names_by_eid.get(h_eid, "")
                full_name = f"npc_dota_hero_{short.lower()}"
                hero_ids[slot] = vocab.hero_to_idx.get(full_name, 0)
                hero_mask[slot] = True
                hp, max_hp = float(h[2]), max(1.0, float(h[3]))
                mp, max_mp = float(h[4]), max(1.0, float(h[5]))
                hx, hy = float(h[9]), float(h[10])
                hero_sc[slot, 0] = hp / max_hp
                hero_sc[slot, 1] = mp / max_mp
                hero_sc[slot, 2] = hx / MAP_HALF
                hero_sc[slot, 3] = hy / MAP_HALF
                hero_sc[slot, 4] = (hx - my_x) / LOCAL_RADIUS
                hero_sc[slot, 5] = (hy - my_y) / LOCAL_RADIUS
                hero_sc[slot, 6] = float(h[6]) / 30.0
                hero_sc[slot, 7] = float(h[7]) / 5.0
                hero_sc[slot, 8] = float(h[8]) / 800.0
                hero_sc[slot, 9] = 1.0 if hp > 0 else 0.0
                hero_sc[slot, 10] = 1.0 if int(h[1]) == my_team else -1.0
                mx = int(np.clip((hx + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                my = int(np.clip((hy + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                minimap[ch_map, my, mx] += 1.0
                for tok in h[11] or []:
                    islot, iname = _parse_item_slot(str(tok))
                    if 0 <= islot < NUM_ITEM_SLOTS:
                        iid = vocab.item_to_idx.get(iname.replace("item_", ""), vocab.item_to_idx.get(iname, 0))
                        it_ids[slot, islot] = iid
                        it_mask[slot, islot] = iid > 0
                        it_dyn[slot, islot, 0] = 1.0

            fill_hero(0, me, 0)
            for i, ah in enumerate(allies, start=1):
                fill_hero(i, ah, 1)
            for i, eh in enumerate(enemies, start=5):
                fill_hero(i, eh, 2)

            unit_kinds = np.zeros((NUM_OTHER_UNITS,), dtype=np.int64)
            unit_sc = np.zeros((NUM_OTHER_UNITS, UNIT_SCALAR_DIM), dtype=np.float32)
            unit_mask = np.zeros((NUM_OTHER_UNITS,), dtype=bool)
            for ui, tw in enumerate(towers[:NUM_OTHER_UNITS]):
                t_eid, t_team, t_kind, t_hp, tx, ty = int(tw[0]), int(tw[1]), int(tw[2]), float(tw[3]), float(tw[4]), float(tw[5])
                slot_eids[t_eid] = NUM_HERO_SLOTS + ui
                unit_kinds[ui] = 1 + t_kind
                unit_mask[ui] = True
                unit_sc[ui, 0] = t_hp / 2500.0
                unit_sc[ui, 2] = tx / MAP_HALF
                unit_sc[ui, 3] = ty / MAP_HALF
                unit_sc[ui, 4] = (tx - my_x) / LOCAL_RADIUS
                unit_sc[ui, 5] = (ty - my_y) / LOCAL_RADIUS
                unit_sc[ui, 9] = 1.0
                unit_sc[ui, 10] = 1.0 if t_team == my_team else -1.0
                mx = int(np.clip((tx + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                my = int(np.clip((ty + MAP_HALF) / (2.0 * MAP_HALF) * 16, 0, 15))
                minimap[3 if t_team == my_team else 4, my, mx] += 1.0

            g_sc = np.zeros((GLOBAL_SCALAR_DIM,), dtype=np.float32)
            g_sc[0] = math.log1p(max(0.0, gt)) / math.log1p(3600.0)
            g_sc[1] = 1.0 if my_team == 2 else -1.0
            g_sc[2] = float(len(allies)) / 4.0
            g_sc[3] = float(len(enemies)) / 5.0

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
            buy_lbl = -100
            if act_cls == 8:  # PURCHASE_ITEM
                buy_lbl = vocab.item_id_to_idx.get(int(ord_row.get("a", 0)), -100)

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
        rng = random.Random(self.seed)
        paths = self.shard_paths[self.start_shard:]
        if self.shuffle:
            paths = list(paths)
            rng.shuffle(paths)
        for p in paths:
            recs = load_shard_records(p, self.vocab, winning_only=self.winning_only)
            n_seq = len(recs) // self.seq_len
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
                    "y_target": torch.tensor([c["y_target"] for c in chunk], dtype=torch.long),
                    "y_local": torch.tensor([c["y_local"] for c in chunk], dtype=torch.long),
                    "y_global": torch.tensor([c["y_global"] for c in chunk], dtype=torch.long),
                    "y_buy": torch.tensor([c["y_buy"] for c in chunk], dtype=torch.long),
                    "y_win": torch.tensor([c["y_win"] for c in chunk], dtype=torch.float32),
                }
