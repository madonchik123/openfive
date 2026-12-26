"""Fast streaming Behavioral Cloning Dataset for OpenFive.

Key OpenFive features:
  - Fixed 2x coordinate scale bug in `_local_xy_to_grid` (`INV_2_LOCAL_R` instead of `INV_LOCAL_R`),
    so (0, 0) maps cleanly to the center cell (8, 8) instead of clamping to the edge!
  - Continuous sub-cell residual target `y_local_sub` in [-0.5, +0.5] for exact
    Arc Warden Spark Wraith / Hook / Arrow / Blink / Ward placement.
  - Real per-hero velocity tracking (`vx, vy, move_speed, is_moving`) in hero_scalars[19..22].
  - Simulated Dota 2 Fog of War (day/night cycle, ally hero + tower + creep vision radii):
    hidden enemies are frozen at `last_seen_pos` with time-decayed cooldowns, `is_visible=0`,
    `time_since_seen_log`, and `pos_freshness_decay` in hero_scalars[17, 18, 23], plus a
    decaying last-seen ghost on minimap channel 8.
  - Ground-truth Fog-of-War belief supervision: `y_enemy_fog_grid` (5,),
    `y_enemy_fog_delta` (5, 2), and `y_enemy_fog_mask` (5,).
  - Per-hero chronological sequence grouping (`iter_hero_sequences`) so every LSTM
    sequence tracks ONE hero across time instead of interleaving all 10 heroes!
  - Backward-compatible `TensorShardDataset` that supports both native v3 `.npz` shards
    and older v2 `.npz` shards (with on-the-fly fog masking augmentation).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset
import zstandard as zstd

try:
    import orjson  # type: ignore

    def _loads(line: str | bytes):
        return orjson.loads(line)
except ImportError:
    def _loads(line: str | bytes):
        return json.loads(line)

from src.common.game_vocab import GameVocab
from src.model.openfive import (
    ABILITY_DYNAMIC_DIM,
    GLOBAL_GRID,
    GLOBAL_SCALAR_DIM,
    ITEM_DYNAMIC_DIM,
    LOCAL_GRID,
    MAP_CHANNELS,
    NUM_ABILITY_SLOTS,
    NUM_ENEMY_SLOTS,
    NUM_HERO_SLOTS,
    NUM_ITEM_SLOTS,
    NUM_OTHER_UNITS,
    UNIT_SCALAR_DIM,
)

MAP_HALF = 8200.0
LOCAL_RADIUS = 1600.0
INV_MAP_HALF = 1.0 / MAP_HALF
INV_LOCAL_R = 1.0 / LOCAL_RADIUS
INV_2_MAP_HALF = 1.0 / (2.0 * MAP_HALF)
INV_2_LOCAL_R = 1.0 / (2.0 * LOCAL_RADIUS)
LOG_3600 = math.log1p(3600.0)
LOG_60 = math.log1p(60.0)
LOG_50K = math.log1p(50000.0)
LOG_15K = math.log1p(15000.0)
FOG_MAX_SUPERVISE_SEC = 25.0
DAY_NIGHT_PERIOD_SEC = 300.0

# Key DOTA_UNIT_STATE_* bits extracted into hero_scalars[24..40]
STATE_BITS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15, 22, 24, 30)

OBS_KEYS = (
    "hero_ids", "hero_scalars", "hero_mask",
    "hero_ab_ids", "hero_ab_dyn", "hero_ab_mask",
    "hero_item_ids", "hero_item_dyn", "hero_item_mask",
    "unit_kinds", "unit_scalars", "unit_mask",
    "global_scalars", "minimap",
)
V2_LABEL_KEYS = ("y_action", "y_ab_slot", "y_item_slot", "y_target", "y_local", "y_global", "y_buy", "y_win")
V3_EXTRA_LABEL_KEYS = (
    "y_local_sub",
    "y_enemy_fog_grid",
    "y_enemy_fog_delta",
    "y_enemy_fog_mask",
    "y_macro_wp",
    "y_death_10s",
)


def _xy_to_grid(x: float, y: float, size: int) -> int:
    gx = int((x + MAP_HALF) * INV_2_MAP_HALF * size)
    gy = int((y + MAP_HALF) * INV_2_MAP_HALF * size)
    if gx < 0:
        gx = 0
    elif gx >= size:
        gx = size - 1
    if gy < 0:
        gy = 0
    elif gy >= size:
        gy = size - 1
    return gy * size + gx


def _local_xy_to_grid_and_sub(dx: float, dy: float, size: int = LOCAL_GRID) -> tuple[int, float, float]:
    """Maps relative (dx, dy) in [-LOCAL_RADIUS, +LOCAL_RADIUS] to (cell_idx, sub_dx, sub_dy)."""
    fx = (dx + LOCAL_RADIUS) * INV_2_LOCAL_R * size
    fy = (dy + LOCAL_RADIUS) * INV_2_LOCAL_R * size
    if fx < 0.0:
        gx, sx = 0, -0.5
    elif fx >= size:
        gx, sx = size - 1, 0.5
    else:
        gx = int(fx)
        sx = (fx - gx) - 0.5
    if fy < 0.0:
        gy, sy = 0, -0.5
    elif fy >= size:
        gy, sy = size - 1, 0.5
    else:
        gy = int(fy)
        sy = (fy - gy) - 0.5
    return gy * size + gx, sx, sy


def _local_xy_to_grid(dx: float, dy: float, size: int = LOCAL_GRID) -> int:
    idx, _, _ = _local_xy_to_grid_and_sub(dx, dy, size)
    return idx


def local_grid_sub_to_xy(idx: int, sub_dx: float = 0.0, sub_dy: float = 0.0, size: int = LOCAL_GRID) -> tuple[float, float]:
    """Inverse of _local_xy_to_grid_and_sub: recovers exact world offset (dx, dy)."""
    gy, gx = divmod(idx, size)
    cell = (2.0 * LOCAL_RADIUS) / size
    dx = (gx + 0.5 + max(-0.5, min(0.5, sub_dx))) * cell - LOCAL_RADIUS
    dy = (gy + 0.5 + max(-0.5, min(0.5, sub_dy))) * cell - LOCAL_RADIUS
    return dx, dy


def _item_slot_idx(raw_slot: int) -> int:
    if 0 <= raw_slot <= 8:
        return raw_slot
    if raw_slot == 15:
        return 9
    if raw_slot == 16:
        return 10
    return -1


def _resolve_order_v2(
    o_type: int,
    ab_eid: int,
    xy,
    my_x: float,
    my_y: float,
    ab_eid_to_slot: dict[int, int],
    it_eid_to_slot: dict[int, int],
) -> tuple[int, int, int]:
    far = False
    if xy and len(xy) >= 2:
        dx = xy[0] - my_x
        dy = xy[1] - my_y
        far = (dx * dx + dy * dy) > (LOCAL_RADIUS * 0.9) ** 2

    if o_type == 1:
        return (2 if far else 1), -100, -100
    if o_type == 2 or o_type == 4:
        return 3, -100, -100
    if o_type == 3:
        return 4, -100, -100
    if o_type == 10 or o_type == 21:
        return 11, -100, -100
    if o_type == 16:
        return 12, -100, -100
    if o_type == 11:
        return 13, ab_eid_to_slot.get(ab_eid, -100), -100
    if 5 <= o_type <= 9:
        if ab_eid in it_eid_to_slot:
            islot = it_eid_to_slot[ab_eid]
            if o_type >= 8:
                return 8, -100, islot
            if o_type >= 6:
                return 9, -100, islot
            return 10, -100, islot
        aslot = ab_eid_to_slot.get(ab_eid, -100)
        if o_type >= 8:
            return 5, aslot, -100
        if o_type >= 6:
            return 6, aslot, -100
        return 7, aslot, -100
    return -1, -100, -100


def _map_order_v1(o_type: int, xy, my_x: float, my_y: float) -> int:
    if o_type == 1:
        if xy and len(xy) >= 2:
            dx = xy[0] - my_x
            dy = xy[1] - my_y
            if (dx * dx + dy * dy) > (LOCAL_RADIUS * 0.9) ** 2:
                return 2
        return 1
    return {
        0: 0, 2: 3, 3: 4, 4: 3, 5: 7, 6: 6, 7: 6,
        8: 5, 9: 5, 10: 11, 11: 13, 16: 12, 21: 11,
    }.get(o_type, -1)


def _is_point_visible_to_team(
    ex: float,
    ey: float,
    team_hero_xy: list[tuple[float, float]],
    hero_vr2: float,
    ally_u_xs: np.ndarray | None,
    ally_u_ys: np.ndarray | None,
    ally_u_vr2: np.ndarray | None,
) -> bool:
    for hx, hy in team_hero_xy:
        dx = ex - hx
        dy = ey - hy
        if dx * dx + dy * dy <= hero_vr2:
            return True
    if ally_u_xs is not None and ally_u_xs.size > 0:
        dx = ally_u_xs - ex
        dy = ally_u_ys - ey
        if bool(np.any(dx * dx + dy * dy <= ally_u_vr2)):
            return True
    return False


def iter_shard_samples(
    path: Path,
    vocab: GameVocab,
    winning_only: bool = False,
    simulate_fog: bool = True,
) -> Iterator[dict]:
    """Streams hero-centric (obs, label) dicts one by one as the shard is parsed."""
    with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
        raw = reader.read()
    lines = raw.splitlines()
    if not lines:
        return
    header = _loads(lines[0])
    is_v2 = header.get("schema_version") == "v2"
    winner = int(header.get("winner", 0))
    hero_to_idx = vocab.hero_to_idx
    ab_to_idx = vocab.ability_to_idx
    it_to_idx = vocab.item_to_idx
    it_id_to_idx = vocab.item_id_to_idx
    hero_idx_by_eid = {
        int(k): hero_to_idx.get(f"npc_dota_hero_{str(v).lower()}", 0)
        for k, v in (header.get("heroes") or {}).items()
    }
    team_pos = 2 if is_v2 else 1
    x_pos = 10 if is_v2 else 9
    y_pos = 11 if is_v2 else 10
    hp_pos = 3 if is_v2 else 2

    vel_state: dict[int, tuple[float, float, float, float, float, float]] = {}
    enemy_mem: dict[tuple[int, int], dict] = {}

    for line in lines[1:]:
        if not line:
            continue
        frame = _loads(line)
        heroes = frame.get("h")
        if not heroes:
            continue

        gt = float(frame.get("gt", 0.0))
        if gt <= 0.0:
            raw_t = float(frame.get("t", 0.0))
            if raw_t > 0.0:
                gt = raw_t / 30.0
        is_night = (int(max(0.0, gt) // DAY_NIGHT_PERIOD_SEC) % 2) == 1
        hero_vr = 800.0 if is_night else 1800.0
        hero_vr2 = hero_vr * hero_vr
        struct_vr = 800.0 if is_night else 1900.0
        creep_vr = 600.0 if is_night else 750.0
        g_log_t = math.log1p(gt if gt > 0.0 else 0.0) / LOG_3600
        g_info = frame.get("g") or (0, 0.0, 0.0)
        raw_units = (frame.get("u") if is_v2 else frame.get("tw")) or ()

        hero_by_eid: dict[int, tuple] = {}
        hero_kit_maps: dict[int, tuple[dict[int, int], dict[int, int]]] = {}
        hero_vel_frame: dict[int, tuple[float, float, float, float]] = {}
        rad_heroes: list[int] = []
        dire_heroes: list[int] = []
        rad_xy: list[tuple[float, float]] = []
        dire_xy: list[tuple[float, float]] = []

        for h in heroes:
            h_eid = h[0]
            hero_by_eid[h_eid] = h
            hx = float(h[x_pos])
            hy = float(h[y_pos])
            alive = h[hp_pos] > 0
            prev = vel_state.get(h_eid)
            if prev is not None and gt > prev[0]:
                dt = gt - prev[0]
                if dt <= 4.0 and alive:
                    vx = (hx - prev[1]) / dt
                    vy = (hy - prev[2]) / dt
                    spd = math.hypot(vx, vy)
                    if spd > 1200.0:  # ignore TP / respawn / blink jumps
                        vx, vy, spd = 0.0, 0.0, 0.0
                else:
                    vx, vy, spd = 0.0, 0.0, 0.0
            else:
                vx, vy, spd = 0.0, 0.0, 0.0
            vel_state[h_eid] = (gt, hx, hy, vx, vy, spd)
            hero_vel_frame[h_eid] = (vx, vy, spd, 1.0 if spd > 15.0 else 0.0)

            if h[team_pos] == 2:
                rad_heroes.append(h_eid)
                if alive:
                    rad_xy.append((hx, hy))
            else:
                dire_heroes.append(h_eid)
                if alive:
                    dire_xy.append((hx, hy))
            if is_v2:
                ab_map = {ab[1]: ab[0] for ab in h[18]}
                it_map: dict[int, int] = {}
                for it in h[19]:
                    isl = _item_slot_idx(it[0])
                    if isl >= 0:
                        it_map[it[1]] = isl
                hero_kit_maps[h_eid] = (ab_map, it_map)

        n_u = len(raw_units)
        u_eids = u_teams = u_kinds = u_hpf = u_xs = u_ys = u_is_struct = None
        team_unit_vis: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {2: None, 3: None}
        if n_u > 0:
            u_eids = np.empty(n_u, dtype=np.int64)
            u_teams = np.empty(n_u, dtype=np.int64)
            u_kinds = np.empty(n_u, dtype=np.int64)
            u_hpf = np.empty(n_u, dtype=np.float32)
            u_xs = np.empty(n_u, dtype=np.float32)
            u_ys = np.empty(n_u, dtype=np.float32)
            u_is_struct = np.zeros(n_u, dtype=bool)
            for i, u in enumerate(raw_units):
                u_eids[i] = u[0]
                u_teams[i] = u[1]
                k = u[2]
                u_kinds[i] = k
                if is_v2:
                    mhp = u[4] if u[4] > 0 else 1
                    u_hpf[i] = u[3] / mhp
                    u_xs[i] = u[5]
                    u_ys[i] = u[6]
                    if k in (2, 3, 4, 8):
                        u_is_struct[i] = True
                else:
                    u_hpf[i] = u[3] * 0.0004
                    u_xs[i] = u[4]
                    u_ys[i] = u[5]
            for t_id in (2, 3):
                tm = u_teams == t_id
                if bool(np.any(tm)):
                    vr = np.where(u_is_struct[tm], struct_vr, creep_vr)
                    team_unit_vis[t_id] = (u_xs[tm], u_ys[tm], (vr * vr).astype(np.float32))

        if simulate_fog:
            for obs_team, ally_xy_list, enemy_list_t in (
                (2, rad_xy, dire_heroes),
                (3, dire_xy, rad_heroes),
            ):
                uv = team_unit_vis[obs_team]
                ux_t, uy_t, uvr_t = uv if uv is not None else (None, None, None)
                for e_eid in enemy_list_t:
                    eh = hero_by_eid[e_eid]
                    ex, ey = float(eh[x_pos]), float(eh[y_pos])
                    e_alive = eh[hp_pos] > 0
                    vis = e_alive and _is_point_visible_to_team(ex, ey, ally_xy_list, hero_vr2, ux_t, uy_t, uvr_t)
                    if vis:
                        vx, vy, spd, mov = hero_vel_frame[e_eid]
                        enemy_mem[(obs_team, e_eid)] = {
                            "gt": gt,
                            "h": eh,
                            "x": ex,
                            "y": ey,
                            "vx": vx,
                            "vy": vy,
                            "spd": spd,
                            "mov": mov,
                        }

        orders = frame.get("ord")
        if not orders:
            continue

        for ord_row in orders:
            units = ord_row.get("u")
            if not units:
                continue
            eid = units[0]
            me = hero_by_eid.get(eid)
            if me is None:
                continue
            my_team = me[team_pos]
            if winning_only and (winner == 2 or winner == 3) and my_team != winner:
                continue
            o_type = ord_row.get("o", -1)
            xy = ord_row.get("xy")
            my_x = float(me[x_pos])
            my_y = float(me[y_pos])

            if is_v2:
                ab_map, it_map = hero_kit_maps[eid]
                act_cls, y_ab_slot, y_it_slot = _resolve_order_v2(
                    o_type, ord_row.get("a", -1), xy, my_x, my_y, ab_map, it_map
                )
            else:
                act_cls = _map_order_v1(o_type, xy, my_x, my_y)
                y_ab_slot, y_it_slot = -100, -100
            if act_cls < 0:
                continue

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

            y_enemy_fog_grid = np.full(NUM_ENEMY_SLOTS, -100, dtype=np.int64)
            y_enemy_fog_delta = np.zeros((NUM_ENEMY_SLOTS, 2), dtype=np.float32)
            y_enemy_fog_mask = np.zeros(NUM_ENEMY_SLOTS, dtype=bool)

            ally_list = [x for x in (rad_heroes if my_team == 2 else dire_heroes) if x != eid][:4]
            enemy_list = (dire_heroes if my_team == 2 else rad_heroes)[:5]
            slot_eids: dict[int, int] = {}

            def fill_hero(slot: int, h_eid: int, ch_map: int, is_enemy: bool = False) -> None:
                h_true = hero_by_eid[h_eid]
                true_x, true_y = float(h_true[x_pos]), float(h_true[y_pos])
                true_alive = h_true[hp_pos] > 0
                dt_fog = 0.0
                is_vis = True

                if is_enemy and simulate_fog:
                    mem = enemy_mem.get((my_team, h_eid))
                    if true_alive:
                        is_vis = mem is not None and mem["gt"] == gt
                        if not is_vis:
                            eslot = slot - 5
                            if 0 <= eslot < NUM_ENEMY_SLOTS:
                                y_enemy_fog_grid[eslot] = _xy_to_grid(true_x, true_y, GLOBAL_GRID)
                                if mem is not None and (gt - mem["gt"]) <= FOG_MAX_SUPERVISE_SEC:
                                    dt_fog = max(0.0, gt - mem["gt"])
                                    y_enemy_fog_mask[eslot] = True
                                    y_enemy_fog_delta[eslot, 0] = max(-3.0, min(3.0, (true_x - mem["x"]) * INV_LOCAL_R))
                                    y_enemy_fog_delta[eslot, 1] = max(-3.0, min(3.0, (true_y - mem["y"]) * INV_LOCAL_R))
                            if mem is None:
                                # Never seen yet — keep hero masked out (no omniscient leak!)
                                return
                            dt_fog = max(0.0, gt - mem["gt"])
                            h = mem["h"]
                            hx, hy = mem["x"], mem["y"]
                            vx, vy, spd, mov = mem["vx"], mem["vy"], mem["spd"], mem["mov"]
                        else:
                            h = h_true
                            hx, hy = true_x, true_y
                            vx, vy, spd, mov = hero_vel_frame[h_eid]
                    else:
                        h = h_true
                        hx, hy = (mem["x"], mem["y"]) if mem is not None else (true_x, true_y)
                        vx, vy, spd, mov = 0.0, 0.0, 0.0, 0.0
                        is_vis = False
                else:
                    h = h_true
                    hx, hy = true_x, true_y
                    vx, vy, spd, mov = hero_vel_frame[h_eid]

                if is_vis:
                    slot_eids[h_eid] = slot
                hero_ids[slot] = hero_idx_by_eid.get(h_eid, 0)
                hero_mask[slot] = True
                if is_v2:
                    t_num = h[2]
                    hp, max_hp = (h[3] if true_alive else 0), h[4] if h[4] > 0 else 1
                    mp, max_mp = h[5], h[6] if h[6] > 0 else 1
                    lvl, ab_pts, atk_r = h[7], h[8], h[9]
                    yaw = math.radians(h[12])
                    ustate = h[13] if is_vis else 0
                    hero_sc[slot, 11] = math.cos(yaw)
                    hero_sc[slot, 12] = math.sin(yaw)
                    hero_sc[slot, 13] = math.log1p(max(0, h[14])) / LOG_50K
                    hero_sc[slot, 14] = math.log1p(max(0, h[15])) / LOG_15K
                    hero_sc[slot, 15] = min(1.0, max(0.0, h[16] - dt_fog) / 120.0)
                    hero_sc[slot, 16] = min(1.0, max(0.0, h_true[17]) / 480.0)
                    if ustate:
                        for bi, bit in enumerate(STATE_BITS):
                            if (ustate >> bit) & 1:
                                hero_sc[slot, 24 + bi] = 1.0
                    for ab in h[18]:
                        aslot = ab[0]
                        if 0 <= aslot < NUM_ABILITY_SLOTS:
                            aid = ab_to_idx.get(ab[2], 0)
                            cd_est = max(0.0, ab[4] - dt_fog)
                            ab_ids[slot, aslot] = aid
                            ab_mask[slot, aslot] = aid > 0
                            ab_dyn[slot, aslot, 0] = ab[3] * 0.25
                            ab_dyn[slot, aslot, 1] = min(1.0, cd_est / 120.0)
                            ab_dyn[slot, aslot, 2] = 1.0 if (ab[3] > 0 and cd_est <= 0.0 and mp >= ab[5]) else 0.0
                            ab_dyn[slot, aslot, 3] = min(1.0, ab[5] * 0.002)
                            ab_dyn[slot, aslot, 4] = min(1.0, ab[6] * 0.1)
                    for it in h[19]:
                        isl = _item_slot_idx(it[0])
                        if 0 <= isl < NUM_ITEM_SLOTS:
                            iname = it[2]
                            iid = it_to_idx.get(iname[5:] if iname.startswith("item_") else iname, 0)
                            cd_est = max(0.0, it[3] - dt_fog)
                            it_ids[slot, isl] = iid
                            it_mask[slot, isl] = iid > 0
                            it_dyn[slot, isl, 0] = 1.0
                            it_dyn[slot, isl, 1] = min(1.0, cd_est / 120.0)
                            it_dyn[slot, isl, 2] = 1.0 if cd_est <= 0.0 else 0.0
                            it_dyn[slot, isl, 3] = min(1.0, it[4] * 0.05)
                else:
                    t_num = h[1]
                    hp, max_hp = (h[2] if true_alive else 0), h[3] if h[3] > 0 else 1
                    mp, max_mp = h[4], h[5] if h[5] > 0 else 1
                    lvl, ab_pts, atk_r = h[6], h[7], h[8]

                hero_sc[slot, 0] = hp / max_hp
                hero_sc[slot, 1] = mp / max_mp
                hero_sc[slot, 2] = hx * INV_MAP_HALF
                hero_sc[slot, 3] = hy * INV_MAP_HALF
                hero_sc[slot, 4] = max(-4.0, min(4.0, (hx - my_x) * INV_LOCAL_R))
                hero_sc[slot, 5] = max(-4.0, min(4.0, (hy - my_y) * INV_LOCAL_R))
                hero_sc[slot, 6] = lvl / 30.0
                hero_sc[slot, 7] = ab_pts * 0.2
                hero_sc[slot, 8] = atk_r / 800.0
                hero_sc[slot, 9] = 1.0 if true_alive else 0.0
                hero_sc[slot, 10] = 1.0 if t_num == my_team else -1.0
                # OpenFive fog & velocity features (slots 17..23)
                hero_sc[slot, 17] = 1.0 if is_vis else 0.0
                hero_sc[slot, 18] = min(1.0, math.log1p(dt_fog) / LOG_60)
                hero_sc[slot, 19] = max(-2.0, min(2.0, vx / 600.0))
                hero_sc[slot, 20] = max(-2.0, min(2.0, vy / 600.0))
                hero_sc[slot, 21] = min(2.0, spd / 550.0)
                hero_sc[slot, 22] = mov
                hero_sc[slot, 23] = math.exp(-dt_fog / 5.0) if true_alive else 0.0

                mx = min(15, max(0, int((hx + MAP_HALF) * INV_2_MAP_HALF * 16)))
                my = min(15, max(0, int((hy + MAP_HALF) * INV_2_MAP_HALF * 16)))
                if is_vis:
                    minimap[ch_map, my, mx] += 1.0
                elif is_enemy and true_alive and dt_fog <= FOG_MAX_SUPERVISE_SEC:
                    # Channel 8: decaying last-seen enemy ghost on minimap!
                    minimap[8, my, mx] += math.exp(-dt_fog / 6.0)

            fill_hero(0, eid, 0, is_enemy=False)
            for i, a_eid in enumerate(ally_list, start=1):
                fill_hero(i, a_eid, 1, is_enemy=False)
            for i, e_eid in enumerate(enemy_list, start=5):
                fill_hero(i, e_eid, 2, is_enemy=True)

            unit_kinds = np.zeros(NUM_OTHER_UNITS, dtype=np.int64)
            unit_sc = np.zeros((NUM_OTHER_UNITS, UNIT_SCALAR_DIM), dtype=np.float32)
            unit_mask = np.zeros(NUM_OTHER_UNITS, dtype=bool)
            if n_u > 0 and u_xs is not None:
                dx = u_xs - my_x
                dy = u_ys - my_y
                pri = np.where(u_is_struct, 0.0, dx * dx + dy * dy)
                if n_u > NUM_OTHER_UNITS:
                    sel = np.argpartition(pri, NUM_OTHER_UNITS)[:NUM_OTHER_UNITS]
                else:
                    sel = np.arange(n_u)
                m = len(sel)
                unit_kinds[:m] = 1 + np.clip(u_kinds[sel], 0, 14)
                unit_mask[:m] = True
                unit_sc[:m, 0] = u_hpf[sel]
                unit_sc[:m, 2] = u_xs[sel] * INV_MAP_HALF
                unit_sc[:m, 3] = u_ys[sel] * INV_MAP_HALF
                unit_sc[:m, 4] = np.clip(dx[sel] * INV_LOCAL_R, -4.0, 4.0)
                unit_sc[:m, 5] = np.clip(dy[sel] * INV_LOCAL_R, -4.0, 4.0)
                unit_sc[:m, 9] = 1.0
                unit_sc[:m, 17] = 1.0
                ut = u_teams[sel]
                unit_sc[:m, 10] = np.where(ut == my_team, 1.0, np.where((ut == 2) | (ut == 3), -1.0, 0.0))
                for ui, s_idx in enumerate(sel):
                    slot_eids[int(u_eids[s_idx])] = NUM_HERO_SLOTS + ui

            g_sc = np.zeros(GLOBAL_SCALAR_DIM, dtype=np.float32)
            g_sc[0] = g_log_t
            g_sc[1] = 1.0 if my_team == 2 else -1.0
            g_sc[2] = len(ally_list) * 0.25
            g_sc[3] = len(enemy_list) * 0.2
            g_sc[7] = 1.0 if is_night else 0.0
            if is_v2:
                g_sc[4] = float(g_info[0])
                g_sc[5] = min(1.0, float(g_info[1]) / 300.0)
                g_sc[6] = min(1.0, float(g_info[2]) / 300.0)

            if xy and len(xy) >= 2:
                local_lbl, sub_dx, sub_dy = _local_xy_to_grid_and_sub(xy[0] - my_x, xy[1] - my_y)
                global_lbl = _xy_to_grid(xy[0], xy[1], GLOBAL_GRID)
            else:
                local_lbl, sub_dx, sub_dy = _local_xy_to_grid_and_sub(0.0, 0.0)
                global_lbl = _xy_to_grid(my_x, my_y, GLOBAL_GRID)

            target_lbl = slot_eids.get(ord_row.get("tg", 0), -100)
            buy_lbl = it_id_to_idx.get(ord_row.get("a", 0), -100) if act_cls == 12 else -100

            yield {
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
                "y_local_sub": np.array([sub_dx, sub_dy], dtype=np.float32),
                "y_global": global_lbl,
                "y_buy": buy_lbl,
                "y_win": 1.0 if my_team == winner else 0.0,
                "y_enemy_fog_grid": y_enemy_fog_grid,
                "y_enemy_fog_delta": y_enemy_fog_delta,
                "y_enemy_fog_mask": y_enemy_fog_mask,
                "y_macro_wp": global_lbl,
                "y_death_10s": 0.0,
                "_meta": (eid, gt, my_x, my_y, float(me[hp_pos])),
            }


def iter_hero_sequences(
    path: Path,
    vocab: GameVocab,
    seq_len: int = 16,
    winning_only: bool = False,
    simulate_fog: bool = True,
) -> Iterator[list[dict]]:
    """Yields single-hero chronological sequences of length `seq_len`."""
    bufs: dict[int, list[dict]] = {}
    for sample in iter_shard_samples(path, vocab, winning_only=winning_only, simulate_fog=simulate_fog):
        eid = sample["_meta"][0]
        buf = bufs.setdefault(eid, [])
        buf.append(sample)
        if len(buf) >= seq_len:
            seq = buf[:seq_len]
            del buf[:seq_len]
            for i in range(seq_len):
                fut = seq[min(i + 6, seq_len - 1)]["_meta"]
                seq[i]["y_macro_wp"] = _xy_to_grid(fut[2], fut[3], GLOBAL_GRID)
                t_now = seq[i]["_meta"][1]
                died = 0.0
                for j in range(i + 1, seq_len):
                    tj = seq[j]["_meta"][1]
                    if tj - t_now > 10.0:
                        break
                    if seq[j]["_meta"][4] <= 0.0:
                        died = 1.0
                        break
                seq[i]["y_death_10s"] = died
            yield seq


def load_shard_records(path: Path, vocab: GameVocab, winning_only: bool = False, simulate_fog: bool = True) -> list[dict]:
    return list(iter_shard_samples(path, vocab, winning_only=winning_only, simulate_fog=simulate_fog))


def _apply_v2_fog_aug(
    obs_seq: dict[str, torch.Tensor],
    rng: random.Random,
    drop_prob: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """On-the-fly Fog-of-War augmentation for legacy v2 `.npz` shards.

    When training v3 on already-packed v2 shards (before re-packing completes), randomly
    drops living enemy heroes into fog mid-sequence, freezing their coords at the last
    visible step, computing time_since_seen & freshness decay, and emitting ground-truth
    supervision for `enemy_fog_grid` + `enemy_fog_delta`!
    """
    h_sc = obs_seq["hero_scalars"]  # (T, 10, 40)
    h_mask = obs_seq["hero_mask"]   # (T, 10)
    T = h_sc.shape[0]
    fog_grid = torch.full((T, NUM_ENEMY_SLOTS), -100, dtype=torch.long)
    fog_delta = torch.zeros((T, NUM_ENEMY_SLOTS, 2), dtype=torch.float32)
    fog_mask = torch.zeros((T, NUM_ENEMY_SLOTS), dtype=torch.bool)

    # Mark all present slots visible by default if v2 didn't populate slot 17
    h_sc[:, :, 17] = h_mask.float()
    h_sc[:, :, 23] = h_mask.float()

    # Estimate relative hero velocities from consecutive steps (for legacy v2 shards)
    if T > 1:
        dt_est = 1.0
        dvx = (h_sc[1:, :, 2] - h_sc[:-1, :, 2]) * MAP_HALF / (dt_est * 600.0)
        dvy = (h_sc[1:, :, 3] - h_sc[:-1, :, 3]) * MAP_HALF / (dt_est * 600.0)
        valid_step = (h_mask[1:] & h_mask[:-1]).float()
        spd_est = torch.sqrt(dvx * dvx + dvy * dvy)
        ok = (spd_est <= 2.0).float() * valid_step
        h_sc[1:, :, 19] = torch.clamp(dvx * ok, -2.0, 2.0)
        h_sc[1:, :, 20] = torch.clamp(dvy * ok, -2.0, 2.0)
        h_sc[1:, :, 21] = torch.clamp(spd_est * ok * (600.0 / 550.0), 0.0, 2.0)
        h_sc[1:, :, 22] = (spd_est * ok > 0.03).float()

    for eslot in range(NUM_ENEMY_SLOTS):
        slot = 5 + eslot
        if rng.random() >= drop_prob:
            continue
        start_t = rng.randint(1, max(1, T - 2))
        prev_t = start_t - 1
        if not bool(h_mask[prev_t, slot]) or float(h_sc[prev_t, slot, 9]) < 0.5:
            continue
        last_x_norm = float(h_sc[prev_t, slot, 2])
        last_y_norm = float(h_sc[prev_t, slot, 3])
        last_sc = h_sc[prev_t, slot].clone()
        end_t = min(T, start_t + rng.randint(2, max(2, T - start_t)))
        for t in range(start_t, end_t):
            if not bool(h_mask[t, slot]) or float(h_sc[t, slot, 9]) < 0.5:
                break
            true_x = float(h_sc[t, slot, 2]) * MAP_HALF
            true_y = float(h_sc[t, slot, 3]) * MAP_HALF
            fog_grid[t, eslot] = _xy_to_grid(true_x, true_y, GLOBAL_GRID)
            fog_delta[t, eslot, 0] = max(-3.0, min(3.0, (true_x - last_x_norm * MAP_HALF) * INV_LOCAL_R))
            fog_delta[t, eslot, 1] = max(-3.0, min(3.0, (true_y - last_y_norm * MAP_HALF) * INV_LOCAL_R))
            fog_mask[t, eslot] = True
            # Freeze observation at last seen state + update stale markers
            dt_sec = float(t - prev_t) * 1.5
            h_sc[t, slot] = last_sc
            h_sc[t, slot, 4] = max(-4.0, min(4.0, (last_x_norm - float(h_sc[t, 0, 2])) * (MAP_HALF * INV_LOCAL_R)))
            h_sc[t, slot, 5] = max(-4.0, min(4.0, (last_y_norm - float(h_sc[t, 0, 3])) * (MAP_HALF * INV_LOCAL_R)))
            h_sc[t, slot, 17] = 0.0
            h_sc[t, slot, 18] = min(1.0, math.log1p(dt_sec) / LOG_60)
            h_sc[t, slot, 23] = math.exp(-dt_sec / 5.0)
    return fog_grid, fog_delta, fog_mask


class TensorShardDataset(IterableDataset):
    """Ultra-fast binary `.npz` shard loader (supports both native v3 and legacy v2 shards!)."""

    def __init__(
        self,
        shard_paths: list[Path],
        winning_only: bool = False,
        shuffle: bool = True,
        start_shard: int = 0,
        seed: int = 42,
        fog_aug_v2: bool = True,
    ):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.winning_only = winning_only
        self.shuffle = shuffle
        self.start_shard = start_shard
        self.seed = seed
        self.fog_aug_v2 = fog_aug_v2

    def __iter__(self) -> Iterator[dict[str, object]]:
        worker_info = torch.utils.data.get_worker_info()
        paths = self.shard_paths[self.start_shard:]
        if worker_info is not None:
            # Split shards across DataLoader workers so workers NEVER duplicate the same matches!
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
                with np.load(p) as data:
                    keys = set(data.files)
                    is_v3 = "y_enemy_fog_grid" in keys
                    n_seq = len(data["y_win"])
                    idxs = list(range(n_seq))
                    if self.shuffle:
                        rng.shuffle(idxs)
                    obs_raw = {k: data[k] for k in OBS_KEYS}
                    lbl_keys = V2_LABEL_KEYS + (V3_EXTRA_LABEL_KEYS if is_v3 else ())
                    lbl_raw = {k: data[k] for k in lbl_keys}
                emitted = 0
                for i in idxs:
                    if self.winning_only and float(lbl_raw["y_win"][i].mean()) < 0.5:
                        continue
                    obs_seq: dict[str, torch.Tensor] = {}
                    for k in OBS_KEYS:
                        arr = obs_raw[k][i]
                        if arr.dtype == np.float16:
                            obs_seq[k] = torch.from_numpy(arr.astype(np.float32))
                        elif arr.dtype == np.int16:
                            obs_seq[k] = torch.from_numpy(arr.astype(np.int64))
                        else:
                            obs_seq[k] = torch.from_numpy(arr.copy())
                    lbl_seq: dict[str, torch.Tensor] = {}
                    for k in lbl_raw:
                        arr = lbl_raw[k][i]
                        if k in ("y_win", "y_local_sub", "y_enemy_fog_delta", "y_death_10s"):
                            lbl_seq[k] = torch.from_numpy(arr.astype(np.float32))
                        elif k == "y_enemy_fog_mask":
                            lbl_seq[k] = torch.from_numpy(arr.astype(bool))
                        else:
                            lbl_seq[k] = torch.from_numpy(arr.astype(np.int64))
                    if not is_v3:
                        T = obs_seq["hero_ids"].shape[0]
                        if self.fog_aug_v2:
                            fg, fd, fm = _apply_v2_fog_aug(obs_seq, rng)
                        else:
                            fg = torch.full((T, NUM_ENEMY_SLOTS), -100, dtype=torch.long)
                            fd = torch.zeros((T, NUM_ENEMY_SLOTS, 2), dtype=torch.float32)
                            fm = torch.zeros((T, NUM_ENEMY_SLOTS), dtype=torch.bool)
                        lbl_seq["y_enemy_fog_grid"] = fg
                        lbl_seq["y_enemy_fog_delta"] = fd
                        lbl_seq["y_enemy_fog_mask"] = fm
                        lbl_seq["y_local_sub"] = torch.zeros((T, 2), dtype=torch.float32)
                        lbl_seq["y_macro_wp"] = torch.full((T,), -100, dtype=torch.long)
                        lbl_seq["y_death_10s"] = torch.full((T,), -1.0, dtype=torch.float32)
                    yield {"obs": obs_seq, **lbl_seq}
                    emitted += 1
                del obs_raw, lbl_raw
                print(f"[data-bin] {p.name} ({'v3' if is_v3 else 'v2+fog'}): {emitted} seqs in {time.monotonic() - t0:.2f}s", flush=True)
            except Exception as exc:
                print(f"[data-bin] skipping {p.name}: {exc}", flush=True)


class ReplaySequenceDataset(IterableDataset):
    """True streaming hero-chronological sequence dataset (OpenFive)."""

    def __init__(
        self,
        shard_paths: list[Path],
        vocab: GameVocab,
        seq_len: int = 16,
        winning_only: bool = False,
        shuffle: bool = True,
        start_shard: int = 0,
        seed: int = 42,
        simulate_fog: bool = True,
    ):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.vocab = vocab
        self.seq_len = seq_len
        self.winning_only = winning_only
        self.shuffle = shuffle
        self.start_shard = start_shard
        self.seed = seed
        self.simulate_fog = simulate_fog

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
            emitted = 0
            try:
                for chunk in iter_hero_sequences(
                    p,
                    self.vocab,
                    seq_len=self.seq_len,
                    winning_only=self.winning_only,
                    simulate_fog=self.simulate_fog,
                ):
                    obs = {
                        k: torch.from_numpy(np.stack([c["obs"][k] for c in chunk], axis=0))
                        for k in OBS_KEYS
                    }
                    yield {
                        "obs": obs,
                        "y_action": torch.tensor([c["y_action"] for c in chunk], dtype=torch.long),
                        "y_ab_slot": torch.tensor([c["y_ab_slot"] for c in chunk], dtype=torch.long),
                        "y_item_slot": torch.tensor([c["y_item_slot"] for c in chunk], dtype=torch.long),
                        "y_target": torch.tensor([c["y_target"] for c in chunk], dtype=torch.long),
                        "y_local": torch.tensor([c["y_local"] for c in chunk], dtype=torch.long),
                        "y_local_sub": torch.from_numpy(np.stack([c["y_local_sub"] for c in chunk], axis=0)),
                        "y_global": torch.tensor([c["y_global"] for c in chunk], dtype=torch.long),
                        "y_buy": torch.tensor([c["y_buy"] for c in chunk], dtype=torch.long),
                        "y_win": torch.tensor([c["y_win"] for c in chunk], dtype=torch.float32),
                        "y_enemy_fog_grid": torch.from_numpy(np.stack([c["y_enemy_fog_grid"] for c in chunk], axis=0)),
                        "y_enemy_fog_delta": torch.from_numpy(np.stack([c["y_enemy_fog_delta"] for c in chunk], axis=0)),
                        "y_enemy_fog_mask": torch.from_numpy(np.stack([c["y_enemy_fog_mask"] for c in chunk], axis=0)),
                        "y_macro_wp": torch.tensor([c["y_macro_wp"] for c in chunk], dtype=torch.long),
                        "y_death_10s": torch.tensor([c["y_death_10s"] for c in chunk], dtype=torch.float32),
                    }
                    emitted += 1
            except Exception as exc:
                print(f"[data] skipping unreadable shard {p.name}: {exc}", flush=True)
                continue
            print(f"[data] streamed {p.name}: {emitted} hero-seqs in {time.monotonic() - t0:.1f}s", flush=True)
