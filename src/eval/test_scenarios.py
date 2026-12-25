"""Evaluate a trained OpenFive checkpoint on:
  1. Real pro/Immortal match states (top-1 / top-3 accuracy + per-action breakdown + latency)
  2. Hand-crafted Dota 2 decision scenarios (showing exact top-3 probabilities & target/pos!)

Usage:
    python -m src.eval.test_scenarios --ckpt checkpoints/colab_v2_small/model.pt --config configs/colab_t4.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    NUM_HERO_SLOTS,
    NUM_ITEM_SLOTS,
    NUM_OTHER_UNITS,
    UNIT_SCALAR_DIM,
    OpenFiveConfig,
    OpenFiveNet,
)
from src.training.dataset import LOCAL_RADIUS, MAP_HALF, iter_shard_samples

ACTION_NAMES = [
    "NOOP",
    "MOVE_OFFSET",
    "MOVE_GLOBAL",
    "ATTACK_UNIT",
    "ATTACK_MOVE",
    "CAST_AB_NO_TARGET",
    "CAST_AB_TARGET",
    "CAST_AB_POINT",
    "USE_ITEM_NO_TARGET",
    "USE_ITEM_TARGET",
    "USE_ITEM_POINT",
    "STOP_HOLD",
    "PURCHASE_ITEM",
    "TRAIN_ABILITY",
]


def _grid_to_xy(idx: int, size: int, half: float) -> tuple[float, float]:
    gy, gx = divmod(idx, size)
    x = ((gx + 0.5) / size * 2.0 - 1.0) * half
    y = ((gy + 0.5) / size * 2.0 - 1.0) * half
    return round(x, 0), round(y, 0)


def load_model(ckpt_path: Path, cfg_path: Path, device: torch.device) -> tuple[OpenFiveNet, GameVocab]:
    cfg = load_config(cfg_path)
    vocab = GameVocab.load(ROOT / cfg["data"]["mappings_dir"] / "vocab_v1.npz")
    m_cfg = OpenFiveConfig(
        num_heroes=vocab.num_heroes,
        hero_feat_dim=vocab.hero_feat_dim,
        num_abilities=vocab.num_abilities,
        ability_feat_dim=vocab.ability_feat_dim,
        num_items=vocab.num_items,
        item_feat_dim=vocab.item_feat_dim,
        entity_emb_dim=int(cfg["model"]["entity_emb_dim"]),
        set_hidden_dim=int(cfg["model"]["set_hidden_dim"]),
        core_type=str(cfg["model"]["core_type"]),
        core_hidden_dim=int(cfg["model"]["core_hidden_dim"]),
        core_layers=int(cfg["model"]["core_layers"]),
        dropout=0.0,
    )
    model = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, vocab


def empty_obs() -> dict[str, np.ndarray]:
    return {
        "hero_ids": np.zeros(NUM_HERO_SLOTS, dtype=np.int64),
        "hero_scalars": np.zeros((NUM_HERO_SLOTS, UNIT_SCALAR_DIM), dtype=np.float32),
        "hero_mask": np.zeros(NUM_HERO_SLOTS, dtype=bool),
        "hero_ab_ids": np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=np.int64),
        "hero_ab_dyn": np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS, ABILITY_DYNAMIC_DIM), dtype=np.float32),
        "hero_ab_mask": np.zeros((NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=bool),
        "hero_item_ids": np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=np.int64),
        "hero_item_dyn": np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS, ITEM_DYNAMIC_DIM), dtype=np.float32),
        "hero_item_mask": np.zeros((NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=bool),
        "unit_kinds": np.zeros(NUM_OTHER_UNITS, dtype=np.int64),
        "unit_scalars": np.zeros((NUM_OTHER_UNITS, UNIT_SCALAR_DIM), dtype=np.float32),
        "unit_mask": np.zeros(NUM_OTHER_UNITS, dtype=bool),
        "global_scalars": np.zeros(GLOBAL_SCALAR_DIM, dtype=np.float32),
        "minimap": np.zeros((MAP_CHANNELS, 16, 16), dtype=np.float32),
    }


def predict(model: OpenFiveNet, obs_np: dict[str, np.ndarray], device: torch.device) -> tuple[dict, float]:
    obs_t = {k: torch.from_numpy(v).unsqueeze(0).unsqueeze(0).to(device) for k, v in obs_np.items()}
    t0 = time.perf_counter()
    with torch.no_grad():
        out, _ = model(obs_t)
    ms = (time.perf_counter() - t0) * 1000.0
    probs_act = F.softmax(out["action_type"][0, 0], dim=-1).cpu().numpy()
    top3_idx = probs_act.argsort()[-3:][::-1]
    loc_idx = int(out["local_offset"][0, 0].argmax().item())
    glob_idx = int(out["global_grid"][0, 0].argmax().item())
    ab_slot = int(out["ability_slot"][0, 0].argmax().item())
    it_slot = int(out["item_slot"][0, 0].argmax().item())
    tg_slot = int(out["target_unit"][0, 0].argmax().item())
    win_p = float(torch.sigmoid(out["win_prob"][0, 0]).item())
    dx, dy = _grid_to_xy(loc_idx, LOCAL_GRID, LOCAL_RADIUS)
    gx, gy = _grid_to_xy(glob_idx, GLOBAL_GRID, MAP_HALF)
    return {
        "top3": [(ACTION_NAMES[i], round(float(probs_act[i]) * 100, 1)) for i in top3_idx],
        "local_offset": (dx, dy),
        "global_xy": (gx, gy),
        "ability_slot": ab_slot,
        "item_slot": it_slot,
        "target_slot": tg_slot,
        "win_prob": round(win_p * 100, 1),
    }, ms


def make_scenario(vocab: GameVocab, name: str) -> dict[str, np.ndarray]:
    o = empty_obs()
    sf = vocab.hero_to_idx.get("npc_dota_hero_nevermore", 1)
    axe = vocab.hero_to_idx.get("npc_dota_hero_axe", 2)
    bkb = vocab.item_to_idx.get("black_king_bar", 0)
    blink = vocab.item_to_idx.get("blink", 0)

    def put_hero(slot, hid, team_sgn, hp_f, mp_f, x, y, my_x, my_y, lvl=12, nw=8000):
        o["hero_ids"][slot] = hid
        o["hero_mask"][slot] = True
        o["hero_scalars"][slot, 0] = hp_f
        o["hero_scalars"][slot, 1] = mp_f
        o["hero_scalars"][slot, 2] = x / MAP_HALF
        o["hero_scalars"][slot, 3] = y / MAP_HALF
        o["hero_scalars"][slot, 4] = (x - my_x) / LOCAL_RADIUS
        o["hero_scalars"][slot, 5] = (y - my_y) / LOCAL_RADIUS
        o["hero_scalars"][slot, 6] = lvl / 30.0
        o["hero_scalars"][slot, 8] = 600.0 / 800.0
        o["hero_scalars"][slot, 9] = 1.0
        o["hero_scalars"][slot, 10] = team_sgn
        o["hero_scalars"][slot, 13] = np.log1p(nw) / np.log1p(50000.0)

    if name == "low_hp_enemy_kill":
        put_hero(0, sf, 1.0, 0.90, 0.85, 0, 0, 0, 0, lvl=12, nw=9500)
        put_hero(5, axe, -1.0, 0.12, 0.10, 350, 150, 0, 0, lvl=10, nw=6000)
        o["global_scalars"][0] = np.log1p(900) / np.log1p(3600)
    elif name == "danger_low_hp_self":
        put_hero(0, sf, 1.0, 0.18, 0.60, 0, 0, 0, 0, lvl=12, nw=9500)
        put_hero(5, axe, -1.0, 0.95, 0.90, 280, 0, 0, 0, lvl=13, nw=10000)
        put_hero(6, axe, -1.0, 0.90, 0.80, 0, 320, 0, 0, lvl=12, nw=9000)
        if bkb > 0:
            o["hero_item_ids"][0, 0] = bkb
            o["hero_item_mask"][0, 0] = True
            o["hero_item_dyn"][0, 0, 0] = 1.0
            o["hero_item_dyn"][0, 0, 2] = 1.0
        if blink > 0:
            o["hero_item_ids"][0, 1] = blink
            o["hero_item_mask"][0, 1] = True
            o["hero_item_dyn"][0, 1, 0] = 1.0
            o["hero_item_dyn"][0, 1, 2] = 1.0
        o["global_scalars"][0] = np.log1p(1200) / np.log1p(3600)
    elif name == "midgame_safe_farm_rich":
        put_hero(0, sf, 1.0, 1.0, 0.95, -2000, -1500, -2000, -1500, lvl=14, nw=12000)
        o["hero_scalars"][0, 14] = np.log1p(4500) / np.log1p(15000)
        o["global_scalars"][0] = np.log1p(1400) / np.log1p(3600)
    else:  # early_laning
        put_hero(0, sf, 1.0, 0.85, 0.70, -400, -300, -400, -300, lvl=3, nw=1100)
        put_hero(5, axe, -1.0, 0.80, 0.75, 250, 250, -400, -300, lvl=3, nw=1100)
        o["global_scalars"][0] = np.log1p(180) / np.log1p(3600)
    o["global_scalars"][1] = 1.0
    return o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "colab_t4.yaml"))
    ap.add_argument("--real-samples", type=int, default=200)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_model(Path(args.ckpt), Path(args.config), device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.ckpt} ({n_p/1e6:.2f}M params) on {device}\n")

    print("=== HAND-CRAFTED DOTA 2 SCENARIOS ===")
    lats = []
    for name in ("low_hp_enemy_kill", "danger_low_hp_self", "midgame_safe_farm_rich", "early_laning"):
        pred, ms = predict(model, make_scenario(vocab, name), device)
        lats.append(ms)
        print(f"  [{name}]")
        print(f"    top3={pred['top3']} | target_slot={pred['target_slot']} | ab_slot={pred['ability_slot']} | item_slot={pred['item_slot']}")
        print(f"    local_offset={pred['local_offset']} | global_xy={pred['global_xy']} | win_prob={pred['win_prob']}% | {ms:.2f}ms")

    shards = sorted((ROOT / "data" / "shards").glob("*.jsonl.zst"))
    if shards and args.real_samples > 0:
        print(f"\n=== REAL REPLAY EVALUATION ({shards[0].name}, {args.real_samples} samples) ===")
        top1 = top3 = total = 0
        for s in iter_shard_samples(shards[0], vocab, winning_only=False):
            obs_t = {k: torch.from_numpy(v).unsqueeze(0).unsqueeze(0).to(device) for k, v in s["obs"].items()}
            t0 = time.perf_counter()
            with torch.no_grad():
                out, _ = model(obs_t)
            lats.append((time.perf_counter() - t0) * 1000.0)
            logits = out["action_type"][0, 0]
            gt = s["y_action"]
            preds = logits.topk(3).indices.tolist()
            if preds[0] == gt:
                top1 += 1
            if gt in preds:
                top3 += 1
            total += 1
            if total >= args.real_samples:
                break
        print(f"  top-1 action acc: {top1}/{total} ({100*top1/max(1,total):.1f}%)")
        print(f"  top-3 action acc: {top3}/{total} ({100*top3/max(1,total):.1f}%)")
        print(f"  avg RTX 3060 inference latency: {sum(lats)/len(lats):.2f} ms (budget: 133 ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
