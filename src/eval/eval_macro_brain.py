"""Dedicated OpenFive v3 Macro Brain Evaluation Harness.

Measures on real pro/Immortal replay sequences (with simulated Fog of War):
  - Top-1 and Top-3 action/intent accuracy
  - Fog-of-War enemy position prediction error in world units (model vs naive last_seen_pos)
  - Sub-cell local position error in world units (coarse cell vs cell + local_sub_offset)
  - Win-probability & 10s death-risk BCE calibration
  - Steady-state RTX 3060 inference latency (ms/tick)

Usage:
    python -m src.eval.eval_macro_brain --ckpt checkpoints/colab_v2_small_2k/model.pt --config configs/colab_t4_v3.yaml --max-seqs 12
"""
from __future__ import annotations

import argparse
import math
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
    LOCAL_GRID,
    NUM_ENEMY_SLOTS,
    OpenFiveConfig,
    OpenFiveNet,
)
from src.training.dataset import LOCAL_RADIUS, OBS_KEYS, iter_hero_sequences, local_grid_sub_to_xy
from src.training.hf_sync import download_shard, list_shards


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "colab_t4_v3.yaml"))
    ap.add_argument("--shard", default=None, help="Local .jsonl.zst replay shard (auto-fetches 1 from HF if omitted)")
    ap.add_argument("--hf-repo", default="madonchik123/openfive-replays")
    ap.add_argument("--max-seqs", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config(args.config)
    vocab = GameVocab.load(ROOT / cfg["data"]["mappings_dir"] / "vocab_v1.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_cfg = OpenFiveConfig(
        num_heroes=vocab.num_heroes,
        hero_feat_dim=vocab.hero_feat_dim,
        num_abilities=vocab.num_abilities,
        ability_feat_dim=vocab.ability_feat_dim,
        num_items=vocab.num_items,
        item_feat_dim=vocab.item_feat_dim,
        entity_emb_dim=int(cfg["model"]["entity_emb_dim"]),
        set_hidden_dim=int(cfg["model"]["set_hidden_dim"]),
        attn_layers=int(cfg["model"].get("attn_layers", 2)),
        attn_heads=int(cfg["model"].get("attn_heads", 4)),
        core_type=str(cfg["model"]["core_type"]),
        core_hidden_dim=int(cfg["model"]["core_hidden_dim"]),
        core_layers=int(cfg["model"]["core_layers"]),
        dropout=0.0,
    )
    model = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    incompat = model.load_state_dict(state, strict=False)
    is_v3 = len(incompat.missing_keys) == 0
    model.eval()
    print(f"[eval] ckpt={args.ckpt} v3={is_v3} device={device} missing_v3_tensors={len(incompat.missing_keys)}", flush=True)

    if args.shard:
        shard_path = Path(args.shard)
    else:
        local_zsts = sorted((ROOT / "data" / "shards").glob("*.jsonl.zst")) if (ROOT / "data" / "shards").exists() else []
        if local_zsts:
            shard_path = local_zsts[0]
        else:
            rem = list_shards(args.hf_repo, prefix="shards/", suffix=".jsonl.zst")
            shard_path = download_shard(args.hf_repo, rem[0], cache_dir=str(ROOT / "data" / "shards"))
    print(f"[eval] replay={shard_path.name}", flush=True)

    total = top1 = top3 = 0
    fog_errs: list[float] = []
    fog_base_errs: list[float] = []
    loc_errs_coarse: list[float] = []
    loc_errs_sub: list[float] = []
    win_bces: list[float] = []
    dth_bces: list[float] = []
    latencies_ms: list[float] = []

    seq_count = 0
    for chunk in iter_hero_sequences(shard_path, vocab, seq_len=16, winning_only=False, simulate_fog=True):
        obs = {k: torch.from_numpy(np.stack([c["obs"][k] for c in chunk], axis=0)).unsqueeze(0).to(device) for k in OBS_KEYS}
        t0 = time.perf_counter()
        with torch.no_grad():
            out, _ = model(obs)
        if seq_count > 0:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        act_logits = out["action_type"][0].cpu().numpy()
        loc_pred = out["local_offset"][0].argmax(dim=-1).cpu().numpy()
        sub_pred = out["local_sub_offset"][0].cpu().numpy()
        fog_delta_pred = out["enemy_fog_delta"][0].cpu().numpy()
        win_prob = torch.sigmoid(out["win_prob"][0]).cpu().numpy()
        dth_prob = torch.sigmoid(out["death_risk"][0]).cpu().numpy()

        for t, c in enumerate(chunk):
            y_act = int(c["y_action"])
            order = act_logits[t].argsort()[::-1]
            top1 += int(order[0] == y_act)
            top3 += int(y_act in order[:3])
            total += 1

            # Spatial precision error (coarse cell center vs cell + sub_offset)
            if y_act in (1, 4, 7, 10):
                tx, ty = local_grid_sub_to_xy(int(c["y_local"]), float(c["y_local_sub"][0]), float(c["y_local_sub"][1]), LOCAL_GRID)
                cx, cy = local_grid_sub_to_xy(int(loc_pred[t]), 0.0, 0.0, LOCAL_GRID)
                sx, sy = local_grid_sub_to_xy(int(loc_pred[t]), float(sub_pred[t, 0]), float(sub_pred[t, 1]), LOCAL_GRID)
                loc_errs_coarse.append(math.hypot(cx - tx, cy - ty))
                loc_errs_sub.append(math.hypot(sx - tx, sy - ty))

            # Fog-of-war enemy prediction error in world units (vs naive last_seen_pos baseline!)
            fm = c["y_enemy_fog_mask"]
            fd = c["y_enemy_fog_delta"]
            for es in range(NUM_ENEMY_SLOTS):
                if fm[es]:
                    true_dx, true_dy = float(fd[es, 0]) * LOCAL_RADIUS, float(fd[es, 1]) * LOCAL_RADIUS
                    pred_dx, pred_dy = float(fog_delta_pred[t, es, 0]) * LOCAL_RADIUS, float(fog_delta_pred[t, es, 1]) * LOCAL_RADIUS
                    fog_errs.append(math.hypot(pred_dx - true_dx, pred_dy - true_dy))
                    fog_base_errs.append(math.hypot(true_dx, true_dy))

            yw = float(c["y_win"])
            wp = float(np.clip(win_prob[t], 1e-5, 1.0 - 1e-5))
            win_bces.append(-(yw * math.log(wp) + (1.0 - yw) * math.log(1.0 - wp)))

            yd = float(c["y_death_10s"])
            dp = float(np.clip(dth_prob[t], 1e-5, 1.0 - 1e-5))
            dth_bces.append(-(yd * math.log(dp) + (1.0 - yd) * math.log(1.0 - dp)))

        seq_count += 1
        if seq_count >= args.max_seqs:
            break

    print("\n=== OpenFive v3 Macro Brain Eval ===")
    print(f"Samples:          {total} ({seq_count} hero-chronological 16-step sequences)")
    print(f"Top-1 action acc: {top1 / max(1, total) * 100:.1f}% ({top1}/{total})")
    print(f"Top-3 action acc: {top3 / max(1, total) * 100:.1f}% ({top3}/{total})")
    if loc_errs_coarse:
        print(f"Local aim err:    coarse={np.mean(loc_errs_coarse):.0f}u  with_sub={np.mean(loc_errs_sub):.0f}u")
    if fog_errs:
        print(f"Fog intercept err: model={np.mean(fog_errs):.0f}u  baseline_last_pos={np.mean(fog_base_errs):.0f}u (n={len(fog_errs)})")
    else:
        print("Fog intercept err: no fogged samples in this replay window")
    print(f"Win-prob BCE:     {np.mean(win_bces):.4f}")
    print(f"Death-risk BCE:   {np.mean(dth_bces):.4f}")
    if latencies_ms:
        print(f"GPU seq latency:  {np.mean(latencies_ms):.2f} ms / 16-step seq")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
