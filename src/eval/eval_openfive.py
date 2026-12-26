"""OpenFive Comprehensive Held-Out Evaluation Harness.

Evaluates one or more checkpoints on a fixed set of held-out `tensors_v3/*.npz`
validation shards and reports:
  - Top-1 / Top-3 action accuracy + active-class macro F1
  - Per-class recall (MOVE_OFF, MOVE_GLB, ATK_UNIT, CAST_*, ITEM_*, STOP, BUY)
  - Spatial aim error: coarse cell vs cell + sub_offset (overall and point-cast only)
  - Macro waypoint error (world units)
  - Fog-of-War enemy intercept error vs last-seen baseline (world units)
  - Win-probability: accuracy, BCE, ECE, and optimal logit temperature T
  - Death-risk (10s): AUROC, BCE, P(DIE) vs P(LIVE) separation ratio
  - Inference latency (single-step live latency + 16-step sequence latency)

Usage:
    python -m src.eval.eval_openfive --val-dir data/val_v3 --ckpts 10k=path1 50k=path2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.common.game_vocab import GameVocab
from src.model.openfive import GLOBAL_GRID, LOCAL_GRID, OpenFiveConfig, OpenFiveNet
from src.training.dataset import LOCAL_RADIUS, MAP_HALF, OBS_KEYS

ACTION_NAMES = (
    "NOOP", "MOVE_OFF", "MOVE_GLB", "ATK_UNIT", "ATK_MOVE",
    "CAST_NO", "CAST_TGT", "CAST_PT", "ITEM_NO", "ITEM_TGT",
    "ITEM_PT", "STOP", "BUY", "TRAIN",
)
ACTIVE_F1_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    rank_sum = ranks[pos].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < bins - 1 else y_prob <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def _fit_temperature(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Finds scalar temperature T > 0 minimizing BCE(sigmoid(logits / T), targets)."""
    best_t, best_bce = 1.0, float("inf")
    for t in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        z = np.clip(logits / t, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        bce = float(-(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)).mean())
        if bce < best_bce:
            best_bce, best_t = bce, t
    return best_t, best_bce


def load_val_batches(val_paths: list[Path], max_seqs_per_shard: int = 128) -> list[tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]]:
    batches = []
    for p in val_paths:
        with np.load(p) as d:
            n = len(d["y_win"])
            idx = np.linspace(0, n - 1, min(max_seqs_per_shard, n), dtype=int)
            obs: dict[str, torch.Tensor] = {}
            for k in OBS_KEYS:
                a = d[k][idx]
                if a.dtype == np.float16:
                    a = a.astype(np.float32)
                elif a.dtype == np.int16:
                    a = a.astype(np.int64)
                obs[k] = torch.from_numpy(a)
            lbl = {
                "y_action": d["y_action"][idx].astype(np.int64),
                "y_local": d["y_local"][idx].astype(np.int64),
                "y_local_sub": d["y_local_sub"][idx].astype(np.float32),
                "y_win": d["y_win"][idx].astype(np.float32),
                "y_death_10s": d["y_death_10s"][idx].astype(np.float32),
                "y_enemy_fog_mask": d["y_enemy_fog_mask"][idx].astype(bool),
                "y_enemy_fog_delta": d["y_enemy_fog_delta"][idx].astype(np.float32),
                "y_macro_wp": d["y_macro_wp"][idx].astype(np.int64) if "y_macro_wp" in d.files else d["y_global"][idx].astype(np.int64),
            }
            batches.append((obs, lbl))
    return batches


@torch.no_grad()
def evaluate_model(
    model: OpenFiveNet,
    val_batches: list[tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]],
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    was_train = model.training
    model.eval()

    tot = top1 = top3 = 0
    tp, fp, fn = Counter(), Counter(), Counter()
    cls_tot, cls_ok = Counter(), Counter()
    loc_c, loc_s, pt_s = [], [], []
    fog_errs, fog_base = [], []
    wp_errs = []
    win_logits_all, win_y_all = [], []
    dth_p_all, dth_y_all = [], []
    lat_ms = []
    act_loss_sum = 0.0
    loc_loss_sum = 0.0
    fog_loss_sum = 0.0
    fog_loss_n = 0
    pred_cnt = Counter()

    cell_loc = (2.0 * LOCAL_RADIUS) / LOCAL_GRID
    cell_glb = (2.0 * MAP_HALF) / GLOBAL_GRID

    for obs_full, lbl_full in val_batches:
        n_seq = obs_full["hero_ids"].shape[0]
        for s0 in range(0, n_seq, batch_size):
            s1 = min(n_seq, s0 + batch_size)
            obs_d = {k: v[s0:s1].to(device, non_blocking=True) for k, v in obs_full.items()}
            t0 = time.perf_counter()
            out, _ = model(obs_d)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            ya = lbl_full["y_action"][s0:s1]
            yl = lbl_full["y_local"][s0:s1]
            ys = lbl_full["y_local_sub"][s0:s1]
            yw = lbl_full["y_win"][s0:s1]
            yd = lbl_full["y_death_10s"][s0:s1]
            fm = lbl_full["y_enemy_fog_mask"][s0:s1]
            fd = lbl_full["y_enemy_fog_delta"][s0:s1]
            ywp = lbl_full["y_macro_wp"][s0:s1]

            act_t = out["action_type"]
            loc_t = out["local_offset"]
            act_loss_sum += float(F.cross_entropy(act_t.reshape(-1, act_t.shape[-1]), torch.from_numpy(ya).to(device).reshape(-1), reduction="sum").item())
            loc_loss_sum += float(F.cross_entropy(loc_t.reshape(-1, loc_t.shape[-1]), torch.from_numpy(yl).to(device).reshape(-1), reduction="sum").item())

            act_l = act_t.cpu().numpy()
            loc_p = loc_t.argmax(dim=-1).cpu().numpy()
            sub_p = out["local_sub_offset"].cpu().numpy()
            fog_d = out["enemy_fog_delta"].cpu().numpy()
            wp_p = out["macro_waypoint"].argmax(dim=-1).cpu().numpy()
            wl = out["win_prob"].cpu().numpy()
            dp = torch.sigmoid(out["death_risk"]).cpu().numpy()

            top3_idx = np.argsort(-act_l, axis=-1)[..., :3]
            p0 = top3_idx[..., 0]
            top1 += int((p0 == ya).sum())
            top3 += int(np.any(top3_idx == ya[..., None], axis=-1).sum())
            tot += int(ya.size)

            for c_id in np.unique(p0):
                pred_cnt[int(c_id)] += int((p0 == c_id).sum())
            for c_id in range(len(ACTION_NAMES)):
                gm = (ya == c_id)
                pm = (p0 == c_id)
                if gm.any():
                    cls_tot[c_id] += int(gm.sum())
                    hit = int((gm & pm).sum())
                    cls_ok[c_id] += hit
                    tp[c_id] += hit
                    fn[c_id] += int((gm & ~pm).sum())
                if pm.any():
                    fp[c_id] += int((pm & ~gm).sum())

            win_logits_all.append(wl.reshape(-1))
            win_y_all.append(yw.reshape(-1))
            valid_d = yd >= 0.0
            if valid_d.any():
                dth_p_all.append(dp[valid_d])
                dth_y_all.append(yd[valid_d])

            # Fog intercept error
            if fm.any():
                tdx, tdy = fd[fm, 0] * LOCAL_RADIUS, fd[fm, 1] * LOCAL_RADIUS
                pdx, pdy = fog_d[fm, 0] * LOCAL_RADIUS, fog_d[fm, 1] * LOCAL_RADIUS
                err = np.hypot(pdx - tdx, pdy - tdy)
                fog_errs.append(err)
                fog_base.append(np.hypot(tdx, tdy))
                fog_loss_sum += float(np.abs(fog_d[fm] - fd[fm]).mean()) * int(fm.sum())
                fog_loss_n += int(fm.sum())

            # Local aim error
            sp = (ya == 1) | (ya == 4) | (ya == 7) | (ya == 10)
            if sp.any():
                yi, ysv = yl[sp], ys[sp]
                pi, psv = loc_p[sp], sub_p[sp]
                tx = ((yi % LOCAL_GRID) + 0.5 + np.clip(ysv[:, 0], -0.5, 0.5)) * cell_loc - LOCAL_RADIUS
                ty = ((yi // LOCAL_GRID) + 0.5 + np.clip(ysv[:, 1], -0.5, 0.5)) * cell_loc - LOCAL_RADIUS
                cx = ((pi % LOCAL_GRID) + 0.5) * cell_loc - LOCAL_RADIUS
                cy = ((pi // LOCAL_GRID) + 0.5) * cell_loc - LOCAL_RADIUS
                sx = ((pi % LOCAL_GRID) + 0.5 + np.clip(psv[:, 0], -0.5, 0.5)) * cell_loc - LOCAL_RADIUS
                sy = ((pi // LOCAL_GRID) + 0.5 + np.clip(psv[:, 1], -0.5, 0.5)) * cell_loc - LOCAL_RADIUS
                e_c = np.hypot(cx - tx, cy - ty)
                e_s = np.hypot(sx - tx, sy - ty)
                loc_c.append(e_c)
                loc_s.append(e_s)
                pt_m = (ya[sp] == 7) | (ya[sp] == 10)
                if pt_m.any():
                    pt_s.append(e_s[pt_m])

            # Macro waypoint error
            wm = ywp >= 0
            if wm.any():
                txw = ((ywp[wm] % GLOBAL_GRID) + 0.5) * cell_glb - MAP_HALF
                tyw = ((ywp[wm] // GLOBAL_GRID) + 0.5) * cell_glb - MAP_HALF
                pxw = ((wp_p[wm] % GLOBAL_GRID) + 0.5) * cell_glb - MAP_HALF
                pyw = ((wp_p[wm] // GLOBAL_GRID) + 0.5) * cell_glb - MAP_HALF
                wp_errs.append(np.hypot(pxw - txw, pyw - tyw))

    f1s = []
    for c_id in ACTIVE_F1_CLASSES:
        if cls_tot[c_id] > 0:
            denom = 2 * tp[c_id] + fp[c_id] + fn[c_id]
            f1s.append((2 * tp[c_id] / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    wl_arr = np.concatenate(win_logits_all)
    wy_arr = np.concatenate(win_y_all)
    wp_arr = 1.0 / (1.0 + np.exp(-np.clip(wl_arr, -20.0, 20.0)))
    wp_clip = np.clip(wp_arr, 1e-6, 1.0 - 1e-6)
    win_bce = float(-(wy_arr * np.log(wp_clip) + (1.0 - wy_arr) * np.log(1.0 - wp_clip)).mean())
    win_acc = float(((wp_arr >= 0.5) == (wy_arr >= 0.5)).mean())
    win_ece = _compute_ece(wy_arr, wp_arr)
    win_temp, win_bce_cal = _fit_temperature(wl_arr, wy_arr)

    dp_arr = np.concatenate(dth_p_all) if dth_p_all else np.zeros(1)
    dy_arr = np.concatenate(dth_y_all) if dth_y_all else np.zeros(1)
    dp_clip = np.clip(dp_arr, 1e-6, 1.0 - 1e-6)
    dth_bce = float(-(dy_arr * np.log(dp_clip) + (1.0 - dy_arr) * np.log(1.0 - dp_clip)).mean())
    dth_auroc = _compute_auroc(dy_arr, dp_arr)
    dth_pos = float(dp_arr[dy_arr > 0.5].mean()) if (dy_arr > 0.5).any() else 0.0
    dth_neg = float(dp_arr[dy_arr <= 0.5].mean()) if (dy_arr <= 0.5).any() else 1e-6

    aim_coarse = float(np.concatenate(loc_c).mean()) if loc_c else 0.0
    aim_sub = float(np.concatenate(loc_s).mean()) if loc_s else 0.0
    aim_pt = float(np.concatenate(pt_s).mean()) if pt_s else 0.0
    fog_err = float(np.concatenate(fog_errs).mean()) if fog_errs else 0.0
    fog_b = float(np.concatenate(fog_base).mean()) if fog_base else 0.0
    wp_err = float(np.concatenate(wp_errs).mean()) if wp_errs else 0.0
    act_loss = act_loss_sum / max(1, tot)
    loc_loss = loc_loss_sum / max(1, tot)

    # Composite validation score (lower is better): balances policy, aim, fog, calibrated win, and death risk!
    val_score = act_loss + 0.45 * loc_loss + 0.25 * win_bce + 0.20 * dth_bce + 0.35 * (fog_loss_sum / max(1, fog_loss_n))

    if was_train:
        model.train()

    return {
        "samples": tot,
        "val_score": round(val_score, 4),
        "act_loss": round(act_loss, 4),
        "loc_loss": round(loc_loss, 4),
        "top1": round(top1 / max(1, tot), 4),
        "top3": round(top3 / max(1, tot), 4),
        "macro_f1": round(macro_f1, 4),
        "aim_coarse": round(aim_coarse, 1),
        "aim_sub": round(aim_sub, 1),
        "aim_point_cast": round(aim_pt, 1),
        "fog_err": round(fog_err, 1),
        "fog_base": round(fog_b, 1),
        "fog_gain": round(fog_err - fog_b, 1),
        "macro_wp_err": round(wp_err, 1),
        "win_acc": round(win_acc, 4),
        "win_bce": round(win_bce, 4),
        "win_ece": round(win_ece, 4),
        "win_temp": win_temp,
        "win_bce_cal": round(win_bce_cal, 4),
        "win_mean": round(float(wp_arr.mean()), 3),
        "dth_bce": round(dth_bce, 4),
        "dth_auroc": round(dth_auroc, 4),
        "dth_pos": round(dth_pos, 4),
        "dth_neg": round(dth_neg, 4),
        "dth_sep": round(dth_pos / max(1e-6, dth_neg), 2),
        "pred_top5": [(ACTION_NAMES[k], round(100.0 * v / max(1, tot), 1)) for k, v in pred_cnt.most_common(5)],
        "recall": {ACTION_NAMES[k]: round(100.0 * cls_ok[k] / cls_tot[k], 1) for k in (1, 2, 3, 5, 6, 7, 8, 10, 11, 12) if cls_tot[k] > 0},
        "batch_ms": round(float(np.mean(lat_ms)), 2) if lat_ms else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", default=str(ROOT / "data" / "val_v3"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "kaggle_2x_t4.yaml"))
    ap.add_argument("--max-seqs", type=int, default=128)
    ap.add_argument("--ckpts", nargs="+", required=True, help="Pairs name=path/to/model.pt")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    val_paths = sorted(Path(args.val_dir).rglob("*.npz"))
    if not val_paths:
        print(f"[eval] ERROR: no .npz shards found in {args.val_dir}", file=sys.stderr)
        return 1
    print(f"[eval] val shards ({len(val_paths)}): {[p.name for p in val_paths]}", flush=True)
    val_batches = load_val_batches(val_paths, max_seqs_per_shard=args.max_seqs)

    cfg = load_config(args.config)
    vocab = GameVocab.load(ROOT / cfg["data"]["mappings_dir"] / "vocab_v1.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = OpenFiveConfig(
        num_heroes=vocab.num_heroes, hero_feat_dim=vocab.hero_feat_dim,
        num_abilities=vocab.num_abilities, ability_feat_dim=vocab.ability_feat_dim,
        num_items=vocab.num_items, item_feat_dim=vocab.item_feat_dim,
        entity_emb_dim=int(cfg["model"]["entity_emb_dim"]),
        set_hidden_dim=int(cfg["model"]["set_hidden_dim"]),
        attn_layers=int(cfg["model"].get("attn_layers", 2)),
        attn_heads=int(cfg["model"].get("attn_heads", 4)),
        core_type=str(cfg["model"]["core_type"]),
        core_hidden_dim=int(cfg["model"]["core_hidden_dim"]),
        core_layers=int(cfg["model"]["core_layers"]),
        dropout=0.0,
    )

    all_res: dict[str, Any] = {}
    for spec in args.ckpts:
        name, path_str = spec.split("=", 1)
        model = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
        state = torch.load(path_str, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=False)
        res = evaluate_model(model, val_batches, device)
        all_res[name] = res
        print(f"\n[{name}] ({res['samples']} held-out timesteps, {res['batch_ms']}ms/batch)")
        print(f"  val_score={res['val_score']:.4f}  act_loss={res['act_loss']:.4f}  loc_loss={res['loc_loss']:.4f}")
        print(f"  top1={res['top1']*100:.1f}%  top3={res['top3']*100:.1f}%  macro_f1={res['macro_f1']*100:.1f}%")
        print(f"  aim: coarse={res['aim_coarse']:.0f}u -> sub={res['aim_sub']:.0f}u  pt_cast={res['aim_point_cast']:.0f}u  macro_wp={res['macro_wp_err']:.0f}u")
        print(f"  fog: model={res['fog_err']:.0f}u vs base={res['fog_base']:.0f}u ({res['fog_gain']:+.0f}u)")
        print(f"  win: acc={res['win_acc']*100:.1f}% bce={res['win_bce']:.4f} ece={res['win_ece']:.4f} mean={res['win_mean']} (best T={res['win_temp']} -> bce={res['win_bce_cal']:.4f})")
        print(f"  dth: auroc={res['dth_auroc']:.4f} bce={res['dth_bce']:.4f} P(DIE)={res['dth_pos']:.4f} vs P(LIVE)={res['dth_neg']:.4f} ({res['dth_sep']:.1f}x)")
        print(f"  pred_top5={res['pred_top5']}")
        print(f"  recall={res['recall']}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
