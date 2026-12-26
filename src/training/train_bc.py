"""Smart-save, resumable Behavioral Cloning trainer for OpenFive.

OpenFive training features:
  - Automatically prefers `tensors_v3/*.npz` (hero-chronological + native fog labels)
    and falls back to `tensors/*.npz` (with on-the-fly fog aug) or raw `shards/*.jsonl.zst`.
  - Trains auxiliary heads:
      * `local_sub_offset` (2x weight on CAST_AB_POINT / USE_ITEM_POINT for Spark Wraith /
        Hook / Blink / Ward precision!)
      * `enemy_fog_grid` + `enemy_fog_delta` (Fog-of-War enemy tracking & intercept vector!)
      * `macro_waypoint` (future +6 step map rotation / bounty / farming target)
      * `death_risk` (10s survival probability to avoid suicide dives)
  - Supports `--init-from <older_model.pt>` via OpenAI Five-style model surgery
    (`src/training/surgery.py`) so you never lose progress across upgrades.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import config_hash, load_config
from src.common.game_vocab import GameVocab
from src.model.openfive import OpenFiveConfig, OpenFiveNet
from src.training.checkpoint import CheckpointManager, DataCursor
from src.training.dataset import ReplaySequenceDataset, TensorShardDataset
from src.training.hf_sync import download_latest_checkpoint, download_shard, list_shards, upload_folder_to_hf
from src.training.surgery import transfer_weights


# OpenFive action weights calibrated from real `tensors_v3` distributions:
#   MOVE_OFF ~67%, ATK_UNIT ~13%, MOVE_GLB ~11%, CAST_NO ~1-6%,
#   STOP/ITEM_NO ~1%, CAST_PT ~0.9%, CAST_TGT ~0.6%, ITEM_PT ~0.35%, BUY/TRAIN ~0.2%.
# Build Brain owns item purchasing 100%, so BUY/TRAIN are softly downweighted to
# stop them from distorting combat/movement logits.
ACTION_CLASS_WEIGHTS = torch.tensor([
    1.0,   # 0: NOOP
    1.0,   # 1: MOVE_OFFSET
    1.3,   # 2: MOVE_GLOBAL
    1.25,  # 3: ATTACK_UNIT
    1.6,   # 4: ATTACK_MOVE
    1.5,   # 5: CAST_AB_NO_TARGET
    2.2,   # 6: CAST_AB_TARGET
    2.2,   # 7: CAST_AB_POINT (Spark Wraith, Hook, Arrow, LSA, Chrono!)
    1.6,   # 8: USE_ITEM_NO_TARGET (BKB, Stick, Smoke, Neutrals)
    2.2,   # 9: USE_ITEM_TARGET (Force, Glimmer, Hex, Bloodthorn)
    2.2,   # 10: USE_ITEM_POINT (Blink, TP, Wards)
    1.3,   # 11: STOP_HOLD
    0.5,   # 12: PURCHASE_ITEM (delegated to Build Brain)
    0.8,   # 13: TRAIN_ABILITY
], dtype=torch.float32)


class ModelEMA:
    """Exponential Moving Average of trainable model parameters (kills streaming BC variance)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        if hasattr(self.ema, "core") and hasattr(self.ema.core, "flatten_parameters"):
            self.ema.core.flatten_parameters()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                src = msd[k].detach()
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def resolve_shards(
    cfg: dict,
    cli_hf_repo: str | None,
    max_shards: int = 0,
    prefer_prefix: str = "tensors_v3/",
) -> tuple[list[Path], list[str], str, bool]:
    """Returns (local_shards, remote_hf_shard_names, hf_repo, is_binary_npz)."""
    local_dir = Path(cfg["data"]["shards_dir"])
    local = sorted(local_dir.glob("*.npz")) if local_dir.exists() else []
    if local:
        return (local[:max_shards] if max_shards > 0 else local), [], "", True
    local = sorted(local_dir.glob("*.jsonl.zst")) if local_dir.exists() else []
    hf_repo = cli_hf_repo or cfg["data"].get("hf_dataset_repo") or os.environ.get("HF_DATASET_REPO", "")
    if local:
        return (local[:max_shards] if max_shards > 0 else local), [], hf_repo, False
    if hf_repo:
        for prefix in (prefer_prefix, "tensors/"):
            remote_bin = [f for f in list_shards(hf_repo, prefix=prefix, suffix=".npz") if not f.endswith(".tmp.npz")]
            if remote_bin:
                if max_shards > 0:
                    remote_bin = remote_bin[:max_shards]
                print(f"[data] FAST MODE: streaming {len(remote_bin)} binary .npz shard(s) from {hf_repo}/{prefix}", flush=True)
                return [], remote_bin, hf_repo, True
        remote = list_shards(hf_repo)
        if max_shards > 0:
            remote = remote[:max_shards]
        print(f"[data] streaming {len(remote)} .jsonl.zst shard(s) on-demand from {hf_repo}", flush=True)
        return [], remote, hf_repo, False
    return [], [], hf_repo, False


def move_obs(obs: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in obs.items()}


def _lr_at_step(step: int, base_lr: float, warmup: int, max_steps: int) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if max_steps <= warmup:
        return base_lr
    prog = min(1.0, max(0.0, float(step - warmup) / float(max_steps - warmup)))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def compute_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    label_smooth: float = 0.02,
    action_weights: torch.Tensor | None = None,
    winning_only: bool = False,
    lose_weight: float = 0.45,
    game_time_norm: torch.Tensor | None = None,
    win_smooth: float = 0.0,
):
    y_act = batch["y_action"]
    y_tg = batch["y_target"]
    y_loc = batch["y_local"]
    y_glob = batch["y_global"]
    y_buy = batch["y_buy"]
    y_win = batch["y_win"]

    sample_w = torch.where(y_win > 0.5, 1.0, lose_weight).reshape(-1)
    ce_per = F.cross_entropy(
        out["action_type"].reshape(-1, out["action_type"].shape[-1]),
        y_act.reshape(-1),
        weight=action_weights,
        label_smoothing=label_smooth,
        reduction="none",
    )
    loss_act = (ce_per * sample_w).sum() / sample_w.sum().clamp_min(1.0)
    loss_loc = F.cross_entropy(
        out["local_offset"].reshape(-1, out["local_offset"].shape[-1]),
        y_loc.reshape(-1),
    )
    loss_glob = F.cross_entropy(
        out["global_grid"].reshape(-1, out["global_grid"].shape[-1]),
        y_glob.reshape(-1),
    )
    # Time-aware win-label smoothing: prevents early-game drafts from forcing 99.9% / 0.1% logits!
    if win_smooth > 0.0:
        if game_time_norm is not None:
            t_frac = game_time_norm.clamp(0.0, 1.0)
            eps = 0.03 + win_smooth * (1.0 - t_frac)
        else:
            eps = win_smooth
        y_win_t = y_win * (1.0 - 2.0 * eps) + eps
    else:
        y_win_t = y_win
    loss_win = F.binary_cross_entropy_with_logits(out["win_prob"], y_win_t)

    loss = loss_act + 0.5 * loss_loc + 0.25 * loss_glob + (0.0 if winning_only else 0.30 * loss_win)

    y_ab = batch.get("y_ab_slot")
    if y_ab is not None and (y_ab >= 0).any():
        loss = loss + 0.8 * F.cross_entropy(
            out["ability_slot"].reshape(-1, out["ability_slot"].shape[-1]),
            y_ab.reshape(-1),
            ignore_index=-100,
        )

    y_it = batch.get("y_item_slot")
    if y_it is not None and (y_it >= 0).any():
        loss = loss + 0.8 * F.cross_entropy(
            out["item_slot"].reshape(-1, out["item_slot"].shape[-1]),
            y_it.reshape(-1),
            ignore_index=-100,
        )

    if (y_tg >= 0).any():
        loss = loss + 0.6 * F.cross_entropy(
            out["target_unit"].reshape(-1, out["target_unit"].shape[-1]),
            y_tg.reshape(-1),
            ignore_index=-100,
        )

    if (y_buy >= 0).any():
        loss = loss + 0.25 * F.cross_entropy(
            out["buy_item"].reshape(-1, out["buy_item"].shape[-1]),
            y_buy.reshape(-1),
            ignore_index=-100,
        )

    # OpenFive: continuous sub-cell placement (3x weight on point-cast spells & items!)
    loss_sub_val = 0.0
    y_sub = batch.get("y_local_sub")
    if y_sub is not None and "local_sub_offset" in out:
        act_f = y_act
        is_spatial = (act_f == 1) | (act_f == 4) | (act_f == 7) | (act_f == 10)
        if is_spatial.any():
            sw = torch.where((act_f == 7) | (act_f == 10), 3.0, 1.0) * is_spatial.float()
            per_sub = F.smooth_l1_loss(out["local_sub_offset"], y_sub, reduction="none").mean(dim=-1)
            loss_sub = (per_sub * sw).sum() / sw.sum().clamp_min(1.0)
            loss = loss + 0.75 * loss_sub
            loss_sub_val = float(loss_sub.detach().item())

    # OpenFive: Fog-of-War enemy belief-state tracking (32x32 heatmap + intercept delta)
    loss_fog_val = 0.0
    y_fg = batch.get("y_enemy_fog_grid")
    if y_fg is not None and "enemy_fog_grid" in out and (y_fg >= 0).any():
        fg_loss = F.cross_entropy(
            out["enemy_fog_grid"].reshape(-1, out["enemy_fog_grid"].shape[-1]),
            y_fg.reshape(-1),
            ignore_index=-100,
        )
        loss = loss + 0.35 * fg_loss
        loss_fog_val = float(fg_loss.detach().item())

    y_fm = batch.get("y_enemy_fog_mask")
    y_fd = batch.get("y_enemy_fog_delta")
    if y_fm is not None and y_fd is not None and "enemy_fog_delta" in out and y_fm.any():
        per_fd = F.smooth_l1_loss(out["enemy_fog_delta"], y_fd, reduction="none").mean(dim=-1)
        mf = y_fm.float()
        fd_loss = (per_fd * mf).sum() / mf.sum().clamp_min(1.0)
        loss = loss + 0.45 * fd_loss
        loss_fog_val += float(fd_loss.detach().item())

    # OpenFive: future macro waypoint (bounty runes, lane rotations, farming routes)
    y_wp = batch.get("y_macro_wp")
    if y_wp is not None and "macro_waypoint" in out and (y_wp >= 0).any():
        loss = loss + 0.2 * F.cross_entropy(
            out["macro_waypoint"].reshape(-1, out["macro_waypoint"].shape[-1]),
            y_wp.reshape(-1),
            ignore_index=-100,
        )

    # OpenFive: 10-second death risk prediction (stops suicide dives!)
    loss_dth_val = 0.0
    y_dth = batch.get("y_death_10s")
    if y_dth is not None and "death_risk" in out and (y_dth >= 0.0).any():
        dm = (y_dth >= 0.0).float()
        per_d = F.binary_cross_entropy_with_logits(out["death_risk"], y_dth.clamp_min(0.0), reduction="none")
        d_loss = (per_d * dm).sum() / dm.sum().clamp_min(1.0)
        loss = loss + 0.25 * d_loss
        loss_dth_val = float(d_loss.detach().item())

    return loss, {
        "loss": float(loss.detach().item()),
        "act": float(loss_act.detach().item()),
        "loc": float(loss_loc.detach().item()),
        "win": float(loss_win.detach().item()),
        "fog": loss_fog_val,
        "sub": loss_sub_val,
        "dth": loss_dth_val,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default="openfive")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--shards-dir", default="", help="Override config data.shards_dir")
    ap.add_argument("--ckpt-dir", default="", help="Override config checkpoint.dir")
    ap.add_argument("--prefer-prefix", default="tensors_v3/")
    ap.add_argument("--init-from", default=None, help="Optional v2 model.pt for surgery warm-start")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--winning-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--stream-batch", type=int, default=20)
    ap.add_argument("--val-dir", default="", help="Local directory of held-out validation .npz shards")
    ap.add_argument("--val-shards", type=int, default=6, help="Number of tail HF shards held out for val when --val-dir is empty")
    ap.add_argument("--val-max-seqs", type=int, default=96, help="Max seqs per val shard during eval")
    ap.add_argument("--eval-every", type=int, default=0, help="Run held-out val eval every N steps (default=save_every)")
    ap.add_argument("--save-every", type=int, default=0, help="Override config checkpoint.save_every_steps")
    ap.add_argument("--lr", type=float, default=0.0, help="Override config training.lr")
    ap.add_argument("--warmup-steps", type=int, default=-1, help="Override config training.warmup_steps")
    ap.add_argument("--micro-batch-size", type=int, default=0, help="Override config training.micro_batch_size")
    ap.add_argument("--grad-accum", type=int, default=0, help="Override config training.grad_accum_steps")
    ap.add_argument("--win-smooth", type=float, default=0.14, help="Early-game win-prob label smoothing amplitude")
    ap.add_argument("--lose-weight", type=float, default=0.45, help="Action loss weight for losing-team samples")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="EMA weight decay (0 disables EMA)")
    ap.add_argument("--no-fog-aug-v2", action="store_true")
    ap.add_argument("--sync-hf", action="store_true", help="Also push checkpoints to HF Hub (works alongside Google Drive!)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.shards_dir:
        cfg["data"]["shards_dir"] = args.shards_dir
    if args.ckpt_dir:
        cfg["checkpoint"]["dir"] = args.ckpt_dir
    c_hash = config_hash(cfg)
    hf_repo = args.hf_repo or cfg["data"].get("hf_dataset_repo") or os.environ.get("HF_DATASET_REPO", "")

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["runtime"]["device"] == "cuda" else "cpu")
    use_amp = device.type == "cuda" and cfg["runtime"]["precision"] in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if cfg["runtime"]["precision"] == "bf16" else torch.float16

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
        attn_layers=int(cfg["model"].get("attn_layers", 2)),
        attn_heads=int(cfg["model"].get("attn_heads", 4)),
        core_type=str(cfg["model"]["core_type"]),
        core_hidden_dim=int(cfg["model"]["core_hidden_dim"]),
        core_layers=int(cfg["model"]["core_layers"]),
        dropout=float(cfg["model"]["dropout"]),
    )
    model = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] run={args.run_id} device={device} amp={use_amp}({cfg['runtime']['precision']}) params={n_params/1e6:.2f}M hash={c_hash}", flush=True)

    if args.init_from and not args.resume:
        src_state = torch.load(args.init_from, map_location=device, weights_only=True)
        rep = transfer_weights(src_state, model)
        n_exact = sum(1 for v in rep.values() if v == "exact")
        n_new = sum(1 for v in rep.values() if v == "new")
        print(f"[surgery] warm-started from {args.init_from}: exact={n_exact} new={n_new} total={len(rep)}", flush=True)

    base_lr = args.lr if args.lr > 0.0 else float(cfg["training"]["lr"])
    warmup_steps = args.warmup_steps if args.warmup_steps >= 0 else int(cfg["training"].get("warmup_steps", 500))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    run_dir = Path(cfg["checkpoint"]["dir"]) / args.run_id
    sync_backend = cfg["checkpoint"].get("sync_backend", "none")
    ckpt_mgr = CheckpointManager(
        run_dir=run_dir,
        keep_last_full=int(cfg["checkpoint"]["keep_last_full"]),
        save_milestone_every=int(cfg["checkpoint"]["save_milestone_every"]),
        sync_target=(cfg["checkpoint"]["sync_target"] if sync_backend == "gdrive" else None),
    )
    ckpt_mgr.install_signal_handlers()

    cursor = DataCursor()
    if args.resume:
        if not (run_dir / "latest.json").exists() and sync_backend == "hf_hub" and hf_repo:
            print(f"[ckpt] trying resume download from HF Hub: {hf_repo}/checkpoints/{args.run_id}")
            download_latest_checkpoint(hf_repo, args.run_id, run_dir)
        loaded = ckpt_mgr.load_latest(model, opt, scaler=scaler, map_location=device)
        if loaded is not None:
            cursor = loaded
            print(f"[ckpt] resumed at step={cursor.global_step} epoch={cursor.epoch} shard={cursor.shard_idx}")
        elif args.init_from:
            src_state = torch.load(args.init_from, map_location=device, weights_only=True)
            rep = transfer_weights(src_state, model)
            print(f"[surgery] no checkpoint to resume; warm-started from {args.init_from} ({sum(1 for v in rep.values() if v == 'exact')} exact)")

    # Auto-use all visible GPUs (e.g. Kaggle 2x T4!) while keeping saved checkpoints single-GPU compatible.
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        n_gpu = torch.cuda.device_count()
        print(f"[train] DataParallel enabled across {n_gpu} GPUs!", flush=True)
        train_model = torch.nn.DataParallel(model)
    else:
        train_model = model

    local_shards, remote_shards, hf_repo, is_bin = resolve_shards(
        cfg, hf_repo, max_shards=args.max_shards, prefer_prefix=args.prefer_prefix
    )
    if not local_shards and not remote_shards:
        print("[train] ERROR: no shards found locally or on HF Hub!", file=sys.stderr)
        return 1

    # Held-out validation split (NEVER trained on — picks best/ honestly!)
    val_batches = None
    val_paths: list[Path] = []
    if args.val_dir:
        val_paths = sorted(Path(args.val_dir).rglob("*.npz"))
    elif remote_shards and is_bin and args.val_shards > 0 and len(remote_shards) > args.val_shards + 10:
        held_out = remote_shards[-args.val_shards:]
        remote_shards = remote_shards[:-args.val_shards]
        val_cache = Path(tempfile.gettempdir()) / "openfive_val_cache"
        val_cache.mkdir(parents=True, exist_ok=True)
        for rel in held_out:
            try:
                val_paths.append(download_shard(hf_repo, rel, cache_dir=str(val_cache)).resolve())
            except Exception as exc:
                print(f"[val] skip val shard {rel}: {exc}", flush=True)
    if val_paths:
        from src.eval.eval_openfive import evaluate_model, load_val_batches
        val_batches = load_val_batches(val_paths, max_seqs_per_shard=args.val_max_seqs)
        print(f"[val] loaded {len(val_paths)} held-out shard(s): {[p.name for p in val_paths]}", flush=True)

    total_shards = len(local_shards) + len(remote_shards)
    print(f"[data] ready: {total_shards} train shard(s) ({'binary .npz' if is_bin else 'jsonl.zst'})", flush=True)
    action_weights = ACTION_CLASS_WEIGHTS.to(device)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    if ema is not None:
        print(f"[ema] enabled (decay={args.ema_decay})", flush=True)

    seq_len = int(cfg["training"]["tbptt_len"])
    micro_bs = args.micro_batch_size if args.micro_batch_size > 0 else int(cfg["training"]["micro_batch_size"])
    grad_accum = args.grad_accum if args.grad_accum > 0 else int(cfg["training"]["grad_accum_steps"])
    save_every = args.save_every if args.save_every > 0 else int(cfg["checkpoint"]["save_every_steps"])
    eval_every = args.eval_every if args.eval_every > 0 else save_every
    max_steps = args.max_steps if args.max_steps > 0 else int(cfg["training"]["max_steps"])
    grad_clip = float(cfg["training"]["grad_clip"])
    label_smooth = float(cfg["action_heads"]["label_smoothing"])
    stream_batch = max(1, int(args.stream_batch))
    cache_root = Path(tempfile.gettempdir()) / "openfive_hf_cache"

    model.train()
    opt.zero_grad(set_to_none=True)
    accum_i = 0
    t_start = time.time()
    last_metrics: dict[str, float] = {}

    def run_val_eval() -> dict | None:
        if not val_batches:
            return None
        from src.eval.eval_openfive import evaluate_model
        eval_net = ema.ema if ema is not None else model
        if hasattr(eval_net, "core") and hasattr(eval_net.core, "flatten_parameters"):
            eval_net.core.flatten_parameters()
        vm = evaluate_model(eval_net, val_batches, device, batch_size=min(64, max(16, micro_bs)))
        print(
            f"[VAL step {cursor.global_step}] score={vm['val_score']:.4f} "
            f"top1={vm['top1']*100:.1f}% top3={vm['top3']*100:.1f}% f1={vm['macro_f1']*100:.1f}% "
            f"aim={vm['aim_sub']:.0f}u(pt={vm['aim_point_cast']:.0f}u) fog={vm['fog_gain']:+.0f}u "
            f"win={vm['win_acc']*100:.1f}%(bce={vm['win_bce']:.3f},ece={vm['win_ece']:.3f},T={vm['win_temp']}) "
            f"dth={vm['dth_auroc']:.3f}({vm['dth_sep']:.1f}x)",
            flush=True,
        )
        return vm

    def flush_checkpoint(is_best: bool = False, val_metrics: dict | None = None) -> None:
        save_metrics = dict(last_metrics)
        if val_metrics:
            save_metrics["val"] = val_metrics
        # Save EMA weights directly to model.pt when EMA is active so best/ & deployments get smoothed weights!
        target_model = ema.ema if (ema is not None and ema.updates >= 10) else model
        ckpt_mgr.save(target_model, opt, cursor, cfg_hash=c_hash, scaler=scaler, metrics=save_metrics, is_best=is_best)
        want_hf = (sync_backend == "hf_hub" or args.sync_hf) and bool(hf_repo)
        if want_hf:
            if not os.environ.get("HF_TOKEN"):
                print("[ckpt] --sync-hf set but HF_TOKEN env var is empty; saved to Google Drive/local only", flush=True)
                return
            try:
                upload_folder_to_hf(
                    local_dir=run_dir,
                    repo_id=hf_repo,
                    path_in_repo=f"checkpoints/{args.run_id}",
                    repo_type="dataset",
                    commit_message=f"{args.run_id} step {cursor.global_step}",
                )
                print(f"[ckpt] synced step {cursor.global_step} -> HF Hub ({hf_repo}/checkpoints/{args.run_id})", flush=True)
            except Exception as exc:
                print(f"[ckpt] HF sync warning (kept on Drive/local): {exc}", file=sys.stderr)

    while cursor.global_step < max_steps and not ckpt_mgr.stop_requested:
        if remote_shards:
            start_i = cursor.shard_idx % len(remote_shards)
            win = remote_shards[start_i : start_i + stream_batch]
            cache_root.mkdir(parents=True, exist_ok=True)
            print(f"[data] fetching window {start_i}..{start_i + len(win) - 1} ({len(win)} shards) -> {cache_root}", flush=True)
            active_shards = []
            for rel in win:
                try:
                    active_shards.append(download_shard(hf_repo, rel, cache_dir=str(cache_root)).resolve())
                except Exception as exc:
                    print(f"[data] skipping bad/incomplete shard {rel}: {exc}", flush=True)
            next_shard_idx = start_i + len(win)
            if not active_shards:
                cursor.shard_idx = next_shard_idx if next_shard_idx < total_shards else 0
                continue
        else:
            active_shards = local_shards[cursor.shard_idx % len(local_shards) :]
            next_shard_idx = len(local_shards)

        if is_bin:
            ds = TensorShardDataset(
                shard_paths=active_shards,
                winning_only=args.winning_only,
                shuffle=True,
                start_shard=0,
                seed=int(cfg["seed"]) + cursor.epoch + cursor.shard_idx,
                fog_aug_v2=not args.no_fog_aug_v2,
            )
        else:
            ds = ReplaySequenceDataset(
                shard_paths=active_shards,
                vocab=vocab,
                seq_len=seq_len,
                winning_only=args.winning_only,
                shuffle=True,
                start_shard=0,
                seed=int(cfg["seed"]) + cursor.epoch + cursor.shard_idx,
                simulate_fog=True,
            )
        num_workers = int(cfg["runtime"].get("num_workers", 0)) if len(active_shards) >= 2 else 0
        dl_kwargs = {
            "batch_size": micro_bs,
            "num_workers": num_workers,
            "pin_memory": (device.type == "cuda"),
            "drop_last": True,  # avoids odd tail batch crash with DataParallel LSTM hidden dim=1
        }
        if num_workers > 0:
            dl_kwargs["prefetch_factor"] = 2
        loader = DataLoader(ds, **dl_kwargs)
        for batch in loader:
            obs = move_obs(batch["obs"], device)
            b_t = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "obs"}

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out, _ = train_model(obs)
                loss, last_metrics = compute_loss(
                    out, b_t,
                    label_smooth=label_smooth,
                    action_weights=action_weights,
                    winning_only=args.winning_only,
                    lose_weight=args.lose_weight,
                    game_time_norm=obs["global_scalars"][:, :, 0],
                    win_smooth=args.win_smooth,
                )
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            accum_i += 1
            if accum_i % grad_accum != 0:
                continue

            cur_lr = _lr_at_step(cursor.global_step, base_lr, warmup_steps, max_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
            cursor.global_step += 1

            if cursor.global_step in (1, 5) or cursor.global_step % 10 == 0 or cursor.global_step == max_steps:
                elapsed = time.time() - t_start
                print(
                    f"[step {cursor.global_step}/{max_steps}] "
                    f"loss={last_metrics['loss']:.4f} act={last_metrics['act']:.4f} "
                    f"loc={last_metrics['loc']:.4f} fog={last_metrics['fog']:.3f} "
                    f"sub={last_metrics['sub']:.3f} dth={last_metrics['dth']:.3f} "
                    f"win={last_metrics['win']:.4f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s",
                    flush=True,
                )

            val_m = None
            did_eval = False
            if cursor.global_step % eval_every == 0:
                val_m = run_val_eval()
                did_eval = True
                if val_m is not None and val_m["val_score"] < cursor.best_val_loss:
                    cursor.best_val_loss = val_m["val_score"]
                    target_m = ema.ema if (ema is not None and ema.updates >= 10) else model
                    ckpt_mgr.save(target_m, opt, cursor, cfg_hash=c_hash, scaler=scaler, metrics={**last_metrics, "val": val_m}, is_best=True)
                    print(f"[ckpt] NEW BEST val_score={cursor.best_val_loss:.4f} at step {cursor.global_step}!", flush=True)
            if cursor.global_step % save_every == 0 or ckpt_mgr.stop_requested:
                if val_m is None and val_batches is not None:
                    val_m = run_val_eval()
                    did_eval = True
                score_now = val_m["val_score"] if val_m is not None else last_metrics["loss"]
                is_best = score_now < cursor.best_val_loss
                if is_best:
                    cursor.best_val_loss = score_now
                flush_checkpoint(is_best=is_best, val_metrics=val_m)

            if cursor.global_step >= max_steps or ckpt_mgr.stop_requested:
                break

        if remote_shards:
            for p in active_shards:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

        if not ckpt_mgr.stop_requested and cursor.global_step < max_steps:
            if next_shard_idx >= total_shards:
                cursor.epoch += 1
                cursor.shard_idx = 0
            else:
                cursor.shard_idx = next_shard_idx

    already_saved = (cursor.global_step % save_every == 0)
    final_val = run_val_eval() if (val_batches is not None and cursor.global_step % eval_every != 0 and not already_saved) else None
    if not already_saved:
        final_score = final_val["val_score"] if final_val is not None else last_metrics.get("loss", float("inf"))
        is_best = bool(last_metrics) and final_score < cursor.best_val_loss
        if is_best:
            cursor.best_val_loss = final_score
        flush_checkpoint(is_best=is_best, val_metrics=final_val)
    print(f"[train] finished cleanly at step={cursor.global_step} best_val={cursor.best_val_loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
