"""Smart-save, resumable Behavioral Cloning trainer for OpenFive.

Runs identically on:
  - Kaggle 2xT4 (`configs/kaggle_2x_t4.yaml`)
  - Google Colab T4 / A100 (`configs/colab_t4.yaml`, `configs/colab_a100.yaml`)
  - Modal A100 (`configs/modal_a100.yaml`)
  - Local RTX 3060 testing (`configs/local_3060.yaml`)

Example:
    python -m src.training.train_bc --config configs/kaggle_2x_t4.yaml --run-id openfive_v1 --resume
"""
from __future__ import annotations

import argparse
import os
import sys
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
from src.training.dataset import ReplaySequenceDataset
from src.training.hf_sync import download_latest_checkpoint, download_shard, list_shards, upload_folder_to_hf


def resolve_shards(cfg: dict, cli_hf_repo: str | None) -> list[Path]:
    local_dir = Path(cfg["data"]["shards_dir"])
    local = sorted(local_dir.glob("*.jsonl.zst")) if local_dir.exists() else []
    hf_repo = cli_hf_repo or cfg["data"].get("hf_dataset_repo") or os.environ.get("HF_DATASET_REPO", "")
    if not local and hf_repo:
        print(f"[data] pulling shard list from Hugging Face: {hf_repo}")
        local_dir.mkdir(parents=True, exist_ok=True)
        for rel in list_shards(hf_repo):
            download_shard(hf_repo, rel, cache_dir=str(local_dir / ".hf_cache"))
        local = sorted((local_dir / ".hf_cache").rglob("*.jsonl.zst"))
    return local


def move_obs(obs: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in obs.items()}


def compute_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], label_smooth: float = 0.02):
    y_act = batch["y_action"]
    y_tg = batch["y_target"]
    y_loc = batch["y_local"]
    y_glob = batch["y_global"]
    y_buy = batch["y_buy"]
    y_win = batch["y_win"]

    loss_act = F.cross_entropy(
        out["action_type"].reshape(-1, out["action_type"].shape[-1]),
        y_act.reshape(-1),
        label_smoothing=label_smooth,
    )
    loss_loc = F.cross_entropy(
        out["local_offset"].reshape(-1, out["local_offset"].shape[-1]),
        y_loc.reshape(-1),
    )
    loss_glob = F.cross_entropy(
        out["global_grid"].reshape(-1, out["global_grid"].shape[-1]),
        y_glob.reshape(-1),
    )
    loss_win = F.binary_cross_entropy_with_logits(out["win_prob"], y_win)

    loss = loss_act + 0.5 * loss_loc + 0.25 * loss_glob + 0.2 * loss_win

    y_ab = batch.get("y_ab_slot")
    if y_ab is not None and (y_ab >= 0).any():
        loss_ab = F.cross_entropy(
            out["ability_slot"].reshape(-1, out["ability_slot"].shape[-1]),
            y_ab.reshape(-1),
            ignore_index=-100,
        )
        loss = loss + 0.8 * loss_ab

    y_it = batch.get("y_item_slot")
    if y_it is not None and (y_it >= 0).any():
        loss_it = F.cross_entropy(
            out["item_slot"].reshape(-1, out["item_slot"].shape[-1]),
            y_it.reshape(-1),
            ignore_index=-100,
        )
        loss = loss + 0.8 * loss_it

    if (y_tg >= 0).any():
        loss_tg = F.cross_entropy(
            out["target_unit"].reshape(-1, out["target_unit"].shape[-1]),
            y_tg.reshape(-1),
            ignore_index=-100,
        )
        loss = loss + 0.6 * loss_tg

    if (y_buy >= 0).any():
        loss_buy = F.cross_entropy(
            out["buy_item"].reshape(-1, out["buy_item"].shape[-1]),
            y_buy.reshape(-1),
            ignore_index=-100,
        )
        loss = loss + 0.6 * loss_buy

    return loss, {
        "loss": float(loss.detach().item()),
        "act": float(loss_act.detach().item()),
        "loc": float(loss_loc.detach().item()),
        "win": float(loss_win.detach().item()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default="openfive_v1")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--winning-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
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
        core_type=str(cfg["model"]["core_type"]),
        core_hidden_dim=int(cfg["model"]["core_hidden_dim"]),
        core_layers=int(cfg["model"]["core_layers"]),
        dropout=float(cfg["model"]["dropout"]),
    )
    model = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] run={args.run_id} device={device} amp={use_amp}({cfg['runtime']['precision']}) params={n_params/1e6:.2f}M hash={c_hash}")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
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

    shards = resolve_shards(cfg, hf_repo)
    if not shards:
        print("[train] ERROR: no .jsonl.zst shards found locally or on HF Hub!", file=sys.stderr)
        return 1
    print(f"[data] found {len(shards)} replay shard(s)")

    seq_len = int(cfg["training"]["tbptt_len"])
    micro_bs = int(cfg["training"]["micro_batch_size"])
    grad_accum = int(cfg["training"]["grad_accum_steps"])
    save_every = int(cfg["checkpoint"]["save_every_steps"])
    max_steps = args.max_steps if args.max_steps > 0 else int(cfg["training"]["max_steps"])
    grad_clip = float(cfg["training"]["grad_clip"])
    label_smooth = float(cfg["action_heads"]["label_smoothing"])

    model.train()
    opt.zero_grad(set_to_none=True)
    accum_i = 0
    t_start = time.time()
    last_metrics: dict[str, float] = {}

    def flush_checkpoint(is_best: bool = False) -> None:
        ckpt_mgr.save(model, opt, cursor, cfg_hash=c_hash, scaler=scaler, metrics=last_metrics, is_best=is_best)
        if sync_backend == "hf_hub" and hf_repo:
            try:
                upload_folder_to_hf(
                    local_dir=run_dir,
                    repo_id=hf_repo,
                    path_in_repo=f"checkpoints/{args.run_id}",
                    repo_type="dataset",
                    commit_message=f"{args.run_id} step {cursor.global_step}",
                )
                print(f"[ckpt] synced step {cursor.global_step} -> HF Hub ({hf_repo})")
            except Exception as exc:
                print(f"[ckpt] HF sync warning (kept locally): {exc}", file=sys.stderr)

    while cursor.global_step < max_steps and not ckpt_mgr.stop_requested:
        ds = ReplaySequenceDataset(
            shard_paths=shards,
            vocab=vocab,
            seq_len=seq_len,
            winning_only=args.winning_only,
            shuffle=True,
            start_shard=cursor.shard_idx % max(1, len(shards)),
            seed=int(cfg["seed"]) + cursor.epoch,
        )
        loader = DataLoader(ds, batch_size=micro_bs, num_workers=0, pin_memory=(device.type == "cuda"))
        for batch in loader:
            obs = move_obs(batch["obs"], device)
            b_t = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "obs"}

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out, _ = model(obs)
                loss, last_metrics = compute_loss(out, b_t, label_smooth=label_smooth)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            accum_i += 1
            if accum_i % grad_accum != 0:
                continue

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            cursor.global_step += 1

            if cursor.global_step % 10 == 0 or cursor.global_step == max_steps:
                elapsed = time.time() - t_start
                print(
                    f"[step {cursor.global_step}/{max_steps}] "
                    f"loss={last_metrics['loss']:.4f} act={last_metrics['act']:.4f} "
                    f"loc={last_metrics['loc']:.4f} win={last_metrics['win']:.4f} "
                    f"elapsed={elapsed:.1f}s"
                )

            if cursor.global_step % save_every == 0 or ckpt_mgr.stop_requested:
                is_best = last_metrics["loss"] < cursor.best_val_loss
                if is_best:
                    cursor.best_val_loss = last_metrics["loss"]
                flush_checkpoint(is_best=is_best)

            if cursor.global_step >= max_steps or ckpt_mgr.stop_requested:
                break

        if not ckpt_mgr.stop_requested and cursor.global_step < max_steps:
            cursor.epoch += 1
            cursor.shard_idx = 0

    is_best = bool(last_metrics) and last_metrics.get("loss", float("inf")) < cursor.best_val_loss
    if is_best:
        cursor.best_val_loss = last_metrics["loss"]
    flush_checkpoint(is_best=is_best)
    print(f"[train] finished cleanly at step={cursor.global_step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
