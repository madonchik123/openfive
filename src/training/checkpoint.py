"""Atomic, crash-safe, portable checkpoint manager for local <-> Google Colab training.

Features:
  - Writes to `.tmp` directory first, fsyncs JSON metadata, then atomically renames.
  - Saves FULL resumable state: model, optimizer, scheduler, AMP scaler, RNG states
    (python, numpy, torch CPU/CUDA), exact dataset shard/offset cursor, config hash.
  - Rolling retention: keeps `best/`, latest `keep_last_full` full checkpoints, and
    periodic lightweight `model.pt` milestones.
  - Graceful SIGINT/SIGTERM preemption flag so Colab/local interrupts flush safely.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


@dataclass
class DataCursor:
    epoch: int = 0
    shard_idx: int = 0
    sample_offset: int = 0
    global_step: int = 0
    best_val_loss: float = float("inf")


def _capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["torch_cuda"]])


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class CheckpointManager:
    def __init__(
        self,
        run_dir: str | Path,
        keep_last_full: int = 2,
        save_milestone_every: int = 10000,
        sync_target: str | Path | None = None,
    ):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_full = max(1, keep_last_full)
        self.save_milestone_every = save_milestone_every
        self.sync_target = Path(sync_target) if sync_target else None
        self.stop_requested = False

    def install_signal_handlers(self) -> None:
        def _handler(signum, _frame):
            self.stop_requested = True
            print(f"[ckpt] caught signal {signum}; will flush atomic checkpoint and exit")

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass

    def _step_dir(self, step: int) -> Path:
        return self.run_dir / f"step_{step:08d}"

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        cursor: DataCursor,
        cfg_hash: str,
        scheduler: Any = None,
        scaler: Any = None,
        metrics: Optional[dict[str, float]] = None,
        is_best: bool = False,
    ) -> Path:
        target = self._step_dir(cursor.global_step)
        tmp = self.run_dir / f".tmp_step_{cursor.global_step:08d}_{int(time.time())}"
        tmp.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), tmp / "model.pt")
        torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
        if scheduler is not None:
            torch.save(scheduler.state_dict(), tmp / "scheduler.pt")
        if scaler is not None:
            torch.save(scaler.state_dict(), tmp / "scaler.pt")
        torch.save(_capture_rng(), tmp / "rng_state.pt")

        _write_json_atomic(tmp / "cursor.json", asdict(cursor))
        meta = {
            "global_step": cursor.global_step,
            "config_hash": cfg_hash,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "metrics": metrics or {},
        }
        _write_json_atomic(tmp / "meta.json", meta)

        if target.exists():
            shutil.rmtree(target)
        os.replace(tmp, target)

        latest_ptr = {
            "latest_step": cursor.global_step,
            "latest_dir": target.name,
            "best_val_loss": cursor.best_val_loss,
            "config_hash": cfg_hash,
        }
        _write_json_atomic(self.run_dir / "latest.json", latest_ptr)

        if is_best:
            best_dir = self.run_dir / "best"
            best_tmp = self.run_dir / f".tmp_best_{int(time.time())}"
            best_tmp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target / "model.pt", best_tmp / "model.pt")
            shutil.copy2(target / "meta.json", best_tmp / "meta.json")
            if best_dir.exists():
                shutil.rmtree(best_dir)
            os.replace(best_tmp, best_dir)

        if self.save_milestone_every > 0 and cursor.global_step > 0 and cursor.global_step % self.save_milestone_every == 0:
            ms_dir = self.run_dir / "milestones"
            ms_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target / "model.pt", ms_dir / f"model_{cursor.global_step:08d}.pt")

        self._prune_old()
        if self.sync_target and self.sync_target.resolve() != self.run_dir.resolve():
            self._mirror_to(self.sync_target, target.name, is_best)
        return target

    def _prune_old(self) -> None:
        steps = sorted(
            [p for p in self.run_dir.iterdir() if p.is_dir() and p.name.startswith("step_")]
        )
        for old in steps[: max(0, len(steps) - self.keep_last_full)]:
            shutil.rmtree(old, ignore_errors=True)

    def _mirror_to(self, dest: Path, step_name: str, is_best: bool) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.run_dir / step_name, dest / step_name, dirs_exist_ok=True)
        shutil.copy2(self.run_dir / "latest.json", dest / "latest.json")
        if is_best and (self.run_dir / "best").exists():
            shutil.copytree(self.run_dir / "best", dest / "best", dirs_exist_ok=True)

    def load_latest(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Any = None,
        scaler: Any = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> Optional[DataCursor]:
        ptr_file = self.run_dir / "latest.json"
        if not ptr_file.exists():
            return None
        ptr = json.loads(ptr_file.read_text(encoding="utf-8"))
        step_dir = self.run_dir / ptr["latest_dir"]
        if not step_dir.exists():
            return None

        model.load_state_dict(torch.load(step_dir / "model.pt", map_location=map_location, weights_only=True))
        if optimizer is not None and (step_dir / "optimizer.pt").exists():
            optimizer.load_state_dict(torch.load(step_dir / "optimizer.pt", map_location=map_location, weights_only=False))
        if scheduler is not None and (step_dir / "scheduler.pt").exists():
            scheduler.load_state_dict(torch.load(step_dir / "scheduler.pt", map_location=map_location, weights_only=False))
        if scaler is not None and (step_dir / "scaler.pt").exists():
            sc_state = torch.load(step_dir / "scaler.pt", map_location=map_location, weights_only=False)
            if sc_state:
                scaler.load_state_dict(sc_state)
            else:
                print("[ckpt] skipping empty scaler.pt (saved on CPU / disabled AMP)", flush=True)
        if restore_rng and (step_dir / "rng_state.pt").exists():
            _restore_rng(torch.load(step_dir / "rng_state.pt", map_location="cpu", weights_only=False))

        cur_data = json.loads((step_dir / "cursor.json").read_text(encoding="utf-8"))
        return DataCursor(**cur_data)
