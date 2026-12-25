"""End-to-end smoke test for OpenFive:
  1. Loads GameVocab (all 128 heroes, 3,190+ abilities, 522+ items)
  2. Instantiates OpenFiveNet (Nano preset) with real static feature matrices
  3. Runs forward + backward step + optimizer update
  4. Saves atomic checkpoint, reloads into a fresh model+optimizer, and verifies
     exact cursor & bit-exact weight restoration!
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import config_hash, load_config
from src.common.game_vocab import GameVocab
from src.model.openfive import (
    ABILITY_DYNAMIC_DIM,
    GLOBAL_SCALAR_DIM,
    ITEM_DYNAMIC_DIM,
    MAP_CHANNELS,
    NUM_ABILITY_SLOTS,
    NUM_HERO_SLOTS,
    NUM_ITEM_SLOTS,
    NUM_OTHER_UNITS,
    UNIT_SCALAR_DIM,
    OpenFiveConfig,
    OpenFiveNet,
)
from src.training.checkpoint import CheckpointManager, DataCursor


def make_dummy_obs(batch_size: int, seq_len: int, vocab: GameVocab, device: torch.device) -> dict[str, torch.Tensor]:
    B, T = batch_size, seq_len
    hero_ids = torch.randint(1, vocab.num_heroes, (B, T, NUM_HERO_SLOTS), device=device)
    hero_mask = torch.ones((B, T, NUM_HERO_SLOTS), dtype=torch.bool, device=device)
    return {
        "hero_ids": hero_ids,
        "hero_scalars": torch.randn((B, T, NUM_HERO_SLOTS, UNIT_SCALAR_DIM), device=device),
        "hero_mask": hero_mask,
        "hero_ab_ids": torch.randint(0, vocab.num_abilities, (B, T, NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), device=device),
        "hero_ab_dyn": torch.randn((B, T, NUM_HERO_SLOTS, NUM_ABILITY_SLOTS, ABILITY_DYNAMIC_DIM), device=device),
        "hero_ab_mask": torch.ones((B, T, NUM_HERO_SLOTS, NUM_ABILITY_SLOTS), dtype=torch.bool, device=device),
        "hero_item_ids": torch.randint(0, vocab.num_items, (B, T, NUM_HERO_SLOTS, NUM_ITEM_SLOTS), device=device),
        "hero_item_dyn": torch.randn((B, T, NUM_HERO_SLOTS, NUM_ITEM_SLOTS, ITEM_DYNAMIC_DIM), device=device),
        "hero_item_mask": torch.ones((B, T, NUM_HERO_SLOTS, NUM_ITEM_SLOTS), dtype=torch.bool, device=device),
        "unit_kinds": torch.randint(0, 16, (B, T, NUM_OTHER_UNITS), device=device),
        "unit_scalars": torch.randn((B, T, NUM_OTHER_UNITS, UNIT_SCALAR_DIM), device=device),
        "unit_mask": torch.ones((B, T, NUM_OTHER_UNITS), dtype=torch.bool, device=device),
        "global_scalars": torch.randn((B, T, GLOBAL_SCALAR_DIM), device=device),
        "minimap": torch.randn((B, T, MAP_CHANNELS, 16, 16), device=device),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "local_3060.yaml"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    vocab_path = ROOT / "data" / "mappings" / "vocab_v1.npz"
    vocab = GameVocab.load(vocab_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__} config_hash={config_hash(cfg)}")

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
    print(f"OpenFiveNet params: {n_params:,} ({n_params / 1e6:.2f}M)")

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]))
    obs = make_dummy_obs(batch_size=2, seq_len=int(cfg["training"]["tbptt_len"]), vocab=vocab, device=device)

    out, hidden = model(obs)
    for k, v in out.items():
        print(f"  head[{k}]: shape={tuple(v.shape)}")

    loss = (
        F.cross_entropy(out["action_type"].reshape(-1, out["action_type"].shape[-1]), torch.zeros(32, dtype=torch.long, device=device))
        + F.mse_loss(out["value"], torch.zeros_like(out["value"]))
        + F.binary_cross_entropy_with_logits(out["win_prob"], torch.full_like(out["win_prob"], 0.5))
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    print(f"backward+step ok: loss={loss.item():.4f}")

    # Atomic save + reload test
    tmp_dir = Path(tempfile.mkdtemp(prefix="openfive_ckpt_test_"))
    try:
        mgr = CheckpointManager(tmp_dir, keep_last_full=2, save_milestone_every=10)
        cur = DataCursor(epoch=1, shard_idx=3, sample_offset=128, global_step=10, best_val_loss=loss.item())
        mgr.save(model, opt, cur, cfg_hash=config_hash(cfg), metrics={"loss": loss.item()}, is_best=True)

        model2 = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=float(cfg["training"]["lr"]))
        loaded = mgr.load_latest(model2, opt2, map_location=device)
        assert loaded is not None and loaded.global_step == 10 and loaded.shard_idx == 3 and loaded.sample_offset == 128
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2), f"mismatch at {n1}"
        print(f"atomic checkpoint save/resume EXACT match verified (step={loaded.global_step}, shard={loaded.shard_idx})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
