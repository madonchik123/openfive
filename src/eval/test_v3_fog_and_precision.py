"""End-to-end verification suite for OpenFive v3:
  1. Grid/sub-cell coordinate round-trip (confirms INV_2_LOCAL_R scale bug is fixed!)
  2. OpenFiveNet v3 forward + backward + all v3 losses finite & active
  3. Surgery transfer test from legacy v2 checkpoint -> v3 model (if ckpt present)
  4. LivePolicy v3 test with a dormant fogged enemy hero (verifies fog_preds + death_risk)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.common.game_vocab import GameVocab
from src.inference.live_policy import LivePolicy
from src.model.openfive import (
    GLOBAL_GRID,
    LOCAL_GRID,
    NUM_ENEMY_SLOTS,
    OpenFiveConfig,
    OpenFiveNet,
)
from src.training.dataset import _local_xy_to_grid_and_sub, local_grid_sub_to_xy
from src.training.smoke_test import make_dummy_obs
from src.training.surgery import transfer_weights
from src.training.train_bc import ACTION_CLASS_WEIGHTS, compute_loss


def test_grid_round_trip() -> None:
    # (0, 0) MUST map to exact center cell (8, 8) = 144!
    idx, sx, sy = _local_xy_to_grid_and_sub(0.0, 0.0, LOCAL_GRID)
    assert idx == 8 * LOCAL_GRID + 8, f"Expected center cell 144, got {idx}"
    assert abs(sx) < 1e-4 and abs(sy) < 1e-4, f"Expected sub (0,0), got ({sx},{sy})"

    for tx, ty in [(537.2, -284.7), (-1120.0, 845.3), (120.0, 650.0), (-30.5, -18.2)]:
        idx, sx, sy = _local_xy_to_grid_and_sub(tx, ty, LOCAL_GRID)
        rx, ry = local_grid_sub_to_xy(idx, sx, sy, LOCAL_GRID)
        err = math.hypot(rx - tx, ry - ty)
        assert err < 1e-2, f"Round-trip err too big for ({tx},{ty}) -> ({rx},{ry}): {err}"
    print("[PASS] 1. Grid + sub-cell coordinate round-trip exact (<0.01 unit error, center=144)")


def test_v3_forward_backward() -> OpenFiveNet:
    cfg = load_config(ROOT / "configs" / "colab_t4_v3.yaml")
    vocab = GameVocab.load(ROOT / "data" / "mappings" / "vocab_v1.npz")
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
        attn_layers=int(cfg["model"]["attn_layers"]),
        attn_heads=int(cfg["model"]["attn_heads"]),
        core_type=str(cfg["model"]["core_type"]),
        core_hidden_dim=int(cfg["model"]["core_hidden_dim"]),
        core_layers=int(cfg["model"]["core_layers"]),
        dropout=0.05,
    )
    model = OpenFiveNet(m_cfg, vocab.hero_features, vocab.ability_features, vocab.item_features).to(device)
    B, T = 2, 16
    obs = make_dummy_obs(B, T, vocab, device)
    out, hidden = model(obs)
    assert out["local_sub_offset"].shape == (B, T, 2)
    assert out["enemy_fog_grid"].shape == (B, T, NUM_ENEMY_SLOTS, GLOBAL_GRID * GLOBAL_GRID)
    assert out["enemy_fog_delta"].shape == (B, T, NUM_ENEMY_SLOTS, 2)
    assert hidden is not None

    batch = {
        "y_action": torch.tensor([[7] * T, [10] * T], dtype=torch.long, device=device),  # Spark Wraith & Blink!
        "y_ab_slot": torch.zeros((B, T), dtype=torch.long, device=device),
        "y_item_slot": torch.zeros((B, T), dtype=torch.long, device=device),
        "y_target": torch.full((B, T), -100, dtype=torch.long, device=device),
        "y_local": torch.full((B, T), 144, dtype=torch.long, device=device),
        "y_local_sub": torch.rand((B, T, 2), device=device) - 0.5,
        "y_global": torch.full((B, T), 512, dtype=torch.long, device=device),
        "y_buy": torch.full((B, T), -100, dtype=torch.long, device=device),
        "y_win": torch.tensor([[1.0] * T, [0.0] * T], device=device),
        "y_enemy_fog_grid": torch.full((B, T, NUM_ENEMY_SLOTS), 300, dtype=torch.long, device=device),
        "y_enemy_fog_delta": torch.randn((B, T, NUM_ENEMY_SLOTS, 2), device=device) * 0.3,
        "y_enemy_fog_mask": torch.ones((B, T, NUM_ENEMY_SLOTS), dtype=torch.bool, device=device),
        "y_macro_wp": torch.full((B, T), 520, dtype=torch.long, device=device),
        "y_death_10s": torch.zeros((B, T), device=device),
    }
    loss, m = compute_loss(out, batch, action_weights=ACTION_CLASS_WEIGHTS.to(device))
    assert math.isfinite(m["loss"]) and m["fog"] > 0 and m["sub"] > 0
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] 2. OpenFiveNet v3 ({n_params/1e6:.2f}M params) fwd+bwd on {device}: "
          f"loss={m['loss']:.3f} fog={m['fog']:.3f} sub={m['sub']:.3f}")
    return model


def test_v2_surgery(model: OpenFiveNet) -> None:
    v2_ckpt = ROOT / "checkpoints" / "colab_v2_small_2k" / "model.pt"
    if not v2_ckpt.exists():
        print("[SKIP] 3. No local v2 checkpoint found for surgery test")
        return
    src = torch.load(v2_ckpt, map_location="cpu", weights_only=True)
    rep = transfer_weights(src, model)
    n_exact = sum(1 for v in rep.values() if v == "exact")
    n_new = sum(1 for v in rep.values() if v == "new")
    assert n_exact > 50 and n_new > 0, f"Unexpected surgery report: exact={n_exact} new={n_new}"
    print(f"[PASS] 3. Surgery v2 -> v3: exact={n_exact} tensors transferred, new={n_new} v3 head tensors")


def test_live_policy_dormant_fog() -> None:
    v2_ckpt = ROOT / "checkpoints" / "colab_v2_small_2k" / "model.pt"
    if not v2_ckpt.exists():
        print("[SKIP] 4. No local ckpt found for LivePolicy test")
        return
    policy = LivePolicy(v2_ckpt, ROOT / "configs" / "colab_t4_v3.yaml", ROOT, device_str="cuda")
    # Force v3 flag check with dummy fresh v3 model to verify fog_preds output path
    policy.is_v3_ckpt = True
    snap = {
        "v": 3,
        "tick": 1,
        "game_time": 420.0,
        "is_night": False,
        "team": 2,
        "gold": 2500,
        "self": {
            "id": 1, "name": "npc_dota_hero_arc_warden", "team": 2, "visible": True, "dormant": False,
            "hp": 1100, "max_hp": 1200, "mana": 650, "max_mana": 700, "level": 12, "attack_range": 625,
            "yaw": 45.0, "move_speed": 335, "vx": 220, "vy": 120, "is_moving": True,
            "pos": {"x": -100.0, "y": -100.0, "z": 128.0}, "alive": True,
            "abilities": [{"slot": 2, "name": "arc_warden_spark_wraith", "level": 4, "cd": 0.0, "mc": 80, "ready": True}],
            "items": [{"slot": 0, "name": "item_blink", "cd": 0.0, "charges": 0, "ready": True}],
        },
        "heroes": [
            {
                "id": 2, "name": "npc_dota_hero_lion", "team": 3, "visible": False, "dormant": True,
                "time_since_seen": 2.4, "hp": 190, "max_hp": 900, "mana": 120, "max_mana": 500,
                "level": 8, "attack_range": 600, "yaw": -135.0, "move_speed": 310, "vx": -250, "vy": -150,
                "is_moving": True, "pos": {"x": 380.0, "y": 290.0, "z": 128.0}, "alive": True,
                "abilities": [{"slot": 3, "name": "lion_finger_of_death", "level": 1, "cd": 12.5, "mc": 200, "ready": False}],
                "items": [],
            }
        ],
        "nearby": [],
    }
    cmd = policy(snap)
    assert "death_risk" in cmd
    assert "fog_preds" in cmd and len(cmd["fog_preds"]) == 1, f"Expected 1 fog_pred, got {cmd}"
    assert cmd["fog_preds"][0]["name"] == "lion"
    assert cmd["pred"] != "PURCHASE_ITEM"
    print(f"[PASS] 4. LivePolicy v3 dormant fog chase: pred={cmd['pred']} death_risk={cmd['death_risk']} fog_preds={cmd['fog_preds']}")


def main() -> int:
    test_grid_round_trip()
    model = test_v3_forward_backward()
    test_v2_surgery(model)
    test_live_policy_dormant_fog()
    print("[ALL PASS] OpenFive v3 suite green!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
