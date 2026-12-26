"""OpenFive Universal Model Architecture.

Evolution of OpenAI Five (arXiv:1912.06680) designed to generalize across ALL 126+
heroes, ALL abilities, ALL items, ALL enemy matchups, and macro map strategy:

  1. Semantic Entity Embeddings: every hero, ability, and item fuses a learnable
     ID embedding with static Dota 2 game-data features (from GameVocab).
  2. Process-Set Pooling: hero abilities (8) & items (11) are encoded with shared
     weights + masked max/mean pooling (order-invariant, handles any hero/build).
  3. Entity Transformer (Self-Attention): attends across ALL visible entities
     (self, 4 allies, 5 enemies, 24 nearby creeps/neutrals, 22 towers/barracks/ancient,
     12 projectiles, global token) so the model explicitly models matchups & threats.
  4. Spatial Minimap CNN: encodes 16x16 map channels (allies, enemies, towers, creeps,
     wards, runes, danger, fog) to learn smart macro positioning ("where to go").
  5. Recurrent Temporal Core (LSTM / GRU): tracks Fog-of-War enemy disappearance,
     cooldowns, Roshan timing, and long-horizon plans.
  6. Factorized OpenAI-Five Action Heads with legal-action masking:
       - action_type (11 core classes)
       - target_unit (dot-product attention over encoded entity tokens)
       - local_offset (17x17 grid around hero)
       - global_grid (32x32 map grid for TP / ward / macro waypoint)
       - buy_item_id (over full item vocabulary)
       - level_ability_slot (0..7)
  7. Auxiliary Multi-Task Heads:
       - win_prob (logit)
       - value_return (scalar)
       - macro_waypoint (32x32 future position distribution)
       - death_risk_10s (logit)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ACTION_TYPES = 14
NUM_ABILITY_SLOTS = 8
NUM_ITEM_SLOTS = 11       # 6 main + 3 backpack + 1 TP + 1 neutral
LOCAL_GRID = 17           # 17x17 = 289
GLOBAL_GRID = 32          # 32x32 = 1024
MAP_CHANNELS = 10
GLOBAL_SCALAR_DIM = 24
UNIT_SCALAR_DIM = 40      # 0..16 core/econ/yaw, 17..23 fog/vel, 24..39 unit_state bits
# Hero scalar indices (shared contract across dataset.py, live_policy.py, pack_tensors.py):
#   0: hp_frac, 1: mp_frac, 2: x_norm, 3: y_norm, 4: dx_norm, 5: dy_norm,
#   6: lvl_norm, 7: ab_pts, 8: atk_range_norm, 9: alive, 10: team_rel,
#   11: cos_yaw, 12: sin_yaw, 13: nw_log, 14: gold_log, 15: buyback_cd, 16: respawn_t,
#   17: is_visible (1=seen, 0=fog), 18: time_since_seen_log, 19: vx_norm, 20: vy_norm,
#   21: move_speed_norm, 22: is_moving, 23: pos_freshness_decay,
#   24..39: 16 DOTA_UNIT_STATE_* modifier state bits
NUM_ENEMY_SLOTS = 5       # hero slots 5..9
ABILITY_DYNAMIC_DIM = 8
ITEM_DYNAMIC_DIM = 8
NUM_HERO_SLOTS = 10       # index 0 = self, 1..4 = allies, 5..9 = enemies
NUM_OTHER_UNITS = 64      # lane creeps, neutral camps, towers, barracks, fort, wards, runes, roshan
TOTAL_ENTITIES = NUM_HERO_SLOTS + NUM_OTHER_UNITS + 1  # +1 global summary token


@dataclass
class OpenFiveConfig:
    num_heroes: int = 129
    hero_feat_dim: int = 33
    num_abilities: int = 3191
    ability_feat_dim: int = 65
    num_items: int = 523
    item_feat_dim: int = 58
    entity_emb_dim: int = 64
    set_hidden_dim: int = 128
    attn_layers: int = 2
    attn_heads: int = 4
    core_type: str = "lstm"   # "lstm" | "gru"
    core_hidden_dim: int = 512
    core_layers: int = 1
    dropout: float = 0.05
    num_action_types: int = NUM_ACTION_TYPES
    local_grid: int = LOCAL_GRID
    global_grid: int = GLOBAL_GRID
    map_channels: int = MAP_CHANNELS


class SemanticEmbedding(nn.Module):
    """Fuses learnable ID embedding with frozen/projected static game-data features."""

    def __init__(self, vocab_size: int, static_dim: int, out_dim: int, static_init: Optional[np.ndarray] = None):
        super().__init__()
        self.id_emb = nn.Embedding(vocab_size, out_dim, padding_idx=0)
        init_table = torch.zeros(vocab_size, static_dim, dtype=torch.float32)
        if static_init is not None:
            rows = min(vocab_size, static_init.shape[0])
            cols = min(static_dim, static_init.shape[1])
            init_table[:rows, :cols] = torch.from_numpy(static_init[:rows, :cols])
        self.register_buffer("static_table", init_table, persistent=True)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        e_id = self.id_emb(ids)
        e_st = self.static_proj(self.static_table[ids])
        return self.fuse(torch.cat([e_id, e_st], dim=-1))


class SetPooler(nn.Module):
    """Shared-weight Process-Set encoder with masked max+mean pooling."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (..., S, D), mask: (..., S) bool True=valid
        h = self.mlp(x)
        m_float = mask.unsqueeze(-1).to(h.dtype)
        denom = m_float.sum(dim=-2).clamp_min(1.0)
        mean_pool = (h * m_float).sum(dim=-2) / denom
        neg_inf = torch.finfo(h.dtype).min
        max_in = h.masked_fill(~mask.unsqueeze(-1), neg_inf)
        max_pool = max_in.max(dim=-2).values
        empty = ~mask.any(dim=-1, keepdim=True)
        max_pool = torch.where(empty, torch.zeros_like(max_pool), max_pool)
        return self.out(torch.cat([mean_pool, max_pool], dim=-1))


class OpenFiveNet(nn.Module):
    def __init__(
        self,
        cfg: OpenFiveConfig,
        hero_static: Optional[np.ndarray] = None,
        ability_static: Optional[np.ndarray] = None,
        item_static: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.cfg = cfg
        d_ent = cfg.entity_emb_dim
        d_set = cfg.set_hidden_dim
        d_core = cfg.core_hidden_dim

        # Semantic vocab embeddings
        self.hero_sem = SemanticEmbedding(cfg.num_heroes, cfg.hero_feat_dim, d_ent, hero_static)
        self.ab_sem = SemanticEmbedding(cfg.num_abilities, cfg.ability_feat_dim, d_ent, ability_static)
        self.item_sem = SemanticEmbedding(cfg.num_items, cfg.item_feat_dim, d_ent, item_static)

        # Ability & item dynamic set encoders per hero
        self.ab_pool = SetPooler(d_ent + ABILITY_DYNAMIC_DIM, d_ent)
        self.item_pool = SetPooler(d_ent + ITEM_DYNAMIC_DIM, d_ent)

        # Hero token projection: [hero_sem, role_slot_emb, unit_scalars, ab_pool, item_pool]
        self.hero_slot_emb = nn.Embedding(3, d_ent // 2)  # 0=self, 1=ally, 2=enemy
        hero_in = d_ent + (d_ent // 2) + UNIT_SCALAR_DIM + d_ent + d_ent
        self.hero_proj = nn.Sequential(
            nn.Linear(hero_in, d_set),
            nn.LayerNorm(d_set),
            nn.SiLU(),
        )

        # Non-hero unit token projection: [kind_emb, unit_scalars]
        self.unit_kind_emb = nn.Embedding(16, d_ent)  # creep, neutral, tower, barracks, ancient, ward, rune, proj...
        self.unit_proj = nn.Sequential(
            nn.Linear(d_ent + UNIT_SCALAR_DIM, d_set),
            nn.LayerNorm(d_set),
            nn.SiLU(),
        )

        # Global scalar + Spatial Minimap CNN
        self.map_cnn = nn.Sequential(
            nn.Conv2d(cfg.map_channels, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, d_set),
            nn.LayerNorm(d_set),
            nn.SiLU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_SCALAR_DIM + d_set, d_set),
            nn.LayerNorm(d_set),
            nn.SiLU(),
        )

        # Entity Transformer (matchup, threat, and teamfight reasoning)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_set,
            nhead=cfg.attn_heads,
            dim_feedforward=d_set * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.entity_attn = nn.TransformerEncoder(enc_layer, num_layers=cfg.attn_layers, enable_nested_tensor=False)

        # Temporal Core (LSTM / GRU) for Fog of War & long-horizon plans
        core_in = d_set * 3  # [global_tok, self_tok, mean_pooled_entities]
        self.core_in_proj = nn.Sequential(
            nn.Linear(core_in, d_core),
            nn.LayerNorm(d_core),
            nn.SiLU(),
        )
        if cfg.core_type == "gru":
            self.core = nn.GRU(d_core, d_core, num_layers=cfg.core_layers, batch_first=True)
        else:
            self.core = nn.LSTM(d_core, d_core, num_layers=cfg.core_layers, batch_first=True)

        # Factorized OpenAI-Five Action Heads (full abilities, items, neutrals, targets, macro!)
        self.action_type_head = nn.Linear(d_core, cfg.num_action_types)
        self.ability_slot_head = nn.Linear(d_core, NUM_ABILITY_SLOTS)
        self.item_slot_head = nn.Linear(d_core, NUM_ITEM_SLOTS)
        self.target_query = nn.Linear(d_core, d_set)
        self.target_key = nn.Linear(d_set, d_set)
        self.local_offset_head = nn.Linear(d_core, cfg.local_grid * cfg.local_grid)
        self.global_grid_head = nn.Linear(d_core, cfg.global_grid * cfg.global_grid)
        self.level_ability_head = nn.Linear(d_core, NUM_ABILITY_SLOTS)
        # Item buy head projects core state into item-embedding space (shares semantics!)
        self.buy_query = nn.Linear(d_core, d_ent)

        # OpenFive precision placement head: continuous sub-cell residual [-0.5, +0.5]
        # inside the winning 17x17 local_offset cell (turns ~188u grid into exact Spark Wraith /
        # Hook / Blink / Ward coordinates!).
        self.local_sub_offset_head = nn.Sequential(
            nn.Linear(d_core, d_set),
            nn.SiLU(),
            nn.Linear(d_set, 2),
        )

        # OpenFive Fog-of-War belief-state heads (predict hidden enemy location & escape vector):
        # Factorized spatial grid basis keeps params tiny while preserving 2D map generalization.
        fog_rank = 64
        self.fog_enemy_query = nn.Linear(d_core, NUM_ENEMY_SLOTS * fog_rank)
        self.fog_grid_basis = nn.Parameter(torch.randn(fog_rank, cfg.global_grid * cfg.global_grid) * 0.02)
        self.fog_enemy_delta_head = nn.Sequential(
            nn.Linear(d_core, d_set),
            nn.SiLU(),
            nn.Linear(d_set, NUM_ENEMY_SLOTS * 2),
        )

        # Auxiliary multi-task heads (smart positioning, survival, Offline RL value)
        self.value_head = nn.Linear(d_core, 1)
        self.win_prob_head = nn.Linear(d_core, 1)
        self.death_risk_head = nn.Linear(d_core, 1)
        self.macro_waypoint_head = nn.Linear(d_core, cfg.global_grid * cfg.global_grid)

        # Cached hero slot type indices: 0=self, 1..4=ally, 5..9=enemy
        slot_types = torch.tensor([0, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=torch.long)
        self.register_buffer("hero_slot_types", slot_types, persistent=False)

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        h = torch.zeros(self.cfg.core_layers, batch_size, self.cfg.core_hidden_dim, device=device, dtype=dtype)
        if self.cfg.core_type == "gru":
            return h
        c = torch.zeros_like(h)
        return (h, c)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        hidden=None,
        legal_action_mask: Optional[torch.Tensor] = None,
        legal_target_mask: Optional[torch.Tensor] = None,
    ) -> tuple[dict[str, torch.Tensor], object]:
        """Expected shapes (B = batch, T = sequence length):
            hero_ids:         (B, T, 10) long
            hero_scalars:     (B, T, 10, UNIT_SCALAR_DIM) float
            hero_mask:        (B, T, 10) bool
            hero_ab_ids:      (B, T, 10, 8) long
            hero_ab_dyn:      (B, T, 10, 8, ABILITY_DYNAMIC_DIM) float
            hero_ab_mask:     (B, T, 10, 8) bool
            hero_item_ids:    (B, T, 10, 11) long
            hero_item_dyn:    (B, T, 10, 11, ITEM_DYNAMIC_DIM) float
            hero_item_mask:   (B, T, 10, 11) bool
            unit_kinds:       (B, T, U) long
            unit_scalars:     (B, T, U, UNIT_SCALAR_DIM) float
            unit_mask:        (B, T, U) bool
            global_scalars:   (B, T, GLOBAL_SCALAR_DIM) float
            minimap:          (B, T, MAP_CHANNELS, 16, 16) float
        """
        B, T = obs["hero_ids"].shape[:2]
        BT = B * T

        # Heroes
        h_ids = obs["hero_ids"].reshape(BT, NUM_HERO_SLOTS)
        h_sc = obs["hero_scalars"].reshape(BT, NUM_HERO_SLOTS, UNIT_SCALAR_DIM)
        h_mask = obs["hero_mask"].reshape(BT, NUM_HERO_SLOTS)

        ab_ids = obs["hero_ab_ids"].reshape(BT, NUM_HERO_SLOTS, NUM_ABILITY_SLOTS)
        ab_dyn = obs["hero_ab_dyn"].reshape(BT, NUM_HERO_SLOTS, NUM_ABILITY_SLOTS, ABILITY_DYNAMIC_DIM)
        ab_mask = obs["hero_ab_mask"].reshape(BT, NUM_HERO_SLOTS, NUM_ABILITY_SLOTS)
        ab_emb = self.ab_pool(torch.cat([self.ab_sem(ab_ids), ab_dyn], dim=-1), ab_mask)

        it_ids = obs["hero_item_ids"].reshape(BT, NUM_HERO_SLOTS, NUM_ITEM_SLOTS)
        it_dyn = obs["hero_item_dyn"].reshape(BT, NUM_HERO_SLOTS, NUM_ITEM_SLOTS, ITEM_DYNAMIC_DIM)
        it_mask = obs["hero_item_mask"].reshape(BT, NUM_HERO_SLOTS, NUM_ITEM_SLOTS)
        it_emb = self.item_pool(torch.cat([self.item_sem(it_ids), it_dyn], dim=-1), it_mask)

        slot_e = self.hero_slot_emb(self.hero_slot_types).unsqueeze(0).expand(BT, -1, -1)
        hero_tok = self.hero_proj(torch.cat([self.hero_sem(h_ids), slot_e, h_sc, ab_emb, it_emb], dim=-1))

        # Other entities (creeps, towers, wards, projectiles, runes)
        U = obs["unit_kinds"].shape[2]
        u_kinds = obs["unit_kinds"].reshape(BT, U)
        u_sc = obs["unit_scalars"].reshape(BT, U, UNIT_SCALAR_DIM)
        u_mask = obs["unit_mask"].reshape(BT, U)
        unit_tok = self.unit_proj(torch.cat([self.unit_kind_emb(u_kinds), u_sc], dim=-1))

        # Global + spatial map summary token
        m_img = obs["minimap"].reshape(BT, self.cfg.map_channels, 16, 16)
        map_emb = self.map_cnn(m_img)
        g_sc = obs["global_scalars"].reshape(BT, GLOBAL_SCALAR_DIM)
        glob_tok = self.global_proj(torch.cat([g_sc, map_emb], dim=-1)).unsqueeze(1)  # (BT, 1, d_set)
        glob_mask = torch.ones((BT, 1), dtype=torch.bool, device=glob_tok.device)

        # Concatenate all entity tokens: [global, 10 heroes, U other units]
        tokens = torch.cat([glob_tok, hero_tok, unit_tok], dim=1)
        tok_mask = torch.cat([glob_mask, h_mask, u_mask], dim=1)  # True = valid
        attn_out = self.entity_attn(tokens, src_key_padding_mask=~tok_mask)

        glob_out = attn_out[:, 0, :]
        self_out = attn_out[:, 1, :]
        ent_tokens = attn_out[:, 1:, :]  # (BT, 10 + U, d_set)
        valid_f = tok_mask[:, 1:].unsqueeze(-1).to(ent_tokens.dtype)
        ent_mean = (ent_tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)

        # Temporal Core
        core_in = self.core_in_proj(torch.cat([glob_out, self_out, ent_mean], dim=-1)).reshape(B, T, -1)
        if hidden is None:
            hidden = self.init_hidden(B, core_in.device, core_in.dtype)
        core_out, new_hidden = self.core(core_in, hidden)
        z = core_out.reshape(BT, -1)

        # Action heads
        action_logits = self.action_type_head(z)
        if legal_action_mask is not None:
            am = legal_action_mask.reshape(BT, -1)
            action_logits = action_logits.masked_fill(~am, torch.finfo(action_logits.dtype).min)

        q_t = self.target_query(z).unsqueeze(1)  # (BT, 1, d_set)
        k_t = self.target_key(ent_tokens)        # (BT, 10+U, d_set)
        target_logits = (q_t * k_t).sum(dim=-1) / (k_t.shape[-1] ** 0.5)
        t_mask = legal_target_mask.reshape(BT, -1) if legal_target_mask is not None else tok_mask[:, 1:]
        target_logits = target_logits.masked_fill(~t_mask, torch.finfo(target_logits.dtype).min)

        # Buy-item logits by dot product against semantic item table (supports all items!)
        all_item_ids = torch.arange(self.cfg.num_items, device=z.device)
        all_item_embs = self.item_sem(all_item_ids)  # (N_item, d_ent)
        buy_logits = F.linear(self.buy_query(z), all_item_embs)

        # OpenFive precision sub-cell offset (bounded to [-0.5, 0.5] cell widths)
        local_sub = torch.tanh(self.local_sub_offset_head(z)) * 0.5

        # OpenFive Fog-of-War enemy belief heads
        fog_q = self.fog_enemy_query(z).reshape(BT, NUM_ENEMY_SLOTS, -1)
        fog_pos_logits = torch.matmul(fog_q, self.fog_grid_basis)  # (BT, 5, 1024)
        fog_delta = self.fog_enemy_delta_head(z).reshape(BT, NUM_ENEMY_SLOTS, 2)

        out = {
            "action_type": action_logits.reshape(B, T, -1),
            "ability_slot": self.ability_slot_head(z).reshape(B, T, -1),
            "item_slot": self.item_slot_head(z).reshape(B, T, -1),
            "target_unit": target_logits.reshape(B, T, -1),
            "local_offset": self.local_offset_head(z).reshape(B, T, -1),
            "local_sub_offset": local_sub.reshape(B, T, 2),
            "global_grid": self.global_grid_head(z).reshape(B, T, -1),
            "level_ability": self.level_ability_head(z).reshape(B, T, -1),
            "buy_item": buy_logits.reshape(B, T, -1),
            "enemy_fog_grid": fog_pos_logits.reshape(B, T, NUM_ENEMY_SLOTS, -1),
            "enemy_fog_delta": fog_delta.reshape(B, T, NUM_ENEMY_SLOTS, 2),
            "value": self.value_head(z).reshape(B, T),
            "win_prob": self.win_prob_head(z).reshape(B, T),
            "death_risk": self.death_risk_head(z).reshape(B, T),
            "macro_waypoint": self.macro_waypoint_head(z).reshape(B, T, -1),
        }
        return out, new_hidden
