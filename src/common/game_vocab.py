"""Build universal semantic vocabularies & static feature vectors for ALL Dota 2
heroes, abilities, and items from OpenDota constants (data/mappings/*.json).

Why this matters:
    Instead of hard-coding separate networks per hero, every entity token carries
    both a learnable ID embedding AND a static game-data descriptor vector (stats,
    attack range, damage type, spell-immunity pierce, disables, mobility, save,
    dispel, aura, etc.). That lets one unified model understand unfamiliar heroes,
    items, and enemy matchups from day 1.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ATTR_MAP = {"str": 0, "agi": 1, "int": 2, "all": 3}
ROLE_TAGS = [
    "Carry", "Support", "Nuker", "Disabler",
    "Jungler", "Durable", "Escape", "Pusher", "Initiator",
]
BEHAVIOR_TAGS = [
    "unit target", "point target", "no target", "passive", "toggle",
    "aoe", "channeled", "autocast", "immediate", "attack modifier",
    "root", "hidden",
]
DMG_TYPES = {"physical": 0, "magical": 1, "pure": 2}
ITEM_QUAL_TAGS = ["component", "common", "rare", "epic", "artifact", "secret_shop", "consumable"]
KEYWORD_TAGS = [
    "stun", "hex", "silence", "root", "leash", "mute", "disarm", "fear", "taunt", "sleep",
    "slow", "break", "dispel", "purge", "blink", "dash", "leap", "invis", "stealth",
    "heal", "restore", "shield", "barrier", "armor", "magic resistance", "spell immunity",
    "debuff immune", "invulnerable", "damage", "crit", "cleave", "lifesteal", "mana",
    "cooldown", "ward", "smoke", "teleport", "aura", "illusion", "summon", "vision",
]


def _first_num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        parts = value.split()
        if not parts:
            return default
        token = parts[0].replace("%", "").replace(",", "")
        try:
            return float(token)
        except ValueError:
            return default
    if isinstance(value, list) and value:
        return _first_num(value[-1], default)
    return default


def _norm_log(value: float, scale: float) -> float:
    return math.log1p(max(0.0, value)) / math.log1p(scale)


def _text_blob(obj: dict[str, Any]) -> str:
    parts = [
        str(obj.get("desc", "")),
        str(obj.get("dname", "")),
        " ".join(str(x) for x in (obj.get("notes", []) if isinstance(obj.get("notes"), list) else [obj.get("notes", "")])),
    ]
    for attrib in obj.get("attrib", []) or []:
        if isinstance(attrib, dict):
            parts.append(str(attrib.get("key", "")))
            parts.append(str(attrib.get("header", "")))
    return " ".join(parts).lower()


@dataclass
class GameVocab:
    hero_to_idx: dict[str, int]
    hero_id_to_idx: dict[int, int]
    hero_features: np.ndarray        # (N_hero, F_hero) float32
    ability_to_idx: dict[str, int]
    ability_features: np.ndarray     # (N_ab, F_ab) float32
    item_to_idx: dict[str, int]
    item_id_to_idx: dict[int, int]
    item_features: np.ndarray        # (N_item, F_item) float32

    @property
    def num_heroes(self) -> int:
        return int(self.hero_features.shape[0])

    @property
    def num_abilities(self) -> int:
        return int(self.ability_features.shape[0])

    @property
    def num_items(self) -> int:
        return int(self.item_features.shape[0])

    @property
    def hero_feat_dim(self) -> int:
        return int(self.hero_features.shape[1])

    @property
    def ability_feat_dim(self) -> int:
        return int(self.ability_features.shape[1])

    @property
    def item_feat_dim(self) -> int:
        return int(self.item_features.shape[1])

    def save(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            hero_features=self.hero_features,
            ability_features=self.ability_features,
            item_features=self.item_features,
            meta=np.array(
                [json.dumps({
                    "hero_to_idx": self.hero_to_idx,
                    "hero_id_to_idx": {str(k): v for k, v in self.hero_id_to_idx.items()},
                    "ability_to_idx": self.ability_to_idx,
                    "item_to_idx": self.item_to_idx,
                    "item_id_to_idx": {str(k): v for k, v in self.item_id_to_idx.items()},
                }, separators=(",", ":"))],
                dtype=object,
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GameVocab":
        data = np.load(path, allow_pickle=True)
        meta = json.loads(str(data["meta"][0]))
        return cls(
            hero_to_idx=meta["hero_to_idx"],
            hero_id_to_idx={int(k): int(v) for k, v in meta["hero_id_to_idx"].items()},
            hero_features=data["hero_features"].astype(np.float32),
            ability_to_idx=meta["ability_to_idx"],
            ability_features=data["ability_features"].astype(np.float32),
            item_to_idx=meta["item_to_idx"],
            item_id_to_idx={int(k): int(v) for k, v in meta["item_id_to_idx"].items()},
            item_features=data["item_features"].astype(np.float32),
        )


def _encode_hero(h: dict[str, Any]) -> np.ndarray:
    attr = [0.0] * 4
    a_idx = ATTR_MAP.get(str(h.get("primary_attr", "")).lower())
    if a_idx is not None:
        attr[a_idx] = 1.0
    is_melee = 1.0 if str(h.get("attack_type", "")).lower() == "melee" else 0.0
    roles = [1.0 if r in (h.get("roles") or []) else 0.0 for r in ROLE_TAGS]
    scalars = [
        is_melee,
        _norm_log(_first_num(h.get("base_health")), 1000.0),
        _norm_log(_first_num(h.get("base_mana")), 1000.0),
        _first_num(h.get("base_armor")) / 10.0,
        _first_num(h.get("base_mr")) / 100.0,
        _norm_log(_first_num(h.get("base_attack_min")) + _first_num(h.get("base_attack_max")), 200.0),
        _first_num(h.get("base_str")) / 40.0,
        _first_num(h.get("base_agi")) / 40.0,
        _first_num(h.get("base_int")) / 40.0,
        _first_num(h.get("str_gain")) / 5.0,
        _first_num(h.get("agi_gain")) / 5.0,
        _first_num(h.get("int_gain")) / 5.0,
        _first_num(h.get("attack_range")) / 800.0,
        _first_num(h.get("projectile_speed")) / 2000.0,
        _first_num(h.get("attack_rate"), 1.7) / 2.5,
        _first_num(h.get("move_speed"), 300.0) / 400.0,
        _first_num(h.get("turn_rate"), 0.6),
        _first_num(h.get("day_vision"), 1800.0) / 2000.0,
        _first_num(h.get("night_vision"), 800.0) / 2000.0,
        _first_num(h.get("legs")) / 8.0,
    ]
    return np.asarray(attr + roles + scalars, dtype=np.float32)


def _encode_ability(ab: dict[str, Any]) -> np.ndarray:
    raw_beh = ab.get("behavior")
    beh_str = " ".join(str(x) for x in raw_beh).lower() if isinstance(raw_beh, list) else str(raw_beh or "").lower()
    beh = [1.0 if tag in beh_str else 0.0 for tag in BEHAVIOR_TAGS]
    dmg = [0.0] * 3
    d_idx = DMG_TYPES.get(str(ab.get("dmg_type", "")).lower())
    if d_idx is not None:
        dmg[d_idx] = 1.0
    bkb = 1.0 if str(ab.get("bkbpierce", "")).lower() == "yes" else 0.0
    dispellable = 1.0 if str(ab.get("dispellable", "")).lower() in ("yes", "strong") else 0.0
    strong_dispel = 1.0 if str(ab.get("dispellable", "")).lower() == "strong" else 0.0
    target_enemy = 1.0 if "enemy" in str(ab.get("target_team", "")).lower() else 0.0
    target_ally = 1.0 if "friendly" in str(ab.get("target_team", "")).lower() else 0.0
    scalars = [
        bkb,
        dispellable,
        strong_dispel,
        target_enemy,
        target_ally,
        _norm_log(_first_num(ab.get("mc")), 500.0),
        _norm_log(_first_num(ab.get("cd")), 180.0),
        _norm_log(_first_num(ab.get("cast_range")), 2000.0),
        _norm_log(_first_num(ab.get("dmg")), 1000.0),
    ]
    blob = _text_blob(ab)
    kw = [1.0 if k in blob else 0.0 for k in KEYWORD_TAGS]
    return np.asarray(beh + dmg + scalars + kw, dtype=np.float32)


def _encode_item(it: dict[str, Any]) -> np.ndarray:
    qual = str(it.get("qual", "")).lower()
    qual_vec = [1.0 if q == qual else 0.0 for q in ITEM_QUAL_TAGS]
    is_neutral = 1.0 if it.get("tier") is not None else 0.0
    tier = _first_num(it.get("tier")) / 5.0
    is_active = 1.0 if (it.get("cd") or it.get("mc") or it.get("charges")) else 0.0
    is_bkb_pierce = 1.0 if str(it.get("bkbpierce", "")).lower() == "yes" else 0.0
    scalars = [
        _norm_log(_first_num(it.get("cost")), 7000.0),
        _norm_log(_first_num(it.get("mc")), 500.0),
        _norm_log(_first_num(it.get("cd")), 180.0),
        _norm_log(_first_num(it.get("charges")), 20.0),
        is_neutral,
        tier,
        is_active,
        is_bkb_pierce,
        1.0 if it.get("created") else 0.0,
        1.0 if it.get("components") else 0.0,
    ]
    blob = _text_blob(it)
    kw = [1.0 if k in blob else 0.0 for k in KEYWORD_TAGS]
    return np.asarray(qual_vec + scalars + kw, dtype=np.float32)


def build_vocab(mappings_dir: str | Path) -> GameVocab:
    mdir = Path(mappings_dir)
    heroes_raw = json.loads((mdir / "heroes.json").read_text(encoding="utf-8"))
    abilities_raw = json.loads((mdir / "abilities.json").read_text(encoding="utf-8"))
    items_raw = json.loads((mdir / "items.json").read_text(encoding="utf-8"))

    # Reserve index 0 for PAD / UNKNOWN across all tables
    hero_to_idx: dict[str, int] = {"<pad>": 0}
    hero_id_to_idx: dict[int, int] = {0: 0}
    hero_rows = []
    for hid_key in sorted(heroes_raw.keys(), key=lambda x: int(x)):
        h = heroes_raw[hid_key]
        idx = len(hero_to_idx)
        name = str(h.get("name", f"hero_{hid_key}"))
        hero_to_idx[name] = idx
        hero_id_to_idx[int(h.get("id", hid_key))] = idx
        hero_rows.append(_encode_hero(h))
    h_dim = hero_rows[0].shape[0]
    hero_features = np.vstack([np.zeros((1, h_dim), dtype=np.float32), np.stack(hero_rows)])

    ability_to_idx: dict[str, int] = {"<pad>": 0}
    ab_rows = []
    for ab_name in sorted(abilities_raw.keys()):
        ab = abilities_raw[ab_name]
        if not isinstance(ab, dict):
            continue
        ability_to_idx[ab_name] = len(ability_to_idx)
        ab_rows.append(_encode_ability(ab))
    a_dim = ab_rows[0].shape[0]
    ability_features = np.vstack([np.zeros((1, a_dim), dtype=np.float32), np.stack(ab_rows)])

    item_to_idx: dict[str, int] = {"<pad>": 0}
    item_id_to_idx: dict[int, int] = {0: 0}
    item_rows = []
    for it_name in sorted(items_raw.keys()):
        it = items_raw[it_name]
        if not isinstance(it, dict):
            continue
        idx = len(item_to_idx)
        item_to_idx[it_name] = idx
        if it.get("id") is not None:
            item_id_to_idx[int(it["id"])] = idx
        item_rows.append(_encode_item(it))
    i_dim = item_rows[0].shape[0]
    item_features = np.vstack([np.zeros((1, i_dim), dtype=np.float32), np.stack(item_rows)])

    return GameVocab(
        hero_to_idx=hero_to_idx,
        hero_id_to_idx=hero_id_to_idx,
        hero_features=hero_features,
        ability_to_idx=ability_to_idx,
        ability_features=ability_features,
        item_to_idx=item_to_idx,
        item_id_to_idx=item_id_to_idx,
        item_features=item_features,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    vocab = build_vocab(root / "data" / "mappings")
    out_file = root / "data" / "mappings" / "vocab_v1.npz"
    vocab.save(out_file)
    print(
        f"saved {out_file}: "
        f"heroes={vocab.num_heroes}x{vocab.hero_feat_dim}, "
        f"abilities={vocab.num_abilities}x{vocab.ability_feat_dim}, "
        f"items={vocab.num_items}x{vocab.item_feat_dim}"
    )
