"""Configuration loader with simple `extends:` inheritance."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load config files: pip install pyyaml"
        ) from exc
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path).resolve()
    raw = _load_yaml(cfg_path)
    parent = raw.get("extends")
    if parent:
        parent_cfg = load_config(cfg_path.parent / str(parent))
        merged = _deep_merge(parent_cfg, raw)
    else:
        merged = deepcopy(raw)
        merged.pop("extends", None)
    merged["_config_path"] = str(cfg_path)
    return merged


def config_hash(cfg: dict[str, Any]) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
