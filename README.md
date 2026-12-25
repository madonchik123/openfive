# OpenFive

Practical recreation of **OpenAI Five**'s Dota 2 agent architecture, redesigned for consumer GPUs (**RTX 3060 8 GB** locally + **Google Colab**), trained from **pro / high-MMR Dota 2 replays** and connected to Dota 2 via **Umbrella Lua v2.1.1**.

> **Full research synthesis, architecture diagrams, API findings, and phased roadmap:** [PLAN.md](file:///C:/OpenFive/PLAN.md)

## Quick Status

- **Stage:** Layout & planning complete (ready for Phase 0 / Phase 1).
- **`madonchik123/dc-build-brain`:** `DC Build Brain` scraper workflow (`441940669`) disabled; `pages-build-deployment` (`442052843`) remains active.
- **Data pools:** Reuses `C:\Scripts\dc_brain\bot\` in-place (no credentials copied here). Current capacity ≈ **4,000 replay salts/day** (8 healthy proxies × 500/day; 126 local refresh tokens available).
- **Local hardware:** RTX 3060 8 GB, Ryzen 5 5600, 15.9 GB RAM, 61.8 GB free disk.
- **Action needed before local GPU training:** Replace CPU-only `torch 2.10.0+cpu` with a CUDA-enabled PyTorch wheel.

## Profiles

- [configs/base.yaml](file:///C:/OpenFive/configs/base.yaml) — shared schema, model presets, action heads, smart-save defaults
- [configs/local_3060.yaml](file:///C:/OpenFive/configs/local_3060.yaml) — local RTX 3060 (8 GB) profile
- [configs/colab_t4.yaml](file:///C:/OpenFive/configs/colab_t4.yaml) — Google Colab Free T4 (15 GB) profile
- [configs/colab_a100.yaml](file:///C:/OpenFive/configs/colab_a100.yaml) — Google Colab Pro A100 (40+ GB) profile

## Directory Layout

- `collector/` — OpenDota match ID discovery + thin GC salt wrapper calling `dc_brain`
- `parser/` — Rust (`source2-demo`) replay parser → compact Parquet/NPZ shards (stream-parse-delete)
- `src/` — PyTorch encoders, LSTM/Transformer core, factorized action heads, smart-save trainer, surgery, ONNX inference server, eval
- `umbrella/` — Umbrella Lua 5.4 live bridge (`shadow_mode` / `record_mode` / `control_mode`)
- `notebooks/` — Google Colab launcher & resume notebook
- `data/`, `checkpoints/`, `runs/` — gitignored runtime artifacts
