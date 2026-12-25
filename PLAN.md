# OpenFive Recreation Plan

> **Goal:** Build a practical, modern, reproducible recreation of OpenAI Five's Dota 2 agent pipeline — streaming live observations and issuing orders through the **Umbrella Lua v2 API**, training primarily on **pro / high-MMR Dota 2 replays** (Behavioral Cloning → Offline RL → optional self-play/DAgger fine-tuning), with **smart-save resumable training** seamlessly portable between this local **RTX 3060 8 GB** PC and **Google Colab**.

---

## 0. Current Environment Snapshot (Verified 2026-12-25)

| Resource | Status | Implication |
|---|---|---|
| **Local GPU** | NVIDIA GeForce RTX 3060 (**8,192 MiB VRAM**) | Comfortably fits 5M–40M param models in `fp16`/`bf16` with grad accumulation |
| **CPU / RAM** | AMD Ryzen 5 5600 (6C/12T), **15.9 GB RAM** | Good for parallel Rust replay parsing (6–8 workers) & data streaming |
| **Disk (`C:`)** | **61.8 GB free** (403 GB used, single drive) | **Never store raw `.dem.bz2` files permanently** — stream, parse, delete immediately |
| **Python** | 3.10.6 | Installed: `numpy 1.26.4`, `pandas 2.3.3`, `pyarrow 20.0.0`, `onnx 1.21.0`, `onnxruntime-gpu 1.23.2`, `zstandard 0.25.0`, `torch 2.10.0+cpu` |
| **PyTorch CUDA** | **CPU-only build (`cuda_available: False`)** | Phase 0 must reinstall CUDA-enabled PyTorch wheel before local GPU training |
| **Rust / Node / Java** | `rustc 1.99.1`, `cargo 1.99.1`, `node v24.14.0`, `OpenJDK 25` | Ready to build custom Rust parser (`source2-demo` already vendored) and reuse Node GC bot |
| **`dc-build-brain` GitHub** | `DC Build Brain` (`441940669`) **disabled**; `pages-build-deployment` (`442052843`) **active** | GitHub Pages stays alive; Steam account/proxy daily quotas are freed up |
| **`dc_brain` pools** | Local: 126 refresh tokens, 251 accounts, 10 proxies<br>Remote health (`dc-brain-data`): 51 `ok` / 70 `unknown` accounts, 8 `ok` / 2 `dead` proxies | **~4,000 replay salts/day** currently (proxy-bound: 8 × 500/day). Adding proxies immediately scales up to 12,600+/day |

> **Security note:** Never copy or commit `.refresh_tokens`, `.tokens.json`, `accounts.txt`, or `.proxies` into `C:\OpenFive`. Reference them in-place from `C:\Scripts\dc_brain\bot\` or via environment variables / Colab Secrets.

---

## 1. Published OpenAI Five Research Synthesis

### 1.1 Complete Chronology of Official OpenAI Publications

1. **August 11, 2017 — *Dota 2* (The International 2017 1v1 Bot)**
   - Shadow Fiend 1v1 mid only, beat Dendi 2–0 live.
   - Trained from scratch via self-play using PPO + handcrafted features/rewards in ~2 weeks on a cluster.
2. **June 25, 2018 — *OpenAI Five***
   - First 5v5 announcement: 5 neural nets playing restricted rules (5 fixed heroes initially, no illusions/summons/bottles/divine rapier, 5 invulnerable couriers, limited items).
   - Introduced **Team Spirit** reward annealing and the **Rapid** distributed RL framework (128,000 CPU cores + 256 P100 GPUs, ~180 years of game experience per day).
3. **August 6, 2018 — *OpenAI Five Benchmark: Results***
   - Expanded to **18 heroes**; defeated a team of 99.95th-percentile players / casters (Blitz, Cap, Fogged, Merlini, MoonMeander) 2–1.
4. **August 23, 2018 — *The International 2018: Results***
   - Lost 0–2 to paiN Gaming and Team Secret (early-game advantage often lost to creative pushing/cheese/drafting and restricted ruleset).
5. **April 13–15, 2019 — *OpenAI Five Finals* (*OpenAI Five defeats Dota 2 world champions*)**
   - Beat reigning TI8 world champions **OG** 2–0 in live Bo3 on a **17-hero pool** (no summons/illusions):
     `Axe, Crystal Maiden, Death Prophet, Earthshaker, Gyrocopter, Lich, Lion, Necrophos, Queen of Pain, Razor, Riki, Shadow Fiend, Slark, Sniper, Sven, Tidehunter, Viper` *(Witch Doctor was dropped from the earlier 18-hero pool)*.
   - **OpenAI Five Arena** (April 18–21, 2019): 42,729 public games played, **99.4% win rate** (only 280 losses; 7,257 games played by humans).
6. **December 13, 2019 — Paper: *Dota 2 with Large Scale Deep Reinforcement Learning* (`arXiv:1912.06680`)**
   - Full technical reference covering **Architecture**, **Observation/Action Spaces**, **Reward Weights (Appendix G)**, **Hyperparameters (Appendix C)**, **Surgery (Appendix B)**, **Rerun** controlled experiment, and **TrueSkill** scaling curves.

### 1.2 Architecture (`arXiv:1912.06680`)

Each of the 5 heroes is controlled by an **identical replica** of the same neural network weights (with its own independent LSTM hidden state).

```mermaid
flowchart LR
    Obs["Game State (~20,000 floats)<br/>Respects Fog of War"] --> Enc["Entity Encoders<br/>'Process Set' modules (shared weights)<br/>+ 8x8 / 14x14 Nearby Map CNN"]
    Enc --> UnitEmb["Unit Embeddings (128-d per entity)"]
    Enc --> Pool["Cross-Hero MaxPool<br/>(top 25% of vector shared across 5 allies)"]
    UnitEmb --> Cat["Concatenate controlled hero emb<br/>+ global/pooled state"]
    Pool --> Cat
    Cat --> LSTM["Single-layer LSTM (4,096 units)<br/>~84% of ~159M params"]
    LSTM --> ActionHead["Primary Action Head<br/>(move, attack, cast, item, buy, ...)"]
    LSTM --> ValueHead["Value Head(s)"]
    ActionHead --> Param["Factorized Parameter Heads:<br/>• Unit Selection (dot product w/ Unit Embeddings)<br/>• Teleport Selection<br/>• Regular / Caster / Ward Offset<br/>• Delay (tick offset)"]
```

Key architectural takeaways:
- **Decision rate:** Acts **every 4 game frames** (at 30 TPS = **7.5 Hz**, ~133 ms per action), yielding ~20,000 timesteps per 45-minute match.
- **Partial observability:** Strictly honors **Fog of War** — no enemy data when out of vision; the recurrent core infers missing threats from history.
- **Why Process Sets matter:** Abilities, items, modifiers, and visible units are unordered sets. Shared-weight MLPs + max-pooling (DeepSets-style) handle variable unit counts and let weights generalize across heroes/units.
- **Why parameter heads are separated:** Splitting `Unit Selection`, `Teleport Selection`, `Regular Offset`, `Caster Offset`, and `Ward Placement Offset` stops rare strategic actions (e.g., TP across the map or placing a ward) from being drowned out by frequent movement/attack clicks.
- **Total action branching factor:** 8,000–80,000 valid actions per step depending on hero state. Legal action masking is mandatory.
- **Model size:** ~159M parameters (`4096`-unit LSTM = ~84% of parameters).

### 1.3 Training, Hyperparameters & Rewards (`arXiv:1912.06680`)

| Item | OpenAI Five Value | Notes |
|---|---|---|
| **Algorithm** | PPO (clipped surrogate) + Adam | Distributed via **Rapid** |
| **Global batch size** | ~2.95M timesteps/update | 1,536 optimizer GPUs × 120 samples × 16 unroll steps (peak) |
| **TBPTT Unroll** | 16 timesteps | ~2.13 seconds of game time per gradient chunk |
| **GAE $\lambda$** | `0.95` | Standard bias-variance smoothing |
| **Discount $\gamma$** | Long-horizon (up to `0.99996` in sparse ablations) | Covers 45–60 minute matches |
| **Team Spirit $\tau$** | Linearly annealed `0.3 → 1.0` | $R_i = (1-\tau) R_i^{\text{solo}} + \tau R^{\text{team\_mean}}$ |
| **Zero-sum shaping** | Team reward minus enemy team reward | Prevents cooperative farming deadlocks |
| **Temporal decay** | Non-win rewards shrink **×0.6 every 10 min** | Prevents late-game shaping from overriding winning |
| **Surgery** | Weight transfer across architecture/feature edits | Crucial lesson: **design schema + embedding tables so we can expand hero/item counts without restarting from zero** |
| **Rerun compute** | **~150 ± 5 PFlops/s-days** over ~2 months | Clean re-run from scratch with fixed setup beat the 10-month surgeried model |

**Appendix G Reward Shaping Table (reference):**

| Event | Weight | Scope | Notes |
|---|---|---|---|
| Win / Loss | Terminal | Team | Primary objective |
| Gold gained | `+0.006` | Solo | Per gold earned (not deducted on spend/loss) |
| XP gained | `+0.002` | Solo | Per XP earned |
| T1 / T2 / T3 / T4 Tower | `2.25 / 3.0 / 4.5 / 2.25` | Team | 2/3 linear on HP loss, 1/3 on kill |
| Killed Hero | `-0.6` | Solo | Negative offset because Dota's native kill gold+XP is already huge |
| Hero Death | `-1.0` | Solo | Direct penalty |

### 1.4 The Reality Check (Compute Gap)

OpenAI's **Rerun** spent **~150 PFlops/s-days** (~10^22 FLOPs) and **128,000 CPU cores** running thousands of headless Dota 2 servers concurrently.
On a single **RTX 3060 8 GB** (or even a Google Colab A100), **pure scratch self-play PPO for 5v5 Dota 2 is completely infeasible** — it would take centuries.

**What *is* feasible and surprisingly strong:**
1. **Behavioral Cloning (BC) from Pro / High-MMR Replays** (like *AlphaStar*'s SL stage and Tencent *JueWu-SL*): skips millions of random-exploration games and gives human-like laning, positioning, last-hitting, spell usage, and itemization in **days of GPU time**.
2. **Scoped Complexity Curriculum**:
   - **Stage A:** 1 hero (e.g., Shadow Fiend or Sniper or Crystal Maiden), 1v1 mid vs built-in bots / players, reduced observation set (~32 nearest units).
   - **Stage B:** 5-hero core lineup / small pool (5–10 simple heroes, no heavy micro/illusions — echoing OpenAI Five's constraint).
   - **Stage C:** OpenAI Five's 17-hero pool (or role-specialized models: Pos 1/2/3/4/5).
   - **Stage D:** All non-micro heroes using **entity/ability/item embeddings** (no hard-coded per-hero network).
3. **Offline RL Refinement** (e.g., Advantage-Weighted Regression / IQL / filtered BC weighted by win + reward-to-go): pushes *above* average replay quality using the exact same static dataset — zero simulator cluster required.
4. **Online DAgger / Human-in-the-Loop & Bot-Match PPO Fine-Tuning**: run our trained model live inside Dota 2 via Umbrella Lua (`OnPrepareUnitOrders` records corrections when a human overrides, or rewards come from real lobby matches vs unfair bots).

---

## 2. Recommended Language & Tech Stack

| Layer | Language / Tool | Why |
|---|---|---|
| **Match ID Discovery** | **Python 3.10+** | OpenDota API (`proMatches`, `explorer`, `publicMatches`), Stratz GraphQL, Valve Web API |
| **GC Replay Salt Fetching** | **Node.js v24** (reuse `dc_brain/bot/`) | Already built, battle-tested ledger (`budget.js`), health quarantine (`health.js`), proxy checker (`proxy_check.js`), auto-sizing (`capacity.js`) |
| **Replay Parsing → Tensors** | **Rust** (`source2-demo` + `zstd` + `arrow`/`parquet`) | Already installed (`rustc 1.99.1`), vendored in `dc_brain/parser/vendor/source2-demo` (patched field-path buffer!), **10–30× faster** than Python/JS and tiny memory footprint |
| **Training & Offline RL** | **Python + PyTorch** (with CUDA!) | Standard ecosystem, Colab native, easy `bf16`/`fp16`, `torch.compile`, `safetensors`, ONNX export, wandb/TensorBoard logging |
| **Model Storage / Checkpoints** | **Safetensors / `.pt` + Parquet / `.npz`** | Compact, fast random-access shard streaming, safe serialization, trivial Google Drive / Hugging Face sync |
| **Live Inference Server** | **Python (`FastAPI`/`aiohttp`) + ONNX Runtime (GPU)** | Decouples heavy model inference from Dota 2's Lua thread; `<15 ms` per tick on RTX 3060 |
| **Dota 2 Client Bridge** | **Umbrella Lua 5.4** | Official scripting API (`v2.1.1`) for reading live state and executing `Player.PrepareUnitOrders` |

> **Why NOT pure C++/Rust for training?** Experiment speed kills ML projects. Training in Python/PyTorch lets you run the exact same code on your PC and Google Colab, while Rust + ONNX Runtime handle both high-throughput bottlenecks (replay parsing and live inference).

---

## 3. Umbrella Lua v2.1.1 Live Integration Design

Based on the verified `umbrella-lua v2.1.1` reference docs:

### 3.1 Key APIs We Will Use
- **Lifecycle:** `OnUpdate()` (every game tick in match), `OnGameEnd()`, `OnPrepareUnitOrders(data)` (capture human overrides for DAgger/recording!), `OnUnitInventoryUpdated`, `OnModifierCreate/Update/Destroy`, `OnProjectile` / `OnLinearProjectileCreate`.
- **State reading:** `GameRules`, `Heroes.GetLocal()`, `Heroes.GetAll()`, `NPCs.InRadius()`, `Towers.GetAll()`, `Runes.GetAll()`, `Trees.InRadius()`, `TempTrees.InRadius()`, `LinearProjectiles.GetAll()`, `Player.GetTeamPlayer()`, `Player.GetTeamData()`, `Player.GetQuickBuyInfo()`, `Player.GetNeutralStashItems()`, `FogOfWar` / `Entity.IsDormant()`.
- **Action execution:** `Player.PrepareUnitOrders(...)` (order types `Enum.UnitOrder` 0..41), `Player.AttackTarget(...)`, `Player.HoldPosition(...)`, `Engine.SetQuickBuy(...)`.
- **Script rules (from `umbrella-lua/SKILL.md`):** Lua 5.4, no `pcall`/`xpcall`, no comments, tabs, `snake_case`, `UPPER_CASE` constants, validate with `luatool.exe check <file> --strict --explain`.

### 3.2 Critical Transport Constraint: `HTTP.Request` vs Sockets
In the documented Umbrella Lua API (`references/api/HTTP.md` and `extended/*.tsv`):
- **Confirmed available:** `HTTP.Request(method, url, data, callback, param)` (async HTTP client, returns boolean immediately and invokes callback on response).
- **Not documented:** raw TCP/UDP sockets, WebSockets, FFI, or `io.popen` (must be tested empirically in Phase 1 to verify if sandboxed).

**Practical design:** Run a tiny local inference server on `http://127.0.0.1:17555/step`:
- Every **0.133 s** (4 game ticks = **7.5 Hz**, matching OpenAI Five's exact action rate!), the Lua script packs the compact JSON state snapshot (only **visible** entities honoring Fog of War + self + allies + objectives + projectiles) and fires **non-blocking** `HTTP.Request("POST", "http://127.0.0.1:17555/step", { data = payload, timeout = 0.25 }, on_action)`.
- Guards against overlapping requests (`state.in_flight` flag) and drops stale responses (by checking `tick` sequence number).
- **Dual modes in the same script:**
  - `shadow_mode`: shows predicted action overlays (`OnDraw`) without pressing buttons — safe way to evaluate!
  - `record_mode`: logs `(obs, human_order)` pairs to the local server via `OnPrepareUnitOrders` for live **DAgger** fine-tuning!
  - `control_mode`: executes predicted orders via `Player.PrepareUnitOrders` (with human-override kill switch hotkey).

> **Note:** Check live Dota 2 terms/risks for whichever lobby mode you test in. Testing against bots in **local/private lobbies** avoids affecting other players and lets you iterate safely.

---

## 4. Replay Data Pipeline & `dc-build-brain` Reuse

### 4.1 What We Changed & Found in `madonchik123/dc-build-brain`
- **Disabled workflow:** `DC Build Brain` (`441940669`) is now `disabled_manually`.
- **Kept active:** `pages-build-deployment` (`442052843`) remains `active` so the GitHub Pages site stays up.
- **Reusable infra in `C:\Scripts\dc_brain\`:**
  - `bot/salts.js` + `bot/gc.js` — completely **mode-agnostic**! Accepts *any* Dota 2 `ids.txt` and outputs `{match_id, cluster, salt, replay_state}`.
  - `bot/budget.js`, `bot/health.js`, `bot/capacity.js`, `bot/proxy_check.js` — enforces **100 req/account/day** and **500 req/IP/day** with UTC reset ledger and automatic quarantine.
  - `parser/vendor/source2-demo` — patched `source2-demo 0.6.0` ready to build in Rust 1.99.1!
- **Current capacity:** With **8 ok proxies** and **51+ ok / 126 local accounts**, you can harvest up to **~4,000 replays/day** right now (bounded by proxies).
  - Example scale: 1,000 pro/Immortal replays ≈ 35–45 min match avg → **~20 million hero-decision timesteps** (100M hero-steps if counting all 5 heroes on the winning team, or **200M hero-steps** across both teams!).

### 4.2 Where to Get Match IDs (and Existing Data)
1. **OpenDota API (`/api/proMatches`, `/api/explorer`)** — free SQL over `public_matches` filtered by `avg_rank_tier >= 75` (Immortal / top 1%), specific patch timestamp, `game_mode IN (1, 2, 22)`, `duration >= 1200`.
2. **Existing parsed datasets (Kaggle / Hugging Face / OpenDota dumps):**
   - Public Kaggle/HF datasets are almost all **summary stats, drafts, ward heatmaps, or win prediction** — great for auxiliary embeddings or value-head pretraining, **NOT tick-by-tick action trajectories** for Behavioral Cloning.
   - Therefore, **our own Rust `source2-demo` pipeline + `dc_brain` salt pool** is our strongest competitive advantage.

## 4.3 Verified Phase 1 Breakthrough: Exact Ground-Truth Orders in `.dem` Replays!

Tested empirically on **2026-12-25** with `parser/target/release/openfive_replay.exe inspect` (Rust `source2-demo`):

| Match | Source | Decompressed Size | Parse Time | `CDotaUserMsgSpectatorPlayerUnitOrders` | Decode Errors |
|---|---|---|---|---|---|
| `9167310351` | **Pro** (*PREMIER SERIES 2*) | `94.11 MB` | **`1.06 s`** | **`107,009` exact orders** | **`0`** |
| `9167549734` | **Immortal pub** | ~75 MB | **`0.67 s`** | **`86,575` exact orders** | **`0`** |

Decoded order breakdown from pro match `9167310351`:
- `MOVE_TO_POSITION` (`1`): `82,691`
- `ATTACK_TARGET` (`4`): `12,391`
- `CAST_NO_TARGET` (`8`): `2,013`
- `HOLD_POSITION` (`10`): `1,893`
- `MOVE_TO_TARGET` (`2`): `1,716`
- `CAST_POSITION` (`5`): `1,674`
- `CAST_TARGET` (`6`): `923`
- `ATTACK_MOVE` (`3`): `718`
- `PURCHASE_ITEM` (`16`, exact item ID in `ability_id`): `260`
- `TRAIN_ABILITY` (`11`, exact skill build): `137`
- `PICKUP_RUNE` (`15`): `144`

**Result:** No inverse-dynamics guesswork is needed! We get exact ground-truth `(state, player_order)` supervision matching Umbrella Lua's `Player.PrepareUnitOrders` 1-to-1, at **~0.7–1.1 seconds per match** in Rust.

### 4.4 Disk-Safe Streaming Pipeline (`61.8 GB` free)
```
OpenDota (pro/Immortal IDs)
   → dc_brain/bot/salts.js (in-place, respects budget.json & health.json)
   → Rust downloader/parser worker pool (6–8 workers):
        1. Stream .dem.bz2 (actually zstd!) to temp file
        2. Parse at 7.5 Hz (every 4th tick) into columnar compact Arrow/Parquet shard (float16 / int16)
        3. Delete .dem.bz2 IMMEDIATELY in `finally` block
        4. Compress shard (~1–3 MB per match instead of ~60–120 MB raw!)
   → Optional auto-upload finished shards to Google Drive / Hugging Face private dataset repo
```
*Math:* At ~2 MB per parsed match in compact Parquet/NPZ, **10,000 matches ≈ 20 GB** — fits easily on `C:` (with plenty of headroom) AND uploads cleanly for Google Colab!

---

## 5. Model Design (Scaled-Down OpenAI Five)

Instead of jumping straight to 159M params, use a **scalable unified architecture** ("OpenFive-Nano → OpenFive-Small → OpenFive-Base"):

| Preset | Entity Emb | Set Hidden | Core | Core Width | Approx Params | Target Hardware |
|---|---|---|---|---|---|---|
| **Nano** | 64 | 128 | GRU / LSTM (1L) | 512 | ~4M | Local RTX 3060 (fast iteration, 1v1 / 1 hero) |
| **Small** | 96 | 192 | LSTM (1L) or Causal Transformer | 1,024 | ~16M | Local RTX 3060 (bf16/fp16) & Colab T4 |
| **Base** | 128 | 256 | LSTM (1–2L) or Transformer | 2,048 | ~60M | Colab L4 / A100 |
| **Full-ish** | 128 | 256 | LSTM (1L) | 4,096 | ~159M | Multi-GPU / OpenAI Five parity |

**Design decisions for Surgery-friendly scaling:**
1. **Unified entity schema (versioned `schema_v1`):**
   - Controlled hero scalars (HP/MP %, pos, vel, facing, gold, level, XP, buyback, alive, respawn, attack range, stats, status flags)
   - Allies (up to 4) + Enemies (up to 5, **masked if dormant/fog**)
   - Nearby creeps/neutrals/summons (top `K=24` by distance, padded + mask)
   - Towers/barracks/ancient (fixed slots, compact status)
   - Active projectiles & ground effects (top `P=12` by distance)
   - Abilities (fixed 8 slots) & Items (6 main + 3 backpack + neutral + TP) encoded by **learnable ID embeddings** + dynamic scalars (cooldown, mana cost, level, charges, castable mask)
   - Global match context (game time, Radiant/Dire score, Roshan timer estimate, glyph CD, team networth delta if visible, **side**, hero role/position)
   - Optional lightweight **16×16 minimap/local grid** (2-layer tiny CNN for terrain/creeps/wards/towers)
2. **Factorized Action Heads (exact OpenAI Five insight):**
   - `action_type` (16–20 classes: NOOP, MOVE_OFFSET, ATTACK_UNIT, ATTACK_MOVE, CAST_ABILITY_0..5, USE_ITEM_0..6, USE_TP, STOP/HOLD, BUY_ITEM, LEVEL_ABILITY, PICKUP_RUNE)
   - `target_unit_idx` (dot-product attention against the encoded **Unit Embeddings**, masked to valid targets!)
   - `offset_xy` (discretized **17×17 local grid** around hero for movement/point-cast; separate head for TP/ward global **32×32 map grid**)
   - `item_buy_id` / `ability_level_slot` (rare-action heads so they never compete with movement clicks)
   - **Legal-action masking** applied at both training loss and inference!
3. **Training Objective (3-stage progression):**
   - **Stage 1 (BC):** Weighted Cross-Entropy on all factorized heads (label smoothing + class-balanced weighting for rare casts/items so the agent doesn't just learn "MOVE_OFFSET 90% of the time").
   - **Stage 2 (Offline RL / Return-Conditioned BC):** Add **Value Head** predicting win probability + discounted return; apply **Advantage-Weighted BC (AWR/IQL)** or Decision-Transformer style conditioning (`win=1`, high-MMR rank).
   - **Stage 3 (Online DAgger / Bot-Match PPO):** Fine-tune live in bot lobbies using human override corrections + shaped OpenAI Five rewards.

---

## 6. Smart-Save, Resumable & Portable Training (Local ↔ Colab)

Because Colab sessions disconnect and local training gets paused/restarted, **every training step must be 100% crash-safe and portable**.

### 6.1 Atomic Checkpoint Format
Every checkpoint directory (`checkpoints/<run_id>/step_00012000/`) writes to `.tmp` first, fsyncs, then atomically renames:
```
checkpoints/<run_id>/
  latest.json          # pointer to newest verified step + best validation loss
  best/
    model.pt           # weights (or model.safetensors)
    meta.json          # config hash, schema_version, git SHA, metrics
  step_00012000/
    model.pt           # fp32 master weights
    optimizer.pt       # AdamW state
    scheduler.pt       # LR schedule state
    scaler.pt          # AMP GradScaler state
    rng_state.pt       # python / numpy / torch CPU+CUDA RNG
    cursor.json        # EXACT shard index, sample offset, epoch, global_step
    meta.json          # wall time, throughput, loss breakdown, hardware profile
```
- **Rolling retention:** Keep `best/`, latest `K=2` full resumable states, plus milestone `model.pt` snapshots every N epochs (protects Google Drive / local disk quota).
- **Preemption handler:** Catch `SIGINT` / `SIGTERM` / Colab timer warnings → flush atomic checkpoint immediately before exit.
- **Exact resume rule:** Starting the same command on **your PC**, pausing at step 12,000, syncing `checkpoints/<run_id>/` + dataset shards to Google Drive (or HF Hub), and opening the Colab notebook **picks up at step 12,001** with identical optimizer momentum and data cursor!
- **Auto-sync backend:** Pluggable checkpoint mirror (`local` | `gdrive` | `hf_hub`), controlled purely via config YAML.
- **Live telemetry:** CSV + TensorBoard logs saved inside the run directory so progress survives disconnects.
- **Surgery utility:** Planned `src/training/surgery.py` to copy matching weights when expanding embedding tables (new heroes/items) or widening layers.

### 6.2 Compute Profiles (`configs/`)
- `configs/local_3060.yaml` — RTX 3060 8 GB, `fp16` AMP, micro-batch 32, grad accum 8, `num_workers=4`, checkpoint every 1,000 steps.
- `configs/colab_t4.yaml` — Colab Free T4 15 GB, `fp16` AMP, micro-batch 64, grad accum 4, Google Drive mount sync.
- `configs/colab_a100.yaml` — Colab Pro A100 40/80 GB, `bf16` AMP, micro-batch 256, `torch.compile=true`, Base/Full model presets.

---

## 7. Repository Layout

```text
C:\OpenFive\
  README.md                  # Quick overview & status
  PLAN.md                    # This research & architecture blueprint
  .gitignore                 # Protects secrets, raw replays, checkpoints, data
  configs/
    base.yaml                # Shared schema, model, action head, reward defaults
    local_3060.yaml          # RTX 3060 8 GB training profile
    colab_t4.yaml            # Google Colab T4 profile
    colab_a100.yaml          # Google Colab A100 profile
  data/
    schemas/                 # Versioned obs/action schema specs (JSON/Protobuf)
    ids/                     # OpenDota pro & high-MMR match ID lists
    salts/                   # Output from dc_brain GC salt fetcher (gitignored)
    shards/                  # Compact parsed Parquet/NPZ shards (gitignored)
    mappings/                # Hero / ability / item ID tables
  collector/                 # Match ID discovery + thin wrapper calling C:\Scripts\dc_brain\bot\salts.js
  parser/                    # Rust crate built on source2-demo -> compact Parquet/NPZ shards
  src/
    common/                  # Schema definitions, config loader, seeding, logging
    model/                   # Process-Set encoders, LSTM/Transformer core, factorized heads
    training/                # BC trainer, Offline RL (AWR/IQL), smart-save checkpoint manager, surgery
    inference/               # Local FastAPI/ONNX Runtime server for Umbrella Lua
    eval/                    # Offline metrics, confusion matrices, replay rollout visualization
  umbrella/                  # Umbrella Lua v2.1.1 client script (shadow / record / control modes)
  notebooks/                 # Google Colab launcher notebook (mount Drive, pull repo, resume run)
  checkpoints/               # Atomic resumable checkpoints (gitignored)
  runs/                      # Logs & TensorBoard events (gitignored)
```

---

## 8. Phased Roadmap

1. **Phase 0 — Environment & Verification**
   - Install CUDA-enabled PyTorch wheel locally (`torch.cuda.is_available() == True`).
   - Optionally add more working proxies to `dc_brain` (currently 8 ok → 4,000 salts/day; more proxies unlock up to 12,600/day with existing tokens).
   - Pick **initial hero scope** (recommended: 1 simple mid/carry like Sniper or Shadow Fiend, *or* 5-hero draft pool).
2. **Phase 1 — Replay Proof-of-Concept (2 Replays)**
   - Pull 1 pro tournament match ID + 1 high-MMR pub ID from OpenDota.
   - Fetch salts via `C:\Scripts\dc_brain\bot\salts.js` (dry test).
   - Build minimal Rust `source2-demo` inspector to **confirm whether `DotaUmSpectatorPlayerUnitOrders` is populated** and finalize exact action-labeling strategy.
   - Freeze `schema_v1`.
3. **Phase 2 — Streaming Data Collector & Shard Builder**
   - Build `collector/collect_pro_ids.py` + `parser/` Rust extractor (`stream → parse 7.5 Hz → write Parquet/NPZ → delete .dem.bz2`).
   - Gather first **500–1,000 matches** (~1–3 GB parsed) and upload to Google Drive / private Hugging Face dataset repo for Colab.
4. **Phase 3 — Behavioral Cloning + Smart-Save Trainer**
   - Implement `OpenFiveNano` (PyTorch) + atomic checkpoint/resume manager.
   - Train locally on RTX 3060 (smoke test) → verify exact stop/resume locally → verify seamless resume on **Google Colab**.
   - Measure top-1/top-5 action-type accuracy, target attention accuracy, move-direction cosine similarity, and cast timing F1.
5. **Phase 4 — Umbrella Lua Live Bridge (`shadow_mode` → `record_mode` → `control_mode`)**
   - Verify Umbrella Lua HTTP latency against `127.0.0.1:17555` (and check if any faster IPC exists).
   - Build Lua script following `umbrella-lua v2.1.1` rules and validate with `luatool.exe check --strict`.
   - Test `shadow_mode` overlay in bot lobby → evaluate decision sanity → enable `control_mode` in local bot lobby.
6. **Phase 5 — Scale Up (Offline RL, DAgger & Surgery)**
   - Scale dataset to 10k+ matches; expand hero pool via `surgery.py`.
   - Add Value Head + AWR / win-conditioned BC.
   - Collect live `record_mode` corrections (DAgger) and run optional bot-lobby PPO fine-tuning with OpenAI Five's annealed Team Spirit rewards.

---

## 9. Open Decisions Before Phase 1 Coding

1. **Initial hero scope:** Start with **1 hero 1v1 mid** (fastest proof-of-life, Shadow Fiend / Sniper), **1 support/core in 5v5**, or **OpenAI Five's 17-hero pool** from day 1?
2. **Match dataset mix:** Pure **official pro/league matches** (cleaner macro & coordination, fewer games/patch) vs **Immortal public matches** (100× more volume, fresher current patch)? *(Recommendation: current-patch Immortal pubs + pro matches tagged with `source` & `win` weight.)*
3. **Cloud sync target for Colab:** **Google Drive** (zero extra setup, 15 GB free) vs **Hugging Face private dataset/model repo** (fast CLI sync, generous free storage, versioned)?
4. **Proxy pool expansion:** Keep current 8 ok proxies (~4k replays/day) or add more working proxies to unlock all 126 local accounts?
