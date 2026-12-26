# PokerGuac v2

[![CI](https://github.com/chorongi/PokerGuac/actions/workflows/ci.yml/badge.svg?branch=phase-7-infra)](https://github.com/chorongi/PokerGuac/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](./pyproject.toml)
[![Envs: PettingZoo | Gymnasium](https://img.shields.io/badge/MARL_Envs-PettingZoo_%7C_Gymnasium-00897B.svg)](#package-architecture)
[![Visual Benchmark: 1280x800 Docker CUA](https://img.shields.io/badge/Visual_Benchmark-1280%C3%97800_Docker_CUA-2496ED.svg?logo=docker&logoColor=white)](#phase-6-visual-computer-use-benchmark)

Modular **2–9 Player No-Limit Texas Hold'em (NLHE)** Multi-Agent Reinforcement Learning (MARL) framework, server-authoritative Web Poker App, and 1280×800 Multimodal Computer-Use benchmark.

- **Implementation Plan:** [`PLAN.md`](./PLAN.md)
- **Architecture & System Design Decisions:** [`DECISIONS.md`](./DECISIONS.md)
- **Agents, Algorithms & Math Reference:** [`pokerguac/agents/README.md`](./pokerguac/agents/README.md)

## Package Architecture

- `pokerguac.core` — Zero-GUI, exact-integer NLHE state machine (`2–9` seats: Heads-Up, 6-Max, 9-Max), self-contained 7-card lookup hand evaluator (`cards.py`), multi-way side-pot solver (`pots.py`), discrete 6-action RL bet buckets + exact `RawAction` chip raises, Big-Blind Ante (`ante_mode="bba"`), and hand-boundary tournament hooks (`engine.py`, `state.py`).
- `pokerguac.envs` — Standardized PettingZoo `AECEnv` (`aec_env.py`) and `Gymnasium` (`gym_env.py`) environments using the universal `268`-dim 9-seat ego-centric POMDP observation tensor and dynamic boolean `action_mask` (`encoder.py`), plus Leduc Hold'em sanity-check environment (`leduc.py`) and visual computer-use protocol contract (`envs.visual`).
- `pokerguac.agents` — Complete bot & solver suite ([full math & algorithm guide](./pokerguac/agents/README.md)): Heuristic archetypes (`RandomLegal`, `CallingStation`, `Nit`, `TAG`, `LAG`), Monte Carlo showdown equity (`EquityPotOddsAgent`), exact Leduc `TabularDCFRSolver` / `TabularCFRPlusSolver` + `NashConv` exploitability, Brown et al. (2019) `DeepCFRTrainer` (`deep_cfr.py`), Masked Actor-Critic (`network.py`), Universal Multi-Table Self-Play PPO via **PyTorch Lightning + Comet (`project="poker"`)** (`ppo_lightning.py`), `SymbolicLLMAgent` (`llm_agent.py` with Anthropic/OpenAI/Offline backends), Comet-first `CheckpointRegistry` (`registry.py`), and CLI entrypoints (`cli.py`).
- `pokerguac.tournament` — Multi-table 9-Max Big-Blind Ante (`BBA`) tournament orchestrator (`manager.py`), escalating blind schedules & re-buy window (`schedule.py`), automatic $\pm 1$ table balancing & table breaking to Final Table (`balancer.py`), and integer prize pool & TDA Rule 57B tie-broken standings (`payouts.py`).
- `pokerguac.eval` — Zero-sum/mask/determinism invariant gates (`invariants.py`) and $N$-seat rotational Duplicate-Deal evaluation (`bb/100 ± 95% CI`) (`duplicate.py`).
- `pokerguac.app` — 100% offline-capable, container-ready FastAPI + WebSocket + Vanilla HTML/CSS/JS Poker UI (`server.py`, `session.py`, `tournament_session.py`, `telemetry.py`, `config.py`, `static/`) supporting **Play**, **Spectator + Policy HUD**, **1280×800 Benchmark**, and **Multi-Table 9-Max BBA Tournament** modes.

## Installation

```bash
conda activate poker && pip install -e '.[dev]'
```

## CLI Commands

- **Launch the Web Poker App (`pokerguac-app`):**
  ```bash
  pokerguac-app --host 127.0.0.1 --port 8000
  ```
  Environment variables (12-factor config): `POKERGUAC_HOST`, `POKERGUAC_PORT`, `POKERGUAC_CHECKPOINT_DIR`, `POKERGUAC_LOG_DIR`, `POKERGUAC_ADMIN_TOKEN`, `POKERGUAC_DEFAULT_SHOT_CLOCK_SEC`.

- **Train Agents (`pokerguac-train --algo {ppo,deep_cfr,tabular_cfr}`):**
  ```bash
  # Universal Multi-Table Masked PPO (NLHE, 2-9 seats)
  pokerguac-train --algo ppo --game nlhe --table-formats 2,3,6,9 --iterations 100 --num-envs 32 --steps-per-iter 2048 --device auto --output checkpoints/universal_ppo.pt

  # External-Sampling Deep CFR (NLHE, Brown et al. ICML 2019)
  pokerguac-train --algo deep_cfr --game nlhe --device cuda --iterations 9 --traversals-per-iter 80 --advantage-steps 250 --strategy-steps 1500 --output checkpoints/deep_cfr.pt

  # Exact Tabular Discounted CFR (Leduc Hold'em)
  pokerguac-train --algo tabular_cfr --game leduc --iterations 1000 --output checkpoints/tabular_cfr_leduc.npz
  ```
  `--algo ppo` also supports `--game leduc`, `--ctde` (684-dim centralized critic), and `--comet` / `--no-comet` (`--project poker`).

- **Evaluate Duplicate-Deal Benchmarks & Leduc `NashConv` (`pokerguac-eval`):**
  ```bash
  # NLHE N-seat rotational Duplicate-Deal benchmark
  # Supported --agent values: ppo, deep_cfr, equity, symbolic_llm, tabular_cfr, nit, tag, lag, calling_station, random
  pokerguac-eval --agent deep_cfr --checkpoint checkpoints/deep_cfr.pt --opponents random,calling_station,nit,tag,lag,equity --num-players 2,6 --num-deals 100

  # Exact Leduc Hold'em Best-Response NashConv & Exploitability
  pokerguac-eval --agent tabular_cfr --num-deals 1000 --leduc-exploitability

  # Headless Multi-Table 9-Max BBA Tournament Benchmark (Win%, Final Table%, ITM%, ROI% ± 95% CI)
  pokerguac-eval --agent ppo --checkpoint checkpoints/universal_ppo.pt --tournament --num-tournaments 20 --tournament-players 18 --max-seats 9 --hands-per-level 10 --max-rebuys 2
  # Freezeout bots (disable re-buys): add --no-bot-rebuys
  ```

- **Run Standalone Visual Computer-Use Benchmarks (`pokerguac-visual-eval`):**
  See [Phase 6: Visual Computer-Use Benchmark](#phase-6-visual-computer-use-benchmark) below for Docker Compose setup and CLI examples across `openai` (`gpt-6.1-terra`), `anthropic`, `openrouter`, and `scripted` baselines.

- **Run the Test Suite (`pytest`):**
  ```bash
  pytest -v
  ```

## Python API Quickstart

### Single-Agent Gymnasium (`PokerGuacGymEnv`)

`PokerGuacGymEnv` wraps a `2–9` player NLHE table around a single hero seat against pluggable opponent policies (`AgentPolicy`, callables, or `None` for uniform legal sampling) and exposes a `268`-dim `observation` plus `6`-dim `action_mask`.

```python
import numpy as np

from pokerguac.agents import TightAggressiveAgent
from pokerguac.envs import PokerGuacGymEnv

env = PokerGuacGymEnv(
    num_players=6,
    opponent_policies=TightAggressiveAgent(),
    stack_range_bb=(50, 150),
    randomize_hero_seat=True,
    sb=50,
    bb=100,
)
rng = np.random.default_rng(42)

obs, info = env.reset(seed=42)
terminated = truncated = False
total_reward_bb = 0.0

while not (terminated or truncated):
    legal_actions = np.flatnonzero(obs["action_mask"])
    action = int(rng.choice(legal_actions))
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward_bb += reward

print(f"Hero seat={info['hero_seat']}, return={total_reward_bb:+.2f} BB")
env.close()
```

### Multi-Agent PettingZoo (`PokerGuacAECEnv`)

`PokerGuacAECEnv` exposes the standard PettingZoo `AECEnv` turn loop (`env.agent_iter()`), supporting independent per-seat policies (`RandomLegalAgent`, `CallingStationAgent`, `TightAggressiveAgent`, `LooseAggressiveAgent`, or `NeuralPolicyAgent`).

```python
import numpy as np

from pokerguac.agents import (
    CallingStationAgent,
    LooseAggressiveAgent,
    RandomLegalAgent,
    TightAggressiveAgent,
)
from pokerguac.envs import PokerGuacAECEnv

env = PokerGuacAECEnv(
    num_players=4,
    sb=50,
    bb=100,
    starting_stack=10_000,
    carry_over_stacks=False,
)
rng = np.random.default_rng(42)
policies = {
    "player_0": TightAggressiveAgent(),
    "player_1": LooseAggressiveAgent(),
    "player_2": CallingStationAgent(),
    "player_3": RandomLegalAgent(),
}

env.reset(seed=42)
for policy in policies.values():
    policy.reset()

hand_rewards_bb: dict[str, float] = {agent: 0.0 for agent in env.possible_agents}
for agent in env.agent_iter():
    obs, reward, termination, truncation, info = env.last()
    hand_rewards_bb[agent] += float(reward)
    if termination or truncation:
        action = None
    else:
        action = policies[agent].act(obs, rng=rng)
    env.step(action)

print("Hand rewards (BB):", hand_rewards_bb)
env.close()
```

### N-Seat Rotational Duplicate-Deal Evaluation (`evaluate_duplicate_deal`)

`evaluate_duplicate_deal` (exported from `pokerguac.eval` / `pokerguac.eval.duplicate`) replays each `deal_seed` across all `num_players` physical seats with Common Random Numbers per `(deal_idx, seat_idx)` to report variance-reduced `bb/100 ± 95% CI`.

```python
from pokerguac.agents import TightAggressiveAgent, make_heuristic_agent
from pokerguac.eval import evaluate_duplicate_deal

candidate = TightAggressiveAgent()
opponents = [make_heuristic_agent("calling_station") for _ in range(5)]

result = evaluate_duplicate_deal(
    candidate=candidate,
    opponents=opponents,
    num_players=6,
    num_deals=50,
    seed=42,
    sb=50,
    bb=100,
    starting_stack=10_000,
    deterministic_candidate=False,
)

print(
    f"{result.candidate_name} ({result.num_players}p, {result.total_hands} hands): "
    f"{result.bb_per_100:+.2f} ± {result.ci_95_bb_per_100:.2f} bb/100 "
    f"in {result.elapsed_sec:.2f}s"
)
```

## 268-Dim Universal 2–9 Seat POMDP Schema

All NLHE agents (2 to 9 seats) consume a fixed **268-dim `float32` ego-centric POMDP observation** (`pokerguac.envs.encoder`) paired with a **6-dim dynamic `action_mask`** (`Fold`, `Check / Call`, `33% Pot`, `75% Pot`, `100% Pot`, `All-In`). Chip values are normalized by `100.0 * bb` (`1.0 == 100 BB`).

| Slice | Dim | Feature Group | Details |
| :--- | :---: | :--- | :--- |
| `[0:52]` | 52 | Private Hole Cards | 1-hot bitmask strictly of the observer's own 2 hole cards |
| `[52:104]` | 52 | Public Board Cards | 1-hot bitmask of revealed Flop / Turn / River cards |
| `[104:108]` | 4 | Betting Street | 1-hot `[PREFLOP, FLOP, TURN, RIVER]` (all zeros at `SHOWDOWN`) |
| `[108:115]` | 7 | Table & Pot Context | `active_players/9`, `total_pot_bb`, `main_pot_bb`, `side_pot_bb`, `cost_to_call_bb`, `min_raise_to_bb`, `pot_odds` |
| `[115:196]` | 81 | Ego-Centric 9-Seat State | `9` seats relative to observer (`0..8`) × `9` features (`occupied`, `in_hand`, `all_in`, `is_btn`, `is_sb`, `is_bb`, `stack_bb`, `street_bet_bb`, `committed_bb`) |
| `[196:268]` | 72 | Sliding Action History | Last `12` actions (left-padded) × `6` features (`rel_seat/8`, `street/3`, `is_fold`, `is_check_call`, `is_bet_raise`, `chip_delta_bb`) |

During optional Centralized Training with Decentralized Execution (`--ctde`), the critic receives a **684-dim** tensor concatenating the `268`-dim POMDP observation with `8 × 52 = 416` opponent hole-card features.

## Baseline, Deep CFR & Universal PPO Benchmarks

For full mathematical derivations, POMDP contracts, and algorithmic details of every bot (`RandomLegal`, `CallingStation`, `Nit`, `TAG`, `LAG`, `EquityPotOdds`, `TabularDCFR`, `DeepCFR`, `UniversalPPO`, `SymbolicLLM`), see [`pokerguac/agents/README.md`](./pokerguac/agents/README.md).

### Leduc Hold'em Exact `NashConv` Exploitability

Computed via exact 288-infoset Best-Response traversal (`compute_leduc_exploitability`):

| Policy / Solver | Exploitability | `NashConv` | `P0 EV` (chips/hand) |
| :--- | :---: | :---: | :---: |
| `UniformRandom` | `2.373611` | `4.747222` | `-0.078125` |
| `Masked PPO` (`Leduc`, 40 iters, 32 envs, CUDA) | `0.874277` | `1.748554` | `-0.187260` |
| `Deep CFR` (`Leduc`, 40 iters, 300 trav/iter) | `0.275309` | `0.550618` | `-0.123732` |
| `Exact Tabular DCFR` (1,000 iters, 0.61s CPU) | **`0.000171`** | **`0.000342`** | `-0.085607` |

### NLHE `2p` Heads-Up & `6p` 6-Max Duplicate-Deal Benchmarks (`bb/100 ± 95% CI`)

Verified N-seat rotational Duplicate-Deal benchmark results (`seed=42`, `50/100` blinds, `10,000` starting stack, `deterministic=False`, Common Random Numbers per `(deal_idx, seat_idx)`):
- `DeepCFR` (`checkpoints/deep_cfr.pt`): `9` outer iterations $\times$ `80` traversals (`720` traversals, `336.44s` on RTX 3090 Ti CUDA).
- `UniversalPPO` (`checkpoints/universal_ppo.pt`): `100` iterations (`204,800` transitions, ~6 min on RTX 3090 Ti CUDA).
- `EquityPotOdds`: `EquityPotOddsAgent(num_rollouts=200)` multi-way Monte Carlo showdown equity + pot-odds baseline.

#### Heads-Up (`2p`, `200` Deals / `400` Hands)

| Candidate | vs `RandomLegal` | vs `CallingStation` | vs `Nit` | vs `TAG` | vs `LAG` | vs `EquityPotOdds` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DeepCFR`** | `-11.34 ± 383.17` | `+241.75 ± 494.26` | `+39.73 ± 99.20` | `-141.03 ± 177.36` | `-80.09 ± 194.47` | `-437.15 ± 453.91` |
| **`UniversalPPO`** | `+299.38 ± 378.93` | `+1092.92 ± 445.44` | `-29.20 ± 139.17` | `-81.77 ± 191.89` | `-98.80 ± 201.68` | `-167.86 ± 353.42` |
| **`EquityPotOdds`** | `+919.33 ± 465.46` | `+316.62 ± 93.69` | `+0.93 ± 105.91` | `-44.63 ± 208.22` | `+77.08 ± 223.26` | `+0.00 ± 0.00` |

#### 6-Max (`6p`, `120` Deals / `720` Hands)

| Candidate | vs `RandomLegal` | vs `CallingStation` | vs `Nit` | vs `TAG` | vs `LAG` | vs `EquityPotOdds` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DeepCFR`** | `+800.17 ± 669.72` | `+238.18 ± 736.76` | `-163.51 ± 152.16` | `-418.02 ± 250.30` | `-588.64 ± 342.45` | `-569.42 ± 369.34` |
| **`UniversalPPO`** | `+446.22 ± 303.42` | `+402.46 ± 579.58` | `-103.59 ± 86.63` | `-114.23 ± 79.63` | `+13.64 ± 97.17` | `-3.43 ± 236.01` |
| **`EquityPotOdds`** | `+383.90 ± 358.07` | `+1709.01 ± 490.51` | `-30.26 ± 45.03` | `-120.81 ± 100.23` | `-147.11 ± 144.12` | `+0.00 ± 0.00` |

> **Note:** Both neural checkpoints above are short ~6-minute RTX 3090 Ti baseline runs (`9` Deep CFR iterations = `720` traversals; `100` PPO iterations = `204,800` transitions) and scale further with larger compute budgets.

## Web App Modes & Security Architecture

The FastAPI server (`pokerguac.app.server`) is strictly **server-authoritative** and **100% offline container-ready** (zero external CDNs, bundled `DejaVuSans` fonts under `/static/fonts/`, and local PNG card assets under `/assets/poker_deck/`).

1. **Play Mode (`/?mode=play`)**
   - Human player vs. `1–8` bots (`RandomLegal`, `CallingStation`, `Nit`, `TAG`, `LAG`, `EquityPotOdds`, `SymbolicLLM`, `UniversalPPO`, or `DeepCFR` from local checkpoints).
   - Supports discrete sizing buttons (`Fold`, `Check/Call`, `33%`, `75%`, `Pot`, `All-In`), bidirectional raise slider + exact numeric chip `RawAction` input (`raise_to`), keyboard hotkeys (`F`, `C`, `1`, `2`, `3`, `A`, `R`), and Chips / BB display toggle.
2. **Spectator + Policy HUD Mode (`/?mode=spectator`)**
   - Bot-vs-Bot tables with **Step Turn**, **Autoplay** (adjustable speed), and an opt-in **Reveal Hole Cards** toggle (`reveal_all_cards`, strictly rejected outside spectator mode).
   - Live **Bot Policy HUD** displays the active bot's `6`-action probability distribution (`action_probs` summing to `1.0`), legal action mask, and neural critic value estimate `V(s)` in BB.
3. **1280×800 Benchmark Mode (`/?mode=benchmark`)**
   - Locked `1280×800` viewport with server-enforced **shot-clock** (auto-checks if `cost_to_call == 0`, else auto-folds on expiry), configurable `2-color` / `4-color` deck, hotkey toggle, and optional Confirm All-In modal.
   - **Capability-Token Security Split:** Clients receive only a scoped `seat_token` (`X-Seat-Token` / `?token=`) which enforces strict POMDP filtering (opponent hole cards and undealt deck cards are never serialized before Showdown, and folded hands remain hidden). Privileged `/api/admin/sessions/{id}/ground_truth` and deterministic `/api/admin/sessions/{id}/reset` require `X-Admin-Token`.
   - **Per-Session JSONL Telemetry & Grounding-Gap Counters:** Appends structured `hand_started`, `turn_action`, `hand_finished` (with all dealt players' actual hole cards annotated with `[Hidden]` when mucked/non-observable), and `ui_event` records to `$POKERGUAC_LOG_DIR/sessions/<session_id>.jsonl`, tracking grounding errors (`disabled_control_click`, `invalid_bet_input`, `confirm_allin_cancelled`, `shot_clock_timeout`).
4. **Multi-Table 9-Max BBA Tournament Modes (`mode=tournament` & `mode=tournament_spectator`)**
   - **Multi-Table Orchestration:** `12–72` entrants across `9-Max` tables (`POST /api/tournaments`, `/ws/tournaments/{id}`) with escalating Big-Blind Ante (`BBA`) schedules, automatic $\pm 1$ table balancing & table breaking down to the Final Table, live standings, and exact integer TDA Rule 57B payouts.
   - **Re-buys & Post-Bust Continuation:** Supports configurable re-buy cutoffs (`rebuy_max_level`), per-player re-buy caps (`max_rebuys_per_player`), optional `human_unlimited_rebuys`, and interactive post-bust choice to spectate remaining bot tables (`POST /next_round`) or fast-forward (`POST /simulate_to_finish`).
   - **Cross-Table Peeking & Zero-Seed POMDP Security:** Players can inspect other live or finished tables via `POST /view_table` with strict POMDP card masking (all unrevealed/folded/mucked cards hidden; `legal_actions` disabled while peeking; `reveal_all_cards` forbidden outside `tournament_spectator` mode). Client requests cannot supply or read RNG seeds (`seed` rejected with `422`), and per-tournament telemetry logs cleanly to `$POKERGUAC_LOG_DIR/tournaments/<tournament_id>.jsonl` with zero seed fields.

## Phase 6: Visual Computer-Use Benchmark

PokerGuac includes an isolated **1280×800 Computer-Use Agent (CUA) & VLM Benchmark** (`pokerguac.envs.visual`) that evaluates multimodal models strictly through rendered RGB screenshots and OSWorld/Anthropic mouse & keyboard primitives against identical seeded single-table deals and multi-table 9-Max BBA tournaments.

### 1. Docker Compose Launch & Two-Container Anti-Cheat Architecture

```bash
# Build and launch poker-server + air-gapped agent-sandbox
docker compose up -d --build
```

- **`poker-server` (`host_control_net` + `sandbox_net`):** Runs the authoritative FastAPI server, core engine, RNG seeds, bot checkpoints, and `X-Admin-Token` scoring endpoints (exposed locally on `127.0.0.1:18080`, port overridable via `POKERGUAC_SERVER_PORT`). On every startup it auto-generates a fresh random 256-bit `secrets.token_urlsafe(32)` admin token (unless `POKERGUAC_ADMIN_TOKEN` is set) and writes it `0600`-owner-only to `$POKERGUAC_HOST_LOG_DIR/.admin_token` (default `./logs/.admin_token`) — **there is zero static/hardcoded admin token anywhere in this repo.**
- **`agent-sandbox` (`sandbox_net` with `internal: true`, `shm_size: "512mb"`):** Air-gapped Xvfb `1280×800` + Chromium Playwright container with **zero external internet access**, no `POKERGUAC_ADMIN_TOKEN`, no checkpoints, and no engine source code. Driven from the host over Unix domain socket `$POKERGUAC_HOST_SANDBOX_RUN_DIR/sandbox.sock` (default `./.docker-run/sandbox.sock`) via `PokerGuacVisualEnv`, whose constructor arguments all default to `None` and are resolved dynamically at call time (`resolve_server_url`, `resolve_sandbox_browser_url`, `resolve_sandbox_uds_path`, `resolve_admin_token` in `pokerguac.envs.visual.env`), anchored to `REPO_ROOT` so they work from any process CWD. `resolve_admin_token` reads the live token from `POKERGUAC_ADMIN_TOKEN`, then `POKERGUAC_ADMIN_TOKEN_FILE` (or `logs/.admin_token`), raising `RuntimeError` only if neither is available.

### 2. Option A `1280×800` Controls & Keyboard Hotkeys

- **Poker Action Buttons & Hotkeys:** Fold `[F]`, Check/Call `[C]`, 33% Pot `[1]`, 75% Pot `[2]`, Pot `[3]`, All-In `[A]`.
- **Custom Bet Sizing:** Click or press `[B]` to focus the numeric `#bet-input` box, type chips (or drag `#bet-slider`), and press `Enter` or click `Raise To`.
- **Multi-Table Tournament Navigation:** Cycle between live/finished tables using Prev `[Q]` (`#btn-prev-table`) / Next `[R]` (`#btn-next-table`) or table tabs, and return with `Return to My Table`.

### 3. Standalone `pokerguac-visual-eval` CLI Examples

```bash
# Deterministic zero-API-cost GUI baseline (Single-Table rotational & Multi-Table tournament)
pokerguac-visual-eval --adapter scripted --format single_table --num-deals 5 --players 6 --output-json logs/visual_scripted_st.json
pokerguac-visual-eval --adapter scripted --format tournament --num-tournaments 3 --players 18 --max-seats 9 --output-json logs/visual_scripted_tourn.json

# OpenAI Skydive Computer-Use (default model: gpt-6.1-terra via /v1/responses)
OPENAI_API_KEY=... pokerguac-visual-eval --adapter openai --model gpt-6.1-terra --format single_table --num-deals 3
OPENAI_API_KEY=... pokerguac-visual-eval --adapter openai --model gpt-6.1-terra --format tournament --num-tournaments 2 --players 18

# Anthropic Claude Computer Use (computer_20250124 1280x800 via /v1/messages)
ANTHROPIC_API_KEY=... pokerguac-visual-eval --adapter anthropic --model claude-sonnet-4-5 --format single_table --num-deals 3

# OpenRouter VLMs (pixel [0..1279]x[0..799] or normalized [0..1000]x[0..1000] coordinates)
OPENROUTER_API_KEY=... pokerguac-visual-eval --adapter openrouter --model qwen/qwen2.5-vl-72b-instruct --coord-space pixel --format single_table --num-deals 3
OPENROUTER_API_KEY=... pokerguac-visual-eval --adapter openrouter --model qwen/qwen2.5-vl-72b-instruct --coord-space norm1000 --format tournament --num-tournaments 2
```

## License

Copyright 2023-2026 Hyukjae Alexander Kwark. Licensed under the [Apache License 2.0](./LICENSE).

Third-party notices for bundled static assets (`DejaVuSans` fonts and playing card deck PNGs) are documented in [`NOTICE`](./NOTICE) and [`pokerguac/app/static/fonts/LICENSE-DejaVu.txt`](./pokerguac/app/static/fonts/LICENSE-DejaVu.txt).
