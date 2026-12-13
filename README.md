# PokerGuac v2

Modular **2–9 Player No-Limit Texas Hold'em (NLHE)** Multi-Agent Reinforcement Learning (MARL) framework, server-authoritative Web Poker App, and future-ready Multimodal Computer-Use benchmark.

- **Implementation Plan:** [`PLAN.md`](./PLAN.md)
- **Architecture & System Design Decisions:** [`DECISIONS.md`](./DECISIONS.md)

## Package Architecture

- `pokerguac.core` — Zero-GUI, exact-integer NLHE state machine (`2–9` seats: Heads-Up, 6-Max, 9-Max), self-contained 7-card lookup hand evaluator (`cards.py`), multi-way side-pot solver (`pots.py`), discrete 6-action RL bet buckets + exact `RawAction` chip raises, and hand-boundary tournament hooks (`engine.py`, `state.py`).
- `pokerguac.envs` — Standardized PettingZoo `AECEnv` (`aec_env.py`) and `Gymnasium` (`gym_env.py`) environments using the universal `268`-dim 9-seat ego-centric POMDP observation tensor and dynamic boolean `action_mask` (`encoder.py`), plus Leduc Hold'em sanity-check environment (`leduc.py`) and visual computer-use protocol contract (`envs.visual`).
- `pokerguac.agents` — Heuristic baselines (`RandomLegal`, `CallingStation`, `TAG`, `LAG`), PyTorch Masked Actor-Critic (`network.py`), Universal Multi-Table Self-Play PPO via **PyTorch Lightning + Comet (`project="poker"`)** (`ppo_lightning.py`), Comet-first `CheckpointRegistry` (`registry.py`), and CLI entrypoints (`cli.py`).
- `pokerguac.eval` — Zero-sum/mask/determinism invariant gates (`gates.py`) and $N$-seat rotational Duplicate-Deal evaluation (`bb/100 ± 95% CI`) (`duplicate.py`).
- `pokerguac.app` — 100% offline-capable, container-ready FastAPI + WebSocket + Vanilla HTML/CSS/JS Poker UI (`server.py`, `session.py`, `telemetry.py`, `config.py`, `static/`) supporting **Play**, **Spectator + Policy HUD**, and **1280×800 Benchmark** modes.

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

- **Train Universal Multi-Table PPO (`pokerguac-train`):**
  ```bash
  pokerguac-train --game nlhe --table-formats 2,3,6,9 --iterations 50 --num-envs 32 --steps-per-iter 2048 --device auto --output checkpoints/universal_ppo.pt
  ```
  Supports `--game leduc` for fast tabular sanity checks, `--ctde` for the 684-dim centralized critic, and `--comet` / `--no-comet` (`--project poker`).

- **Evaluate Duplicate-Deal Benchmarks (`pokerguac-eval`):**
  ```bash
  pokerguac-eval --agent ppo --checkpoint universal_ppo.pt --opponents random,calling_station,tag,lag --num-players 2,6 --num-deals 100
  ```

- **Run the Test Suite (`pytest`):**
  ```bash
  pytest -v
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

## Web App Modes & Security Architecture

The FastAPI server (`pokerguac.app.server`) is strictly **server-authoritative** and **100% offline container-ready** (zero external CDNs, bundled `DejaVuSans` fonts under `/static/fonts/`, and local PNG card assets under `/assets/poker_deck/`).

1. **Play Mode (`/?mode=play`)**
   - Human player vs. `1–8` bots (`TAG`, `LAG`, `CallingStation`, `RandomLegal`, or `Universal PPO` from local checkpoints).
   - Supports discrete sizing buttons (`Fold`, `Check/Call`, `33%`, `75%`, `Pot`, `All-In`), bidirectional raise slider + exact numeric chip `RawAction` input (`raise_to`), keyboard hotkeys (`F`, `C`, `1`, `2`, `3`, `A`, `R`), and Chips / BB display toggle.
2. **Spectator + Policy HUD Mode (`/?mode=spectator`)**
   - Bot-vs-Bot tables with **Step Turn**, **Autoplay** (adjustable speed), and an opt-in **Reveal Hole Cards** toggle (`reveal_all_cards`, strictly rejected outside spectator mode).
   - Live **Bot Policy HUD** displays the active bot's `6`-action probability distribution (`action_probs` summing to `1.0`), legal action mask, and neural critic value estimate `V(s)` in BB.
3. **1280×800 Benchmark Mode (`/?mode=benchmark`)**
   - Locked `1280×800` viewport with server-enforced **shot-clock** (auto-checks if `cost_to_call == 0`, else auto-folds on expiry), configurable `2-color` / `4-color` deck, hotkey toggle, and optional Confirm All-In modal.
   - **Capability-Token Security Split:** Clients receive only a scoped `seat_token` (`X-Seat-Token` / `?token=`) which enforces strict POMDP filtering (opponent hole cards and undealt deck cards are never serialized before Showdown, and folded hands remain hidden). Privileged `/api/admin/sessions/{id}/ground_truth` and deterministic `/api/admin/sessions/{id}/reset` require `X-Admin-Token`.
   - **JSONL Telemetry & Grounding-Gap Counters:** Appends structured `hand_started`, `turn_action`, `hand_finished`, and `ui_event` records to `$POKERGUAC_LOG_DIR/telemetry.jsonl`, tracking grounding errors (`disabled_control_click`, `invalid_bet_input`, `confirm_allin_cancelled`, `shot_clock_timeout`).
