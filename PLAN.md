# Project Plan — PokerGuac v2 (MARL Gym Framework, Web App & Computer-Use Benchmark)

**Status:** Approved Plan — Ready for Phase 0 Execution  
**Companion Architecture & System Design Guide:** [`DECISIONS.md`](./DECISIONS.md)  
**Target Environment:** Conda env `poker` (`Python 3.11`, WSL2 Ubuntu; Docker `v29+` deferred to Phase 5)

---

## 1. Project Vision & Strategic Positioning

**PokerGuac v2** is a modular, high-throughput Multi-Agent Reinforcement Learning (MARL) framework and server-authoritative poker application for **No-Limit Texas Hold'em (2 to 9 players: Heads-Up, 6-Max, and 9-Max Full Ring)**.

Beyond training game-theoretic / self-play poker bots, every boundary in PokerGuac v2 is architected from Day 1 to scale into an **OSWorld-class Multimodal Computer-Use Benchmark** (seeing a `1280x800` screen and playing poker strictly via mouse and keyboard actions):

1. **Fast Symbolic Path (50k–100k+ hands/sec):** Vectorized POMDP tensors + dynamic boolean action masks for training a Universal Multi-Table (`2–9` seats, variable `10–250 BB` stack depth) Masked Self-Play PPO bot via **PyTorch Lightning + Comet (`project="poker"`)** and running statistically tight Duplicate-Deal evaluations.
2. **Interactive & Computer-Use Web Path:** A local, offline-capable **FastAPI + Browser Poker Client** (using tracked `assets/poker_deck/*.png`) that supports human Play-vs-Bot, Bot-vs-Bot Spectator + live policy HUD, and a deterministic `1280x800` Benchmark mode—with clean tournament seat/blind hooks ready for Multi-Table Tournament (`TournamentManager`) orchestration in Phase 5.
3. **Isolating the "Visual-Motor Grounding Gap" (Phase 6 Extension):** Because the exact same authoritative engine and calibrated RL bot checkpoints back both interfaces, a foundation model can be evaluated on **identical duplicate-dealt seeds** in **Symbolic API Mode** vs. **Visual Computer-Use Mode** (pixels $\rightarrow$ mouse clicks, slider drags, keyboard typing)—cleanly separating perception/motor grounding errors from strategic reasoning errors.

---

## 2. Retrospective & Diagnostic Audit of `PokerGuac` v1

Before planning `v2`, a full runtime audit of `v1` identified why a clean-room core engine and package split are required:

| Area | `PokerGuac` v1 State (Verified Findings) | `PokerGuac` v2 Target Architecture |
| :--- | :--- | :--- |
| **Package Coupling** | `pokerguac/__init__.py` imports `arcade` unconditionally; circular `ImportError` between `poker/__init__.py`, `poker_table.py`, and `config.py`. | Strict zero-GUI `pokerguac.core` and `pokerguac.envs`; Web App isolated in `pokerguac.app`. |
| **Hand Evaluator** | Pure Python OOP (`rules.py`, ~100 hands/s) with 4 verified ranking bugs: reversed kicker loop (`Q-J high` beats `K-high`), paired boards breaking straights, `A-5` wheel beating `6-high` straight, and `Trips.__lt__` `[:-1]` empty slice. | Integer cards (`0..51`) + fast 7-card lookup evaluator (50k–100k+ hands/s) verified against canonical poker equivalence classes. |
| **Betting & Rules** | Float chip stacks; `_action_finished` compares `PlayerStatus` to `PlayerAction.RAISE` (always `False`); postflop doesn't reset turn to left of Button; non-standard Heads-Up blinds; min-raise checks `>= BB` instead of `>= last_raise_increment`. | Exact **integer chip accounting**, multi-way side-pot engine, standard NLHE min-raise tracking, exact HU (Button = SB) and 3–9 player rules, auto-runout when $\le 1$ player can act. |
| **Table Size & Obs** | Variable-length Python objects tied to seat count. | **Universal 9-seat ego-centric padded tensor**—identical observation shape across **2-Max, 6-Max, and 9-Max**. |
| **Action Interface** | Unconstrained float bets from heuristic scripts. | **Dual engine entry:** 6 discrete bet-sizing buckets + boolean `action_mask` for RL, **and** exact chip raises (`RaiseTo(chips)`) for GUI slider/keyboard inputs. |
| **UI & WSL2 Support** | `arcade==2.6.17` desktop window (`PYOPENGL_PLATFORM=osmesa` workaround on WSL2), all cards face-up, keypress-only stepping. | **Server-Authoritative FastAPI + Browser UI**: native in WSL2, strict server-side POMDP card hiding, mouse/keyboard controls, Playwright & OSWorld ready. |

---

## 3. System Architecture & 3-Tier Execution Model

### 3.1 Layered Architecture (One Engine, Two Modalities)

```text
               ┌────────────────────────────────────────────────────────┐
               │          Evaluation & Benchmark Harness (eval/)        │
               │ - N-Seat Rotational Duplicate-Deal (bb/100 ± 95% CI)   │
               │ - Automated Invariant Gates (Zero-Sum, Masks, Replay)  │
               │ - Paired Symbolic vs. Visual Grounding-Gap Telemetry   │
               └───────────┬────────────────────────────────┬───────────┘
                           │                                │
      Fast Symbolic Path   │                                │  Multimodal / OSWorld Path
     (50k+ hands/s RL)     │                                │  (Phase 5: Pixels + Mouse/KB)
                           ▼                                ▼
     ┌───────────────────────────────┐        ┌──────────────────────────────────┐
     │   2A. Symbolic RL Gym (envs/) │        │ 2B. Computer-Use Env (envs/vis/) │
     │ - PettingZoo AECEnv (2–9p)    │        │ - Obs: RGB Screenshot (1280x800) │
     │ - Single-Agent Gymnasium Env  │        │ - Act: Anthropic/OSWorld Schema  │
     │ - Fixed 9-Seat Obs + Mask[6]  │        │   (click, drag, type, key, wait) │
     └──────────────┬────────────────┘        └────────────────┬─────────────────┘
                    │                                          │ Pure Mouse & KB
                    │                                          ▼
                    │                         ┌──────────────────────────────────┐
                    │                         │  3. Authoritative Web App (app/) │
                    │                         │ - FastAPI Host (seat vs admin tk)│
                    │                         │ - 2–9 Seat Table UI (100% local  │
                    │                         │   assets & font, buttons, slider,│
                    │                         │   numeric bet input, history log)│
                    │                         └────────────────┬─────────────────┘
                    │                                          │ HTTP / WebSocket
                    └────────────────────┬─────────────────────┘ (POMDP-filtered!)
                                         ▼
                    ┌──────────────────────────────────────────┐
                    │     1. Headless Core Engine (core/)      │
                    │ - Integer cards (0..51) & integer chips  │
                    │ - Fast 7-card lookup hand evaluator      │
                    │ - 2–9 Seats (HU, 6-Max, 9-Max), side-pots│
                    │ - Discrete RL buckets + raw chip raises  │
                    └──────────────────────────────────────────┘
```

### 3.2 Three Execution Modes (Speed vs. Sandbox Isolation)

Keeping `pokerguac/core` pure allows the same engine to run at three trust boundaries (detailed in [`DECISIONS.md`](./DECISIONS.md)):

1. **Mode 1 — In-Process Execution (Phases 2–3 RL Training):**
   - `PokerEngine` runs directly inside Python worker memory (`Gymnasium` `AsyncVectorEnv` across CPU cores in conda env `poker`).
   - Zero IPC/HTTP serialization on every step, preserving **50k–100k+ hands/sec** throughput.
2. **Mode 2 — Authoritative Host Server Process (Phase 4 Web App):**
   - `PokerEngine`, RNG deck seeds, and opponent RL checkpoints live strictly inside the FastAPI server process.
   - Browser clients authenticate with a scoped `seat_token` and receive **only** their own 2 private cards + public board/pot/action state. Server enforces shot-clock timeouts (auto-check/fold).
3. **Mode 3 — External Host Server + Isolated Desktop Sandbox (Phase 5 OSWorld Extension):**
   - In Phase 5 `docker-compose` (`internal: true` offline bridge network), `poker-server` runs **outside** the `agent-sandbox` container (Xvfb `1280x800` + Chromium).
   - Even if a Computer-Use agent has root `bash` and DevTools inside `agent-sandbox`, opponent hole cards, future deck cards, bot weights, and `admin_token` scoring endpoints physically do not exist inside the sandbox.

### 3.3 Repository Layout

```text
pokerguac/
├── core/
│   ├── cards.py          # Integer cards (0..51), deck RNG, fast 7-card lookup evaluator
│   ├── pots.py           # Exact integer chip accounting & multi-way side-pot solver
│   ├── state.py          # Hand/table state dataclasses, seat roles (2–9p), legal bounds
│   └── engine.py         # Step-based NLHE state machine (discrete buckets + raw chip raises)
├── envs/
│   ├── encoder.py        # Universal 9-seat ego-centric POMDP tensor encoder + action_mask
│   ├── aec_env.py        # PettingZoo AECEnv (turn-based MARL, 2–9 players)
│   ├── gym_env.py        # Single-agent Gymnasium wrapper vs. pluggable OpponentPool
│   ├── leduc.py          # Fast Leduc Hold'em sanity-check environment
│   └── visual/
│       └── protocol.py   # Phase 5 extension contract (ScreenshotObs & OSWorld/Anthropic actions)
├── agents/
│   ├── base.py           # Unified AgentPolicy ABC (act, action_probs, reset)
│   ├── heuristics.py     # RandomLegal, CallingStation, TightAggressive (TAG), LooseAggressive (LAG)
│   ├── network.py        # PyTorch Masked Actor-Critic (LayerNorm + SiLU Residual MLP, optional CTDE critic)
│   ├── ppo_lightning.py  # PyTorch Lightning PPO trainer + CometLogger(project="poker") + 70/20/10 League Pool
│   └── registry.py       # Checkpoint loader: local git-ignored cache -> Comet ("poker") -> cloud URL hook
├── eval/
│   ├── invariants.py     # Zero-sum, side-pot, mask-compliance & deterministic replay gates
│   └── duplicate.py      # N-seat rotational Duplicate-Deal benchmark (bb/100 ± 95% CI)
├── tournament/           # (Phase 5 Extension) Multi-Table Tournament Manager (blinds, rebalancing, payouts)
└── app/
    ├── config.py         # 12-Factor env config (HOST, PORT, CHECKPOINT_DIR, LOG_DIR, tokens)
    ├── server.py         # FastAPI REST/WS server (seat_token POMDP filter vs. admin_token control)
    ├── session.py        # Game session runner, bot turn scheduler, shot-clock timer
    ├── telemetry.py      # JSONL hand + UI-control telemetry logger
    └── static/           # Offline HTML/CSS/JS 2–9 seat poker client + bundled font + card assets
```

---

## 4. Core Engine & RL Environment Specification

### 4.1 Table Sizes & NLHE Rules (`2 <= num_players <= 9`)
- **Supported Formats:** Configurable `max_seats` and `num_players` from **2 (Heads-Up)** through **6 (6-Max)** up to **9 (9-Max Full Ring)**.
- **Heads-Up Special Case (`2` active players):** Button seat posts Small Blind, acts **first** preflop, and acts **last** on Flop, Turn, and River.
- **Multi-Way (`3–9` active players):** `Button + 1` posts SB, `Button + 2` posts BB; `UTG` (`Button + 3`) acts first preflop; first active player clockwise from Button acts first postflop.
- **Chip Units, Stack Modes & Tournament-Ready Hooks:**
  - All internal arithmetic uses **exact integers** with default **`SB = 50`, `BB = 100`, `ante = 0`, `starting_stack = 10,000` (`100 BB`)** for fine-grained sub-BB fractional pot sizing without float drift (configurable to any integer `(sb, bb, ante, stack)`).
  - Hand-evaluator (`pokerguac/core/cards.py`) is a **self-contained lookup-table 7-card evaluator** owned directly in the repo (zero third-party C/poker-wheel black box).
  - Supports **Episodic Hand Reset Mode** (default `100 BB` or randomized asymmetric `10–250 BB` stacks for tournament-ready RL training), **Multi-Hand Session Mode** (stack carry-over), and **Hand-Boundary Tournament Hooks** (`seat_player(seat, player_id, stack)`, `unseat_player(seat) -> stack`, `set_blinds(sb, bb, ante=0)`, and dead-button handling on blind eliminations) so Phase 5 `TournamentManager` requires zero core refactoring.
- **Min-Raise & All-In Reopening Rules:**
  - Standard NLHE tracking of `current_street_bet` and `last_full_raise_increment` (initialized to `BB` each street).
  - A short all-in (`raise_increment < last_full_raise_increment`) does **not** reopen raising for players who have already acted on the current price.
  - When all remaining players in the hand are all-in (or at most 1 player still has chips behind after matching the highest bet), betting closes immediately and remaining community cards run out automatically to showdown.

### 4.2 Universal 9-Seat Ego-Centric Observation Schema (`dtype=float32`)
To allow a **single neural network input dimension** across Heads-Up (2p), 6-Max (6p), and Full-Ring (9p), seats are padded to `MAX_SEATS = 9` and **cyclically rotated relative to the observing player** (`slot 0 = observer`, `slots 1..8 = clockwise relative seats`):

| Feature Segment | Dims | Encoding Description |
| :--- | :---: | :--- |
| **Private Hole Cards** | `52` | Multi-hot binary vector of observer's 2 private cards. |
| **Public Board Cards** | `52` | Multi-hot binary vector of visible community cards (0, 3, 4, or 5 bits set). |
| **Betting Street** | `4` | One-hot `[Preflop, Flop, Turn, River]`. |
| **Table Context & Pot** | `7` | `[num_active_hand_players / 9, total_pot_bb, main_pot_bb, side_pot_bb, cost_to_call_bb, min_raise_to_bb, pot_odds]`, where `pot_odds = call / max(pot + call, eps)`. |
| **Ego-Centric 9-Seat State** | `9 x 9 = 81` | Per relative slot `0..8`: `[is_occupied, is_in_hand, is_all_in, is_button, is_sb, is_bb, stack_bb / 100, street_bet_bb / 100, total_hand_bet_bb / 100]`. |
| **Sliding Action History** | `K x 6` (`K=12` $\rightarrow$ `72`) | Last `K=12` actions in current hand: `[rel_seat_norm, street_norm, is_fold, is_check_call, is_raise_or_allin, bet_delta_bb / 100]`. |

**Fixed Total Observation Size:** **`268` floats (`float32`)**—compact, fast for MLP/Residual/GRU policies, and invariant across 2-player, 6-player, and 9-player tables.

*(Optional CTDE Training Critic Input:* Appends the remaining `8 x 52` opponent hole-card multi-hot vectors or compact card embeddings during centralized PPO value estimation only; stripped at execution time.)

### 4.3 Dual Action Space & Dynamic Action Masking

#### A. Discrete RL Action Space (`Discrete(6)`)
```python
class PokerAction(IntEnum):
    FOLD = 0
    CHECK_CALL = 1
    BET_33_POT = 2   # Raise total street bet by ~0.33 * pot_after_call
    BET_75_POT = 3   # Raise total street bet by ~0.75 * pot_after_call
    BET_POT = 4      # Raise total street bet by ~1.00 * pot_after_call
    ALL_IN = 5       # Commit entire remaining stack
```
**Strict Boolean Mask (`action_mask: bool[6]`):**
1. `FOLD (0)`: `True` iff `cost_to_call > 0` (never allow dominated free-check folds).
2. `CHECK_CALL (1)`: Always `True` for an active turn player (`CHECK` when `cost_to_call == 0`, capped `CALL` when `cost_to_call > 0`).
3. `BET_33_POT, BET_75_POT, BET_POT (2, 3, 4)`: `True` iff raising is open to this player, target total bet $\ge$ `min_raise_to`, and target total bet $<$ player's all-in total (so distinct from `ALL_IN`).
4. `ALL_IN (5)`: `True` iff `player_stack > cost_to_call` and (raising is open **or** `cost_to_call >= player_stack` is already covered by `CHECK_CALL`, keeping `ALL_IN` exclusively for aggressive shoves > call).

#### B. Raw Chip Action Interface (Web UI & Phase 5 Computer-Use)
- `RawAction(kind: Literal["fold", "check_call", "raise_to"], raise_to_chips: Optional[int])`
- Validates `min_raise_to <= raise_to_chips <= max_commit_chips` (or exact all-in), updates identical engine state and normalized action history (`bet_delta_bb`), allowing humans/VLMs using the slider or numeric input box to play seamlessly against RL bots trained on the 6-action abstraction.

---

## 5. Reward Design, Self-Play League & Duplicate-Deal Evaluation

1. **Sparse Zero-Sum Terminal Payoffs:**
   - Intermediate step rewards are strictly `0.0`.
   - At hand termination: $R_i = \frac{\text{FinalStack}_i - \text{InitialStack}_i}{\text{BB}}$, satisfying $\sum_{i=1}^N R_i = 0$ exactly.
   - No arbitrary dense shaping (preserves Nash Equilibrium invariance).
2. **Universal Multi-Table League PPO via PyTorch Lightning + Comet (`pokerguac/agents/ppo_lightning.py`):**
   - **Single Universal Policy (`2–9` seats):** One `PokerPPOLightningModule` (`lightning`) trained on CUDA (`RTX 3090 Ti`) across **format-balanced parallel rollout workers** (`2p` HU, `6p` 6-Max, `9p` Full-Ring, plus mixed `3–8p` counts) and **mixed stack depths** (`100 BB` standard + `10–250 BB` asymmetric tournament stacks).
   - **Experiment & Model Tracking (`Comet`):** Logs metrics, learning curves, and model artifacts via `CometLogger(project_name="poker")`.
   - **Checkpoint Resolution (`pokerguac/agents/registry.py`):** Local `checkpoints/` remain git-ignored and generated via CLI; runtime resolution checks local `POKERGUAC_CHECKPOINT_DIR` first $\rightarrow$ pulls/caches from **Comet (`project="poker"`)** $\rightarrow$ falls back to `POKERGUAC_MODEL_URL` for future public cloud sharing.
   - **Opponent Sampling Mix:** `70%` latest policy self-play, `20%` historical checkpoint pool (prevents rock-paper-scissors cycling), `10%` heuristic anchors (`CallingStation`, `TAG`, `LAG`).
3. **$N$-Seat Rotational Duplicate-Deal Benchmark (`pokerguac/eval/duplicate.py`):**
   - For an $N$-player table ($N \in \{2, \dots, 9\}$), each deck seed $D_k$ is replayed **$N$ times** while rotating the evaluated agent through all $N$ seats (`0, 1, ..., N-1`) against the fixed opponent lineup.
   - Cancels card-distribution and positional variance across all table sizes, outputting `bb/100` win rate $\pm$ 95% confidence interval.

---

## 6. Simple Web App & Container-Ready Design (`pokerguac/app/`)

### 6.1 Three App Modes
1. **Play vs. Bot Mode:** Human selects table size (`2–9` seats), starting stack (`100 BB`), and opponent lineup (any mix of `Random`, `CallingStation`, `TAG`, `LAG`, or trained PPO `.pt` checkpoints). Opponent cards stay strictly hidden on the server until showdown.
2. **Spectator + Bot HUD Mode:** Watch Bot-vs-Bot in step-by-step or autoplay mode with speed control, face-up card toggle, and live policy probability bars (`P(Fold), P(Call), ...`) + value estimate $V(s)$.
3. **Deterministic Benchmark Mode (`?mode=benchmark`):**
   - Locks table viewport to `1280x800`, hides coaching HUD, supports `2-color` vs. `4-color` card style, optional keyboard hotkeys (`on/off`), optional "Confirm All-In" modal, and optional shot-clock timer.
   - Full GUI controls: `Fold` / `Check` / `Call` buttons, preset bet chips (`33%`, `75%`, `Pot`, `All-In`), **draggable bet slider**, **focusable numeric bet input + `Raise` button**, and **scrollable hand-history log**.

### 6.2 Four Container-Ready Rules Baked into Phase 4
To keep Phases 0–4 fast in native conda while making Phase 5 `docker-compose` a zero-refactor drop-in:
1. **Env-Driven Host Binding & Relative Frontend URLs:** FastAPI binds `POKERGUAC_HOST` (`0.0.0.0` ready) / `POKERGUAC_PORT`; frontend JS uses relative `/api/...` and `ws://${window.location.host}/ws/...` (zero hardcoded `localhost`).
2. **100% Offline Static Assets & Bundled Font:** All card PNGs (`assets/poker_deck/*.png`), CSS/JS, and UI/monospace fonts served locally—zero CDN calls (works on `internal: true` offline Docker networks and renders pixel-identically across WSL2 and Xvfb).
3. **Capability Token Split (`seat_token` vs. `admin_token`):** Player browser uses `seat_token` (scoped strictly to its own POMDP view and turn actions); benchmark harness endpoints (seed control, hand reset, ground-truth state/scores) require `X-Admin-Token`.
4. **Externalized Paths:** Checkpoints read from `POKERGUAC_CHECKPOINT_DIR` and JSONL hand/UI telemetry written to `POKERGUAC_LOG_DIR`.

---

## 7. Automated Verification Gates (`pytest`)

Every phase is gated on automated invariants:
1. **Hand Evaluator Equivalence Test:** Exhaustive / Monte-Carlo verification of 7-card category counts (exact combinatorics over $\binom{52}{7} = 133,784,560$ or stratified canonical test vectors covering wheel straights, paired-board straights, kicker ordering, trips/full-house ties, and royal/straight flushes).
2. **Zero-Sum & Side-Pot Conservation Gate:** 50,000 randomized hands across `2, 3, 6, 9` players with asymmetric stacks asserting $\sum \text{stacks}_{\text{end}} == \sum \text{stacks}_{\text{start}}$ with **exact integer equality** (`0` chip drift).
3. **Action-Mask & Raw-Raise Compliance Gate:** 100,000 random masked env steps + fuzzed raw chip raises asserting zero illegal state transitions.
4. **Deterministic Replay Gate:** Identical `(seed, action_sequence)` produces bitwise-identical observations, masks, and terminal rewards.
5. **POMDP Anti-Leak API Gate:** Automated FastAPI test asserting `seat_token` payloads never contain opponent hole cards or undealt deck cards prior to showdown.

---

## 8. Step-by-Step Implementation Roadmap (Stacked Feature Branch + PR per Phase)

*Git Workflow:* Each phase is developed on its own feature branch (`phase-0-scaffold`, `phase-1-core`, `phase-2-envs`, `phase-3-agents`, `phase-4-app`), pushed to `origin` for a GitHub Pull Request, and immediately branched forward to the next phase without blocking on PR review.

### Phase 0 (`phase-0-scaffold`): Git History Cleanup, Legacy Removal & `v2` Scaffold
- [x] Commit the 5 staged `v1` WIP files as historical snapshot `chore(v1): archive final WIP v1 state before v2 rewrite`.
- [x] Remove legacy `v1` code (`pokerguac/{poker,poker_arcade,manager,poker_engine.py,config.py,trainer.py}`, `play_vs_agent.py`, `requirements.txt`, old `tests/test_*.py`, `assets/.gitignore`), un-ignore and track `assets/poker_deck/*.png` (`53` PNGs), and commit `PLAN.md` + `DECISIONS.md`.
- [x] Create `pyproject.toml`, install required packages in conda env `poker` (CUDA `torch`, `lightning`, `comet_ml`, `pytest`, `gymnasium`, `pettingzoo`, `fastapi`, `uvicorn[standard]`, `httpx`), scaffold `pokerguac/{core,envs,agents,eval,app}` + `tests/test_smoke.py`, verify, and push `origin/phase-0-scaffold`.

### Phase 1 (`phase-1-core`): High-Speed 2–9 Max Headless Engine (`pokerguac/core/`)
- [x] Implement integer card encoding (`0..51`) and self-contained lookup-table 7-card hand evaluator (`core/cards.py`).
- [x] Implement exact integer pot & multi-way side-pot solver (`core/pots.py`, default `SB=50, BB=100, stack=10,000`).
- [x] Implement 2–9 seat NLHE state machine (`core/state.py`, `core/engine.py`) supporting HU, 6-Max, and 9-Max, discrete RL actions, raw chip raises, and hand-boundary tournament hooks (`seat_player`, `unseat_player`, `set_blinds`, dead-button rules).
- [x] Pass 50,000-hand zero-sum, side-pot, evaluator equivalence/bug-regression, and throughput tests; push `origin/phase-1-core`.

### Phase 2 (`phase-2-envs`): PettingZoo `AECEnv`, `Gymnasium` Wrapper & Visual Stub (`pokerguac/envs/`)
- [x] Implement universal 268-dim 9-seat ego-centric encoder & dynamic boolean `action_mask` (`envs/encoder.py`).
- [x] Implement `PokerGuacAECEnv` (`envs/aec_env.py`) and single-agent `PokerGuacGymEnv` (`envs/gym_env.py`).
- [x] Implement fast `LeducHoldem` sanity environment (`envs/leduc.py`).
- [x] Add Phase 6 Computer-Use protocol contract (`envs/visual/protocol.py`).
- [x] Pass PettingZoo `api_test` across 2p, 6p, and 9p + 100k-step mask compliance test; push `origin/phase-2-envs`.

### Phase 3 (`phase-3-agents`): Bot Ladder, Universal Lightning+Comet PPO & Duplicate-Deal Eval (`pokerguac/agents/`, `pokerguac/eval/`)
- [x] Implement unified `AgentPolicy` interface and heuristic baselines (`RandomLegal`, `CallingStation`, `TAG`, `LAG`).
- [x] Implement $N$-seat rotational Duplicate-Deal evaluator (`eval/duplicate.py`) reporting `bb/100` $\pm$ 95% CI.
- [x] Implement PyTorch Masked Actor-Critic (`agents/network.py`), `PokerPPOLightningModule` (`agents/ppo_lightning.py`) with `CometLogger(project_name="poker")`, balanced `2–9p` workers + `10–250 BB` variable stack training, and Comet-first `CheckpointRegistry` (`agents/registry.py`).
- [x] Validate learning on Leduc + train Universal Multi-Table NLHE policy beating heuristic baselines across HU & 6-Max; push `origin/phase-3-agents`.

### Phase 4 (`phase-4-app`): Server-Authoritative FastAPI + Browser Poker App (`pokerguac/app/`)
- [x] Build FastAPI backend (`app/server.py`, `app/session.py`, `app/telemetry.py`) adhering to all 4 container-ready rules (`seat_token` vs. `admin_token`, POMDP filtering, shot-clock, JSONL telemetry, Comet/local checkpoint loading).
- [x] Build offline 2–9 seat oval Poker Table Web UI (`app/static/`) using `assets/poker_deck/*.png` + bundled font, supporting **Play vs. Bot**, **Spectator + Bot HUD**, and **`1280x800` Benchmark Mode** (buttons, presets, draggable slider, numeric bet input, hand history log, modals).
- [x] Pass API anti-leak tests and end-to-end Play/Spectator/Benchmark integration tests; update `README.md` and push `origin/phase-4-app`.

### Phase 5 (`phase-5-tournament`): Multi-Table Poker Tournament Manager (`pokerguac/tournament/`)
- [x] Implement `TournamentManager` orchestrating $M$ `PokerEngine` tables: shuffled initial seat draw, escalating `BlindSchedule` (`sb, bb, ante`), automatic $\pm 1$ `TableBalancer` & table breaking down to Final Table, elimination standings & `PrizePool`.
- [x] Add multi-table Tournament lobby/view in the Web App supporting mixed **Humans + Bots** (with seamless table/seat transfer when a human's table rebalances).

### Phase 6 (`phase-6-visual`): OSWorld / Computer-Use Benchmark (`pokerguac/envs/visual/`)
- [x] Implement `PokerGuacVisualEnv` driving the Phase 4/5 Web App via Playwright / Dockerized Xvfb (`1280x800` RGB screenshots $\rightarrow$ OSWorld / Anthropic mouse & keyboard primitives across single-table and multi-table 9-Max BBA tournaments).
- [x] Add `docker-compose.yml` (`internal: true` offline network isolating `poker-server` from `agent-sandbox`, configured with explicit `shm_size: '512mb'` and `.docker-run/sandbox.sock` UDS control).
- [x] Implement 3 CUA/VLM adapters (`AnthropicComputerUseAdapter`, `OpenAIResponsesComputerUseAdapter` defaulting to `gpt-6.1-terra`, and `OpenRouterVLMAdapter` with `pixel`/`norm1000` coords), deterministic `ScriptedGUIBaseline`, and the standalone Visual Computer-Use Benchmark runner + `pokerguac-visual-eval` CLI (`evaluate_visual_single_table` & `evaluate_visual_tournament`).
