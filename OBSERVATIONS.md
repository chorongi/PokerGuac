# Empirical Playtest & Benchmark Observations — PokerGuac v2

**Companion Project Plan:** [`PLAN.md`](PLAN.md)  
**Companion Architecture Decisions:** [`DECISIONS.md`](DECISIONS.md)  
**Agents, Solvers & Benchmark Reference:** [`pokerguac/agents/README.md`](pokerguac/agents/README.md)  
**Purpose:** Records concrete, verified empirical findings from live human-vs-bot playtests, Duplicate-Deal evaluations, exact Leduc `NashConv` ladders, GPU profiling, and telemetry operations—alongside engineering takeaways for the next iteration.

---

## Table of Contents

1. [OBS-01: Early-RL "Tight Push-or-Fold" Local Optimum in `UniversalPPO` (`100` Iterations / `204,800` Steps)](#obs-01-early-rl-tight-push-or-fold-local-optimum-in-universalppo-100-iterations--204800-steps)
2. [OBS-02: `DeepCFR` Single-Node GPU Inference Bottleneck vs. `TabularDCFR` Exact Convergence](#obs-02-deepcfr-single-node-gpu-inference-bottleneck-vs-tabulardcfr-exact-convergence)
3. [OBS-03: Card-Math vs. Range-Math Divide (`EquityPotOddsAgent` vs. Positional `TAG`/`LAG`)](#obs-03-card-math-vs-range-math-divide-equitypotoddsagent-vs-positional-taglag)
4. [OBS-04: Web App Hand History & Telemetry Architecture (`logs/telemetry.jsonl`)](#obs-04-web-app-hand-history--telemetry-architecture-logstelemetryjsonl)

---

## OBS-01: Early-RL "Tight Push-or-Fold" Local Optimum in `UniversalPPO` (`100` Iterations / `204,800` Steps)

### Empirical Observation

In both live human-vs-bot playtesting and controlled 6-Max self-play diagnostics, the 100-iteration `UniversalPPO` checkpoint (`checkpoints/universal_ppo.pt`, `204,800` transitions over ~6 minutes on RTX 3090 Ti CUDA) converged to a **tight push-or-fold local optimum** rather than balanced multi-street postflop sizing.

#### 1. Live Human-vs-Bot 6-Max Playtest Telemetry (`session_id: 4ce7dd41b8004408aa99e6648488cd40`)

Across `119` recorded `UniversalPPO` decisions in a live 6-Max Web App session (`50/100` blinds, `10,000` starting stack):

| Action Bucket | Count | Share of Decisions | Behavioral Note |
| :--- | :---: | :---: | :--- |
| `FOLD` | `93` | `78.2%` | Extreme nitty fold frequency across marginal spots |
| `CHECK_CALL` | `14` | `11.8%` | Low passive continue rate |
| `BET_75_POT` / `BET_POT` | `6` | `5.0%` | Minimal intermediate sizing usage |
| `ALL_IN` | `6` | `5.0%` | **`50%` (`6/12`) of all aggressive raises were straight `ALL_IN` shoves** |

Concrete failure examples observed in telemetry included `105–223 BB` (`10,593–22,338` chip) preflop open-shoves and 3-bet jams directly into `150–438` chip pots—risking >100 BB to win 1.5–4.4 BB without an intermediate `3x`/`2.5x` raise.

#### 2. 150-Hand 6-Max Self-Play Diagnostic (`checkpoints/universal_ppo.pt`)

| Action Bucket | Share of Actions | Share of Aggressive Actions (`BET_*` + `ALL_IN`) |
| :--- | :---: | :---: |
| `FOLD` | `63.07%` | — |
| `CHECK_CALL` | `20.01%` | — |
| `BET_33_POT` | `1.81%` | `10.7%` |
| `BET_75_POT` | `4.98%` | `29.4%` |
| `BET_POT` | `3.94%` | `23.3%` |
| `ALL_IN` | `6.20%` | **`~37%` (`6.20 / 16.93`)** |

### Root Causes

1. **Short 6-Minute Horizon (`204,800` Transitions) Favors 1-Step Tree Collapse:** With `100` iterations (`num_envs=32`, `steps_per_iter=2048`), multi-street postflop sequences suffer high-variance GAE credit assignment across 4 streets (`Preflop -> Flop -> Turn -> River`). Pushing `ALL_IN` preflop collapses the remaining game tree into a single immediate terminal evaluation, giving the critic a clean, low-variance TD target early in training.
2. **Flat `Discrete(6)` Action Abstraction at Arbitrary Stack Depth (`SPR > 20–100`):** Exposing `ALL_IN` as a top-level discrete button at `100–223 BB` stack-to-pot ratios (`SPR > 20–100`) makes a catastrophically over-sized shove available in every open/3-bet node where no human or solver strategy should jam.
3. **League Payoff Distortion Against Loose Early Self-Play & `CallingStation`:** Against `CallingStation`, `UniversalPPO` prints `+1,092.92 bb/100` (`2p`) and `+402.46 bb/100` (`6p`) by jamming strong hands and collecting light calls. Meanwhile, against early random/loose opponents, the probability that any given opponent holds `AA`/`KK` and punishes a `150 BB` open-jam is `<1%` per opponent—creating a deceptive positive gradient for preflop shoving before opponents learn disciplined 3-bet/call-off traps.
4. **Unannealed `ent_coef = 0.008` Under Stochastic Sampling:** Keeping constant entropy regularization (`0.008`) preserves residual probability mass on `ALL_IN` logits even in low-EV spots; under stochastic sampling (`deterministic=False`), that tail mass periodically fires `200 BB` shoves.

### Next-Iteration Engineering Remedies (*Pluribus* / *DeepStack* / *ReBeL*)

1. **SPR-Gated Geometric Action Abstraction:** Replace raw unconditional `ALL_IN` exposure with a stack-to-pot-ratio gate: when `SPR > 4`, restrict upper bet buckets to geometric raises (`2.5x Pot` or `3x Raise`) and snap the top raise bucket to `ALL_IN` only when `SPR <= 4` (or when a pot-sized/geometric raise already commits `>= 40–50%` of effective stack).
2. **Extended Curriculum (`2,000–5,000` Iterations / `4M–10M` Steps):** Scale training 20–50x beyond the 6-minute smoke budget and shift league opponent sampling weights away from `RandomLegal` / `CallingStation` toward `TAG`, `LAG`, and `EquityPotOdds` so deep-stack over-shoves are reliably punished by tight-aggressive ranges.
3. **Entropy Schedule Decay (`0.01 -> 0.001`):** Anneal `ent_coef` from `0.01` down to `0.001` over training so early exploration narrows into sharp, stack-appropriate bet distributions.

---

## OBS-02: `DeepCFR` Single-Node GPU Inference Bottleneck vs. `TabularDCFR` Exact Convergence

### Empirical Observation

On small exact games (Leduc Hold'em, `288` info states), neural `DeepCFR` learns strong strategies significantly faster per iteration than `Masked PPO`. However, on No-Limit Hold'em (`NLHE`), recursive Python tree traversal creates a severe single-observation GPU launch bottleneck compared to vectorized PPO rollouts.

#### 1. Exact Leduc Hold'em `NashConv` Exploitability Ladder (`288` Info States)

Evaluated with exact Best-Response traversal (`compute_leduc_exploitability`):

| Solver / Policy | Exploitability | `NashConv` ($\text{BR}_0 + \text{BR}_1$) | `P0 EV` (chips/hand) | Wall-Clock / Budget |
| :--- | :---: | :---: | :---: | :--- |
| `UniformRandom` (`LeducRandomLegalAgent`) | `2.373611` | `4.747222` | `-0.078125` | Baseline |
| `Masked PPO` (`Leduc`, CUDA) | `0.874277` | `1.748554` | `-0.187260` | `40` iters, `32` envs |
| `Deep CFR` (`Leduc`, CUDA) | `0.275309` | `0.550618` | `-0.123732` | `40` iters, `300` trav/iter |
| `Exact Tabular DCFR` (CPU) | **`0.000171`** | **`0.000342`** | **`-0.085607`** | `1,000` iters in `0.61s` CPU |

- **Zero-Error Algorithmic Floor & Linear-CFR Bias Fix:** A 20-iteration zero-error Tabular ES-MCCFR reference established an empirical lower bound of `0.2661` exploitability at that traversal scale. Reaching `0.275309` cleanly with `DeepCFR` required replacing per-minibatch ratio weights (`t / mean_batch(t)`) with **full-buffer Linear-CFR weight normalization** (`w = t / mean_buffer(t)` combined with without-replacement epoch permutations). Per-minibatch ratio scaling introduces **finite-minibatch Jensen ratio bias** ($\mathbb{E}[t / \bar{t}_{\text{batch}}] \neq t / \mathbb{E}[\bar{t}]$), systematically distorting regret weighting across epochs.

#### 2. NLHE RTX 3090 Ti Runtime Profiling (`traversals_per_iter=80`, `max_traverser_depth=4`)

| Phase / Metric | Measured Wall-Clock | Explanation |
| :--- | :---: | :--- |
| `Iter 1` | `4.21s` | Zero-advantage fast path (untrained advantage net skipped; uniform fallback) |
| `Iter 2+` | `24.31s` / iter | Every visited info state triggers a sequential single-observation CUDA forward pass |
| Full Run (`9` iters / `720` trav) | `336.44s` | `~5.6` minutes total (`~37.4s/iter` amortized including advantage + strategy SGD updates) |

Because Python's external-sampling MCCFR recurses depth-first through the game tree, each node evaluates `batch_size = 1` on the GPU—saturating CPU-to-CUDA kernel launch overhead and Python dispatch rather than tensor ALU throughput. The `32,768`-entry per-iteration `obs.tobytes()` regret-matching cache recovers repeat-infoset lookups within an iteration, but unique postflop states still pay the serial launch penalty.

### Next-Iteration Scaling Unlock

1. **Vectorized Wave / Frontier Batched Traversal:** Switch from recursive depth-first traversal to breadth-first or multi-game **wave/frontier traversal** that queues leaf/decision nodes across parallel traversals and evaluates `256–1,024` observations per batched GPU forward pass.
2. **CPU C++ / ONNX Intra-Iteration Inference:** Alternatively, export/run the small MLP advantage networks on CPU (C++ / ONNX Runtime / `torch.jit` with zero CUDA launch latency) for `batch_size = 1` traversal queries, reserving CUDA strictly for advantage/strategy SGD training epochs.

---

## OBS-03: Card-Math vs. Range-Math Divide (`EquityPotOddsAgent` vs. Positional `TAG`/`LAG`)

### Empirical Observation

In Duplicate-Deal benchmarks (`2p` `200` deals / `400` hands; `6p` `120` deals / `720` hands, `seed=42`, `50/100` blinds, `10,000` stack), the zero-training Monte Carlo heuristic `EquityPotOddsAgent` (`num_rollouts=200`) reveals a sharp structural boundary between **raw hand equity against uniform random hands** and **range-conditioned equity against positional aggression**:

| Matchup | `2p` Heads-Up (`bb/100`) | `6p` 6-Max (`bb/100`) | Interpretation |
| :--- | :---: | :---: | :--- |
| vs `RandomLegal` | `+919.33 ± 465.46` | `+383.90 ± 358.07` | Pure pot-odds discipline crushes unconstrained aggression |
| vs `CallingStation` | `+316.62 ± 93.69` | `+1,709.01 ± 490.51` | Value-bets thin and prints massively against multi-way passive callers |
| vs `Nit` | `+0.93 ± 105.91` | `-30.26 ± 45.03` | Near-even HU; bleeds blinds slightly in 6-Max without stealing logic |
| vs `TAG` | `-44.63 ± 208.22` | **`-120.81 ± 100.23`** | Exploited multi-way by tight, polarized value ranges |
| vs `LAG` | `+77.08 ± 223.26` | **`-147.11 ± 144.12`** | Exploited in 6-Max by positional continuation/barrel pressure |
| vs `EquityPotOdds` | `+0.00 ± 0.00` | `+0.00 ± 0.00` | Exact Duplicate-Deal mirror symmetry check |

### Root Cause: Uniform Unseen-Card Rollouts Ignore Bayesian Range Narrowing

`EquityPotOddsAgent` estimates showdown equity by dealing `N=200` uniform random hands to remaining opponents. That model assumes an opponent reaching the turn or river still holds an unconditioned uniform subset of unseen cards. In reality, each voluntary raise or barrel from a `TAG` or positional `LAG` filters out weak holdings (`Bayesian range narrowing`):

- On a scary river where a `TAG` fires a `75%–100%` pot value bet, a medium bluff-catcher may still show **`~45%` equity against uniform random hands** (exceeding `33%` pot odds, triggering a call), while holding **`<15%` real equity against the `TAG`'s polarized value range** (two-pair+, sets, straights, flushes).
- Conversely, `EquityPotOddsAgent` lacks fold-equity modeling and bluff frequency balancing, so it cannot steal pots or pressure capped ranges in position.

### Engineering Takeaway

- `EquityPotOddsAgent` is an ideal **zero-training baseline, value-extraction yardstick, and RL curriculum gatekeeper**, but cannot serve as a game-theoretic ceiling proxy. Beating `TAG` and `LAG` consistently in 6-Max requires either **belief-state / action-history range conditioning** (neural RL / CFR policies trained over the 268-dim action history) or explicit **Bayesian range particle filtering**.

---

## OBS-04: Web App Hand History & Per-Session Telemetry Architecture (`logs/sessions/<session_id>.jsonl`)

### Current Behavior (Upgraded from Single `logs/telemetry.jsonl`)

The FastAPI Web App (`pokerguac/app/`) persists live session telemetry via `TelemetryLogger` (`pokerguac/app/telemetry.py`) into **per-session append-only JSONL files** under `$POKERGUAC_LOG_DIR/sessions/<session_id>.jsonl` (validated against `[A-Za-z0-9_-]+` to prevent path traversal, opened with `"a"` under `threading.Lock`).

- **Event Stream Schema:** Logs `hand_started`, `turn_action`, `hand_finished`, and `ui_event` (`disabled_control_click`, `invalid_bet_input`, `confirm_allin_cancelled`, `shot_clock_timeout`, `deck_style`, `hotkeys_enabled`, `confirm_allin_modal`) with UTC timestamps (`timestamp`, `ts_ms`) and per-session grounding-gap counters.
- **Post-Hand Dealt Hole Cards with `[Hidden]` Muck Annotations:** In on-disk `hand_finished` records (`logs/sessions/<session_id>.jsonl`), every dealt player's actual `cards` are logged alongside `observable` / `mucked` booleans and `display` (`"[Qh Qd]"` when observable vs `"[7c 2d] [Hidden]"` when mucked / folded / won without showdown), plus `contested_pot`, `won_amounts`, and `uncalled_returns`.
- **POMDP-Filtered Browser Hand-History Export & Freezeout Winner Modal:** Client-facing `GET /api/sessions/{session_id}/hand_history?format=txt|json` (`X-Seat-Token`, wired to the **Download Full Hand History** button in `#winner-modal`) remains strictly POMDP-filtered so unrevealed opponent cards stay `[Hidden]` without leaking mucked holdings over client tokens.
- **Single-Pass Bot Decision Caching:** `PokerSession` caches each bot's evaluated HUD/action tuple in `_evaluate_bot_turn_locked` / `_pending_spectator_decision` before stepping, **halving live `SymbolicLLMAgent` API calls** (preventing duplicate LLM inference between Spectator HUD pre-display and turn execution).

### Next-Iteration Upgrade Path

1. **Indexed SQLite Analytics Store:** Optionally mirror `logs/sessions/<session_id>.jsonl` into an indexed SQLite store (`logs/hands.db` indexed on `(session_id, hand_number, event_type)`) for cross-session aggregate queries at multi-thousand-session scale.
2. **External Solver Export Adapter:** Add an admin-only converter from `logs/sessions/<session_id>.jsonl` to canonical **PokerStars-format `.txt`** hand histories for direct import into external GTO tools (PioSolver / GTO+ / PokerTracker).
