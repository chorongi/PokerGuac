# PokerGuac Agents: Algorithms, Mathematics, POMDP Contract & Benchmarks

This directory (`pokerguac/agents/`) implements every decision-making agent, reinforcement learning trainer, game-theoretic solver, and checkpoint artifact loader in **PokerGuac v2**. Every agent—whether heuristic, Monte Carlo, tabular CFR, Deep CFR, PPO, or LLM—interacts with environments through the same strict Partial-Observable Markov Decision Process (POMDP) interface.

---

## Table of Contents

1. [Unified `AgentPolicy` & Strict 268-Dim POMDP Contract](#1-unified-agentpolicy--strict-268-dim-pomdp-contract)
2. [Heuristic Archetype Matrix (`RandomLegal`, `CallingStation`, `Nit`, `TAG`, `LAG`)](#2-heuristic-archetype-matrix)
3. [`EquityPotOddsAgent` (Multi-Way Monte Carlo Showdown Equity)](#3-equitypotoddsagent-multi-way-monte-carlo-showdown-equity)
4. [`TabularDCFRSolver` (Exact Leduc DCFR / CFR+ & `NashConv` Exploitability)](#4-tabulardcfrsolver-exact-leduc-dcfr--cfr--nashconv-exploitability)
5. [`DeepCFR` (External-Sampling MCCFR, Reservoir Buffers & Strategy Distillation)](#5-deepcfr-external-sampling-mccfr-reservoir-buffers--strategy-distillation)
6. [`UniversalPPO` (Masked Actor-Critic, Episodic GAE & 70/20/10 League Self-Play)](#6-universalppo-masked-actor-critic-episodic-gae--702010-league-self-play)
7. [`SymbolicLLMAgent` & Paired Grounding-Gap Attribution (`ADR-09`)](#7-symbolicllmagent--paired-grounding-gap-attribution-adr-09)
8. [Verified Benchmark Tables](#8-verified-benchmark-tables)
9. [CLI Reference (`pokerguac-train` & `pokerguac-eval`)](#9-cli-reference-pokerguac-train--pokerguac-eval)

---

## 1. Unified `AgentPolicy` & Strict 268-Dim POMDP Contract

**Source:** [`base.py`](./base.py), [`../envs/encoder.py`](../envs/encoder.py)

### `AgentPolicy` Interface

Every bot inherits from the abstract base class `AgentPolicy` and receives **only** `obs_dict = {"observation": np.ndarray, "action_mask": np.ndarray}`—never a `PokerEngine` reference or hidden opponent cards:

| Method | Signature | Contract |
| :--- | :--- | :--- |
| `name` | `@property -> str` | Human-readable label for eval tables and Spectator HUD |
| `reset()` | `-> None` | Resets any per-hand state between hands |
| `action_probs(obs_dict)` | `-> float32[A]` | Legal probability distribution (`sum == 1.0`, `probs[~mask] == 0.0`) |
| `value_estimate(obs_dict)` | `-> float \| None` | Optional state value estimate $V(s)$ in BB (neural critic agents) |
| `act(obs_dict, rng, deterministic)` | `-> int` | Samples from `action_probs` (or `argmax` when `deterministic=True`) |

### `sanitize_action_probs(probs, action_mask)`

To guarantee that no numerical instability, `NaN`/`Inf`, negative score, or illegal probability mass can ever leak out of an agent:

$$
\tilde{p}_a = \begin{cases}
\max(p_a, 0) & \text{if } m_a = 1 \text{ and } p_a \text{ is finite} \\
0 & \text{otherwise}
\end{cases},
\qquad
\pi(a \mid o) = \begin{cases}
\dfrac{\tilde{p}_a}{\sum_{b=0}^{A-1} \tilde{p}_b} & \text{if } \sum_{b=0}^{A-1} \tilde{p}_b > 0 \\[8pt]
\dfrac{m_a}{\sum_{b=0}^{A-1} m_b} & \text{otherwise (uniform legal fallback)}
\end{cases}
$$

All computations inside `sanitize_action_probs` run in `float64` before casting to `float32` and renormalizing over `action_mask`.

### Strict 268-Dim NLHE POMDP Observation Schema

For any $N$-seat NLHE table ($2 \le N \le 9$), `encode_observation(engine, observer_seat)` maps the visible state into $\mathbb{R}^{268}$ (with chip amounts normalized by $100 \cdot \text{BB}$, so $1.0 \equiv 100\text{ BB}$):

| Slice | Dim | Feature Block | Exact Contents |
| :--- | :---: | :--- | :--- |
| `[0:52]` | 52 | Private Hole Cards | 1-hot bitmask strictly of observer's 2 private cards |
| `[52:104]` | 52 | Public Board Cards | 1-hot bitmask of revealed Flop / Turn / River cards |
| `[104:108]` | 4 | Street One-Hot | `[PREFLOP, FLOP, TURN, RIVER]` (all zeros at `SHOWDOWN`) |
| `[108:115]` | 7 | Table & Pot Context | `active_players/9`, `total_pot_bb`, `main_pot_bb`, `side_pot_bb`, `cost_to_call_bb`, `min_raise_to_bb`, `pot_odds` |
| `[115:196]` | 81 | Ego-Centric 9-Seat State | $9$ relative seats (`0..8`) $\times$ $9$ features (`occupied`, `in_hand`, `all_in`, `is_btn`, `is_sb`, `is_bb`, `stack_bb`, `street_bet_bb`, `committed_bb`) |
| `[196:268]` | 72 | Sliding Action History | Last $12$ actions (left-padded) $\times$ $6$ features (`rel_seat/8`, `street/3`, `is_fold`, `is_check_call`, `is_bet_raise`, `chip_delta_bb`) |

Discrete 6-action vector (`action_mask` of shape `(6,)`):
`0=FOLD`, `1=CHECK_CALL`, `2=BET_33_POT`, `3=BET_75_POT`, `4=BET_POT`, `5=ALL_IN`.

During optional Centralized Training with Decentralized Execution (`--ctde`), `encode_ctde_critic_obs` appends $8 \times 52 = 416$ opponent hole-card features to form a **684-dim** centralized critic input while the actor continues to consume strictly the **268-dim** POMDP slice.

### Leduc Hold'em 39-Dim Lossless POMDP Contract

For exact game-theoretic verification on 2-player Leduc Hold'em (`../envs/leduc.py`), `LeducHoldemGame` exposes a **lossless 39-dim observation** (`[0:3]` private card rank `J/Q/K`, `[3:6]` board rank, `[6:8]` round, `[8:10]` seat, `[10:15]` normalized pot/bets/call, `[15:39]` $2 \times 4 \times 3$ exact action history) and a **3-action mask** (`0=FOLD`, `1=CHECK_CALL`, `2=BET_RAISE`). `decode_leduc_obs_to_info_state(obs)` recovers the canonical information-set string (e.g. `p0:K|Q|cr/r`) directly from the observation tensor without touching the game object.

---

## 2. Heuristic Archetype Matrix

**Source:** [`heuristics.py`](./heuristics.py)

All five heuristic archetypes decode positional context, effective stack depth, pot odds, and hand strength strictly from the 268-dim POMDP vector.

### Hand Strength Functions

1. **Preflop (`preflop_hand_strength`):** Evaluates the standard **Chen Formula** over rank points (`2=1.0, ..., T=5.0, J=6.0, Q=7.0, K=8.0, A=10.0`), pair doubling ($\max(5, 2s)$ + $0.5$ for `JJ+`), suited bonus ($+2$), gap penalties ($-1, -2, -4, -5$), and low-connector bonus ($+1$), linearly mapped onto $[0, 1]$:
   $$S_{\text{pre}} = \text{clip}\!\left(\frac{\text{Chen}(h_0, h_1) + 1.5}{22.0},\; 0,\; 1\right) \in [0, 1]$$
   where `72o` $\mapsto 0.0$ and `AA` $\mapsto 1.0$.

2. **Postflop (`postflop_hand_strength`):** Maps the exact 7-card lookup rank (`1..7462`) onto category-calibrated intervals `_CATEGORY_BOUNDS` (e.g., High Card `[0.04, 0.24]`, One Pair `[0.27, 0.57]`, Two Pair `[0.61, 0.74]`, Trips `[0.76, 0.84]`, Straight `[0.85, 0.88]`, Flush `[0.89, 0.93]`, Full House `[0.94, 0.97]`, Quads `[0.98, 0.99]`, Straight Flush `[0.995, 1.0]`), discounts board-only pairs (`<= 0.26`), and adds Flop/Turn draw equity bonuses (flush draw $+0.18$/$+0.10$, OESD $+0.15$/$+0.08$, gutshot $+0.07$/$+0.04$).

### Archetype Calibration Matrix

Let $b = \min(\text{players\_behind}, 7)$, $n_{\text{act}}$ be active players in the hand, and $p_{\text{odds}} = \frac{\text{call}}{\text{pot} + \text{call}}$:

| Archetype | Class | 6-Max Calibration | Preflop Open / Limp Rule | Preflop 3-Bet / Defense | Postflop Strategy |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **RandomLegal** | `RandomLegalAgent` | ~80%+ / ~55% | Uniform $\pi(a) = m_a / \sum_j m_j$ | Uniform over legal actions | Uniform over legal actions |
| **CallingStation** | `CallingStationAgent` | ~100% / ~0% | Always `CHECK_CALL` (never raises or folds) | Always calls | Passive check/call station |
| **Nit (Tight-Passive)** | `NitAgent` | ~10% VPIP / ~6.5% PFR | Open $\ge 0.405 + 0.013 b$; Limp $\ge 0.289 + 0.011 b$ | 3-bet $\ge 0.60$; vs 3-bet call $\ge 0.71$, 4-bet $\ge 0.80$ | Fit-or-fold: value bet $\ge 0.64$, zero air bluffs, over-folds to large bets ($< 0.66$) |
| **TAG (Tight-Aggressive)** | `TightAggressiveAgent` | ~22% VPIP / ~18% PFR | Raise-or-fold: Open $\ge 0.238 + 0.020 b$ | 3-bet $\ge 0.47$ ($-0.03$ steal); call $\ge \max(0.37, 0.5 p_{\text{odds}}+0.22) - \text{pos}$ | Value bet $\ge 0.46 + 0.03(n_{\text{act}}-2)$; call $\ge p_{\text{odds}} + 0.14 + \text{mw}$; IP flop stab $\ge 0.36$ |
| **LAG (Loose-Aggressive)** | `LooseAggressiveAgent` | ~35% VPIP / ~28% PFR | Raise-or-fold: Open $\ge 0.140 + 0.018 b$ | 3-bet $\ge 0.38$ ($-0.04$ steal); wide call $\ge \max(0.30, 0.5 p_{\text{odds}}+0.14) - \text{pos}$ | Probe/value $\ge 0.35 + 0.02(n_{\text{act}}-2)$; high-freq c-bet ($n_{\text{act}} \le 3$); semi-bluff raises |

**Complexity:** $O(1)$ time and $O(1)$ memory per decision ($\ll 0.1\text{ ms}$).

---

## 3. `EquityPotOddsAgent` (Multi-Way Monte Carlo Showdown Equity)

**Source:** [`equity.py`](./equity.py)

`EquityPotOddsAgent` is a pure mathematical expected-value baseline combining unbiased multi-way Monte Carlo showdown rollouts with immediate pot-odds and fair-share thresholds.

### Multi-Way Showdown Estimator

Given known cards $K = \{h_0, h_1\} \cup B$ ($|B| \in \{0, 3, 4, 5\}$) and $M = \max(1, n_{\text{active}} - 1)$ active opponents, `estimate_showdown_equity` draws $N$ independent rollouts (`num_rollouts=200` by default) without replacement of $(5 - |B|) + 2M$ cards from the $52 - |K|$ unseen deck cards. On rollout $r$, each player's 7-card score $S_p^{(r)} = \text{evaluate\_7cards}(\cdot)$ is compared against Hero's score $S_{\text{hero}}^{(r)}$:

$$
\hat{E}_N = \frac{1}{N} \sum_{r=1}^{N} \frac{\mathbb{I}\!\left[S_{\text{hero}}^{(r)} = \max_{p} S_p^{(r)}\right]}{\left|\left\{p : S_p^{(r)} = \max_{q} S_q^{(r)}\right\}\right|} \in [0, 1]
$$

Because each rollout's equity outcome $X_r \in [0, 1]$ satisfies $\text{Var}(X_r) \le \frac{1}{4}$ (Popoviciu's inequality), the Monte Carlo standard error is strictly bounded by:

$$
\text{SE}(\hat{E}_N) = \frac{\sigma(X)}{\sqrt{N}} \le \frac{0.5}{\sqrt{N}} \xrightarrow{\;N=200\;} \text{SE} \le 0.0354
$$

To preserve pure stateless `action_probs(obs_dict)` determinism, `EquityPotOddsAgent` hashes the 268-dim observation buffer via `blake2b(obs.tobytes())` to seed the per-observation rollout RNG.

### Pot-Odds & Fair-Share Decision Policy

Let pot odds $p_{\text{call}} = \dfrac{c}{P + c}$ (for cost to call $c$ and total pot $P$), multi-way fair share $f = \dfrac{1}{\max(2, n_{\text{active}})}$, baseline $b = \max(p_{\text{call}}, f)$, and equity edge $\Delta = \hat{E}_N - b$:

- **Facing a bet ($c > 0$):**
  - **Fold** if $\hat{E}_N < p_{\text{call}} - 0.03$ (3% slack for implied odds).
  - **Call** if $p_{\text{call}} - 0.03 \le \hat{E}_N < b + 0.06$.
  - **Value-Raise** if $\Delta \ge 0.06$, allocating $\text{raise\_share} = \text{clip}(0.50 + 1.50(\Delta - 0.06), 0.50, 0.95)$ across legal bet buckets (`BET_33_POT`, `BET_75_POT`, `BET_POT`, `ALL_IN` when $\Delta > 0.22$) and `1 - raise_share` to `CHECK_CALL`.
- **Unopened / Checkable pot ($c = 0$):**
  - **Check** if $\hat{E}_N < f + 0.12$.
  - **Bet** if $\hat{E}_N \ge f + 0.12$, shifting sizing weight from `33%` toward `75%`/`100%` pot as normalized excess $(\hat{E}_N - f - 0.12) / \max(1 - f - 0.12, 0.15)$ increases.

### Complexity & Card-Math vs. Range-Math Limitations

- **Time Complexity:** $O(N \cdot (1 + M))$ fast 7-card lookup evaluations per decision (~1.5–4 ms at $N=200$).
- **Space Complexity:** $O(N \cdot (5 - |B| + 2M))$ temporary permutation matrix.
- **Card-Math vs. Range-Math Limit:** Sampling opponent hands **uniformly** from unseen cards ignores **action-conditioned ranges** (an opponent 3-betting or barreling river has a heavily top-weighted or polarized range, not random `72o`), ignores **fold equity** (zero pure bluffs), and ignores **multi-street implied/reverse-implied odds**. Consequently, `EquityPotOdds` dominates `RandomLegal` and `CallingStation` yet concedes EV to range-aware positional heuristics (`TAG`, `LAG`) in 6-Max.

---

## 4. `TabularDCFRSolver` (Exact Leduc DCFR / CFR+ & `NashConv` Exploitability)

**Source:** [`cfr_tabular.py`](./cfr_tabular.py)

For Leduc Hold'em (`30` ordered private deals with probability $1/30$, `4` Round-1$\to$Round-2 public board cards with probability $1/4$, and `288` canonical information sets), `TabularDCFRSolver` compiles the full extensive-form game tree (`_CompiledLeducTree`) into depth-indexed NumPy edge arrays for exact vectorized tree traversals.

### Counterfactual Regret & Regret Matching

For player $i \in \{0, 1\}$, information set $I$, and action $a \in A(I)$, the counterfactual value under strategy profile $\sigma^t$ is:

$$
v_i^{\sigma^t}(I, a) = \sum_{h \in I} \pi_{-i}^{\sigma^t}(h)\,\pi_c(h) \sum_{z \sqsupseteq ha} \pi^{\sigma^t}(ha, z)\, u_i(z),
\qquad
r_i^t(I, a) = v_i^{\sigma^t}(I, a) - \sum_{b \in A(I)} \sigma^t(I, b)\, v_i^{\sigma^t}(I, b)
$$

Current strategy $\sigma^{t+1}(I, \cdot)$ is computed via **Regret Matching**:

$$
\sigma^{t+1}(I, a) = \begin{cases}
\dfrac{\max(R_i^t(I, a),\, 0)}{\sum_{b \in A(I)} \max(R_i^t(I, b),\, 0)} & \text{if } \sum_{b \in A(I)} \max(R_i^t(I, b),\, 0) > 0 \\[8pt]
\dfrac{1}{|A(I)|} & \text{otherwise}
\end{cases}
$$

### Discounted CFR (`DCFR`) & `CFR+`

After adding instantaneous regret $r_i^t(I, a)$ to cumulative regret $R_i^{t-1}(I, a)$, `TabularDCFRSolver` applies **Brown & Sandholm (AAAI 2019) Discounted CFR** with defaults $(\alpha=1.5,\; \beta=0.0,\; \gamma=2.0)$ and alternating player updates:

$$
R_i^t(I, a) = \begin{cases}
\left(R_i^{t-1}(I, a) + r_i^t(I, a)\right) \cdot \dfrac{t^\alpha}{t^\alpha + 1} & \text{if } R_i^{t-1}(I, a) + r_i^t(I, a) > 0 \\[8pt]
\left(R_i^{t-1}(I, a) + r_i^t(I, a)\right) \cdot \dfrac{t^\beta}{t^\beta + 1} & \text{otherwise}
\end{cases}
$$

$$
S_i^t(I, a) = \left( S_i^{t-1}(I, a) + \pi_c(I)\,\pi_i^{\sigma^t}(I)\, \sigma^t(I, a) \right) \cdot \left(\frac{t}{t + 1}\right)^\gamma,
\qquad
\bar{\sigma}_i^T(I, a) = \frac{S_i^T(I, a)}{\sum_{b \in A(I)} S_i^T(I, b)}
$$

Setting `variant="cfr+"` recovers **CFR+** ($\alpha=\infty, \beta=-\infty, \gamma=1$, i.e. positive regret floor $R_+^t$ and linear strategy weighting); `variant="cfr"` recovers vanilla CFR ($\alpha=\infty, \beta=\infty, \gamma=0$).

### Exact Best-Response & `NashConv` Exploitability

`compute_leduc_exploitability(policy_fn)` evaluates any `AgentPolicy`, dictionary, or callable over all 288 info sets by computing exact bottom-up infoset Best Responses:

$$
\text{BR}_0(\sigma_1) = \max_{\sigma_0'} u_0(\sigma_0', \sigma_1),
\qquad
\text{BR}_1(\sigma_0) = \max_{\sigma_1'} u_1(\sigma_0, \sigma_1')
$$

$$
\text{NashConv}(\sigma) = \text{BR}_0(\sigma_1) + \text{BR}_1(\sigma_0) \ge 0,
\qquad
\text{Exploitability}(\sigma) = \frac{\text{NashConv}(\sigma)}{2}
$$

Because two-player Leduc Hold'em is strictly zero-sum ($u_0 + u_1 = 0$), $\text{NashConv}(\sigma) = 0$ if and only if $\sigma$ is an exact Nash Equilibrium.

**Complexity:** $O(|H|)$ per iteration (~0.61 ms/iter; 1,000 iterations solve Leduc to $\text{Exploitability} = 1.71 \times 10^{-4}$ in **0.61s**), $O(|I| \cdot |A|)$ memory ($288 \times 3$ `float64` arrays).

---

## 5. `DeepCFR` (External-Sampling MCCFR, Reservoir Buffers & Strategy Distillation)

**Source:** [`deep_cfr.py`](./deep_cfr.py)

`DeepCFRTrainer` implements **Brown, Lerer, Gross & Sandholm (ICML 2019)** for both 2-player Leduc Hold'em and universal 2–9 seat NLHE (`268`-dim POMDP) without tabular abstraction.

### 1. External-Sampling MCCFR over `PokerEngine.clone()`

On each outer iteration $t \in \{1, \dots, T\}$, for a sampled hand and designated traverser seat $i$:

- **Traverser Decision Nodes ($p = i$):** Deep-clone the game state (`engine.clone()` / `game.clone()`) across every legal action $a \in \{a : m_a = 1\}$ (up to `max_traverser_depth=4` in NLHE to prevent exponential multi-street blowup, after which it samples $a \sim \sigma_t$), compute action utilities $u(I, a)$ and expected node utility $\bar{u}(I) = \sum_a \sigma_t(I, a)\, u(I, a)$, and store instantaneous regrets:
  $$r_t(I, a) = m_a \cdot \big(u(I, a) - \bar{u}(I)\big) \implies \text{push } (x_I, m_I, t, r_t) \text{ into Advantage Buffer } M_V$$
- **Opponent Decision Nodes ($p \ne i$):** Compute $\sigma_t(I)$ via Regret Matching on the current Advantage Network $V_{\theta_{t-1}}(x_I)$, store the strategy sample $(x_I, m_I, t, \sigma_t)$ into Strategy Buffer $M_\Pi$, and sample **one** action $a \sim \sigma_t(I)$ to advance the trajectory.

### 2. Vitter Algorithm R Reservoir Sampling (`ReservoirBuffer`)

Both $M_V$ and $M_\Pi$ use fixed-capacity (`capacity=200,000`) contiguous NumPy buffers updated via **Vitter's Algorithm R**: when the $k$-th sample arrives ($k \ge C$), draw $j \sim \text{Uniform}\{0, \dots, k\}$; if $j < C$, overwrite slot $j$. Every observed sample across iterations $1 \dots T$ has exact marginal retention probability $\min(1, C / k_{\text{total}})$ in $O(1)$ time per push.

### 3. Linear-CFR $t$-Weighted Advantage Networks & Regret Matching

At the end of iteration $t$, a fresh `AdvantageNetwork` (Residual LayerNorm+SiLU MLP, `hidden_dim=128, num_blocks=2` with $+164$ differentiable card-symmetry and stack-ratio features on NLHE, or `hidden_dim=64, num_blocks=1` on Leduc) is **re-initialized from scratch** (preventing stale gradient momentum across changing regret scales) and trained for `advantage_train_steps` using Linear-CFR iteration weight $w(\tau) = \tau / \bar{\tau}$:

$$
\mathcal{L}_V(\theta_t) = \mathbb{E}_{(x, m, \tau, r) \sim M_V}\!\left[ \frac{\tau}{\bar{\tau}} \cdot \frac{1}{\sum_a m_a} \sum_{a : m_a = 1} \ell\!\left(V_{\theta_t}(x)_a,\; r_a\right) \right]
$$

where $\ell$ is squared error (or Huber loss). At traversal time, `regret_matching(V(x), m)` maps predicted advantages onto $\Delta^{|A|}$ (positive-regret normalization if $\sum_a \max(V_a, 0) > 10^{-8}$, uniform if all legal advantages are equal, or $\arg\max_{a: m_a=1} V_a$ otherwise), backed by a per-iteration observation inference cache (capped at `32,768` entries and cleared after each iteration's network update).

### 4. Strategy Network Distillation (`MaskedActorCritic`)

After all $T$ iterations, `distill_strategy_network` trains a fresh `MaskedActorCritic` actor trunk (`hidden_dim=128, num_blocks=2`) on $M_\Pi$ with Linear-CFR $t$-weighted masked soft cross-entropy:

$$
\mathcal{L}_\Pi(\phi) = \mathbb{E}_{(x, m, \tau, \sigma) \sim M_\Pi}\!\left[ -\frac{\tau}{\bar{\tau}} \sum_{a : m_a = 1} \sigma_a \log \text{softmax}\!\big(\text{mask}(f_\phi(x), m)\big)_a \right]
$$

and packages it into `NeuralPolicyAgent` (`checkpoints/deep_cfr.pt`), ready for CPU/GPU batched inference and the Web App Spectator HUD.

### Complexity & Scaling Note

- **Time Complexity:** $O\!\left(T \cdot K_{\text{trav}} \cdot \bar{b}^{d_{\max}} \cdot C_{\text{step}}\right)$ for traversals plus $O(T \cdot S_{\text{adv}} B + S_\Pi B)$ for SGD updates. Note that traversal calls `AdvantageNetwork` with batch size $1$ per node, making Python tree traversal + single-sample GPU/CPU inference the dominant wall-clock cost (~24–40s per 80 NLHE traversals on CUDA).
- **Space Complexity:** $O\!\big(C_{\text{buf}} (D + 2A)\big)$ for the contiguous reservoir arrays (~235 MB at $C=200,000, D=268, A=6$).

---

## 6. `UniversalPPO` (Masked Actor-Critic, Episodic GAE & 70/20/10 League Self-Play)

**Source:** [`network.py`](./network.py), [`ppo_lightning.py`](./ppo_lightning.py), [`registry.py`](./registry.py)

### Masked Actor-Critic Architecture (`MaskedActorCritic`)

`MaskedActorCritic` decouples separate Residual LayerNorm+SiLU MLP trunks for Actor and Critic (`hidden_dim=256, num_blocks=3` on NLHE; `128, 2` on Leduc). On NLHE (`obs_dim=268`), `_extract_nlhe_card_and_stack_features` appends **164 differentiable strict-POMDP features** (rank counts, pocket pairs, top/second/overpair indicators, flushes/draws, 5-card straight windows, effective stack, log-SPR, raise counts) to form a 432-dim actor input.

Pre-softmax legal action masking fills illegal logits with `-1e9`:

$$
\tilde{z}_a = \begin{cases} z_a & \text{if } m_a = 1 \\ -10^9 & \text{if } m_a = 0 \end{cases},
\qquad
\pi_\theta(a \mid o, m) = \text{softmax}(\tilde{z})_a
$$

so illegal actions receive zero probability and zero policy gradient. Critic predictions are scaled by `value_scale=10.0` (so raw head outputs of $\sim \pm 1$ represent $\pm 10\text{ BB}$) and trained with Smooth L1 loss ($\beta = 5.0$) on NLHE to stay robust against multi-way all-in variance.

### Episodic GAE & Clipped PPO Objective

For each completed hand per learner seat with terminal reward $R_T \in \mathbb{R}$ (in BB, zero intermediate rewards $r_t = 0$ for $t < T-1$):

$$
\delta_t = r_t + \gamma\, V(s_{t+1})\,\mathbb{I}[t < T-1] - V(s_t),
\qquad
\hat{A}_t^{\text{GAE}} = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \delta_{t+l},
\qquad
\hat{R}_t = \hat{A}_t^{\text{GAE}} + V(s_t)
$$

with $\gamma = 1.0$, $\lambda = 0.95$. Minibatch updates minimize the clipped surrogate objective with entropy regularization and **independent actor/critic gradient norm clipping** (`max_grad_norm=0.5`):

$$
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}\!\left[\min\!\left(r_t(\theta)\tilde{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\tilde{A}_t\right)\right] + c_v\, \mathcal{L}_{\text{value}} - c_H\, \mathcal{H}\big(\pi_\theta(\cdot \mid o_t, m_t)\big)
$$

where $r_t(\theta) = \exp(\log \pi_\theta(a_t|o_t) - \log \pi_{\theta_{\text{old}}}(a_t|o_t))$, $\tilde{A}_t$ is batch-normalized advantage, $\epsilon=0.2$, $c_v=0.5$, and $c_H=0.008$.

### 70/20/10 League Self-Play & Multi-Table Curriculum

`VectorizedLeagueRolloutCollector` steps `num_envs=32` parallel `PokerEngine` tables simultaneously with a **single batched GPU/CPU forward pass** per vector step across:

- **Balanced Table Formats:** Round-robin across `(2, 3, 6, 9)` seats (`table_formats`) so Heads-Up, 3-Max, 6-Max, and 9-Max receive equal hand exposure.
- **Stack Regimes:** 50% standard `100 BB` cash stacks and 50% randomized asymmetric `10–250 BB` tournament stacks.
- **70 / 20 / 10 Opponent Mixture:** Per non-hero seat, 70% latest self-play policy, 20% FIFO `LeaguePool` historical snapshots (max 16), and 10% heuristic anchors (`RandomLegal`, `CallingStation`, `Nit`, `TAG`, `LAG`).

### PPO vs. CFR Trade-Offs

| Dimension | `UniversalPPO` (On-Policy MARL) | `DeepCFR` / `TabularDCFR` (Game-Theoretic CFR) |
| :--- | :--- | :--- |
| **Convergence Guarantee** | No universal Nash guarantee in zero-sum imperfect-info games; mitigated via 70/20/10 League Self-Play | Proven $\mathcal{O}(1/\sqrt{T})$ regret bound toward Nash Equilibrium in 2p zero-sum |
| **Rollout Complexity** | **Linear** $O(B \cdot H)$ batched vectorized steps (~550+ steps/sec on GPU) | **Branching** $O(K \cdot \bar{b}^{d_{\max}})$ tree traversals via `clone()` |
| **Multi-Player Scaling (`2–9p`)** | Native via ego-centric 268-dim League Self-Play | Heuristic extension (multi-player CFR has no Nash convergence guarantee) |
| **Compute Efficiency (Same 5m Budget)** | ~200,000+ transitions, strong NLHE exploitability vs weak/mid tiers | Fast convergence on Leduc (288 infosets), needs larger traversal budgets on NLHE |

---

## 7. `SymbolicLLMAgent` & Paired Grounding-Gap Attribution (`ADR-09`)

**Source:** [`llm_agent.py`](./llm_agent.py), [`../../DECISIONS.md`](../../DECISIONS.md)

### Deterministic POMDP Prompt Serialization

`format_symbolic_poker_prompt(obs_dict)` deterministically translates strictly the `(268,)` POMDP vector and `(6,)` `action_mask` into structured text (Street, Hero Hole Cards, Revealed Board Cards, Active Players, Total/Main/Side Pot, Cost to Call, Min Raise To, Pot Odds %, Hero & Effective Stacks, Relative Seat Table, Sliding Action History, and Legal Actions), requesting strictly:

```json
{"action": "<ACTION_NAME>", "reasoning": "<short rationale>"}
```

### Constrained JSON Parsing, Fallbacks & Telemetry

`parse_symbolic_llm_action(response_text, action_mask)` handles raw JSON, markdown-fenced JSON blocks, embedded JSON objects via `json.JSONDecoder.raw_decode`, action aliases (`CHECK`, `CALL`, `33%`, `SHOVE`, integer IDs), and illegal/malformed outputs (falling back deterministically to `CHECK_CALL` if legal, else the first legal action). Every call updates `SymbolicLLMStats` (`calls`, `valid_parses`, `illegal_attempts`, `fallbacks`, `total_latency_ms`).

### Pluggable Backends

- `AnthropicMessagesBackend` (`ANTHROPIC_API_KEY`, stdlib `urllib.request`)
- `OpenAICompatibleBackend` (`OPENAI_API_KEY` / `OPENROUTER_API_KEY`, OpenAI/OpenRouter Chat Completions)
- `OfflineHeuristicLLMBackend` (default zero-dependency offline fallback computing `preflop_hand_strength` / `postflop_hand_strength` + pot odds purely from the serialized text prompt)

### Paired Symbolic-vs-Visual Grounding-Gap Attribution (`ADR-09`)

Because `SymbolicLLMAgent` and the `1280x800` Web App Computer-Use agent (`/?mode=benchmark`) can be evaluated on the **exact same Duplicate-Deal seed set** $\mathcal{D}$ against identical opponents, PokerGuac isolates perception-and-control failures from poker reasoning error:

$$
\Delta_{\text{grounding}} = \text{EV}_{\text{symbolic}}(\mathcal{D}) - \text{EV}_{\text{visual}}(\mathcal{D})
$$

Server-side telemetry (`telemetry.jsonl`) decomposes $\Delta_{\text{grounding}}$ into concrete failure modes (`disabled_control_click`, `invalid_bet_input`, `confirm_allin_cancelled`, `shot_clock_timeout`, and 2-color vs. 4-color deck suit misreads).

---

## 8. Verified Benchmark Tables

### Leduc Hold'em Exact `NashConv` Exploitability Table

Computed via exact 288-infoset Best-Response traversal (`compute_leduc_exploitability`):

| Policy / Solver | Exploitability | `NashConv` ($\text{BR}_0 + \text{BR}_1$) | `BR_P0` | `BR_P1` | `P0 EV` (chips/hand) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UniformRandom` (`LeducRandomLegalAgent`) | `2.373611` | `4.747222` | `+2.087500` | `+2.659722` | `-0.078125` |
| `Masked PPO` (`Leduc`, 40 iters, 32 envs, CUDA) | `0.874277` | `1.748554` | `+0.770823` | `+0.977730` | `-0.187260` |
| `Deep CFR` (`Leduc`, 40 iters, 300 trav/iter) | `0.275309` | `0.550618` | `+0.155629` | `+0.394990` | `-0.123732` |
| `Exact Tabular DCFR` (1,000 iters, 0.61s CPU) | **`0.000171`** | **`0.000342`** | `-0.085447` | `+0.085789` | `-0.085607` |

> **Result Check:** Leduc Hold'em's exact Nash Equilibrium value for Player 0 is `-0.0856` chips/hand; `TabularDCFRSolver` converges to `1.71e-4` exploitability in 0.61 seconds, and `DeepCFR` (40 iters) beats `Masked PPO` (40 iters) by $> 3\times$ lower exploitability (`0.275` vs `0.874`).

### NLHE `2p` Heads-Up Duplicate-Deal Benchmarks (`200` Deals / `400` Hands, `seed=42`)

Evaluated with `evaluate_duplicate_deal(..., num_players=2, num_deals=200, seed=42, sb=50, bb=100, starting_stack=10_000, deterministic_candidate=False)`:
- `DeepCFR`: `checkpoints/deep_cfr.pt` (`9` iters $\times$ `80` traversals = `720` traversals, `336.44s` on RTX 3090 Ti CUDA)
- `UniversalPPO`: `checkpoints/universal_ppo.pt` (`100` iters, `204,800` transitions, ~6 min on RTX 3090 Ti CUDA)
- `EquityPotOdds`: `EquityPotOddsAgent(num_rollouts=200)`

| Candidate | vs `RandomLegal` | vs `CallingStation` | vs `Nit` | vs `TAG` | vs `LAG` | vs `EquityPotOdds` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DeepCFR`** (`720` trav, ~5.6m) | `-11.34 ± 383.17` | `+241.75 ± 494.26` | `+39.73 ± 99.20` | `-141.03 ± 177.36` | `-80.09 ± 194.47` | `-437.15 ± 453.91` |
| **`UniversalPPO`** (`100` iters) | `+299.38 ± 378.93` | `+1092.92 ± 445.44` | `-29.20 ± 139.17` | `-81.77 ± 191.89` | `-98.80 ± 201.68` | `-167.86 ± 353.42` |
| **`EquityPotOdds`** (`N=200`) | `+919.33 ± 465.46` | `+316.62 ± 93.69` | `+0.93 ± 105.91` | `-44.63 ± 208.22` | `+77.08 ± 223.26` | `+0.00 ± 0.00` |

### NLHE `6p` 6-Max Duplicate-Deal Benchmarks (`120` Deals / `720` Hands, `seed=42`)

Evaluated with `evaluate_duplicate_deal(..., num_players=6, num_deals=120, seed=42, sb=50, bb=100, starting_stack=10_000, deterministic_candidate=False)`:

| Candidate | vs `RandomLegal` | vs `CallingStation` | vs `Nit` | vs `TAG` | vs `LAG` | vs `EquityPotOdds` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DeepCFR`** (`720` trav, ~5.6m) | `+800.17 ± 669.72` | `+238.18 ± 736.76` | `-163.51 ± 152.16` | `-418.02 ± 250.30` | `-588.64 ± 342.45` | `-569.42 ± 369.34` |
| **`UniversalPPO`** (`100` iters) | `+446.22 ± 303.42` | `+402.46 ± 579.58` | `-103.59 ± 86.63` | `-114.23 ± 79.63` | `+13.64 ± 97.17` | `-3.43 ± 236.01` |
| **`EquityPotOdds`** (`N=200`) | `+383.90 ± 358.07` | `+1709.01 ± 490.51` | `-30.26 ± 45.03` | `-120.81 ± 100.23` | `-147.11 ± 144.12` | `+0.00 ± 0.00` |

> **Takeaway:** On the identical ~5.6-minute single-GPU budget, `DeepCFR` handles `9` outer iterations (`720` traversals) because branching tree traversal makes single-sample network evaluations the bottleneck—beating `RandomLegal` (`+800.17` in 6-Max) and `CallingStation`/`Nit` in HU, while `UniversalPPO` processes `204,800` vectorized transitions to achieve stronger 6-Max defense against `TAG`/`LAG`/`EquityPotOdds`. `EquityPotOdds` hits exact `+0.00 ± 0.00` mirror symmetry and dominates `CallingStation` (`+1709.01` in 6-Max), while losing to positional `TAG`/`LAG` due to the Card-Math vs. Range-Math gap.

---

## 9. CLI Reference (`pokerguac-train` & `pokerguac-eval`)

### Training (`pokerguac-train`)

```bash
# Universal 2-9 Seat Masked PPO (PyTorch Lightning + Comet)
pokerguac-train --algo ppo --game nlhe --table-formats 2,3,6,9 --iterations 100 --num-envs 32 --steps-per-iter 2048 --device cuda --output checkpoints/universal_ppo.pt

# External-Sampling Deep CFR (NLHE)
pokerguac-train --algo deep_cfr --game nlhe --device cuda --iterations 9 --traversals-per-iter 80 --advantage-steps 250 --strategy-steps 1500 --output checkpoints/deep_cfr.pt

# Exact Tabular DCFR on Leduc Hold'em
pokerguac-train --algo tabular_cfr --game leduc --iterations 1000 --output checkpoints/tabular_cfr_leduc.npz
```

### Evaluation (`pokerguac-eval`)

```bash
# NLHE N-seat rotational Duplicate-Deal benchmark (any agent: ppo, deep_cfr, equity, symbolic_llm, nit, tag, lag, calling_station, random)
pokerguac-eval --agent deep_cfr --checkpoint checkpoints/deep_cfr.pt --opponents random,calling_station,nit,tag,lag,equity --num-players 2,6 --num-deals 100

# Leduc Hold'em Exact NashConv Exploitability
pokerguac-eval --agent tabular_cfr --num-deals 1000 --leduc-exploitability
```
