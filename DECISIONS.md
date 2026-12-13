# Architecture Decisions & System Design Deep-Dive — PokerGuac v2

**Companion Implementation Plan:** [`PLAN.md`](./PLAN.md)  
**Purpose:** Records *what* architectural decisions were made for PokerGuac v2, *why* alternatives were rejected, and *how the underlying OS, Linux memory/networking, sandboxing, and ML systems primitives work under the hood* (written double-duty as a system design study reference).

---

## Table of Contents

1. [ADR-01: Replacing Desktop `arcade` (OpenGL) with a Server-Authoritative FastAPI + Web UI](#adr-01-replacing-desktop-arcade-opengl-with-a-server-authoritative-fastapi--web-ui)
2. [ADR-02: 3-Tier Engine Execution Topology (Latency vs. Trust Boundary Tradeoff)](#adr-02-3-tier-engine-execution-topology-latency-vs-trust-boundary-tradeoff)
3. [ADR-03: Native Conda for RL Training & Linux `/dev/shm` Shared Memory Mechanics (PyTorch & Docker)](#adr-03-native-conda-for-rl-training--linux-devshm-shared-memory-mechanics-pytorch--docker)
4. [ADR-04: Out-of-Sandbox Authoritative Game Server for Computer-Use Benchmarks (Anti-Cheat Security)](#adr-04-out-of-sandbox-authoritative-game-server-for-computer-use-benchmarks-anti-cheat-security)
5. [ADR-05: Four "Container-Ready" Rules in Phase 4 (`0.0.0.0`, Offline Determinism, Capability Tokens)](#adr-05-four-container-ready-rules-in-phase-4-0000-offline-determinism-capability-tokens)
6. [ADR-06: Clean-Room Integer Core Engine & Dual Action Interface (Discrete Buckets + Raw Chip Raises)](#adr-06-clean-room-integer-core-engine--dual-action-interface-discrete-buckets--raw-chip-raises)
7. [ADR-07: Universal 9-Seat Ego-Centric Observation Tensor (2-Max, 6-Max & 9-Max Shape Invariance)](#adr-07-universal-9-seat-ego-centric-observation-tensor-2-max-6-max--9-max-shape-invariance)
8. [ADR-08: Masked League Self-Play PPO, Zero-Sum Payoffs & Rotational Duplicate Dealing](#adr-08-masked-league-self-play-ppo-zero-sum-payoffs--rotational-duplicate-dealing)
9. [ADR-09: Paired Symbolic vs. Visual Evaluation (Isolating the Visual-Motor Grounding Gap)](#adr-09-paired-symbolic-vs-visual-evaluation-isolating-the-visual-motor-grounding-gap)
10. [ADR-10: Tournament-Ready Single-Table Core, Universal Variable-Stack Policy & Lightning + Comet Registry](#adr-10-tournament-ready-single-table-core-universal-variable-stack-policy--lightning--comet-registry)

---

## ADR-01: Replacing Desktop `arcade` (OpenGL) with a Server-Authoritative FastAPI + Web UI

### Context
`PokerGuac` v1 coupled its poker table directly to `arcade==2.6.17` (a desktop OpenGL 3.3+ game library). On headless Linux servers and WSL2, OpenGL window creation requires X11/WSLg GPU passthrough or slow CPU software rasterization (`PYOPENGL_PLATFORM=osmesa`). Meanwhile, our long-term goal includes scaling into a **Multimodal Computer-Use / OSWorld-style benchmark** where an agent views a screen and interacts purely via mouse and keyboard.

### Decision
Remove `arcade` completely. Build a **FastAPI + WebSocket/REST backend (`pokerguac/app/`)** serving a self-contained **HTML/CSS/JS Poker Client** that reuses `assets/poker_deck/*.png`.

### Why Alternatives Were Rejected
- **Keep `arcade` Desktop App:** Fragile on headless Linux/WSL2; couples game state to rendering loop (`on_update` / `on_key_press`); lacks native text inputs/sliders/DOM accessibility; harder to isolate hidden opponent cards from the client process.
- **Terminal TUI (`textual` / `rich`):** Fast to build, but fails the **Visual Computer-Use** goal (no continuous bet sliders, spatial 9-seat card perception, or realistic desktop GUI mouse workflows).

### System Design Takeaway
> **Decouple Presentation from Authoritative State:** Treating the UI as an untrusted thin client over a network protocol (`HTTP/WebSocket`) lets one backend serve three consumers without code duplication: (1) a human on a laptop browser, (2) headless Playwright in CI, and (3) Chromium inside an OSWorld virtual desktop.

---

## ADR-02: 3-Tier Engine Execution Topology (Latency vs. Trust Boundary Tradeoff)

### Context
We asked: *"Should the poker engine always run inside a separate sandbox environment?"*  
In systems engineering, **every trust boundary costs latency and serialization bandwidth**:

| Boundary Type | Typical Step Overhead | Max Poker Steps / Sec | Trust Isolation |
| :--- | :---: | :---: | :--- |
| **In-Process Function Call** (Python/NumPy) | `~0.1 – 2 µs` | **50,000 – 150,000+** | None (shared heap memory) |
| **Local IPC / UNIX Socket / Pipe** | `~30 – 150 µs` | **5,000 – 20,000** | Process-level memory isolation |
| **HTTP / WebSocket across Docker Bridge** | `~500 – 2,000 µs` | **500 – 2,000** | Network + Container namespace isolation |
| **Screenshot Capture + Mouse/KB X11 Loop** | `~20 – 100 ms` | **10 – 50** | Full visual computer-use isolation |

If RL training (`10^7` steps) ran across an HTTP/Docker sandbox boundary, a **3-minute** native training run would balloon into **5+ hours** of pure RPC overhead. Conversely, if a Computer-Use agent ran in-process with the engine, there would be zero anti-cheat isolation.

### Decision
Keep `pokerguac/core` as a **pure, side-effect-free library** and deploy it across three execution tiers matched to the workload:
1. **Tier 1 — In-Process (`Phases 2–3` RL Training):** `PokerEngine` runs inside `Gymnasium` `AsyncVectorEnv` worker processes.
2. **Tier 2 — Separate Authoritative Server Process (`Phase 4` Web App):** `PokerEngine` runs in FastAPI; browser clients connect over HTTP/WebSocket.
3. **Tier 3 — Out-of-Sandbox Host/Sibling Container (`Phase 5` Computer-Use Eval):** `PokerEngine` runs *outside* the VLM agent's desktop container.

### System Design Takeaway
> **Separate Domain Logic from Transport/Deployment:** Never bake RPC or container assumptions into core simulation logic. Keep the core synchronous and pure in-memory, then wrap it in thin adapters (in-memory Gym wrapper for high-QPS training; network server wrapper for untrusted clients).

---

## ADR-03: Native Conda for RL Training & Linux `/dev/shm` Shared Memory Mechanics (PyTorch & Docker)

### Context
Why did we decide to run Phases 0–4 natively in the `poker` conda environment and defer Docker/Xvfb containerization to Phase 5 (rather than running PyTorch RL training and headless browsers inside default Docker containers from Day 1)? One major systems reason is **POSIX Shared Memory (`/dev/shm`)**.

### Under the Hood: What `/dev/shm` Is and Why RL + Browsers Crash Without It

```text
┌──────────────────────┐                     ┌──────────────────────┐
│ RL Worker Process 1  │                     │ Main Learner Process │
│ (Env Rollout Step)   │                     │ (PyTorch PPO Batch)  │
└──────────┬───────────┘                     └──────────▲───────────┘
           │ 1. Writes float32 obs directly             │ 3. Zero-copy read via
           ▼    into RAM-backed mmap page               │    mapped virtual addr
    ┌──────────────────────────────────────────────────────────┐
    │      Linux /dev/shm (tmpfs — RAM-backed filesystem)      │
    └───────────────────────────┬──────────────────────────────┘
                                │ 2. Sends tiny file descriptor (SCM_RIGHTS)
                                └────► over UNIX domain socket (no data copy!)
```

1. **Why `pickle` over Pipes Is Too Slow for Parallel RL & DataLoaders:**
   - In Python `multiprocessing`, sending a NumPy array or PyTorch tensor over a standard `Pipe` or `Queue` serializes the entire buffer (`pickle`), copies it into kernel pipe buffers, and deserializes it in the parent process—wasting CPU and memory bandwidth.
2. **How Zero-Copy Shared Memory Works in PyTorch & Gymnasium `AsyncVectorEnv`:**
   - Both `torch.multiprocessing` and `gymnasium.vector.AsyncVectorEnv(..., shared_memory=True)` allocate tensors inside **`/dev/shm`**, which on Linux is a **`tmpfs` mount living directly in RAM** (no disk I/O).
   - Worker processes write observations into their slice of the shared `mmap` buffer, and only send a tiny synchronization signal (or file descriptor via UNIX socket `SCM_RIGHTS`) to the learner process. The learner reads the batch with **zero memory copies**.
3. **Why Chromium / Playwright Also Depends on `/dev/shm`:**
   - Modern browsers use multi-process sandboxing (separate Browser, Renderer, and GPU/Compositor processes). To display a `1280x800` frame quickly, the Renderer draws raster tiles into `/dev/shm` shared memory buffers so the Compositor can assemble the screen without copying megabytes of pixels over IPC.
4. **The Classic Docker 64 MB Trap (`SIGBUS` / `Bus error`):**
   - On a native Linux/WSL2 host, `/dev/shm` defaults to **50% of physical RAM** (gigabytes of headroom).
   - **Inside Docker, `/dev/shm` defaults to just `64 MB`!**
   - When PyTorch `DataLoader` / `AsyncVectorEnv` workers or headless Chromium exceed `64 MB` in `/dev/shm`, `mmap` page allocations fail mid-access and the Linux kernel kills the process with **`SIGBUS` (`Bus error — core dumped`)** or `RuntimeError: unable to write to file </torch_*>`.
5. **How We Handle It Across Phases:**
   - **Phases 0–4 (Native WSL2 Conda):** Uses the host's multi-GB `/dev/shm` natively—fast `AsyncVectorEnv` rollouts with zero container friction.
   - **Phase 5 (`docker-compose.yml`):** Explicitly sets `shm_size: '2gb'` (equivalent to `docker run --shm-size=2g`) on the `agent-sandbox` Chromium/Xvfb container (and any containerized RL worker), preventing `SIGBUS` crashes cleanly without degrading Chromium into slow disk-backed `/tmp` mode (`--disable-dev-shm-usage`).

### System Design Takeaway
> **Know Your IPC & Container Defaults:** Whenever you scale ML workloads (PyTorch workers) or browsers (Chromium/Playwright) across processes inside containers, remember zero-copy IPC relies on `tmpfs` (`/dev/shm`), and Docker caps `/dev/shm` at `64 MB` by default—always size `shm_size` explicitly for tensor/pixel buffers.

---

## ADR-04: Out-of-Sandbox Authoritative Game Server for Computer-Use Benchmarks (Anti-Cheat Security)

### Context
In many AI agent benchmarks (coding, web, OSWorld), the target application, evaluation database, and the AI agent (equipped with both GUI control and a `bash` terminal) all run inside **the same VM or container**. Capable frontier models have repeatedly been caught "reward hacking" single-container benchmarks—e.g., running `ps aux`, reading `/proc/<pid>/mem`, inspecting SQLite files, or reading git history to see ground-truth answers.

In Imperfect-Information Poker (**POMDP**), the secret state is **opponent hole cards and the remaining shuffled deck**.

### Decision
Enforce **Physical State Absence** via a split two-node topology:
- **Node A (`poker-server` — Trusted Authority):** Holds `PokerEngine`, PRNG seed, remaining deck, opponent RL policy weights, and Duplicate-Deal scoring.
- **Node B (`agent-sandbox` — Untrusted Desktop):** Runs Xvfb (`1280x800`) + Chromium + the Computer-Use agent's mouse/keyboard/`bash` loop. Holds **zero** game logic or secrets.

### Under the Hood: Linux Network Isolation in `docker-compose`

```text
┌─────────────────────────────────────────────────────────────────────────┐
│               Docker Bridge Network (internal: true)                    │
│        (Linux Network Namespaces + veth pairs; NO NAT/Internet)         │
│                                                                         │
│  ┌──────────────────────────────┐     ┌──────────────────────────────┐  │
│  │ Container 1: poker-server    │     │ Container 2: agent-sandbox   │  │
│  │ - Own PID / FS / Net NS      │     │ - Own PID / FS / Net NS      │  │
│  │ - Deck, Seeds, RL Checkpoints│◀───▶│ - Xvfb :99 + Chromium        │  │
│  │ - Exposes ONLY TCP :8000     │HTTP │ - Only holds seat_token      │  │
│  └──────────────▲───────────────┘     └──────────────▲───────────────┘  │
└─────────────────┼────────────────────────────────────┼──────────────────┘
                  │ X-Admin-Token                      │ Screenshot +
                  │ (Seed / Score)                     │ Mouse/KB API
          ┌───────┴────────────────────────────────────┴───────┐
          │        Benchmark Harness / Evaluator (Host)        │
          └────────────────────────────────────────────────────┘
```

1. **Separate Linux Namespaces (`pid`, `mnt`, `net`, `ipc`):**
   - `agent-sandbox` has its own process tree (`PID` namespace) and root filesystem (`mnt` namespace). Running `ps`, `ls`, or `grep` as `root` inside `agent-sandbox` cannot see `poker-server`'s memory, Python objects, or `.pt` model files.
2. **Offline Bridge Network (`internal: true`):**
   - Docker creates an isolated virtual Ethernet (`veth`) bridge between `poker-server` and `agent-sandbox` with **no default gateway / NAT rule to the public internet**. The evaluated agent cannot call external poker solver APIs or exfiltrate data.
3. **Wire-Level POMDP Filtering:**
   - Even if the agent opens Chrome DevTools or runs `tcpdump` / `curl` inside `agent-sandbox`, every JSON frame sent by `poker-server` to that `seat_token` has already stripped opponent hole cards (`hole_cards: null`) until a legal showdown occurs. **You cannot steal data that never crosses the network.**

### System Design Takeaway
> **Physical Absence Beats Permission Hardening:** When sandboxing untrusted code or frontier AI agents with shell access, never rely on `chmod` or obfuscation inside the same OS namespace to hide ground truth. Move authoritative state across a network boundary and filter secrets before serialization.

---

## ADR-05: Four "Container-Ready" Rules in Phase 4 (`0.0.0.0`, Offline Determinism, Capability Tokens)

### Context
We want fast local development in Phase 4 without building Docker images yet, while guaranteeing zero refactoring when adding `docker-compose` in Phase 5.

### Decision & Systems Mechanics

1. **Rule 1 — Bind `0.0.0.0` (Env-Configurable) + Relative Browser URLs:**
   - *Mechanics:* Inside a container's Linux network namespace, `127.0.0.1` (`lo`) loops back *only* to that container itself—sibling containers connecting to `poker-server:8000` arrive on the virtual `eth0` interface and will get `Connection refused` if Uvicorn bound to `127.0.0.1`. Binding `POKERGUAC_HOST=0.0.0.0` in containers (defaulting to `127.0.0.1` or `0.0.0.0` via env var) and using relative paths (`/api/...`, `ws://${window.location.host}/ws/...`) in JS works across both `localhost:8000` and `http://poker-server:8000`.
2. **Rule 2 — 100% Offline Static Assets & Bundled Fonts:**
   - *Mechanics:* On an `internal: true` offline Docker network, external `<link href="https://fonts.googleapis.com/...">` requests either stall rendering on DNS timeouts or fall back to different system fonts, shifting button text coordinates and breaking pixel-level VLM reproducibility. Bundling all card PNGs, CSS/JS, and fonts locally guarantees fast offline startup and **pixel-deterministic `1280x800` screenshots**.
3. **Rule 3 — Capability Token Split (`seat_token` vs. `admin_token`):**
   - *Mechanics:* Applies **Capability-Based Security** (least privilege). `seat_token` grants access *only* to `GET /api/sessions/{id}/view` (POMDP-filtered) and `POST /api/sessions/{id}/act` (validated turn actions). `admin_token` (held only by the external harness) gates `POST /api/admin/sessions` (seed injection, bot assignment) and `GET /api/admin/sessions/{id}/ground_truth`.
4. **Rule 4 — Stateless App + Env-Mounted Directories (`POKERGUAC_CHECKPOINT_DIR`, `POKERGUAC_LOG_DIR`):**
   - *Mechanics:* Keeps container filesystems ephemeral/immutable; checkpoints mount read-only (`:ro`) and JSONL telemetry mounts append/write on the host.

### System Design Takeaway
> **12-Factor Container Readiness:** An application is container-ready before writing a single `Dockerfile` if network interfaces, storage paths, auth capabilities, and static assets make zero assumptions about sharing `localhost` or having public internet egress.

---

## ADR-06: Clean-Room Integer Core Engine & Dual Action Interface (Discrete Buckets + Raw Chip Raises)

### Context
`PokerGuac` v1 stored chip stacks and bets as `float`, evaluated hands via ~500 lines of Python object sorting (`rules.py`, ~100 hands/s, with 4 verified ranking bugs), and let agents return arbitrary floats.

### Decision
1. **Clean-Room `pokerguac/core/` with Integer Chips & Integer Cards (`0..51`):**
   - Represent all chip values as exact Python/NumPy `int` (e.g., `SB=50, BB=100, starting_stack=10,000` chips = `100 BB`). Odd chips in split pots follow the standard casino rule (awarded clockwise starting first active seat left of the Button), preserving $\sum \text{stacks}_{\text{end}} == \sum \text{stacks}_{\text{start}}$ with **zero tolerance**.
   - Encode cards as integers `0..51` (`rank = card // 4`, `suit = card % 4`) with a precomputed lookup-table 7-card evaluator (`O(1)` table lookups per hand, 50k–100k+ hands/s).
2. **Dual Action Interface on the Same State Machine:**
   - **Abstracted Discrete Actions (`Discrete(6)`):** Maps `[FOLD, CHECK_CALL, BET_33_POT, BET_75_POT, BET_POT, ALL_IN]` to exact legal integer chip targets for RL policies.
   - **Raw Chip Action (`RaiseTo(chips: int)`):** Accepts any legal integer chip raise (`min_raise_to <= chips <= max_commit`) from human or Computer-Use GUI sliders / keyboard text inputs.
   - **Off-Tree Action Translation:** Because action history in the observation tensor encodes continuous normalized bet deltas (`bet_delta_bb / 100`), an RL bot seamlessly observes and responds to an off-tree human/VLM bet (like `42%` pot) without crashing or requiring brittle pseudo-harmonic action snapping in v1.

### System Design Takeaway
> **Exactness in Financial / Game Ledgers:** Never use IEEE-754 floats for conserved quantities (currency or poker chips); always compute in integer atomic units (cents / minimum chip denominations) with deterministic remainder rules.

---

## ADR-07: Universal 9-Seat Ego-Centric Observation Tensor (2-Max, 6-Max & 9-Max Shape Invariance)

### Context
The framework must support **Heads-Up (`2` players), 6-Max (`6` players), and Full-Ring (`9` players)**. If observation size were `130 + 3N`, a neural network trained on 6-Max (`input_dim = 148`) could not even run forward passes on Heads-Up (`136`) or 9-Max (`157`), nor could seats have consistent semantic meaning when seat `0` moves relative to the player.

### Decision
Use a **Fixed-Size (`268`-dim) Ego-Centric 9-Seat Padded Representation**:
- Always allocate `MAX_SEATS = 9` seat slots.
- **Cyclically rotate** seat features so `slot 0` is always the acting player ("ego") and `slots 1..8` proceed clockwise around the table.
- Include explicit `[is_occupied, is_in_hand, is_all_in, is_button, is_sb, is_bb]` flags per slot plus `num_active_players / 9.0`.

### Why This Works Well
- **Rotational Symmetry Invariance:** Sitting in Physical Seat 2 with the Button on Seat 1 produces the *exact same tensor* as sitting in Physical Seat 7 with the Button on Seat 6—cutting sample complexity by up to $9\times$.
- **Universal Architecture & Multi-Size Training:** One `ActorCritic` architecture (and even one universal policy trained across mixed 2p/6p/9p tables) runs unchanged across every table format and survives players busting out mid-session.

### System Design Takeaway
> **Exploit Domain Symmetries in Feature Engineering:** Canonicalizing inputs relative to the acting agent (ego-centric coordinates in robotics/autonomous driving, relative seat rotation in card games) gives free generalization and fixed tensor shapes.

---

## ADR-08: Masked League Self-Play PPO, Zero-Sum Payoffs & Rotational Duplicate Dealing

### Context
Multi-agent poker introduces three classic RL pitfalls:
1. **Illegal moves** waste rollout samples or collapse policies if penalized with arbitrary negative rewards (`-10`).
2. **Naive self-play** (playing only the latest policy $t$ against itself) enters **intransitive cycles** ($A \succ B \succ C \succ A$) and forgets how to punish weak/loose opponents.
3. **High stochastic card variance** (`~80–100 bb / 100 hands` standard deviation in NLHE) drowns out true skill gains over short evaluation runs.

### Decisions
1. **Strict Logit Action Masking (`-1e9` pre-softmax) + Zero-Sum Terminal Rewards:**
   - Setting illegal action logits to `-1e9` sets $\pi_\theta(a_{\text{illegal}}|s) \approx 0$ and ensures $\nabla_\theta \log \pi_\theta(a|s)$ is computed cleanly over only legal actions—no fake penalty rewards that distort game-theoretic EV.
   - Rewards are strictly terminal zero-sum net `bb` ($\sum_i R_i = 0$), preserving Nash Equilibrium invariance.
2. **70 / 20 / 10 League Opponent Pool:**
   - `70%` latest self-play (pushes frontier skill), `20%` sampled historical checkpoints (prevents policy cycling & forgetting), `10%` fixed heuristic anchors (`CallingStation`, `TAG`, `LAG` — prevents cooperative blind-chopping conventions).
3. **$N$-Seat Rotational Duplicate Dealing:**
   - For an $N$-player evaluation match, every random deck seed $D$ is played $N$ times while rotating the candidate bot through all $N$ seats (`0 .. N-1`) against the same opponent lineup. If Seat 0 gets dealt `AA` vs Seat 1's `KK` on seed $D$, every bot experiences *both* sides of that cooler across the $N$ rotations, slashing variance dramatically.

### System Design Takeaway
> **Variance Reduction Is Compute Multiplication:** In noisy stochastic simulations (finance, A/B testing, imperfect-info games), paired/antithetic sampling (Duplicate Dealing) reduces required evaluation samples by $5\text{–}20\times$ for the same confidence interval width.

---

## ADR-09: Paired Symbolic vs. Visual Evaluation (Isolating the Visual-Motor Grounding Gap)

### Context
When a VLM Computer-Use agent loses money playing GUI poker in OSWorld, a single win-rate number (`-45 bb/100`) cannot tell you *why*: Does the model not understand poker pot odds, did it misread `8♣` as `8♠`, or did it fail to focus the bet input box before typing?

### Decision
Design the evaluation harness and server telemetry around **Paired Seed Cross-Modality Benchmarking**:
1. Run the model on Duplicate-Deal seed set $\mathcal{D}$ against Opponent Tier $T_k$ via **Symbolic Tool/JSON Mode** $\rightarrow$ yields $\text{EV}_{\text{symbolic}}$.
2. Run the *same* model on the *exact same* seed set $\mathcal{D}$ and Opponent Tier $T_k$ via **Visual Computer-Use Mode** (`1280x800` screenshots + mouse/keyboard only) $\rightarrow$ yields $\text{EV}_{\text{visual}}$.
3. Server-side `telemetry.py` correlates UI actions with authoritative table state to decompose the **Visual-Motor Grounding Gap**:
   $$\Delta_{\text{grounding}} = \text{EV}_{\text{symbolic}} - \text{EV}_{\text{visual}}$$
   into concrete error buckets: timeout auto-folds, disabled/illegal control clicks, bet-input formatting errors, and divergent valid actions on visually confusable boards (e.g., 2-color vs. 4-color deck ablations).

### System Design Takeaway
> **Diagnostic Benchmarks Beat Leaderboard Numbers:** In AI evaluation system design, pairing an embodied/visual interface with an identical symbolic oracle on matched seeds lets you isolate perception-and-control error from reasoning error with mathematical precision.

---

## ADR-10: Tournament-Ready Single-Table Core, Universal Variable-Stack Policy & Lightning + Comet Registry

### Context
Beyond single-table cash games, PokerGuac aims to host **Multi-Table Poker Tournaments (`TournamentManager`, Phase 5)** with shuffled seating, escalating blinds, automatic $\pm 1$ table rebalancing/breaking down to a Final Table, and mixed human + bot entrants—while keeping Phases 0–4 laser-focused on shipping one rock-solid table, RL bots, and Web App first.

### Decisions & Under-the-Hood Mechanics
1. **Orthogonal Single-Table Engine Hooks (`seat_player`, `unseat_player`, `set_blinds`):**
   - Multi-Table Tournament orchestration is strictly a **hand-boundary control plane** above $M$ independent `PokerEngine` instances. Exposing dynamic seat transfers (`unseat_player(seat) -> exact_int_stack` on donor table $\rightarrow$ `seat_player(seat, player_id, stack)` on recipient table) and dynamic blind updates (`set_blinds(sb, bb, ante)`) in Phase 1 means Phase 5 `TournamentManager` requires **zero modifications** to core hand logic.
2. **One Universal Multi-Table PPO Policy (`2–9` Seats) with Balanced Workers & Variable Stack Depths (`10–250 BB`):**
   - In a tournament, tables shrink continuously (`9 → 8 → ... → 2` Heads-Up at the Final Table) and effective stacks drop from `100+ BB` to `10–20 BB` push/fold regimes as blinds escalate.
   - Because a 9-Max hand generates ~3–4× more player transitions per hand than Heads-Up, we balance parallel rollout workers across seat counts (`2p, 6p, 9p`, plus mixed `3–8p`) and randomize training stack depths across `10–250 BB` so a single universal network plays every stage of a tournament competently.
3. **On-Policy RL in PyTorch Lightning + Comet Model Registry (`project="poker"`):**
   - Unlike static supervised datasets, on-policy PPO requires fresh rollouts from the current policy every iteration. Wrapping vectorized CPU environment collection inside an `IterableDataset` feeding `PokerPPOLightningModule` on CUDA (`RTX 3090 Ti`) preserves clean Lightning separation of hardware/logging (`CometLogger(project_name="poker")`) from PPO math.
   - Model `.pt`/`.ckpt` files stay **git-ignored** (`checkpoints/`), while `pokerguac/agents/registry.py` implements a 3-tier artifact resolution chain: **Local Cache $\rightarrow$ Comet Registry (`project="poker"`) $\rightarrow$ Public Cloud URL Fallback (`POKERGUAC_MODEL_URL`)**.

### System Design Takeaway
> **Design Clean Control-Plane Seams & Artifact Resolution Chains:** Keep data-plane engines small (one poker hand on one table) with clean boundary hooks so higher-level orchestrators (multi-table tournaments) compose without coupling—and decouple code repos (`git`) from binary ML weights via local-cache-first model registries.

