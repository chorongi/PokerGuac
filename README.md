# PokerGuac v2

Modular **2–9 Player No-Limit Texas Hold'em (NLHE)** Multi-Agent Reinforcement Learning (MARL) framework, server-authoritative Web Poker App, and future-ready Multimodal Computer-Use benchmark.

- **Implementation Plan:** [`PLAN.md`](./PLAN.md)
- **Architecture & System Design Decisions:** [`DECISIONS.md`](./DECISIONS.md)

## Package Architecture

- `pokerguac.core` — Zero-GUI, exact-integer NLHE state machine (`2–9` seats: Heads-Up, 6-Max, 9-Max), self-contained 7-card lookup hand evaluator, multi-way side-pot solver, discrete RL bet buckets + raw chip raises, and hand-boundary tournament hooks.
- `pokerguac.envs` — Standardized PettingZoo `AECEnv` and `Gymnasium` environments using a universal `268`-dim 9-seat ego-centric POMDP observation tensor and dynamic boolean `action_mask`, plus Leduc sanity-check env and visual computer-use protocol contract (`envs.visual`).
- `pokerguac.agents` — Heuristic baselines (`RandomLegal`, `CallingStation`, `TAG`, `LAG`), PyTorch Masked Actor-Critic, Universal Multi-Table Self-Play PPO via **PyTorch Lightning + Comet (`project="poker"`)**, and Comet-first `CheckpointRegistry`.
- `pokerguac.eval` — Zero-sum/mask/determinism invariant gates and $N$-seat rotational Duplicate-Deal evaluation (`bb/100 ± 95% CI`).
- `pokerguac.app` — Offline-capable, container-ready FastAPI + Browser Poker UI (`Play vs. Bot`, `Spectator + Policy HUD`, and `1280x800 Benchmark Mode`).

## Quick Test

```bash
conda activate poker
pytest
```
