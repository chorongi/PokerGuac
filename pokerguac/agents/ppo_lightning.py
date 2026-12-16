"""PyTorch Lightning Masked PPO trainer, vectorized multi-table league collector, and Leduc sanity mode."""

from __future__ import annotations

try:
    import comet_ml  # noqa: F401
except ImportError:
    comet_ml = None  # type: ignore[assignment]

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal, NamedTuple

import lightning as L
from lightning.pytorch.loggers import CometLogger
import numpy as np
import torch
from torch.optim import Optimizer
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from pokerguac.agents.base import AgentPolicy
from pokerguac.agents.heuristics import (
    CallingStationAgent,
    LooseAggressiveAgent,
    NitAgent,
    RandomLegalAgent,
    TightAggressiveAgent,
)
from pokerguac.agents.network import MaskedActorCritic, NeuralPolicyAgent
from pokerguac.agents.registry import DEFAULT_COMET_PROJECT, REPO_ROOT
from pokerguac.core.engine import PokerEngine
from pokerguac.core.pots import DEFAULT_ANTE, DEFAULT_BB, DEFAULT_SB
from pokerguac.core.state import MAX_SEATS, MIN_SEATS
from pokerguac.envs.encoder import (
    ACTION_DIM,
    CTDE_OBS_DIM,
    OBS_DIM,
    encode_ctde_critic_obs,
    encode_observation,
)
from pokerguac.envs.leduc import (
    LEDUC_ACTION_DIM,
    LEDUC_NUM_CARDS,
    LEDUC_OBS_DIM,
    LeducAECEnv,
    LeducAction,
    LeducHoldemGame,
)
from pokerguac.eval.duplicate import evaluate_duplicate_deal


class PPOMinibatch(NamedTuple):
    """One PPO minibatch yielded by PPORolloutIterableDataset."""

    obs: torch.Tensor
    mask: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


@dataclass
class RolloutBatch:
    """Collected on-policy rollout buffer before minibatching."""

    obs: torch.Tensor
    mask: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


@dataclass
class _PendingStep:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float


class LeaguePool:
    """Bounded FIFO pool of historical NeuralPolicyAgent snapshots (default max 16)."""

    def __init__(self, max_snapshots: int = 16) -> None:
        if max_snapshots < 1:
            raise ValueError(f"max_snapshots must be >= 1, got {max_snapshots}")
        self.max_snapshots: int = int(max_snapshots)
        self._snapshots: deque[NeuralPolicyAgent] = deque(maxlen=self.max_snapshots)
        self.total_added: int = 0

    def __len__(self) -> int:
        return len(self._snapshots)

    @property
    def snapshots(self) -> tuple[NeuralPolicyAgent, ...]:
        return tuple(self._snapshots)

    def add_snapshot(
        self,
        policy: NeuralPolicyAgent,
        device: str | torch.device = "cpu",
    ) -> NeuralPolicyAgent:
        """Clone ``policy`` onto ``device`` and append to the historical snapshot pool."""
        self.total_added += 1
        snap = policy.clone_weights(
            device=device,
            name=f"{policy.name}_snap_{self.total_added}",
        )
        self._snapshots.append(snap)
        return snap

    def sample_index(self, rng: np.random.Generator) -> int:
        if not self._snapshots:
            raise RuntimeError("Cannot sample from an empty LeaguePool")
        return int(rng.integers(0, len(self._snapshots)))

    def get(self, idx: int) -> NeuralPolicyAgent:
        return self._snapshots[idx]

    def sample(self, rng: np.random.Generator) -> NeuralPolicyAgent:
        return self._snapshots[self.sample_index(rng)]


def _compute_episodic_gae(
    steps: list[_PendingStep],
    terminal_reward: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[list[float], list[float]]:
    """Compute exact per-seat episodic GAE advantages and returns for one completed hand."""
    n = len(steps)
    advantages = [0.0] * n
    returns = [0.0] * n
    gae = 0.0
    for t in range(n - 1, -1, -1):
        reward = terminal_reward if t == n - 1 else 0.0
        next_value = 0.0 if t == n - 1 else steps[t + 1].value
        delta = reward + gamma * next_value - steps[t].value
        gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae
        returns[t] = gae + steps[t].value
    return advantages, returns


class LeducRandomLegalAgent(AgentPolicy):
    """Uniformly random legal baseline for 3-action Leduc Hold'em."""

    def __init__(self, name: str = "LeducRandomLegal") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if mask.shape != (LEDUC_ACTION_DIM,):
            raise ValueError(f"Expected mask shape ({LEDUC_ACTION_DIM},), got {mask.shape}")
        cnt = float(np.count_nonzero(mask))
        if cnt <= 0.0:
            raise ValueError("Leduc action_mask has no legal actions")
        return np.where(mask, 1.0 / cnt, 0.0).astype(np.float32)

    def act(
        self,
        obs_dict: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> int:
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            raise ValueError("Leduc action_mask has no legal actions")
        if deterministic:
            return int(legal[0])
        gen = rng if rng is not None else np.random.default_rng()
        return int(legal[int(gen.integers(0, len(legal)))])


class LeducPassiveAgent(AgentPolicy):
    """Passive baseline for Leduc Hold'em: always CHECK_CALL (action 1)."""

    def __init__(self, name: str = "LeducPassive") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        probs = np.zeros(LEDUC_ACTION_DIM, dtype=np.float32)
        if mask[LeducAction.CHECK_CALL]:
            probs[LeducAction.CHECK_CALL] = 1.0
        else:
            legal = np.flatnonzero(mask)
            if len(legal) == 0:
                raise ValueError("Leduc action_mask has no legal actions")
            probs[int(legal[0])] = 1.0
        return probs

    def act(
        self,
        obs_dict: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> int:
        probs = self.action_probs(obs_dict)
        return int(np.argmax(probs))


def _act_leduc_compatible(
    policy: AgentPolicy,
    obs_dict: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    deterministic: bool = False,
) -> int:
    """Allow evaluating against either 3-action Leduc policies or RandomLegal/CallingStation."""
    if isinstance(policy, RandomLegalAgent):
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        legal = np.flatnonzero(mask)
        return int(legal[0]) if deterministic else int(legal[int(rng.integers(0, len(legal)))])
    if isinstance(policy, CallingStationAgent):
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if mask[LeducAction.CHECK_CALL]:
            return int(LeducAction.CHECK_CALL)
        return int(np.flatnonzero(mask)[0])
    return policy.act(obs_dict, rng=rng, deterministic=deterministic)


def evaluate_leduc_duplicate(
    candidate: AgentPolicy,
    opponent: AgentPolicy,
    repeats: int = 4,
    seed: int = 42,
    deterministic_candidate: bool = True,
) -> float:
    """Full-enumeration 120-deal x 2-seat duplicate evaluation on Leduc (returns chips/hand)."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    rng = np.random.default_rng(seed)
    all_deals: list[tuple[int, int, int]] = [
        (c0, c1, cb)
        for c0 in range(LEDUC_NUM_CARDS)
        for c1 in range(LEDUC_NUM_CARDS)
        if c1 != c0
        for cb in range(LEDUC_NUM_CARDS)
        if cb != c0 and cb != c1
    ]

    game = LeducHoldemGame(seed=seed)
    total_payoff = 0.0
    total_hands = 0

    for _ in range(repeats):
        for deal in all_deals:
            for hero_seat in (0, 1):
                candidate.reset()
                opponent.reset()
                game.reset(cards=deal)
                while not game.is_terminal:
                    actor = game.current_player
                    assert actor is not None
                    obs_dict = game.encode_obs_dict(actor)
                    if actor == hero_seat:
                        act = _act_leduc_compatible(
                            candidate,
                            obs_dict,
                            rng=rng,
                            deterministic=deterministic_candidate,
                        )
                    else:
                        act = _act_leduc_compatible(
                            opponent,
                            obs_dict,
                            rng=rng,
                            deterministic=False,
                        )
                    game.step(act)
                total_payoff += float(game.payoffs[hero_seat])
                total_hands += 1

    return total_payoff / max(total_hands, 1)


class VectorizedLeagueRolloutCollector:
    """High-throughput batched rollout collector over parallel PokerEngine tables.

    Features:
    - Format-balanced tables across ``table_formats`` (default ``(2, 3, 6, 9)``).
    - Mixed stacks: 50% standard 100 BB, 50% asymmetric randomized 10-250 BB stacks.
    - 70% latest self-play, 20% historical LeaguePool snapshots, 10% heuristic anchors.
    - Single batched PyTorch forward pass per vector step across all active learner seats.
    """

    def __init__(
        self,
        num_envs: int = 32,
        table_formats: Sequence[int] = (2, 3, 6, 9),
        stack_range_bb: tuple[int, int] = (10, 250),
        standard_stack_prob: float = 0.50,
        standard_stack_bb: int = 100,
        league_probs: tuple[float, float, float] = (0.70, 0.20, 0.10),
        league_pool: LeaguePool | None = None,
        use_ctde: bool = False,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        sb: int = DEFAULT_SB,
        bb: int = DEFAULT_BB,
        ante: int = DEFAULT_ANTE,
        seed: int = 42,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if not table_formats:
            raise ValueError("table_formats must not be empty")
        for fmt in table_formats:
            if not (MIN_SEATS <= int(fmt) <= MAX_SEATS):
                raise ValueError(f"Table format must be in {MIN_SEATS}..{MAX_SEATS}, got {fmt}")
        min_bb, max_bb = int(stack_range_bb[0]), int(stack_range_bb[1])
        if min_bb <= 0 or max_bb < min_bb:
            raise ValueError(f"Invalid stack_range_bb: {stack_range_bb}")
        if len(league_probs) != 3 or any(p < 0.0 for p in league_probs):
            raise ValueError(f"Invalid league_probs: {league_probs}")
        prob_sum = float(sum(league_probs))
        if prob_sum <= 0.0:
            raise ValueError("league_probs must sum to > 0")

        self.num_envs: int = int(num_envs)
        self.table_formats: tuple[int, ...] = tuple(int(n) for n in table_formats)
        self.stack_range_bb: tuple[int, int] = (min_bb, max_bb)
        self.standard_stack_prob: float = float(standard_stack_prob)
        self.standard_stack_bb: int = int(standard_stack_bb)
        self.league_probs: tuple[float, float, float] = (
            float(league_probs[0]) / prob_sum,
            float(league_probs[1]) / prob_sum,
            float(league_probs[2]) / prob_sum,
        )
        self.league_pool: LeaguePool = (
            LeaguePool() if league_pool is None else league_pool
        )
        self.use_ctde: bool = bool(use_ctde)
        self.gamma: float = float(gamma)
        self.gae_lambda: float = float(gae_lambda)
        self.sb: int = int(sb)
        self.bb: int = int(bb)
        self.ante: int = int(ante)

        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._heuristics: tuple[AgentPolicy, ...] = (
            RandomLegalAgent(),
            CallingStationAgent(),
            NitAgent(),
            TightAggressiveAgent(),
            LooseAggressiveAgent(),
        )

        self.engines: list[PokerEngine] = [
            PokerEngine(max_seats=MAX_SEATS, sb=self.sb, bb=self.bb, ante=self.ante)
            for _ in range(self.num_envs)
        ]
        # Per-env seat role tags: ("self_play", -1) | ("snapshot", snap_idx) | ("heuristic", h_idx)
        self._seat_roles: list[dict[int, tuple[str, int]]] = [
            {} for _ in range(self.num_envs)
        ]
        self._pending: list[dict[int, list[_PendingStep]]] = [
            {} for _ in range(self.num_envs)
        ]
        self._format_cursor: int = 0

        # Telemetry counters for verification and diagnostics.
        self.hands_completed: int = 0
        self.observed_table_formats: set[int] = set()
        self.standard_stack_hands: int = 0
        self.asymmetric_stack_hands: int = 0
        self.min_sampled_stack_bb: float = float("inf")
        self.max_sampled_stack_bb: float = 0.0
        self.opponent_role_counts: dict[str, int] = {
            "self_play": 0,
            "snapshot": 0,
            "heuristic": 0,
        }

        for env_idx in range(self.num_envs):
            self._reset_table_hand(env_idx)

    def _sample_stacks(self, n_players: int) -> list[int]:
        if float(self._rng.random()) < self.standard_stack_prob:
            self.standard_stack_hands += 1
            chips = self.standard_stack_bb * self.bb
            stack_bb = float(self.standard_stack_bb)
            self.min_sampled_stack_bb = min(self.min_sampled_stack_bb, stack_bb)
            self.max_sampled_stack_bb = max(self.max_sampled_stack_bb, stack_bb)
            return [chips] * n_players

        self.asymmetric_stack_hands += 1
        min_bb, max_bb = self.stack_range_bb
        sampled_bbs = self._rng.integers(min_bb, max_bb + 1, size=n_players)
        self.min_sampled_stack_bb = min(
            self.min_sampled_stack_bb, float(sampled_bbs.min())
        )
        self.max_sampled_stack_bb = max(
            self.max_sampled_stack_bb, float(sampled_bbs.max())
        )
        return [int(bb_amt) * self.bb for bb_amt in sampled_bbs]

    def _assign_roles(self, n_players: int) -> dict[int, tuple[str, int]]:
        hero_seat = int(self._rng.integers(0, n_players))
        roles: dict[int, tuple[str, int]] = {hero_seat: ("self_play", -1)}
        p_self, p_snap, _ = self.league_probs
        n_snaps = len(self.league_pool)

        for seat in range(n_players):
            if seat == hero_seat:
                continue
            u = float(self._rng.random())
            if u < p_self:
                roles[seat] = ("self_play", -1)
                self.opponent_role_counts["self_play"] += 1
            elif u < p_self + p_snap and n_snaps > 0:
                snap_idx = int(self._rng.integers(0, n_snaps))
                roles[seat] = ("snapshot", snap_idx)
                self.opponent_role_counts["snapshot"] += 1
            elif u < p_self + p_snap:
                roles[seat] = ("self_play", -1)
                self.opponent_role_counts["self_play"] += 1
            else:
                h_idx = int(self._rng.integers(0, len(self._heuristics)))
                roles[seat] = ("heuristic", h_idx)
                self.opponent_role_counts["heuristic"] += 1
        return roles

    def _reset_table_hand(self, env_idx: int) -> None:
        for _ in range(32):
            n_players = self.table_formats[self._format_cursor % len(self.table_formats)]
            self._format_cursor += 1
            self.observed_table_formats.add(n_players)

            stacks = self._sample_stacks(n_players)
            roles = self._assign_roles(n_players)

            engine = PokerEngine(
                max_seats=n_players,
                sb=self.sb,
                bb=self.bb,
                ante=self.ante,
            )
            for seat_idx in range(n_players):
                engine.seat_player(seat_idx, f"p{seat_idx}", stacks[seat_idx])

            btn = int(self._rng.integers(0, n_players))
            engine.button_seat = (btn - 1) % n_players
            hand_seed = int(self._rng.integers(0, 2**31 - 1))
            engine.start_hand(seed=hand_seed)

            if engine.hand_in_progress and engine.actor_seat is not None:
                self.engines[env_idx] = engine
                self._seat_roles[env_idx] = roles
                self._pending[env_idx] = {
                    s: [] for s, (kind, _) in roles.items() if kind == "self_play"
                }
                return

        raise RuntimeError(f"Failed to deal an active hand for env {env_idx}")

    def collect(
        self,
        model: MaskedActorCritic,
        device: torch.device,
        rollout_steps: int,
    ) -> RolloutBatch:
        """Collect ``rollout_steps`` completed-hand on-policy transitions via batched forward passes."""
        if rollout_steps < 1:
            raise ValueError(f"rollout_steps must be >= 1, got {rollout_steps}")

        feat_dim = CTDE_OBS_DIM if self.use_ctde else OBS_DIM
        buf_obs: list[np.ndarray] = []
        buf_mask: list[np.ndarray] = []
        buf_actions: list[int] = []
        buf_logp: list[float] = []
        buf_adv: list[float] = []
        buf_ret: list[float] = []

        was_training = model.training
        model.eval()

        try:
            while len(buf_actions) < rollout_steps:
                step_actions: dict[int, int] = {}

                learner_envs: list[int] = []
                learner_seats: list[int] = []
                learner_obs_list: list[np.ndarray] = []
                learner_mask_list: list[np.ndarray] = []

                snap_groups: dict[int, tuple[list[int], list[np.ndarray], list[np.ndarray]]] = {}

                for env_idx in range(self.num_envs):
                    engine = self.engines[env_idx]
                    if not engine.hand_in_progress or engine.actor_seat is None:
                        self._reset_table_hand(env_idx)
                        engine = self.engines[env_idx]

                    actor = engine.actor_seat
                    assert actor is not None
                    role_kind, role_idx = self._seat_roles[env_idx][actor]
                    mask = np.asarray(engine.legal_actions().action_mask, dtype=np.int8)

                    if role_kind == "self_play":
                        obs = (
                            encode_ctde_critic_obs(engine, actor)
                            if self.use_ctde
                            else encode_observation(engine, actor)
                        )
                        learner_envs.append(env_idx)
                        learner_seats.append(actor)
                        learner_obs_list.append(obs)
                        learner_mask_list.append(mask)
                    elif role_kind == "snapshot" and role_idx < len(self.league_pool):
                        obs_pomdp = encode_observation(engine, actor)
                        grp = snap_groups.get(role_idx)
                        if grp is None:
                            grp = ([], [], [])
                            snap_groups[role_idx] = grp
                        grp[0].append(env_idx)
                        grp[1].append(obs_pomdp)
                        grp[2].append(mask)
                    else:
                        obs_pomdp = encode_observation(engine, actor)
                        h_agent = self._heuristics[role_idx % len(self._heuristics)]
                        act = h_agent.act(
                            {"observation": obs_pomdp, "action_mask": mask},
                            rng=self._rng,
                        )
                        step_actions[env_idx] = act

                # Single batched forward pass on target device for all learner seats!
                if learner_envs:
                    obs_np = np.stack(learner_obs_list, axis=0)
                    mask_np = np.stack(learner_mask_list, axis=0)
                    with torch.no_grad():
                        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                        mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
                        dist, values_t = model(obs_t, mask_t)
                        actions_t = dist.sample()
                        logp_t = dist.log_prob(actions_t)

                        actions_np = actions_t.cpu().numpy()
                        logp_np = logp_t.cpu().numpy()
                        values_np = values_t.cpu().numpy()

                    for i, env_idx in enumerate(learner_envs):
                        seat = learner_seats[i]
                        act = int(actions_np[i])
                        if mask_np[i, act] == 0:
                            act = int(np.flatnonzero(mask_np[i])[0])
                        step_actions[env_idx] = act
                        self._pending[env_idx][seat].append(
                            _PendingStep(
                                obs=obs_np[i],
                                mask=mask_np[i],
                                action=act,
                                logp=float(logp_np[i]),
                                value=float(values_np[i]),
                            )
                        )

                # Batched forward passes per active historical snapshot.
                for snap_idx, (s_envs, s_obs, s_masks) in snap_groups.items():
                    snap_agent = self.league_pool.get(snap_idx)
                    s_actions = snap_agent.act_batch(
                        np.stack(s_obs, axis=0),
                        np.stack(s_masks, axis=0),
                        rng=self._rng,
                    )
                    for i, env_idx in enumerate(s_envs):
                        step_actions[env_idx] = int(s_actions[i])

                # Advance all parallel tables by one action and flush completed hands.
                for env_idx in range(self.num_envs):
                    engine = self.engines[env_idx]
                    engine.step(step_actions[env_idx])
                    if not engine.hand_in_progress:
                        self.hands_completed += 1
                        for seat, traj in self._pending[env_idx].items():
                            if not traj:
                                continue
                            term_r = float(engine.rewards_bb.get(seat, 0.0))
                            advs, rets = _compute_episodic_gae(
                                traj,
                                terminal_reward=term_r,
                                gamma=self.gamma,
                                gae_lambda=self.gae_lambda,
                            )
                            for step_item, adv_val, ret_val in zip(
                                traj, advs, rets, strict=True
                            ):
                                buf_obs.append(step_item.obs)
                                buf_mask.append(step_item.mask)
                                buf_actions.append(step_item.action)
                                buf_logp.append(step_item.logp)
                                buf_adv.append(adv_val)
                                buf_ret.append(ret_val)
                        self._reset_table_hand(env_idx)
        finally:
            model.train(was_training)

        obs_out = np.stack(buf_obs[:rollout_steps], axis=0).astype(np.float32, copy=False)
        mask_out = np.stack(buf_mask[:rollout_steps], axis=0).astype(bool, copy=False)
        assert obs_out.shape == (rollout_steps, feat_dim)

        return RolloutBatch(
            obs=torch.as_tensor(obs_out, dtype=torch.float32),
            mask=torch.as_tensor(mask_out, dtype=torch.bool),
            actions=torch.as_tensor(buf_actions[:rollout_steps], dtype=torch.long),
            old_logp=torch.as_tensor(buf_logp[:rollout_steps], dtype=torch.float32),
            advantages=torch.as_tensor(buf_adv[:rollout_steps], dtype=torch.float32),
            returns=torch.as_tensor(buf_ret[:rollout_steps], dtype=torch.float32),
        )


class LeducRolloutCollector:
    """Batched rollout collector over parallel LeducAECEnv instances for fast PPO sanity gates."""

    def __init__(
        self,
        num_envs: int = 32,
        league_probs: tuple[float, float, float] = (0.70, 0.20, 0.10),
        league_pool: LeaguePool | None = None,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        seed: int = 42,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        prob_sum = float(sum(league_probs))
        if prob_sum <= 0.0:
            raise ValueError("league_probs must sum to > 0")

        self.num_envs: int = int(num_envs)
        self.league_probs: tuple[float, float, float] = (
            float(league_probs[0]) / prob_sum,
            float(league_probs[1]) / prob_sum,
            float(league_probs[2]) / prob_sum,
        )
        self.league_pool: LeaguePool = (
            LeaguePool() if league_pool is None else league_pool
        )
        self.gamma: float = float(gamma)
        self.gae_lambda: float = float(gae_lambda)
        self._rng: np.random.Generator = np.random.default_rng(seed)

        self._heuristics: tuple[AgentPolicy, ...] = (
            LeducRandomLegalAgent(),
            LeducPassiveAgent(),
        )
        self.envs: list[LeducAECEnv] = [LeducAECEnv() for _ in range(self.num_envs)]
        self._seat_roles: list[dict[int, tuple[str, int]]] = [
            {} for _ in range(self.num_envs)
        ]
        self._pending: list[dict[int, list[_PendingStep]]] = [
            {} for _ in range(self.num_envs)
        ]
        self.hands_completed: int = 0

        for env_idx in range(self.num_envs):
            self._reset_env(env_idx)

    def _reset_env(self, env_idx: int) -> None:
        hand_seed = int(self._rng.integers(0, 2**31 - 1))
        self.envs[env_idx].reset(seed=hand_seed)

        hero = int(self._rng.integers(0, 2))
        opp = 1 - hero
        roles: dict[int, tuple[str, int]] = {hero: ("self_play", -1)}

        p_self, p_snap, _ = self.league_probs
        n_snaps = len(self.league_pool)
        u = float(self._rng.random())
        if u < p_self:
            roles[opp] = ("self_play", -1)
        elif u < p_self + p_snap and n_snaps > 0:
            roles[opp] = ("snapshot", int(self._rng.integers(0, n_snaps)))
        elif u < p_self + p_snap:
            roles[opp] = ("self_play", -1)
        else:
            roles[opp] = ("heuristic", int(self._rng.integers(0, len(self._heuristics))))

        self._seat_roles[env_idx] = roles
        self._pending[env_idx] = {
            s: [] for s, (kind, _) in roles.items() if kind == "self_play"
        }

    def collect(
        self,
        model: MaskedActorCritic,
        device: torch.device,
        rollout_steps: int,
    ) -> RolloutBatch:
        """Collect ``rollout_steps`` Leduc transitions across parallel LeducAECEnv games."""
        if rollout_steps < 1:
            raise ValueError(f"rollout_steps must be >= 1, got {rollout_steps}")

        buf_obs: list[np.ndarray] = []
        buf_mask: list[np.ndarray] = []
        buf_actions: list[int] = []
        buf_logp: list[float] = []
        buf_adv: list[float] = []
        buf_ret: list[float] = []

        was_training = model.training
        model.eval()

        try:
            while len(buf_actions) < rollout_steps:
                step_actions: dict[int, int] = {}

                learner_envs: list[int] = []
                learner_seats: list[int] = []
                learner_obs: list[np.ndarray] = []
                learner_masks: list[np.ndarray] = []
                snap_groups: dict[int, tuple[list[int], list[np.ndarray], list[np.ndarray]]] = {}

                for env_idx in range(self.num_envs):
                    env = self.envs[env_idx]
                    if env.game.is_terminal or env.game.current_player is None:
                        self._reset_env(env_idx)

                    agent_name = env.agent_selection
                    actor = 0 if agent_name == "player_0" else 1
                    obs_dict = env.observe(agent_name)
                    obs = obs_dict["observation"]
                    mask = obs_dict["action_mask"]

                    role_kind, role_idx = self._seat_roles[env_idx][actor]
                    if role_kind == "self_play":
                        learner_envs.append(env_idx)
                        learner_seats.append(actor)
                        learner_obs.append(obs)
                        learner_masks.append(mask)
                    elif role_kind == "snapshot" and role_idx < len(self.league_pool):
                        grp = snap_groups.get(role_idx)
                        if grp is None:
                            grp = ([], [], [])
                            snap_groups[role_idx] = grp
                        grp[0].append(env_idx)
                        grp[1].append(obs)
                        grp[2].append(mask)
                    else:
                        h_agent = self._heuristics[role_idx % len(self._heuristics)]
                        step_actions[env_idx] = h_agent.act(obs_dict, rng=self._rng)

                if learner_envs:
                    obs_np = np.stack(learner_obs, axis=0)
                    mask_np = np.stack(learner_masks, axis=0)
                    with torch.no_grad():
                        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                        mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
                        dist, values_t = model(obs_t, mask_t)
                        actions_t = dist.sample()
                        logp_t = dist.log_prob(actions_t)

                        actions_np = actions_t.cpu().numpy()
                        logp_np = logp_t.cpu().numpy()
                        values_np = values_t.cpu().numpy()

                    for i, env_idx in enumerate(learner_envs):
                        seat = learner_seats[i]
                        act = int(actions_np[i])
                        if mask_np[i, act] == 0:
                            act = int(np.flatnonzero(mask_np[i])[0])
                        step_actions[env_idx] = act
                        self._pending[env_idx][seat].append(
                            _PendingStep(
                                obs=obs_np[i],
                                mask=mask_np[i],
                                action=act,
                                logp=float(logp_np[i]),
                                value=float(values_np[i]),
                            )
                        )

                for snap_idx, (s_envs, s_obs, s_masks) in snap_groups.items():
                    snap_agent = self.league_pool.get(snap_idx)
                    s_actions = snap_agent.act_batch(
                        np.stack(s_obs, axis=0),
                        np.stack(s_masks, axis=0),
                        rng=self._rng,
                    )
                    for i, env_idx in enumerate(s_envs):
                        step_actions[env_idx] = int(s_actions[i])

                for env_idx in range(self.num_envs):
                    env = self.envs[env_idx]
                    env.step(step_actions[env_idx])
                    if env.game.is_terminal:
                        self.hands_completed += 1
                        payoffs = env.game.payoffs
                        for seat, traj in self._pending[env_idx].items():
                            if not traj:
                                continue
                            advs, rets = _compute_episodic_gae(
                                traj,
                                terminal_reward=float(payoffs[seat]),
                                gamma=self.gamma,
                                gae_lambda=self.gae_lambda,
                            )
                            for step_item, adv_val, ret_val in zip(
                                traj, advs, rets, strict=True
                            ):
                                buf_obs.append(step_item.obs)
                                buf_mask.append(step_item.mask)
                                buf_actions.append(step_item.action)
                                buf_logp.append(step_item.logp)
                                buf_adv.append(adv_val)
                                buf_ret.append(ret_val)
                        self._reset_env(env_idx)
        finally:
            model.train(was_training)

        obs_out = np.stack(buf_obs[:rollout_steps], axis=0).astype(np.float32, copy=False)
        mask_out = np.stack(buf_mask[:rollout_steps], axis=0).astype(bool, copy=False)

        return RolloutBatch(
            obs=torch.as_tensor(obs_out, dtype=torch.float32),
            mask=torch.as_tensor(mask_out, dtype=torch.bool),
            actions=torch.as_tensor(buf_actions[:rollout_steps], dtype=torch.long),
            old_logp=torch.as_tensor(buf_logp[:rollout_steps], dtype=torch.float32),
            advantages=torch.as_tensor(buf_adv[:rollout_steps], dtype=torch.float32),
            returns=torch.as_tensor(buf_ret[:rollout_steps], dtype=torch.float32),
        )


class PPORolloutIterableDataset(IterableDataset[PPOMinibatch]):
    """On-policy IterableDataset collecting one fresh rollout per epoch and yielding minibatches."""

    def __init__(
        self,
        module: PokerPPOLightningModule,
        minibatch_size: int,
        update_epochs: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.module = module
        self.minibatch_size = int(minibatch_size)
        self.update_epochs = int(update_epochs)
        self._gen = torch.Generator()
        self._gen.manual_seed(int(seed))

    def __iter__(self) -> Iterator[PPOMinibatch]:
        batch = self.module.collect_rollout()
        n = batch.obs.shape[0]
        adv = batch.advantages
        adv_norm = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        mb_size = min(self.minibatch_size, n)
        for _ in range(self.update_epochs):
            perm = torch.randperm(n, generator=self._gen)
            for start in range(0, n, mb_size):
                idx = perm[start : start + mb_size]
                yield PPOMinibatch(
                    obs=batch.obs[idx],
                    mask=batch.mask[idx],
                    actions=batch.actions[idx],
                    old_logp=batch.old_logp[idx],
                    advantages=adv_norm[idx],
                    returns=batch.returns[idx],
                )


class PokerPPOLightningModule(L.LightningModule):
    """PyTorch Lightning Masked PPO trainer for Universal Multi-Table NLHE and Leduc Hold'em."""

    def __init__(
        self,
        game: Literal["nlhe", "leduc"] = "nlhe",
        num_envs: int = 32,
        rollout_steps: int = 2048,
        minibatch_size: int = 256,
        update_epochs: int = 4,
        lr: float | None = None,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float | None = None,
        max_grad_norm: float = 0.5,
        hidden_dim: int | None = None,
        num_blocks: int | None = None,
        use_ctde: bool = False,
        table_formats: Sequence[int] = (2, 3, 6, 9),
        stack_range_bb: tuple[int, int] = (10, 250),
        standard_stack_prob: float = 0.50,
        standard_stack_bb: int = 100,
        league_probs: tuple[float, float, float] = (0.70, 0.20, 0.10),
        league_max_snapshots: int = 16,
        snapshot_interval: int = 1,
        eval_interval: int = 5,
        eval_deals: int = 40,
        eval_num_players: int = 6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        game_key = game.strip().lower()
        if game_key not in ("nlhe", "leduc"):
            raise ValueError(f"game must be 'nlhe' or 'leduc', got {game!r}")

        self.game: str = game_key
        self.num_envs: int = int(num_envs)
        self.rollout_steps: int = int(rollout_steps)
        self.minibatch_size: int = int(minibatch_size)
        self.update_epochs: int = int(update_epochs)
        self.lr: float = (
            float(lr) if lr is not None else (3e-4 if game_key == "nlhe" else 1.5e-3)
        )
        self.gamma: float = float(gamma)
        self.gae_lambda: float = float(gae_lambda)
        self.clip_eps: float = float(clip_eps)
        self.vf_coef: float = float(vf_coef)
        self.ent_coef: float = (
            float(ent_coef)
            if ent_coef is not None
            else (0.008 if game_key == "nlhe" else 0.015)
        )
        self.max_grad_norm: float = float(max_grad_norm)
        self.use_ctde: bool = bool(use_ctde) and game_key == "nlhe"
        self.table_formats: tuple[int, ...] = tuple(int(x) for x in table_formats)
        self.stack_range_bb: tuple[int, int] = (
            int(stack_range_bb[0]),
            int(stack_range_bb[1]),
        )
        self.standard_stack_prob: float = float(standard_stack_prob)
        self.standard_stack_bb: int = int(standard_stack_bb)
        self.league_probs: tuple[float, float, float] = (
            float(league_probs[0]),
            float(league_probs[1]),
            float(league_probs[2]),
        )
        self.snapshot_interval: int = int(snapshot_interval)
        self.eval_interval: int = int(eval_interval)
        self.eval_deals: int = int(eval_deals)
        self.eval_num_players: int = int(eval_num_players)
        self.seed: int = int(seed)

        if game_key == "nlhe":
            obs_dim = OBS_DIM
            action_dim = ACTION_DIM
            critic_dim = CTDE_OBS_DIM if self.use_ctde else OBS_DIM
            resolved_hidden = 256 if hidden_dim is None else int(hidden_dim)
            resolved_blocks = 3 if num_blocks is None else int(num_blocks)
        else:
            obs_dim = LEDUC_OBS_DIM
            action_dim = LEDUC_ACTION_DIM
            critic_dim = LEDUC_OBS_DIM
            resolved_hidden = 128 if hidden_dim is None else int(hidden_dim)
            resolved_blocks = 2 if num_blocks is None else int(num_blocks)

        self.save_hyperparameters()

        torch.manual_seed(self.seed)
        self.model = MaskedActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=resolved_hidden,
            num_blocks=resolved_blocks,
            critic_obs_dim=critic_dim,
        )

        self.league_pool = LeaguePool(max_snapshots=league_max_snapshots)
        # Seed pool with initial policy so the 20% snapshot tier is active immediately.
        self.league_pool.add_snapshot(self.export_policy(device="cpu", name="init_policy"))

        self.collector: VectorizedLeagueRolloutCollector | LeducRolloutCollector
        if game_key == "nlhe":
            self.collector = VectorizedLeagueRolloutCollector(
                num_envs=self.num_envs,
                table_formats=self.table_formats,
                stack_range_bb=self.stack_range_bb,
                standard_stack_prob=self.standard_stack_prob,
                standard_stack_bb=self.standard_stack_bb,
                league_probs=self.league_probs,
                league_pool=self.league_pool,
                use_ctde=self.use_ctde,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                seed=self.seed,
            )
        else:
            self.collector = LeducRolloutCollector(
                num_envs=self.num_envs,
                league_probs=self.league_probs,
                league_pool=self.league_pool,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                seed=self.seed,
            )

        self.last_metrics: dict[str, float] = {}

    def collect_rollout(self) -> RolloutBatch:
        """Collect one on-policy rollout batch on ``self.device``."""
        return self.collector.collect(
            model=self.model,
            device=self.device,
            rollout_steps=self.rollout_steps,
        )

    def train_dataloader(self) -> DataLoader[PPOMinibatch]:
        dataset = PPORolloutIterableDataset(
            module=self,
            minibatch_size=self.minibatch_size,
            update_epochs=self.update_epochs,
            seed=self.seed + self.current_epoch,
        )
        return DataLoader(dataset, batch_size=None, num_workers=0)

    def configure_optimizers(self) -> Optimizer | dict[str, Any]:
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, eps=1e-5)
        max_ep = int(getattr(self.trainer, "max_epochs", 0) or 0)
        if self.game == "nlhe" and max_ep >= 20:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=max_ep,
                eta_min=self.lr * 0.15,
            )
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch"},
            }
        return opt

    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        clip_val = (
            float(gradient_clip_val)
            if gradient_clip_val is not None and float(gradient_clip_val) > 0.0
            else self.max_grad_norm
        )
        if clip_val <= 0.0:
            return
        if self.game == "nlhe":
            # Clip actor and critic trunks independently so large multi-way all-in
            # value residuals cannot suppress policy gradient updates.
            actor_params = [
                p
                for n, p in self.model.named_parameters()
                if n.startswith("actor_") and p.grad is not None
            ]
            critic_params = [
                p
                for n, p in self.model.named_parameters()
                if n.startswith("critic_") and p.grad is not None
            ]
            if actor_params:
                torch.nn.utils.clip_grad_norm_(actor_params, clip_val)
            if critic_params:
                torch.nn.utils.clip_grad_norm_(critic_params, clip_val)
        else:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm or "norm",
            )

    def training_step(self, batch: PPOMinibatch, batch_idx: int) -> torch.Tensor:
        obs, mask, actions, old_logp, advantages, returns = batch
        dist, values = self.model(obs, mask)

        new_logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        log_ratio = new_logp - old_logp
        ratio = torch.exp(log_ratio)
        approx_kl = ((ratio - 1.0) - log_ratio).mean()

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        scale = float(getattr(self.model, "value_scale", 1.0))
        if self.game == "nlhe":
            value_loss = F.smooth_l1_loss(values / scale, returns / scale, beta=5.0)
        else:
            value_loss = F.mse_loss(values / scale, returns / scale)
        loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

        metrics = {
            "train/policy_loss": policy_loss.detach(),
            "train/value_loss": value_loss.detach(),
            "train/entropy": entropy.detach(),
            "train/approx_kl": approx_kl.detach(),
        }
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size= int(obs.shape[0]),
        )
        for k, v in metrics.items():
            self.last_metrics[k] = float(v.item())
        return loss

    def run_benchmark_eval(self, num_deals: int | None = None) -> dict[str, float]:
        """Run Duplicate-Deal evaluation against Random, CallingStation/Passive, and TAG."""
        deals = self.eval_deals if num_deals is None else int(num_deals)
        candidate = self.export_policy(device="cpu")

        if self.game == "nlhe":
            n_players = self.eval_num_players
            vs_random = evaluate_duplicate_deal(
                candidate=candidate,
                opponents=[RandomLegalAgent() for _ in range(n_players - 1)],
                num_players=n_players,
                num_deals=deals,
                seed=self.seed + 101,
            ).bb_per_100
            vs_calling = evaluate_duplicate_deal(
                candidate=candidate,
                opponents=[CallingStationAgent() for _ in range(n_players - 1)],
                num_players=n_players,
                num_deals=deals,
                seed=self.seed + 202,
            ).bb_per_100
            vs_tag = evaluate_duplicate_deal(
                candidate=candidate,
                opponents=[TightAggressiveAgent() for _ in range(n_players - 1)],
                num_players=n_players,
                num_deals=deals,
                seed=self.seed + 303,
            ).bb_per_100
        else:
            # Leduc chips/hand scaled x100 to chips/100 hands for consistent metric schema.
            vs_random = 100.0 * evaluate_leduc_duplicate(
                candidate=candidate,
                opponent=LeducRandomLegalAgent(),
                repeats=2,
                seed=self.seed + 101,
            )
            vs_calling = 100.0 * evaluate_leduc_duplicate(
                candidate=candidate,
                opponent=LeducPassiveAgent(),
                repeats=2,
                seed=self.seed + 202,
            )
            vs_tag = vs_calling

        return {
            "eval/vs_random_bb100": float(vs_random),
            "eval/vs_calling_bb100": float(vs_calling),
            "eval/vs_tag_bb100": float(vs_tag),
        }

    def on_train_epoch_end(self) -> None:
        completed_iter = self.current_epoch + 1
        if self.snapshot_interval > 0 and completed_iter % self.snapshot_interval == 0:
            self.league_pool.add_snapshot(
                self.export_policy(
                    device="cpu",
                    name=f"{self.game}_ppo_iter_{completed_iter}",
                )
            )

        max_epochs = getattr(self.trainer, "max_epochs", None)
        is_last = max_epochs is not None and completed_iter == int(max_epochs)
        if self.eval_interval > 0 and (
            completed_iter % self.eval_interval == 0 or is_last
        ):
            eval_metrics = self.run_benchmark_eval()
            self.log_dict(
                eval_metrics,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )
            self.last_metrics.update(eval_metrics)

    def export_policy(
        self,
        device: str | torch.device = "cpu",
        name: str | None = None,
    ) -> NeuralPolicyAgent:
        """Clone current policy weights onto ``device`` as a standalone NeuralPolicyAgent."""
        default_name = "UniversalPPO" if self.game == "nlhe" else "LeducPPO"
        target_device = torch.device(device)
        cloned = MaskedActorCritic(**self.model.config_dict())
        state_copy = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }
        cloned.load_state_dict(state_copy)
        cloned.to(target_device)
        cloned.eval()
        return NeuralPolicyAgent(
            model=cloned,
            device=target_device,
            name=default_name if name is None else name,
            metadata={
                "game": self.game,
                "epochs_completed": int(self.current_epoch),
                "use_ctde": self.use_ctde,
            },
        )


def build_comet_logger(
    project_name: str = DEFAULT_COMET_PROJECT,
    experiment_name: str | None = None,
    offline: bool = False,
    offline_directory: str | Path | None = None,
    api_key: str | None = None,
    workspace: str | None = None,
) -> CometLogger:
    """Build a Lightning CometLogger using non-deprecated CometLogger.__init__ kwargs."""
    resolved_key = (
        api_key if api_key is not None else os.environ.get("COMET_API_KEY", "").strip()
    )
    use_online = (not offline) and bool(resolved_key)

    kwargs: dict[str, Any] = {
        "project": project_name,
        "online": use_online,
        "parse_args": False,
        "auto_log_co2": False,
    }
    if use_online and resolved_key:
        kwargs["api_key"] = resolved_key
    if workspace:
        kwargs["workspace"] = workspace
    if experiment_name is not None:
        kwargs["name"] = experiment_name

    if not use_online:
        off_dir = (
            Path(offline_directory)
            if offline_directory is not None
            else (REPO_ROOT / "checkpoints" / "comet_offline")
        )
        off_dir.mkdir(parents=True, exist_ok=True)
        kwargs["offline_directory"] = str(off_dir)

    return CometLogger(**kwargs)


__all__ = [
    "PPOMinibatch",
    "RolloutBatch",
    "LeaguePool",
    "LeducRandomLegalAgent",
    "LeducPassiveAgent",
    "evaluate_leduc_duplicate",
    "VectorizedLeagueRolloutCollector",
    "LeducRolloutCollector",
    "PPORolloutIterableDataset",
    "PokerPPOLightningModule",
    "build_comet_logger",
]
