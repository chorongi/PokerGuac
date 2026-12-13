"""Single-agent Gymnasium wrapper around PokerEngine for high-speed PPO/MaskablePPO rollouts."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pokerguac.core.cards import card_to_str
from pokerguac.core.engine import PokerEngine
from pokerguac.core.pots import DEFAULT_ANTE, DEFAULT_BB, DEFAULT_SB, DEFAULT_STARTING_STACK
from pokerguac.core.state import MAX_SEATS, MIN_SEATS, PokerAction
from pokerguac.envs.encoder import (
    ACTION_DIM,
    OBS_HIGH,
    OBS_LOW,
    encode_action_mask,
    encode_obs_dict,
)

class AgentPolicyLike(Protocol):
    def act(self, obs: dict[str, np.ndarray], **kwargs: Any) -> Any: ...


OpponentPolicy = Callable[..., Any] | AgentPolicyLike
_MAX_RESET_REDEALS: int = 64


def _validate_int_param(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _validate_player_counts(num_players: int | Sequence[int]) -> tuple[int, ...]:
    if not isinstance(num_players, bool) and isinstance(num_players, Integral):
        counts = (int(num_players),)
    elif isinstance(num_players, Sequence) and not isinstance(num_players, (str, bytes)):
        if len(num_players) == 0:
            raise ValueError("num_players sequence must not be empty")
        counts = tuple(_validate_int_param(n, "num_players[]") for n in num_players)
    else:
        raise ValueError(
            f"num_players must be an int or non-empty Sequence[int], got {num_players!r}"
        )

    for n in counts:
        if not (MIN_SEATS <= n <= MAX_SEATS):
            raise ValueError(
                f"Every player count must be in {MIN_SEATS}..{MAX_SEATS}, got {n}"
            )
    return counts


def _validate_stack_range(
    stack_range_bb: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if stack_range_bb is None:
        return None
    if not isinstance(stack_range_bb, (tuple, list)) or len(stack_range_bb) != 2:
        raise ValueError(
            f"stack_range_bb must be a (min_bb, max_bb) pair, got {stack_range_bb!r}"
        )
    min_bb = _validate_int_param(stack_range_bb[0], "stack_range_bb[0]")
    max_bb = _validate_int_param(stack_range_bb[1], "stack_range_bb[1]")
    if min_bb <= 0 or max_bb < min_bb:
        raise ValueError(
            f"stack_range_bb must satisfy 0 < min_bb <= max_bb, got {(min_bb, max_bb)}"
        )
    return min_bb, max_bb


def _is_policy_object(policy: object) -> bool:
    return hasattr(policy, "act") and callable(policy.act)


def _is_valid_policy(policy: object) -> bool:
    return callable(policy) or _is_policy_object(policy)


def _accepts_two_positional_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return len(pos_params) >= 2


def _accepts_rng_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if p.name == "rng" and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _takes_zero_required_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if (
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and p.default is inspect.Parameter.empty
        ):
            return False
    return True


class PokerGuacGymEnv(gym.Env[dict[str, np.ndarray], int]):
    """Single-agent Gymnasium environment for 2-9 player NLHE against pluggable opponents."""

    metadata: dict[str, Any] = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        num_players: int | Sequence[int] = 6,
        opponent_policies: OpponentPolicy | Sequence[OpponentPolicy | None] | None = None,
        stack_range_bb: tuple[int, int] | None = None,
        randomize_hero_seat: bool = True,
        sb: int = DEFAULT_SB,
        bb: int = DEFAULT_BB,
        ante: int = DEFAULT_ANTE,
        starting_stack: int = DEFAULT_STARTING_STACK,
        max_seats: int = MAX_SEATS,
        strict_action_mask: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        self._player_counts: tuple[int, ...] = _validate_player_counts(num_players)
        self.stack_range_bb: tuple[int, int] | None = _validate_stack_range(stack_range_bb)
        self.randomize_hero_seat: bool = bool(randomize_hero_seat)
        self.sb: int = _validate_int_param(sb, "sb")
        self.bb: int = _validate_int_param(bb, "bb")
        self.ante: int = _validate_int_param(ante, "ante")
        self.starting_stack: int = _validate_int_param(starting_stack, "starting_stack")
        if self.starting_stack <= 0:
            raise ValueError(f"starting_stack must be > 0, got {self.starting_stack}")

        m_seats = _validate_int_param(max_seats, "max_seats")
        if not (MIN_SEATS <= m_seats <= MAX_SEATS):
            raise ValueError(
                f"max_seats must be in {MIN_SEATS}..{MAX_SEATS}, got {m_seats}"
            )
        self.max_seats: int = m_seats
        self.strict_action_mask: bool = bool(strict_action_mask)

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected one of "
                f"{self.metadata['render_modes']} or None"
            )
        self.render_mode: str | None = render_mode

        self._single_policy: OpponentPolicy | None = None
        self._policy_pool: tuple[OpponentPolicy | None, ...] | None = None
        self._configure_opponent_policies(opponent_policies)

        self.observation_space: spaces.Dict = spaces.Dict(
            {
                "observation": spaces.Box(
                    low=OBS_LOW.copy(),
                    high=OBS_HIGH.copy(),
                    dtype=np.float32,
                ),
                "action_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(ACTION_DIM,),
                    dtype=np.int8,
                ),
            }
        )
        self.action_space: spaces.Discrete = spaces.Discrete(ACTION_DIM)

        self.current_num_players: int = self._player_counts[0]
        self.hero_seat: int = 0
        self._seat_policies: dict[int, OpponentPolicy | None] = {}
        self._episode_count: int = 0
        self._redeals: int = 0
        self._walk_rewards_bb: float = 0.0
        self.engine: PokerEngine = PokerEngine(
            max_seats=max(self.max_seats, self.current_num_players),
            sb=self.sb,
            bb=self.bb,
            ante=self.ante,
        )

    def _configure_opponent_policies(
        self,
        opponent_policies: OpponentPolicy | Sequence[OpponentPolicy | None] | None,
    ) -> None:
        if opponent_policies is None:
            self._single_policy = None
            self._policy_pool = None
        elif _is_valid_policy(opponent_policies):
            self._single_policy = opponent_policies
            self._policy_pool = None
        elif isinstance(opponent_policies, Sequence) and not isinstance(
            opponent_policies, (str, bytes)
        ):
            if len(opponent_policies) == 0:
                raise ValueError("opponent_policies sequence must not be empty")
            for p in opponent_policies:
                if p is not None and not _is_valid_policy(p):
                    raise ValueError(
                        "Every entry in opponent_policies must be callable, an "
                        f"AgentPolicy with .act(), or None, got {p!r}"
                    )
            self._single_policy = None
            self._policy_pool = tuple(opponent_policies)
        else:
            raise ValueError(
                "opponent_policies must be None, a callable/AgentPolicy, "
                "or a sequence of callables/AgentPolicies"
            )

    def _assign_seat_policies(self, n_players: int) -> None:
        opp_seats = [s for s in range(n_players) if s != self.hero_seat]
        if self._policy_pool is None:
            self._seat_policies = {s: self._single_policy for s in opp_seats}
        elif len(self._policy_pool) == len(opp_seats):
            self._seat_policies = {
                seat: policy for seat, policy in zip(opp_seats, self._policy_pool, strict=True)
            }
        else:
            pool_len = len(self._policy_pool)
            self._seat_policies = {
                seat: self._policy_pool[seat % pool_len] for seat in opp_seats
            }

        seen_ids: set[int] = set()
        for policy in self._seat_policies.values():
            if policy is None or id(policy) in seen_ids:
                continue
            seen_ids.add(id(policy))
            if (
                hasattr(policy, "reset")
                and callable(policy.reset)
                and _takes_zero_required_args(policy.reset)
            ):
                policy.reset()

    def _sample_stacks(self, n_players: int) -> list[int]:
        if self.stack_range_bb is None:
            return [self.starting_stack] * n_players
        min_bb, max_bb = self.stack_range_bb
        low = min_bb * self.bb
        high_excl = max_bb * self.bb + 1
        return [int(self.np_random.integers(low, high_excl)) for _ in range(n_players)]

    def _select_opponent_action(
        self, opp_seat: int, opp_obs: dict[str, np.ndarray]
    ) -> int:
        mask = opp_obs["action_mask"]
        policy = self._seat_policies.get(opp_seat)
        if policy is None:
            legal_indices = np.flatnonzero(mask)
            choice_idx = int(self.np_random.integers(0, len(legal_indices)))
            return int(legal_indices[choice_idx])

        if _is_policy_object(policy):
            if _accepts_rng_kwarg(policy.act):
                raw_out = policy.act(opp_obs, rng=self.np_random)
            else:
                raw_out = policy.act(opp_obs)
        elif _accepts_two_positional_args(policy):
            raw_out = policy(opp_obs["observation"], mask)
        else:
            raw_out = policy(opp_obs)

        if isinstance(raw_out, tuple):
            raw_out = raw_out[0]
        act_int = _validate_int_param(raw_out, "opponent_action")
        if not (0 <= act_int < ACTION_DIM) or mask[act_int] != 1:
            raise ValueError(
                f"Opponent policy for seat {opp_seat} returned illegal action {act_int} "
                f"with action_mask={mask.tolist()}"
            )
        return act_int

    def _advance_opponents(self) -> None:
        while self.engine.hand_in_progress and self.engine.actor_seat != self.hero_seat:
            opp_seat = self.engine.actor_seat
            assert opp_seat is not None
            opp_obs = encode_obs_dict(self.engine, opp_seat)
            opp_action = self._select_opponent_action(opp_seat, opp_obs)
            self.engine.step(opp_action)

    def _build_info(
        self,
        *,
        illegal_action_fallback: bool,
        hand_number: int | None = None,
    ) -> dict[str, Any]:
        return {
            "num_players": self.current_num_players,
            "hero_seat": self.hero_seat,
            "button_seat": self.engine.button_seat,
            "hand_number": (
                self.engine.hand_number if hand_number is None else hand_number
            ),
            "street": int(self.engine.street),
            "illegal_action_fallback": illegal_action_fallback,
            "redeals": self._redeals,
            "walk_rewards_bb": self._walk_rewards_bb,
        }

    def action_masks(self) -> np.ndarray:
        """Return shape (6,) bool legal action mask for MaskablePPO conventions."""
        return encode_action_mask(self.engine, self.hero_seat).astype(bool)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)

        opts = options or {}
        if "num_players" in opts and opts["num_players"] is not None:
            n_players = _validate_int_param(opts["num_players"], "options['num_players']")
            if not (MIN_SEATS <= n_players <= MAX_SEATS):
                raise ValueError(
                    f"options['num_players'] must be in {MIN_SEATS}..{MAX_SEATS}, got {n_players}"
                )
        elif len(self._player_counts) == 1:
            n_players = self._player_counts[0]
        else:
            idx = int(self.np_random.integers(0, len(self._player_counts)))
            n_players = self._player_counts[idx]

        fixed_hero: int | None = None
        if "hero_seat" in opts and opts["hero_seat"] is not None:
            fixed_hero = _validate_int_param(opts["hero_seat"], "options['hero_seat']")
            if not (0 <= fixed_hero < n_players):
                raise ValueError(
                    f"options['hero_seat'] must be in 0..{n_players - 1}, got {fixed_hero}"
                )

        fixed_button: int | None = None
        if "button_seat" in opts and opts["button_seat"] is not None:
            fixed_button = _validate_int_param(opts["button_seat"], "options['button_seat']")
            if not (0 <= fixed_button < n_players):
                raise ValueError(
                    f"options['button_seat'] must be in 0..{n_players - 1}, got {fixed_button}"
                )

        self.current_num_players = n_players
        table_seats = max(self.max_seats, n_players)
        redeals = 0
        walk_rewards_bb = 0.0

        for attempt in range(_MAX_RESET_REDEALS):
            if fixed_hero is not None:
                self.hero_seat = fixed_hero
            elif self.randomize_hero_seat:
                self.hero_seat = int(self.np_random.integers(0, n_players))
            else:
                self.hero_seat = 0

            if fixed_button is not None:
                btn = fixed_button
            elif attempt == _MAX_RESET_REDEALS - 1:
                btn = (
                    self.hero_seat
                    if n_players == 2
                    else (self.hero_seat - 3) % n_players
                )
            else:
                btn = int(self.np_random.integers(0, n_players))

            self._assign_seat_policies(n_players)
            stacks = self._sample_stacks(n_players)

            self.engine = PokerEngine(
                max_seats=table_seats,
                sb=self.sb,
                bb=self.bb,
                ante=self.ante,
            )
            for seat_idx in range(n_players):
                role = "hero" if seat_idx == self.hero_seat else f"opp_{seat_idx}"
                self.engine.seat_player(seat_idx, role, stacks[seat_idx])

            # Set predecessor seat so start_hand() advances button_seat directly onto btn.
            self.engine.button_seat = (btn - 1) % n_players
            hand_seed = int(self.np_random.integers(0, 2**31 - 1))
            self.engine.start_hand(seed=hand_seed)
            self._advance_opponents()

            if self.engine.hand_in_progress and self.engine.actor_seat == self.hero_seat:
                break

            redeals += 1
            if not self.engine.hand_in_progress:
                walk_rewards_bb += float(self.engine.rewards_bb.get(self.hero_seat, 0.0))

        if not (self.engine.hand_in_progress and self.engine.actor_seat == self.hero_seat):
            raise RuntimeError(
                f"No live hero decision could be dealt within {_MAX_RESET_REDEALS} attempts "
                f"(num_players={n_players}, hero_seat={self.hero_seat}, "
                f"starting_stack={self.starting_stack}, bb={self.bb})"
            )

        self._episode_count += 1
        self._redeals = redeals
        self._walk_rewards_bb = walk_rewards_bb

        obs = encode_obs_dict(self.engine, self.hero_seat)
        info = self._build_info(
            illegal_action_fallback=False,
            hand_number=self._episode_count,
        )
        return obs, info

    def step(
        self, action: int | np.integer | PokerAction
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        act_int = _validate_int_param(action, "action")
        if not (0 <= act_int < ACTION_DIM):
            raise ValueError(f"Action must be in 0..{ACTION_DIM - 1}, got {act_int}")

        if not self.engine.hand_in_progress:
            obs = encode_obs_dict(self.engine, self.hero_seat)
            return obs, 0.0, True, False, self._build_info(illegal_action_fallback=False)

        if self.engine.actor_seat != self.hero_seat:
            raise RuntimeError(
                f"Expected hero_seat={self.hero_seat} to act, got actor_seat={self.engine.actor_seat}"
            )

        mask = self.engine.legal_actions().action_mask
        illegal_fallback = False
        if not mask[act_int]:
            if self.strict_action_mask:
                raise ValueError(
                    f"Illegal action {act_int} for hero_seat={self.hero_seat}; "
                    f"action_mask={mask}"
                )
            illegal_fallback = True
            act_int = int(PokerAction.CHECK_CALL)

        self.engine.step(act_int)
        self._advance_opponents()

        terminated = not self.engine.hand_in_progress
        truncated = False
        reward = (
            float(self.engine.rewards_bb.get(self.hero_seat, 0.0))
            if terminated
            else 0.0
        )
        obs = encode_obs_dict(self.engine, self.hero_seat)
        info = self._build_info(illegal_action_fallback=illegal_fallback)
        return obs, reward, terminated, truncated, info

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        board_str = " ".join(card_to_str(c) for c in self.engine.board) if self.engine.board else "-"
        lines = [
            f"Hand #{self.engine.hand_number} | N={self.current_num_players} | "
            f"HeroSeat={self.hero_seat} | Street={self.engine.street.name} | "
            f"Pot={self.engine.total_pot} | Board=[{board_str}] | Actor={self.engine.actor_seat}"
        ]
        for seat_idx in range(self.current_num_players):
            s = self.engine.seats[seat_idx]
            tag = "HERO" if seat_idx == self.hero_seat else "OPP "
            status = "FOLD" if s.folded else ("ALLIN" if s.all_in else "LIVE")
            lines.append(
                f"  [{tag}] seat {seat_idx}: stack={s.stack} bet={s.street_bet} {status}"
            )
        return "\n".join(lines)

    def close(self) -> None:
        return None


__all__ = ["PokerGuacGymEnv"]
