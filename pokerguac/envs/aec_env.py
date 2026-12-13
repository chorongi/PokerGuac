"""PettingZoo 1.28 AECEnv wrapper around PokerEngine with universal 268-dim POMDP observations."""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from pokerguac.core.cards import card_to_str
from pokerguac.core.engine import PokerEngine
from pokerguac.core.pots import DEFAULT_ANTE, DEFAULT_BB, DEFAULT_SB, DEFAULT_STARTING_STACK
from pokerguac.core.state import MAX_SEATS, MIN_SEATS, PokerAction, RawAction
from pokerguac.envs.encoder import ACTION_DIM, OBS_HIGH, OBS_LOW, encode_obs_dict


def _validate_int_param(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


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


class PokerGuacAECEnv(AECEnv[str, dict[str, np.ndarray], int]):
    """Multi-agent PettingZoo AECEnv for 2-9 player No-Limit Texas Hold'em."""

    metadata: dict[str, Any] = {
        "render_modes": ["ansi"],
        "name": "pokerguac_aec_v0",
    }

    def __init__(
        self,
        num_players: int = 6,
        max_seats: int = MAX_SEATS,
        sb: int = DEFAULT_SB,
        bb: int = DEFAULT_BB,
        ante: int = DEFAULT_ANTE,
        starting_stack: int = DEFAULT_STARTING_STACK,
        stack_range_bb: tuple[int, int] | None = None,
        carry_over_stacks: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        n_players = _validate_int_param(num_players, "num_players")
        if not (MIN_SEATS <= n_players <= MAX_SEATS):
            raise ValueError(
                f"num_players must be in {MIN_SEATS}..{MAX_SEATS}, got {n_players}"
            )
        m_seats = _validate_int_param(max_seats, "max_seats")
        if not (MIN_SEATS <= m_seats <= MAX_SEATS):
            raise ValueError(
                f"max_seats must be in {MIN_SEATS}..{MAX_SEATS}, got {m_seats}"
            )
        if m_seats < n_players:
            raise ValueError(
                f"max_seats ({m_seats}) must be >= num_players ({n_players})"
            )
        start_stack = _validate_int_param(starting_stack, "starting_stack")
        if start_stack <= 0:
            raise ValueError(f"starting_stack must be > 0, got {start_stack}")

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected one of "
                f"{self.metadata['render_modes']} or None"
            )

        self.num_players: int = n_players
        self.table_seats: int = m_seats
        self.sb: int = _validate_int_param(sb, "sb")
        self.bb: int = _validate_int_param(bb, "bb")
        self.ante: int = _validate_int_param(ante, "ante")
        self.starting_stack: int = start_stack
        self.stack_range_bb: tuple[int, int] | None = _validate_stack_range(stack_range_bb)
        self.carry_over_stacks: bool = bool(carry_over_stacks)
        self.render_mode: str | None = render_mode

        self.engine: PokerEngine = PokerEngine(
            max_seats=self.table_seats,
            sb=self.sb,
            bb=self.bb,
            ante=self.ante,
        )
        self._rng: np.random.Generator = np.random.default_rng()
        self._initialized: bool = False
        self._skip_agent_selection: str | None = None

        self.possible_agents: list[str] = [f"player_{i}" for i in range(self.num_players)]
        self._agent_to_seat: dict[str, int] = {
            agent: idx for idx, agent in enumerate(self.possible_agents)
        }
        self._seat_to_agent: dict[int, str] = {
            idx: agent for idx, agent in enumerate(self.possible_agents)
        }

        self.observation_spaces: dict[str, spaces.Dict] = {
            agent: spaces.Dict(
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
            for agent in self.possible_agents
        }
        self.action_spaces: dict[str, spaces.Discrete] = {
            agent: spaces.Discrete(ACTION_DIM) for agent in self.possible_agents
        }

        self.agents: list[str] = []
        self.rewards: dict[str, float] = {}
        self._cumulative_rewards: dict[str, float] = {}
        self.terminations: dict[str, bool] = {}
        self.truncations: dict[str, bool] = {}
        self.infos: dict[str, dict[str, Any]] = {}
        self.agent_selection: str = self.possible_agents[0]

    def observation_space(self, agent: str) -> spaces.Dict:
        if agent not in self.observation_spaces:
            raise KeyError(f"Unknown agent {agent!r}")
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        if agent not in self.action_spaces:
            raise KeyError(f"Unknown agent {agent!r}")
        return self.action_spaces[agent]

    def _sample_initial_stacks(self) -> list[int]:
        if self.stack_range_bb is None:
            return [self.starting_stack] * self.num_players
        min_bb, max_bb = self.stack_range_bb
        low = min_bb * self.bb
        high_excl = max_bb * self.bb + 1
        return [
            int(self._rng.integers(low, high_excl)) for _ in range(self.num_players)
        ]

    def _reset_table_and_seat(self) -> None:
        self.engine = PokerEngine(
            max_seats=self.table_seats,
            sb=self.sb,
            bb=self.bb,
            ante=self.ante,
        )
        stacks = self._sample_initial_stacks()
        for seat_idx, agent in enumerate(self.possible_agents):
            self.engine.seat_player(seat_idx, agent, stacks[seat_idx])

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if seed is not None:
            seed_int = _validate_int_param(seed, "seed")
            self._rng = np.random.default_rng(seed_int)

        force_reset_stacks = bool(options.get("reset_stacks", False)) if options else False
        hand_seed = int(self._rng.integers(0, 2**31 - 1))

        active_with_chips = sum(
            1
            for seat_idx in range(self.num_players)
            if self.engine.seats[seat_idx].occupied and self.engine.seats[seat_idx].stack > 0
        )
        need_fresh_table = (
            not self.carry_over_stacks
            or not self._initialized
            or force_reset_stacks
            or active_with_chips < MIN_SEATS
        )

        table_was_reset = bool(need_fresh_table)
        if need_fresh_table:
            self._reset_table_and_seat()
            self.engine.start_hand(seed=hand_seed)
            self._initialized = True
        else:
            if self.engine.hand_in_progress:
                restore = {
                    seat_idx: self.engine.seats[seat_idx].initial_hand_stack
                    for seat_idx in range(self.num_players)
                }
                self.engine.start_hand(seed=hand_seed, reset_stacks=restore)
            else:
                self.engine.start_hand(seed=hand_seed)

        self.agents = [
            self._seat_to_agent[seat_idx]
            for seat_idx in range(self.num_players)
            if self.engine.seats[seat_idx].in_hand
        ]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {
            agent: {"table_reset": table_was_reset} for agent in self.agents
        }
        self._skip_agent_selection = None

        if self.engine.hand_in_progress:
            self.terminations = {agent: False for agent in self.agents}
            assert self.engine.actor_seat is not None
            self.agent_selection = self._seat_to_agent[self.engine.actor_seat]
        else:
            # Immediate auto-runout (e.g. all players all-in from blinds/antes).
            self.terminations = {agent: True for agent in self.agents}
            self.rewards = {
                agent: float(self.engine.rewards_bb.get(self._agent_to_seat[agent], 0.0))
                for agent in self.agents
            }
            self._accumulate_rewards()
            self.agent_selection = self.agents[0]

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        if agent not in self._agent_to_seat:
            raise KeyError(f"Unknown agent {agent!r}")
        return encode_obs_dict(self.engine, self._agent_to_seat[agent])

    def _finish_live_step(self) -> None:
        if self.engine.hand_in_progress:
            assert self.engine.actor_seat is not None
            self.agent_selection = self._seat_to_agent[self.engine.actor_seat]
        else:
            self.rewards = {
                agent: float(self.engine.rewards_bb.get(self._agent_to_seat[agent], 0.0))
                for agent in self.agents
            }
            self.terminations = {agent: True for agent in self.agents}
            self._deads_step_first()
        self._accumulate_rewards()

    def step(self, action: int | np.integer | PokerAction | None) -> None:
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
            return

        if action is None:
            raise ValueError("Live agent cannot take action=None")

        agent = self.agent_selection
        seat = self._agent_to_seat[agent]
        if not self.engine.hand_in_progress or self.engine.actor_seat != seat:
            raise RuntimeError(
                f"Engine actor mismatch: agent_selection={agent!r} (seat {seat}), "
                f"engine.actor_seat={self.engine.actor_seat}"
            )

        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        self.engine.step(action)
        self._finish_live_step()

    def step_raw(self, raw_action: RawAction) -> None:
        """Execute an exact chip ``RawAction`` for the currently selected live agent."""
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            raise RuntimeError(
                f"Cannot call step_raw for terminated agent {self.agent_selection!r}"
            )

        agent = self.agent_selection
        seat = self._agent_to_seat[agent]
        if not self.engine.hand_in_progress or self.engine.actor_seat != seat:
            raise RuntimeError(
                f"Engine actor mismatch: agent_selection={agent!r} (seat {seat}), "
                f"engine.actor_seat={self.engine.actor_seat}"
            )

        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        self.engine.step_raw(raw_action)
        self._finish_live_step()

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        board_str = " ".join(card_to_str(c) for c in self.board_cards) if self.engine.board else "-"
        lines = [
            f"Hand #{self.engine.hand_number} | Street={self.engine.street.name} | "
            f"Pot={self.engine.total_pot} | Board=[{board_str}] | Actor={self.engine.actor_seat}"
        ]
        for seat_idx in range(self.num_players):
            s = self.engine.seats[seat_idx]
            status = "FOLD" if s.folded else ("ALLIN" if s.all_in else "LIVE")
            if not s.in_hand:
                status = "OUT"
            lines.append(
                f"  seat {seat_idx} ({self._seat_to_agent[seat_idx]}): "
                f"stack={s.stack} bet={s.street_bet} {status}"
            )
        output = "\n".join(lines)
        return output

    @property
    def board_cards(self) -> list[int]:
        return self.engine.board

    def close(self) -> None:
        return None


__all__ = ["PokerGuacAECEnv"]
