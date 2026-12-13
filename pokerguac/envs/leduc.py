"""Standard 2-player Leduc Hold'em game tree and PettingZoo AECEnv sanity environment."""

from __future__ import annotations

from enum import IntEnum
from numbers import Integral
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

LEDUC_NUM_CARDS: int = 6
LEDUC_RANK_NAMES: tuple[str, str, str] = ("J", "Q", "K")
LEDUC_ANTE: int = 1
LEDUC_ROUND_BET_SIZES: tuple[int, int] = (2, 4)
LEDUC_MAX_RAISES_PER_ROUND: int = 2
LEDUC_ACTION_DIM: int = 3
LEDUC_OBS_DIM: int = 39

_MAX_PLAYER_COMMITMENT: float = float(
    LEDUC_ANTE
    + LEDUC_MAX_RAISES_PER_ROUND * LEDUC_ROUND_BET_SIZES[0]
    + LEDUC_MAX_RAISES_PER_ROUND * LEDUC_ROUND_BET_SIZES[1]
)
_MAX_TOTAL_POT: float = 2.0 * _MAX_PLAYER_COMMITMENT
_MAX_ACTIONS_PER_ROUND: int = 4
_ACTION_HISTORY_CHARS: tuple[str, str, str] = ("f", "c", "r")


class LeducAction(IntEnum):
    """Discrete 3-action space for standard Leduc Hold'em."""

    FOLD = 0
    CHECK_CALL = 1
    BET_RAISE = 2


def leduc_card_rank(card: int) -> int:
    """Return Leduc card rank in ``0..2`` (``0=J, 1=Q, 2=K``) from card id ``0..5``."""
    if isinstance(card, bool) or not isinstance(card, Integral) or not (0 <= int(card) < LEDUC_NUM_CARDS):
        raise ValueError(f"card must be in 0..{LEDUC_NUM_CARDS - 1}, got {card!r}")
    return int(card) // 2


def leduc_card_to_str(card: int) -> str:
    """Return human-readable Leduc card string such as ``'Js'`` or ``'Kh'``."""
    rank = leduc_card_rank(card)
    suit = ("s", "h")[int(card) % 2]
    return f"{LEDUC_RANK_NAMES[rank]}{suit}"


def leduc_hand_strength(private_card: int, board_card: int) -> tuple[int, int]:
    """Return comparable hand rank tuple: pair with board > high card K > Q > J."""
    priv_rank = leduc_card_rank(private_card)
    board_rank = leduc_card_rank(board_card)
    is_pair = 1 if priv_rank == board_rank else 0
    return (is_pair, priv_rank)


class LeducHoldemGame:
    """Lightweight 2-player Leduc Hold'em state machine for tree search, CFR, and RL.

    Rules:
    - 6-card deck: J, Q, K x 2 suits (cards ``0..5``, rank = ``card // 2``).
    - 1 private card per player + 1 public board card revealed on Round 2.
    - 1 chip ante each; Round 1 fixed bet size 2, Round 2 fixed bet size 4.
    - Maximum 2 bet/raise actions per betting round.
    - Actions: ``0=FOLD``, ``1=CHECK_CALL``, ``2=BET_RAISE``.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self.private_cards: list[int] = [0, 2]
        self._hidden_board_card: int = 4
        self.board_card: int | None = None
        self.round_idx: int = 0
        self.bets: list[int] = [LEDUC_ANTE, LEDUC_ANTE]
        self.street_bets: list[int] = [0, 0]
        self.raises_this_round: int = 0
        self.actions_this_round: int = 0
        self.current_player: int | None = 0
        self.is_terminal: bool = False
        self.winner: int | None = None
        self.payoffs: list[float] = [0.0, 0.0]
        self.round_histories: list[list[int]] = [[], []]
        self.reset(seed=seed)

    def reset(
        self,
        seed: int | None = None,
        cards: tuple[int, int, int] | None = None,
    ) -> LeducHoldemGame:
        """Start a new Leduc hand, optionally with deterministic seed or ``(p0, p1, board)`` cards."""
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, Integral):
                raise ValueError(f"seed must be an integer, got {seed!r}")
            self._rng = np.random.default_rng(int(seed))

        if cards is not None:
            if len(cards) != 3:
                raise ValueError(f"cards must be a 3-tuple (p0, p1, board), got {cards!r}")
            c0, c1, cb = (int(cards[0]), int(cards[1]), int(cards[2]))
            for c in (c0, c1, cb):
                leduc_card_rank(c)
            if len({c0, c1, cb}) != 3:
                raise ValueError(f"cards must be 3 distinct cards, got {cards!r}")
            self.private_cards = [c0, c1]
            self._hidden_board_card = cb
        else:
            perm = self._rng.permutation(LEDUC_NUM_CARDS)
            self.private_cards = [int(perm[0]), int(perm[1])]
            self._hidden_board_card = int(perm[2])

        self.board_card = None
        self.round_idx = 0
        self.bets = [LEDUC_ANTE, LEDUC_ANTE]
        self.street_bets = [0, 0]
        self.raises_this_round = 0
        self.actions_this_round = 0
        self.current_player = 0
        self.is_terminal = False
        self.winner = None
        self.payoffs = [0.0, 0.0]
        self.round_histories = [[], []]
        return self

    def clone(self) -> LeducHoldemGame:
        """Return an independent copy of the current game state for CFR / tree traversal."""
        copy_game = LeducHoldemGame.__new__(LeducHoldemGame)
        copy_game._rng = self._rng
        copy_game.private_cards = list(self.private_cards)
        copy_game._hidden_board_card = self._hidden_board_card
        copy_game.board_card = self.board_card
        copy_game.round_idx = self.round_idx
        copy_game.bets = list(self.bets)
        copy_game.street_bets = list(self.street_bets)
        copy_game.raises_this_round = self.raises_this_round
        copy_game.actions_this_round = self.actions_this_round
        copy_game.current_player = self.current_player
        copy_game.is_terminal = self.is_terminal
        copy_game.winner = self.winner
        copy_game.payoffs = list(self.payoffs)
        copy_game.round_histories = [list(self.round_histories[0]), list(self.round_histories[1])]
        return copy_game

    @property
    def pot(self) -> int:
        return self.bets[0] + self.bets[1]

    def action_mask(self, player: int | None = None) -> np.ndarray:
        """Return ``int8[3]`` mask for ``[FOLD, CHECK_CALL, BET_RAISE]``."""
        mask = np.zeros(LEDUC_ACTION_DIM, dtype=np.int8)
        if self.is_terminal or self.current_player is None:
            return mask
        if player is not None:
            if isinstance(player, bool) or not isinstance(player, Integral) or int(player) not in (0, 1):
                raise ValueError(f"player must be 0 or 1, got {player!r}")
            if int(player) != self.current_player:
                return mask

        actor = self.current_player
        opp = 1 - actor
        facing_bet = self.street_bets[opp] > self.street_bets[actor]

        if facing_bet:
            mask[LeducAction.FOLD] = 1
        mask[LeducAction.CHECK_CALL] = 1
        if self.raises_this_round < LEDUC_MAX_RAISES_PER_ROUND:
            mask[LeducAction.BET_RAISE] = 1
        return mask

    def legal_actions(self) -> list[int]:
        """Return sorted list of legal integer action IDs at the current node."""
        mask = self.action_mask()
        return [idx for idx in range(LEDUC_ACTION_DIM) if mask[idx] == 1]

    def _advance_round_or_showdown(self) -> None:
        if self.round_idx == 0:
            self.round_idx = 1
            self.board_card = self._hidden_board_card
            self.street_bets = [0, 0]
            self.raises_this_round = 0
            self.actions_this_round = 0
            self.current_player = 0
            return

        self.is_terminal = True
        self.current_player = None
        assert self.board_card is not None
        s0 = leduc_hand_strength(self.private_cards[0], self.board_card)
        s1 = leduc_hand_strength(self.private_cards[1], self.board_card)
        pot_share = float(self.bets[0])
        if s0 > s1:
            self.winner = 0
            self.payoffs = [pot_share, -pot_share]
        elif s1 > s0:
            self.winner = 1
            self.payoffs = [-pot_share, pot_share]
        else:
            self.winner = None
            self.payoffs = [0.0, 0.0]

    def step(self, action: int | np.integer | LeducAction) -> tuple[bool, list[float]]:
        """Apply one legal action and return ``(is_terminal, payoffs)``."""
        if self.is_terminal or self.current_player is None:
            raise RuntimeError("Cannot step a terminal LeducHoldemGame")
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise ValueError(f"action must be an integer, got {action!r}")

        act_int = int(action)
        mask = self.action_mask()
        if not (0 <= act_int < LEDUC_ACTION_DIM) or mask[act_int] != 1:
            raise ValueError(f"Illegal Leduc action {act_int}; legal mask={mask.tolist()}")

        actor = self.current_player
        opp = 1 - actor
        self.round_histories[self.round_idx].append(act_int)
        self.actions_this_round += 1

        if act_int == LeducAction.FOLD:
            loss = float(self.bets[actor])
            self.is_terminal = True
            self.current_player = None
            self.winner = opp
            self.payoffs = [0.0, 0.0]
            self.payoffs[actor] = -loss
            self.payoffs[opp] = loss
        elif act_int == LeducAction.CHECK_CALL:
            to_call = self.street_bets[opp] - self.street_bets[actor]
            if to_call > 0:
                self.street_bets[actor] += to_call
                self.bets[actor] += to_call
                self._advance_round_or_showdown()
            elif self.actions_this_round >= 2:
                self._advance_round_or_showdown()
            else:
                self.current_player = opp
        else:  # LeducAction.BET_RAISE
            bet_size = LEDUC_ROUND_BET_SIZES[self.round_idx]
            to_call = self.street_bets[opp] - self.street_bets[actor]
            delta = to_call + bet_size
            self.street_bets[actor] += delta
            self.bets[actor] += delta
            self.raises_this_round += 1
            self.current_player = opp

        return self.is_terminal, list(self.payoffs)

    def info_state_str(self, player: int) -> str:
        """Return canonical CFR information-state string for ``player`` (``0`` or ``1``).

        Never leaks the opponent's private card or the hidden Round 2 board card during Round 1.
        """
        if isinstance(player, bool) or not isinstance(player, Integral) or int(player) not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player!r}")
        p = int(player)
        priv = LEDUC_RANK_NAMES[leduc_card_rank(self.private_cards[p])]
        board = (
            LEDUC_RANK_NAMES[leduc_card_rank(self.board_card)]
            if self.board_card is not None
            else "-"
        )
        r1 = "".join(_ACTION_HISTORY_CHARS[a] for a in self.round_histories[0])
        r2 = "".join(_ACTION_HISTORY_CHARS[a] for a in self.round_histories[1])
        hist = r1 if self.round_idx == 0 and not r2 else f"{r1}/{r2}"
        return f"p{p}:{priv}|{board}|{hist}"

    def encode_observation(self, player: int) -> np.ndarray:
        """Encode lossless ``float32[39]`` POMDP observation in ``[0.0, 1.0]`` for ``player``."""
        if isinstance(player, bool) or not isinstance(player, Integral) or int(player) not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player!r}")
        p = int(player)
        opp = 1 - p
        obs = np.zeros(LEDUC_OBS_DIM, dtype=np.float32)

        # [0:3] Private card rank one-hot (J, Q, K).
        obs[leduc_card_rank(self.private_cards[p])] = 1.0

        # [3:6] Public board card rank one-hot (zeros during Round 1).
        if self.board_card is not None:
            obs[3 + leduc_card_rank(self.board_card)] = 1.0

        # [6:8] Current betting round one-hot.
        obs[6 + self.round_idx] = 1.0

        # [8:10] Player seat one-hot.
        obs[8 + p] = 1.0

        # [10:15] Normalized commitment, pot, cost-to-call, and raises-this-round.
        to_call = max(0, self.street_bets[opp] - self.street_bets[p])
        obs[10] = self.bets[p] / _MAX_PLAYER_COMMITMENT
        obs[11] = self.bets[opp] / _MAX_PLAYER_COMMITMENT
        obs[12] = self.pot / _MAX_TOTAL_POT
        obs[13] = to_call / float(LEDUC_ROUND_BET_SIZES[1])
        obs[14] = self.raises_this_round / float(LEDUC_MAX_RAISES_PER_ROUND)

        # [15:27] Round 1 history (4 x 3 one-hot), [27:39] Round 2 history (4 x 3 one-hot).
        for round_i in range(2):
            base = 15 + round_i * (_MAX_ACTIONS_PER_ROUND * LEDUC_ACTION_DIM)
            for slot_i, act in enumerate(self.round_histories[round_i][:_MAX_ACTIONS_PER_ROUND]):
                obs[base + slot_i * LEDUC_ACTION_DIM + act] = 1.0

        return obs

    def encode_obs_dict(self, player: int) -> dict[str, np.ndarray]:
        """Return ``{'observation': float32[39], 'action_mask': int8[3]}`` for ``player``."""
        return {
            "observation": self.encode_observation(player),
            "action_mask": self.action_mask(player),
        }


class LeducAECEnv(AECEnv[str, dict[str, np.ndarray], int]):
    """PettingZoo 1.28 AECEnv wrapper around 2-player Leduc Hold'em."""

    metadata: dict[str, Any] = {
        "render_modes": ["ansi"],
        "name": "leduc_holdem_v0",
    }

    def __init__(self, render_mode: str | None = None) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected one of "
                f"{self.metadata['render_modes']} or None"
            )
        self.render_mode: str | None = render_mode
        self.game: LeducHoldemGame = LeducHoldemGame()
        self._rng: np.random.Generator = np.random.default_rng()

        self.possible_agents: list[str] = ["player_0", "player_1"]
        self._agent_to_player: dict[str, int] = {"player_0": 0, "player_1": 1}

        self.observation_spaces: dict[str, spaces.Dict] = {
            agent: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(LEDUC_OBS_DIM,),
                        dtype=np.float32,
                    ),
                    "action_mask": spaces.Box(
                        low=0,
                        high=1,
                        shape=(LEDUC_ACTION_DIM,),
                        dtype=np.int8,
                    ),
                }
            )
            for agent in self.possible_agents
        }
        self.action_spaces: dict[str, spaces.Discrete] = {
            agent: spaces.Discrete(LEDUC_ACTION_DIM) for agent in self.possible_agents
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

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, Integral):
                raise ValueError(f"seed must be an integer, got {seed!r}")
            self._rng = np.random.default_rng(int(seed))

        cards = options.get("cards") if options else None
        hand_seed = int(self._rng.integers(0, 2**31 - 1))
        self.game.reset(seed=hand_seed, cards=cards)

        self.agents = list(self.possible_agents)
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        assert self.game.current_player is not None
        self.agent_selection = self.possible_agents[self.game.current_player]

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        if agent not in self._agent_to_player:
            raise KeyError(f"Unknown agent {agent!r}")
        return self.game.encode_obs_dict(self._agent_to_player[agent])

    def info_state_str(self, agent: str | int) -> str:
        """Return canonical CFR information-state string for ``agent`` (name or seat index)."""
        player = self._agent_to_player[agent] if isinstance(agent, str) else int(agent)
        return self.game.info_state_str(player)

    def step(self, action: int | np.integer | LeducAction | None) -> None:
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
            return

        if action is None:
            raise ValueError("Live agent cannot take action=None")

        agent = self.agent_selection
        player = self._agent_to_player[agent]
        if self.game.is_terminal or self.game.current_player != player:
            raise RuntimeError(
                f"Actor mismatch: agent_selection={agent!r} (player {player}), "
                f"game.current_player={self.game.current_player}"
            )

        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        done, payoffs = self.game.step(action)

        if not done:
            assert self.game.current_player is not None
            self.agent_selection = self.possible_agents[self.game.current_player]
        else:
            self.rewards = {
                self.possible_agents[i]: float(payoffs[i]) for i in range(2)
            }
            self.terminations = {a: True for a in self.agents}
            self._deads_step_first()
        self._accumulate_rewards()

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        board_str = (
            leduc_card_to_str(self.game.board_card)
            if self.game.board_card is not None
            else "-"
        )
        p0 = leduc_card_to_str(self.game.private_cards[0])
        p1 = leduc_card_to_str(self.game.private_cards[1])
        return (
            f"Leduc Round={self.game.round_idx + 1} | Pot={self.game.pot} | "
            f"Board={board_str} | P0={p0}({self.game.bets[0]}) | "
            f"P1={p1}({self.game.bets[1]}) | Actor={self.game.current_player}"
        )

    def close(self) -> None:
        return None


__all__ = [
    "LEDUC_NUM_CARDS",
    "LEDUC_RANK_NAMES",
    "LEDUC_ANTE",
    "LEDUC_ROUND_BET_SIZES",
    "LEDUC_MAX_RAISES_PER_ROUND",
    "LEDUC_ACTION_DIM",
    "LEDUC_OBS_DIM",
    "LeducAction",
    "leduc_card_rank",
    "leduc_card_to_str",
    "leduc_hand_strength",
    "LeducHoldemGame",
    "LeducAECEnv",
]
