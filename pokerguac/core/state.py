"""Core NLHE table/hand state types, discrete RL actions, raw chip actions, and legal specs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

MIN_SEATS: int = 2
MAX_SEATS: int = 9
NUM_DISCRETE_ACTIONS: int = 6


class Street(IntEnum):
    """Betting streets and terminal showdown stage in Texas Hold'em."""

    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SHOWDOWN = 4


class PokerAction(IntEnum):
    """Discrete 6-action RL abstraction for No-Limit Texas Hold'em."""

    FOLD = 0
    CHECK_CALL = 1
    BET_33_POT = 2
    BET_75_POT = 3
    BET_POT = 4
    ALL_IN = 5


RawActionKind = Literal["fold", "check_call", "raise_to"]
AnteMode = Literal["individual", "bba"]


@dataclass(frozen=True)
class RawAction:
    """Exact integer chip action for Web UI controls and Computer-Use agents."""

    kind: RawActionKind
    raise_to: int | None = None


@dataclass(frozen=True)
class ActionRecord:
    """Immutable record of a validated player turn action within a hand."""

    seat: int
    street: Street
    kind: str
    chip_delta: int
    street_total: int
    pot_after: int
    discrete_action: PokerAction | None = None


@dataclass
class SeatState:
    """Mutable per-seat state across hands and within an active hand."""

    seat_idx: int
    player_id: str | None = None
    occupied: bool = False
    stack: int = 0
    initial_hand_stack: int = 0
    in_hand: bool = False
    folded: bool = False
    all_in: bool = False
    street_bet: int = 0
    total_committed: int = 0
    hole_cards: tuple[int, int] | None = None
    dead_committed: int = 0


@dataclass(frozen=True)
class LegalActionSpec:
    """Complete legal action specification and discrete 6-action mask for the current actor."""

    actor_seat: int
    cost_to_call: int
    call_delta: int
    can_fold: bool
    can_raise_open: bool
    min_raise_to: int
    max_raise_to: int
    action_mask: tuple[bool, bool, bool, bool, bool, bool]
    bucket_targets: dict[int, int]


__all__ = [
    "MIN_SEATS",
    "MAX_SEATS",
    "NUM_DISCRETE_ACTIONS",
    "Street",
    "PokerAction",
    "RawActionKind",
    "AnteMode",
    "RawAction",
    "ActionRecord",
    "SeatState",
    "LegalActionSpec",
]
