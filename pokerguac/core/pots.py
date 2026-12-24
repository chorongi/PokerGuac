"""Exact integer side-pot construction and pot settlement for 2-9 player NLHE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from numbers import Integral

DEFAULT_SB: int = 50
DEFAULT_BB: int = 100
DEFAULT_ANTE: int = 0
DEFAULT_STARTING_STACK: int = 10_000


@dataclass(frozen=True)
class SidePot:
    """A single pot slice with exact chip amount and eligible non-folded seats."""

    amount: int
    eligible_seats: tuple[int, ...]


def _validate_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    iv = _validate_int(value, name)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative, got {iv}")
    return iv


def build_side_pots(
    total_committed: Sequence[int],
    folded_seats: AbstractSet[int],
    *,
    dead_pot: int = 0,
) -> list[SidePot]:
    """Slice total commitments into main and side pots across active contributors.

    Dead money from folded seats is folded into the slices up to each folded
    player's commitment level; any dead money above the highest active
    commitment is added to the top pot so no chip is ever dropped. Any
    ``dead_pot`` (such as Big Blind Ante) is added to ``pots[0].amount``
    whenever ``pots`` is non-empty.
    """
    dead_pot_int = _validate_non_negative_int(dead_pot, "dead_pot")
    committed = [
        _validate_non_negative_int(amt, f"total_committed[{seat}]")
        for seat, amt in enumerate(total_committed)
    ]
    if sum(committed) == 0:
        return []

    folded = set(folded_seats)
    active_seats = [
        seat for seat, amt in enumerate(committed) if amt > 0 and seat not in folded
    ]
    if not active_seats:
        raise ValueError(
            "Cannot build side pots when chips are committed but no active non-folded seats remain"
        )

    levels = sorted({committed[seat] for seat in active_seats})
    pots: list[SidePot] = []
    prev_level = 0

    for level in levels:
        slice_amount = 0
        for amt in committed:
            if amt > prev_level:
                slice_amount += min(amt, level) - prev_level
        eligible = tuple(seat for seat in active_seats if committed[seat] >= level)
        pots.append(SidePot(amount=slice_amount, eligible_seats=eligible))
        prev_level = level

    max_active_level = levels[-1]
    excess_dead_money = sum(
        amt - max_active_level for amt in committed if amt > max_active_level
    )
    if excess_dead_money > 0:
        top_pot = pots[-1]
        pots[-1] = SidePot(
            amount=top_pot.amount + excess_dead_money,
            eligible_seats=top_pot.eligible_seats,
        )

    if dead_pot_int > 0 and pots:
        main_pot = pots[0]
        pots[0] = SidePot(
            amount=main_pot.amount + dead_pot_int,
            eligible_seats=main_pot.eligible_seats,
        )

    return pots


def settle_pots(
    total_committed: Sequence[int],
    folded_seats: AbstractSet[int],
    hand_scores: Mapping[int, int],
    button_seat: int,
    max_seats: int = 9,
    dead_pot: int = 0,
) -> tuple[list[int], list[SidePot]]:
    """Distribute each pot slice to its highest-scoring eligible seat(s).

    Odd remainder chips (``pot.amount % len(winners)``) are awarded 1 chip each
    to tied winners in clockwise seat order starting left of ``button_seat``.
    """
    num_seats = len(total_committed)
    max_seats_int = _validate_int(max_seats, "max_seats")
    if max_seats_int < 1:
        raise ValueError(f"max_seats must be >= 1, got {max_seats_int}")
    if num_seats > max_seats_int:
        raise ValueError(
            f"max_seats ({max_seats_int}) must be >= len(total_committed) ({num_seats})"
        )
    button_int = _validate_int(button_seat, "button_seat")
    if not (0 <= button_int < max_seats_int):
        raise ValueError(
            f"button_seat must be in 0..{max_seats_int - 1}, got {button_int}"
        )

    pots = build_side_pots(total_committed, folded_seats, dead_pot=dead_pot)
    payouts = [0] * num_seats
    clockwise_order = [
        (button_int + offset) % max_seats_int for offset in range(1, max_seats_int + 1)
    ]

    for pot in pots:
        if len(pot.eligible_seats) == 1:
            payouts[pot.eligible_seats[0]] += pot.amount
            continue

        best_score: int | None = None
        winner_set: set[int] = set()
        for seat in pot.eligible_seats:
            if seat not in hand_scores:
                raise ValueError(f"Missing hand score for eligible seat {seat}")
            score = _validate_int(hand_scores[seat], f"hand_scores[{seat}]")
            if best_score is None or score > best_score:
                best_score = score
                winner_set = {seat}
            elif score == best_score:
                winner_set.add(seat)

        base_share, remainder = divmod(pot.amount, len(winner_set))
        for seat in winner_set:
            payouts[seat] += base_share

        if remainder > 0:
            ordered_winners = [seat for seat in clockwise_order if seat in winner_set]
            for seat in ordered_winners[:remainder]:
                payouts[seat] += 1

    return payouts, pots
