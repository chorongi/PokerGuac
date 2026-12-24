"""Unit and fuzz tests for pokerguac.core.pots."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pokerguac.core.pots import (
    DEFAULT_ANTE,
    DEFAULT_BB,
    DEFAULT_SB,
    DEFAULT_STARTING_STACK,
    SidePot,
    build_side_pots,
    settle_pots,
)


def test_constants_and_side_pot_dataclass() -> None:
    """Default blind/stack constants and frozen SidePot dataclass match spec."""
    assert DEFAULT_SB == 50
    assert DEFAULT_BB == 100
    assert DEFAULT_ANTE == 0
    assert DEFAULT_STARTING_STACK == 10_000

    pot = SidePot(amount=300, eligible_seats=(0, 2))
    assert pot.amount == 300
    assert pot.eligible_seats == (0, 2)
    with pytest.raises(FrozenInstanceError):
        pot.amount = 400  # type: ignore[misc]


def test_heads_up_equal_asymmetric_and_fold_win() -> None:
    """Heads-up pots handle equal bets, uncalled all-in overbet, and fold wins."""
    # Equal commitment, seat 1 wins
    payouts, pots = settle_pots(
        total_committed=[500, 500],
        folded_seats=set(),
        hand_scores={0: 100, 1: 200},
        button_seat=0,
        max_seats=2,
    )
    assert pots == [SidePot(amount=1000, eligible_seats=(0, 1))]
    assert payouts == [0, 1000]
    assert sum(payouts) == 1000

    # Asymmetric heads-up all-in: seat 0 commits 300 and wins main pot, seat 1 gets 700 uncalled back
    payouts, pots = settle_pots(
        total_committed=[300, 1000],
        folded_seats=set(),
        hand_scores={0: 500, 1: 200},
        button_seat=0,
        max_seats=2,
    )
    assert pots == [
        SidePot(amount=600, eligible_seats=(0, 1)),
        SidePot(amount=700, eligible_seats=(1,)),
    ]
    assert payouts == [600, 700]
    assert sum(payouts) == 1300

    # Fold win with empty hand_scores
    payouts, pots = settle_pots(
        total_committed=[50, 300],
        folded_seats={0},
        hand_scores={},
        button_seat=0,
        max_seats=2,
    )
    assert pots == [SidePot(amount=350, eligible_seats=(1,))]
    assert payouts == [0, 350]


def test_three_way_asymmetric_all_in_side_pots() -> None:
    """3-way asymmetric all-in creates main pot, side pot, and uncalled top slice."""
    # Seat 0: 100 (best hand), Seat 1: 300 (second best), Seat 2: 700 (worst hand)
    committed = [100, 300, 700]
    payouts, pots = settle_pots(
        total_committed=committed,
        folded_seats=set(),
        hand_scores={0: 900, 1: 500, 2: 100},
        button_seat=0,
    )
    assert pots == [
        SidePot(amount=300, eligible_seats=(0, 1, 2)),
        SidePot(amount=400, eligible_seats=(1, 2)),
        SidePot(amount=400, eligible_seats=(2,)),
    ]
    assert payouts == [300, 400, 400]
    assert sum(payouts) == sum(committed)


def test_four_way_asymmetric_all_in_side_pots() -> None:
    """4-way asymmetric all-ins slice accurately across all 4 tiers."""
    committed = [100, 250, 600, 1000]
    # Seat 0 wins main (100*4=400); Seat 2 beats Seat 1 in side1 (150*3=450)
    # and wins side2 (350*2=700); Seat 3 takes uncalled top bet (400).
    payouts, pots = settle_pots(
        total_committed=committed,
        folded_seats=set(),
        hand_scores={0: 7000, 1: 2000, 2: 5000, 3: 1000},
        button_seat=2,
    )
    assert pots == [
        SidePot(amount=400, eligible_seats=(0, 1, 2, 3)),
        SidePot(amount=450, eligible_seats=(1, 2, 3)),
        SidePot(amount=700, eligible_seats=(2, 3)),
        SidePot(amount=400, eligible_seats=(3,)),
    ]
    assert payouts == [400, 0, 1150, 400]
    assert sum(payouts) == sum(committed)


def test_folded_dead_money_below_between_and_above_thresholds() -> None:
    """Dead money from folded seats merges cleanly without dropping a single chip."""
    # Below (seat 0: 50 folded) and between (seat 2: 200 folded) active levels (100, 400)
    committed = [50, 100, 200, 400, 400]
    payouts, pots = settle_pots(
        total_committed=committed,
        folded_seats={0, 2},
        hand_scores={1: 900, 3: 400, 4: 800},
        button_seat=0,
    )
    # Slice <= 100: 50 + 100 + 100 + 100 + 100 = 450, eligible (1, 3, 4) -> seat 1 wins
    # Slice 100..400: 0 + 0 + 100 + 300 + 300 = 700, eligible (3, 4) -> seat 4 wins
    assert pots == [
        SidePot(amount=450, eligible_seats=(1, 3, 4)),
        SidePot(amount=700, eligible_seats=(3, 4)),
    ]
    assert payouts == [0, 450, 0, 0, 700]
    assert sum(payouts) == sum(committed)

    # Folded dead money strictly ABOVE highest active threshold (seat 2 folded after putting 500)
    committed_above = [100, 200, 500]
    payouts_above, pots_above = settle_pots(
        total_committed=committed_above,
        folded_seats={2},
        hand_scores={0: 900, 1: 200},
        button_seat=1,
    )
    # Main <= 100: 100 + 100 + 100 = 300, eligible (0, 1) -> seat 0 wins
    # Top 100..200 + 300 excess dead money = 500, eligible (1,) -> seat 1 claims
    assert pots_above == [
        SidePot(amount=300, eligible_seats=(0, 1)),
        SidePot(amount=500, eligible_seats=(1,)),
    ]
    assert payouts_above == [300, 500, 0]
    assert sum(payouts_above) == sum(committed_above)


def test_uncalled_top_bets_and_all_but_one_folded() -> None:
    """Sole eligible seat claims uncalled top slice or fold-win pot without hand_scores."""
    # Uncalled top slice with only showdown scores for contested main pot
    committed = [150, 150, 600]
    payouts, pots = settle_pots(
        total_committed=committed,
        folded_seats=set(),
        hand_scores={0: 300, 1: 300, 2: 100},
        button_seat=0,
    )
    assert pots == [
        SidePot(amount=450, eligible_seats=(0, 1, 2)),
        SidePot(amount=450, eligible_seats=(2,)),
    ]
    assert payouts == [225, 225, 450]

    # All-but-one folded: sole active player claims all dead money cleanly
    payouts_fold, pots_fold = settle_pots(
        total_committed=[50, 100, 250, 500, 0],
        folded_seats={0, 1, 2},
        hand_scores={},
        button_seat=0,
    )
    assert pots_fold == [SidePot(amount=900, eligible_seats=(3,))]
    assert payouts_fold == [0, 0, 0, 900, 0]


def test_split_pot_odd_chips_clockwise_from_button() -> None:
    """Odd remainder chips are awarded 1 each clockwise starting left of button_seat."""
    # 3-way split of 101 chips (30 each from {1, 4, 7} + 11 dead money from folded seat 0)
    # 101 // 3 = 33 rem 2; Button at 5 -> clockwise from left of button: 6, 7, 8, 0, 1, 2, 3, 4, 5
    # Winners in clockwise order: [7, 1, 4] -> seats 7 and 1 get +1 chip
    payouts, pots = settle_pots(
        total_committed=[11, 30, 0, 0, 30, 0, 0, 30, 0],
        folded_seats={0},
        hand_scores={1: 500, 4: 500, 7: 500},
        button_seat=5,
        max_seats=9,
    )
    assert pots == [SidePot(amount=101, eligible_seats=(1, 4, 7))]
    assert payouts == [0, 34, 0, 0, 33, 0, 0, 34, 0]
    assert sum(payouts) == 101

    # When button itself (seat 7) is a tied winner, button is last in clockwise order
    payouts_btn, _ = settle_pots(
        total_committed=[11, 30, 0, 0, 30, 0, 0, 30, 0],
        folded_seats={0},
        hand_scores={1: 500, 4: 500, 7: 500},
        button_seat=7,
        max_seats=9,
    )
    # Clockwise from 8: 8, 0, 1, 2, 3, 4, 5, 6, 7 -> winners [1, 4, 7]
    assert payouts_btn == [0, 34, 0, 0, 34, 0, 0, 33, 0]
    assert sum(payouts_btn) == 101

    # 6-max table wrap-around: button=5, tied winners {0, 3} with 101 chips + 150 dead money = 251
    # 251 // 2 = 125, rem = 1; left of button=5 is seat 0 -> seat 0 gets 126, seat 3 gets 125
    payouts_6max, pots_6max = settle_pots(
        total_committed=[100, 51, 0, 100, 0, 0],
        folded_seats={1},
        hand_scores={0: 777, 3: 777},
        button_seat=5,
        max_seats=6,
    )
    assert pots_6max == [SidePot(amount=251, eligible_seats=(0, 3))]
    assert payouts_6max == [126, 0, 0, 125, 0, 0]


def test_zero_pot_and_validation_errors() -> None:
    """Zero commitments yield empty pots; invalid inputs raise ValueError."""
    assert build_side_pots([0, 0, 0], set()) == []
    payouts, pots = settle_pots([0, 0, 0], set(), {}, button_seat=0)
    assert payouts == [0, 0, 0]
    assert pots == []

    with pytest.raises(ValueError):
        build_side_pots([-10, 100], set())

    with pytest.raises(ValueError):
        build_side_pots([True, 100], set())  # type: ignore[list-item]

    with pytest.raises(ValueError):
        build_side_pots([50, 100], {0, 1})

    with pytest.raises(ValueError):
        settle_pots([100, 100], set(), {0: 100}, button_seat=0)

    with pytest.raises(ValueError):
        settle_pots([100, 100], set(), {0: 100, 1: 200}, button_seat=5, max_seats=4)

    with pytest.raises(ValueError):
        settle_pots([100, 100, 100], set(), {0: 1, 1: 2, 2: 3}, button_seat=0, max_seats=2)

    for bad_dead in (-1, -100, True, False, 1.5, "50"):
        with pytest.raises(ValueError):
            build_side_pots([0, 0], set(), dead_pot=bad_dead)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            settle_pots(
                [0, 0], set(), {}, button_seat=0, dead_pot=bad_dead  # type: ignore[arg-type]
            )


def test_dead_pot_bba_main_pot_and_short_stack_all_in() -> None:
    """Dead pot (BBA) goes exclusively into pots[0] so short-stack (< BB) all-in wins full BBA."""
    # Short-stack seat 0 posts 30 (< BB=100), BB seat 1 posts 100 live + 100 dead_pot.
    # Seat 0 wins showdown -> gets 30*2 + 100 (full dead_pot) = 160; BB gets 70 uncalled live excess.
    payouts, pots = settle_pots(
        total_committed=[30, 100],
        folded_seats=set(),
        hand_scores={0: 900, 1: 200},
        button_seat=0,
        max_seats=2,
        dead_pot=100,
    )
    assert pots == [
        SidePot(amount=160, eligible_seats=(0, 1)),
        SidePot(amount=70, eligible_seats=(1,)),
    ]
    assert payouts == [160, 70]
    assert sum(payouts) == 30 + 100 + 100

    # Multi-way side pots with dead_pot: dead_pot enters pots[0] only, not side pots
    # Seat 0: 40 (best), Seat 1: 200 (worst), Seat 2: 500 (2nd best), dead_pot=100
    pots_multi = build_side_pots([40, 200, 500], set(), dead_pot=100)
    assert pots_multi == [
        SidePot(amount=220, eligible_seats=(0, 1, 2)),  # 40*3 + 100 dead_pot
        SidePot(amount=320, eligible_seats=(1, 2)),  # 160*2
        SidePot(amount=300, eligible_seats=(2,)),  # 300 uncalled
    ]
    payouts_multi, _ = settle_pots(
        total_committed=[40, 200, 500],
        folded_seats=set(),
        hand_scores={0: 999, 1: 100, 2: 500},
        button_seat=0,
        max_seats=3,
        dead_pot=100,
    )
    assert payouts_multi == [220, 0, 620]
    assert sum(payouts_multi) == 40 + 200 + 500 + 100

    # Uncontested fold win with dead_pot awards full pot including dead_pot
    payouts_fold, pots_fold = settle_pots(
        total_committed=[50, 100],
        folded_seats={0},
        hand_scores={},
        button_seat=0,
        max_seats=2,
        dead_pot=100,
    )
    assert pots_fold == [SidePot(amount=250, eligible_seats=(1,))]
    assert payouts_fold == [0, 250]

    # Zero commitments with dead_pot > 0 returns empty pots safely
    assert build_side_pots([0, 0], set(), dead_pot=100) == []
    p_zero, pots_zero = settle_pots([0, 0], set(), {}, button_seat=0, dead_pot=100)
    assert p_zero == [0, 0]
    assert pots_zero == []


def test_fuzz_1000_random_cases_chip_conservation() -> None:
    """1,000 randomized pot configurations conserve exact integer chip totals."""
    rng = np.random.default_rng(20250304)

    for _ in range(1000):
        num_seats = int(rng.integers(2, 10))
        max_seats = int(rng.integers(num_seats, 10))
        button_seat = int(rng.integers(0, max_seats))

        committed = [
            int(rng.choice([0, 1, 50, 100, int(rng.integers(1, 5000))]))
            for _ in range(num_seats)
        ]
        # Force duplicate levels occasionally to test tied all-in slices
        if num_seats >= 3 and rng.random() < 0.35:
            src = int(rng.integers(0, num_seats))
            dst = int(rng.integers(0, num_seats))
            committed[dst] = committed[src]

        positive_seats = [s for s, amt in enumerate(committed) if amt > 0]
        folded: set[int] = set()
        if positive_seats:
            for s in positive_seats:
                if rng.random() < 0.4:
                    folded.add(s)
            if len(folded) == len(positive_seats):
                folded.remove(positive_seats[int(rng.integers(0, len(positive_seats)))])

        # Generate scores with frequent ties
        hand_scores = {
            s: int(rng.integers(1, 25))
            for s in range(num_seats)
            if committed[s] > 0 and s not in folded
        }

        payouts, pots = settle_pots(
            total_committed=committed,
            folded_seats=folded,
            hand_scores=hand_scores,
            button_seat=button_seat,
            max_seats=max_seats,
        )

        total = sum(committed)
        assert len(payouts) == num_seats
        assert all(type(p) is int and p >= 0 for p in payouts)
        assert sum(payouts) == total
        assert sum(pot.amount for pot in pots) == total
        assert all(type(pot.amount) is int and pot.amount > 0 for pot in pots)
        for s in range(num_seats):
            if s in folded or committed[s] == 0:
                assert payouts[s] == 0
