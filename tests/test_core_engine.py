"""Unit, NLHE rule-edge-case, replay determinism, and 50k-hand zero-sum tests for core engine."""

from __future__ import annotations

import time
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import pokerguac.core as core
from pokerguac.core import (
    MAX_SEATS,
    ActionRecord,
    LegalActionSpec,
    PokerAction,
    PokerEngine,
    RawAction,
    SeatState,
    SidePot,
    Street,
)
from pokerguac.eval.invariants import (
    run_random_hands_invariant_check,
    verify_action_mask,
    verify_card_disjointness,
    verify_hand_conservation,
)


def test_public_exports_and_state_types() -> None:
    """pokerguac.core exports clean public API and state enums/dataclasses match spec."""
    assert MAX_SEATS == 9
    assert [int(s) for s in Street] == [0, 1, 2, 3, 4]
    assert Street.PREFLOP == 0
    assert Street.FLOP == 1
    assert Street.TURN == 2
    assert Street.RIVER == 3
    assert Street.SHOWDOWN == 4

    assert [int(a) for a in PokerAction] == [0, 1, 2, 3, 4, 5]
    assert PokerAction.FOLD == 0
    assert PokerAction.CHECK_CALL == 1
    assert PokerAction.BET_33_POT == 2
    assert PokerAction.BET_75_POT == 3
    assert PokerAction.BET_POT == 4
    assert PokerAction.ALL_IN == 5

    raw = RawAction(kind="raise_to", raise_to=300)
    assert raw.kind == "raise_to"
    assert raw.raise_to == 300
    with pytest.raises(FrozenInstanceError):
        raw.raise_to = 400  # type: ignore[misc]

    rec = ActionRecord(
        seat=0,
        street=Street.PREFLOP,
        kind="call",
        chip_delta=50,
        street_total=100,
        pot_after=200,
        discrete_action=PokerAction.CHECK_CALL,
    )
    assert rec.discrete_action == PokerAction.CHECK_CALL

    seat = SeatState(
        seat_idx=1,
        player_id="p1",
        occupied=True,
        stack=10_000,
        initial_hand_stack=10_000,
        in_hand=True,
        folded=False,
        all_in=False,
        street_bet=50,
        total_committed=50,
        hole_cards=(0, 51),
    )
    assert seat.hole_cards == (0, 51)

    for symbol in (
        "Deck",
        "evaluate_7cards",
        "SidePot",
        "build_side_pots",
        "settle_pots",
        "MAX_SEATS",
        "Street",
        "PokerAction",
        "RawAction",
        "ActionRecord",
        "SeatState",
        "LegalActionSpec",
        "PokerEngine",
    ):
        assert hasattr(core, symbol)


def test_constructor_and_tournament_hooks() -> None:
    """Constructor bounds and hand-boundary hooks enforce invariants and RuntimeError mid-hand."""
    for bad_seats in (0, 1, 10, -2, True):
        with pytest.raises(ValueError):
            PokerEngine(max_seats=bad_seats)  # type: ignore[arg-type]

    for bad_blinds in ((0, 100, 0), (-10, 100, 0), (100, 50, 0), (50, 100, -1)):
        with pytest.raises(ValueError):
            PokerEngine(sb=bad_blinds[0], bb=bad_blinds[1], ante=bad_blinds[2])

    eng = PokerEngine(max_seats=6, sb=50, bb=100, ante=0)
    eng.seat_player(0, "p0", 5_000)
    eng.seat_player(2, "p2", 8_000)

    # Duplicate seat or player_id rejected
    with pytest.raises(ValueError):
        eng.seat_player(0, "p9", 5_000)
    with pytest.raises(ValueError):
        eng.seat_player(4, "p0", 5_000)
    with pytest.raises(ValueError):
        eng.unseat_player(1)

    eng.set_blinds(sb=100, bb=200, ante=25)
    assert (eng.sb, eng.bb, eng.ante) == (100, 200, 25)

    eng.start_hand(seed=101)
    assert eng.hand_in_progress

    # All hand-boundary hooks raise RuntimeError while hand is in progress
    with pytest.raises(RuntimeError):
        eng.seat_player(4, "p4", 5_000)
    with pytest.raises(RuntimeError):
        eng.unseat_player(0)
    with pytest.raises(RuntimeError):
        eng.set_blinds(50, 100, 0)
    with pytest.raises(RuntimeError):
        eng.start_hand()

    # Finish hand via fold and verify unseat returns exact stack
    eng.step(PokerAction.FOLD)
    assert not eng.hand_in_progress
    assert eng.hand_over

    # Calling legal_actions / step / step_raw when no hand is in progress raises RuntimeError
    with pytest.raises(RuntimeError):
        eng.legal_actions()
    with pytest.raises(RuntimeError):
        eng.step(PokerAction.CHECK_CALL)
    with pytest.raises(RuntimeError):
        eng.step_raw(RawAction("check_call"))

    s0_expected = eng.seats[0].stack
    returned = eng.unseat_player(0)
    assert returned == s0_expected
    assert not eng.seats[0].occupied
    assert eng.seats[0].stack == 0


def test_blind_allin_immediate_runout_and_strict_action_validation() -> None:
    """Hands where <= 1 player has chips behind after blinds settle automatically; illegal inputs raise ValueError."""
    # Case 1: SB has 30, BB has 10_000 (SB=50, BB=100) -> SB all-in 30, BB covers at 100 -> immediate showdown
    eng = PokerEngine(max_seats=4, sb=50, bb=100)
    eng.seat_player(0, "short_sb", 30)
    eng.seat_player(2, "deep_bb", 10_000)
    eng.start_hand(seed=77)
    assert not eng.hand_in_progress
    assert eng.street == Street.SHOWDOWN
    assert len(eng.board) == 5
    assert sum(s.stack for s in eng.seats) == 10_030
    assert sum(eng.net_chips.values()) == 0

    # Case 2: Unseating the previous button seat still advances button clockwise cleanly
    eng.seat_player(1, "p1", 5_000)
    eng.seat_player(3, "p3", 5_000)
    eng.unseat_player(0)  # seat 0 was button in hand 1
    eng.start_hand(seed=78, reset_stacks={1: 5_000, 2: 5_000, 3: 5_000})
    assert eng.button_seat == 1
    assert eng.sb_seat == 2
    assert eng.bb_seat == 3
    assert eng.actor_seat == 1

    # Strict validation of malformed discrete & raw actions
    for bad_discrete in (-1, 6, 99, True, False, "fold"):
        with pytest.raises(ValueError):
            eng.step(bad_discrete)  # type: ignore[arg-type]

    spec = eng.legal_actions()
    for bad_raw in (
        RawAction("fold", raise_to=100),
        RawAction("check_call", raise_to=100),
        RawAction("raise_to", raise_to=None),
        RawAction("raise_to", raise_to=True),  # type: ignore[arg-type]
        RawAction("raise_to", raise_to=spec.min_raise_to - 1),
        RawAction("raise_to", raise_to=spec.max_raise_to + 1),
        RawAction("invalid_kind"),  # type: ignore[arg-type]
        "not_a_raw_action",
    ):
        with pytest.raises(ValueError):
            eng.step_raw(bad_raw)  # type: ignore[arg-type]


def test_heads_up_blinds_and_turn_order_across_all_streets() -> None:
    """In Heads-Up (2 active), Button == SB, acts first preflop and last on Flop/Turn/River."""
    eng = PokerEngine(max_seats=6, sb=50, bb=100)
    eng.seat_player(1, "alice", 10_000)
    eng.seat_player(4, "bob", 10_000)

    eng.start_hand(seed=42)
    assert eng.button_seat == 1
    assert eng.sb_seat == 1
    assert eng.bb_seat == 4
    assert eng.seats[1].street_bet == 50
    assert eng.seats[4].street_bet == 100
    assert eng.actor_seat == 1  # Button/SB acts FIRST preflop

    # Preflop: Button calls 50 -> BB gets option -> BB checks (cannot fold for free)
    spec_sb = eng.legal_actions()
    assert spec_sb.cost_to_call == 50
    assert spec_sb.can_fold is True
    eng.step(PokerAction.CHECK_CALL)

    assert eng.street == Street.PREFLOP
    assert eng.actor_seat == 4  # BB preflop option
    spec_bb = eng.legal_actions()
    assert spec_bb.cost_to_call == 0
    assert spec_bb.can_fold is False
    with pytest.raises(ValueError):
        eng.step(PokerAction.FOLD)
    eng.step(PokerAction.CHECK_CALL)

    # Flop, Turn, River: BB (seat 4) acts FIRST, Button (seat 1) acts LAST
    for expected_street, expected_board_len in (
        (Street.FLOP, 3),
        (Street.TURN, 4),
        (Street.RIVER, 5),
    ):
        assert eng.street == expected_street
        assert len(eng.board) == expected_board_len
        assert eng.actor_seat == 4
        eng.step(PokerAction.CHECK_CALL)
        assert eng.actor_seat == 1
        eng.step(PokerAction.CHECK_CALL)

    assert not eng.hand_in_progress
    assert eng.street == Street.SHOWDOWN
    assert len(eng.board) == 5
    assert sum(eng.net_chips.values()) == 0
    assert sum(s.stack for s in eng.seats) == 20_000

    # Next hand: button rotates clockwise from seat 1 to seat 4
    eng.start_hand(seed=43)
    assert eng.button_seat == 4
    assert eng.sb_seat == 4
    assert eng.bb_seat == 1
    assert eng.actor_seat == 4


def test_6max_and_9max_blind_utg_and_postflop_turn_order() -> None:
    """Verify exact clockwise blind, UTG preflop, and post-button postflop turn order on 6-Max and 9-Max."""
    for table_size in (6, 9):
        eng = PokerEngine(max_seats=table_size, sb=50, bb=100, ante=0)
        for s_idx in range(table_size):
            eng.seat_player(s_idx, f"p{s_idx}", 10_000)

        eng.start_hand(seed=100 + table_size)
        assert eng.button_seat == 0
        assert eng.sb_seat == 1
        assert eng.bb_seat == 2

        # Preflop: UTG (seat 3) through BB (seat 2) in exact clockwise order
        expected_preflop = list(range(3, table_size)) + [0, 1, 2]
        observed_preflop: list[int] = []
        while eng.hand_in_progress and eng.street == Street.PREFLOP:
            assert eng.actor_seat is not None
            observed_preflop.append(eng.actor_seat)
            eng.step(PokerAction.CHECK_CALL)
        assert observed_preflop == expected_preflop

        # Postflop (Flop, Turn, River): SB (seat 1) through BTN (seat 0) clockwise
        expected_postflop = list(range(1, table_size)) + [0]
        for expected_street in (Street.FLOP, Street.TURN, Street.RIVER):
            assert eng.street == expected_street
            observed_street: list[int] = []
            while eng.hand_in_progress and eng.street == expected_street:
                assert eng.actor_seat is not None
                observed_street.append(eng.actor_seat)
                eng.step(PokerAction.CHECK_CALL)
            assert observed_street == expected_postflop

        assert not eng.hand_in_progress
        assert eng.street == Street.SHOWDOWN
        assert len(eng.board) == 5
        verify_hand_conservation(eng, table_size * 10_000)


def test_voluntary_all_in_preflop_autorunout_and_uncontested_street_folds() -> None:
    """Preflop all-in auto-runs out 5 cards with 0 prompts; flop/turn fold wins deal 0 extra cards."""
    # 1. Voluntary preflop all-in + call -> immediate 5-card showdown with 0 further prompts
    eng = PokerEngine(max_seats=2, sb=50, bb=100)
    eng.seat_player(0, "p0", 5_000)
    eng.seat_player(1, "p1", 5_000)
    eng.start_hand(seed=555)
    assert eng.actor_seat == 0

    eng.step(PokerAction.ALL_IN)
    assert eng.hand_in_progress
    assert eng.actor_seat == 1

    eng.step(PokerAction.CHECK_CALL)
    assert not eng.hand_in_progress
    assert eng.street == Street.SHOWDOWN
    assert eng.actor_seat is None
    assert len(eng.board) == 5
    assert len(eng.action_history) == 2
    verify_hand_conservation(eng, 10_000)

    # 2. Uncontested fold win on Flop deals 0 Turn/River cards
    eng.start_hand(seed=556, reset_stacks=5_000)
    eng.step(PokerAction.CHECK_CALL)  # SB/BTN calls
    eng.step(PokerAction.CHECK_CALL)  # BB checks
    assert eng.street == Street.FLOP
    assert len(eng.board) == 3
    eng.step_raw(RawAction("raise_to", 200))  # BB bets 200
    eng.step(PokerAction.FOLD)  # BTN folds
    assert not eng.hand_in_progress
    assert eng.street == Street.FLOP
    assert len(eng.board) == 3
    assert eng.hand_scores == {}
    verify_hand_conservation(eng, 10_000)

    # 3. Uncontested fold win on Turn deals 0 River cards
    eng.start_hand(seed=557, reset_stacks=5_000)
    eng.step(PokerAction.CHECK_CALL)
    eng.step(PokerAction.CHECK_CALL)
    eng.step(PokerAction.CHECK_CALL)
    eng.step(PokerAction.CHECK_CALL)
    assert eng.street == Street.TURN
    assert len(eng.board) == 4
    eng.step_raw(RawAction("raise_to", 300))  # BB bets 300
    eng.step(PokerAction.FOLD)  # BTN folds
    assert not eng.hand_in_progress
    assert eng.street == Street.TURN
    assert len(eng.board) == 4
    assert eng.hand_scores == {}
    verify_hand_conservation(eng, 10_000)


def test_elimination_button_movement_and_blind_escalation() -> None:
    """Eliminated seats (stack == 0) are skipped cleanly as button advances and blinds escalate."""
    eng = PokerEngine(max_seats=4, sb=50, bb=100, ante=0)
    for i in range(4):
        eng.seat_player(i, f"p{i}", 1_000)

    # Hand 1: BTN=0, SB=1, BB=2, UTG=3. Seat 1 (SB, 100 chips) calls all-in and busts naturally.
    eng.start_hand(seed=1, reset_stacks={0: 1_000, 1: 100, 2: 5_000, 3: 1_000})
    assert (eng.button_seat, eng.sb_seat, eng.bb_seat) == (0, 1, 2)
    eng.step(PokerAction.FOLD)  # UTG (3)
    eng.step(PokerAction.FOLD)  # BTN (0)
    eng.step(PokerAction.CHECK_CALL)  # SB (1) calls remaining 50 -> all-in vs BB (2)
    assert not eng.hand_in_progress
    assert eng.seats[1].stack == 0

    # Escalate blinds between hands; next hand (no reset_stacks) skips busted seat 1
    eng.set_blinds(sb=100, bb=200, ante=25)
    eng.start_hand(seed=2)
    assert eng.seats[1].in_hand is False
    assert eng.button_seat == 2  # skipped busted seat 1
    assert eng.sb_seat == 3
    assert eng.bb_seat == 0
    assert eng.seats[3].street_bet == 100
    assert eng.seats[3].total_committed == 125
    assert eng.seats[0].street_bet == 200
    assert eng.seats[0].total_committed == 225

    # Finish hand via folds and eliminate seat 3 -> drops to 2-player Heads-Up (0 & 2)
    eng.step(PokerAction.FOLD)  # BTN (2)
    eng.step(PokerAction.FOLD)  # SB (3)
    eng.start_hand(seed=3, reset_stacks={0: 3_000, 1: 0, 2: 3_000, 3: 0})
    assert eng.button_seat == 0
    assert eng.sb_seat == 0  # Heads-Up: Button == SB
    assert eng.bb_seat == 2
    assert eng.actor_seat == 0


def test_multiway_positions_antes_and_short_blinds() -> None:
    """Multi-way positions (BTN, SB, BB, UTG), antes excluded from street_bet, and short BB rules."""
    eng = PokerEngine(max_seats=6, sb=50, bb=100, ante=10)
    for idx in (0, 2, 3, 5):
        eng.seat_player(idx, f"p{idx}", 5_000)

    eng.start_hand(seed=7)
    assert eng.button_seat == 0
    assert eng.sb_seat == 2
    assert eng.bb_seat == 3
    assert eng.actor_seat == 5  # UTG = next_active(bb_seat=3)

    # Antes (10 * 4 = 40) are in total_committed, NOT street_bet
    assert eng.seats[0].street_bet == 0 and eng.seats[0].total_committed == 10
    assert eng.seats[2].street_bet == 50 and eng.seats[2].total_committed == 60
    assert eng.seats[3].street_bet == 100 and eng.seats[3].total_committed == 110
    assert eng.seats[5].street_bet == 0 and eng.seats[5].total_committed == 10
    assert eng.total_pot == 40 + 50 + 100

    # All call around to Flop -> first active clockwise from button (seat 0) is seat 2 (SB)
    eng.step(PokerAction.CHECK_CALL)  # seat 5
    eng.step(PokerAction.CHECK_CALL)  # seat 0
    eng.step(PokerAction.CHECK_CALL)  # seat 2
    eng.step(PokerAction.CHECK_CALL)  # seat 3 (BB option)
    assert eng.street == Street.FLOP
    assert eng.actor_seat == 2

    # Reset with short BB (BB has 40 total -> 10 ante + 30 blind < SB 50)
    eng.start_hand(seed=8, reset_stacks={0: 5_000, 2: 5_000, 3: 5_000, 5: 40})
    # Button advances 0 -> 2, SB = 3 (posts 50), BB = 5 (posts 10 ante + 30 BB = all-in)
    assert eng.button_seat == 2
    assert eng.sb_seat == 3
    assert eng.bb_seat == 5
    assert eng.seats[5].all_in is True
    assert eng.seats[5].street_bet == 30
    assert eng.current_street_bet == 100  # TDA Rule 42: >= 2 non-all-in live players -> full BB
    assert eng.last_full_raise_increment == 100  # still full BB


def test_non_reopening_short_all_in_vs_full_raise() -> None:
    """Short all-in does not reopen raising for seats that already acted at current full_raise_count."""
    eng = PokerEngine(max_seats=4, sb=50, bb=100)
    # Seat 0: BTN (5000), Seat 1: SB (160 total), Seat 2: BB (5000), Seat 3: UTG (5000)
    eng.seat_player(0, "btn", 5_000)
    eng.seat_player(1, "sb_short", 160)
    eng.seat_player(2, "bb", 5_000)
    eng.seat_player(3, "utg", 5_000)

    eng.start_hand(seed=99)
    assert (eng.button_seat, eng.sb_seat, eng.bb_seat, eng.actor_seat) == (0, 1, 2, 3)

    # UTG (seat 3) makes a full raise to 300 (+200 increment -> last_full_raise_increment = 200)
    eng.step_raw(RawAction("raise_to", 300))
    assert eng.full_raise_count == 1
    assert eng.last_full_raise_increment == 200

    # BTN (seat 0) calls 300 (acts at full_raise_count == 1)
    eng.step_raw(RawAction("check_call"))

    # SB (seat 1) had 160 initial stack (50 posted, 110 behind < cost_to_call 250 -> capped call!)
    # Wait: 160 <= 300, let's test a true short all-in ABOVE 300 (e.g. 420, increment +120 < 200)!
    eng.start_hand(
        seed=99,
        reset_stacks={0: 5_000, 1: 420, 2: 5_000, 3: 5_000},
    )
    # Button rotated to seat 1! Let's check positions: BTN=1 (420), SB=2, BB=3, UTG=0
    assert (eng.button_seat, eng.sb_seat, eng.bb_seat, eng.actor_seat) == (1, 2, 3, 0)

    # UTG (seat 0) raises to 300 (increment = 200 >= 100 -> full_raise_count = 1, last_inc = 200)
    eng.step_raw(RawAction("raise_to", 300))
    assert eng.full_raise_count == 1
    assert eng.last_full_raise_increment == 200

    # BTN (seat 1, stack 420) shoves short all-in to 420 (increment = 120 < 200)
    spec_btn = eng.legal_actions()
    assert spec_btn.actor_seat == 1
    assert spec_btn.can_raise_open is True
    assert spec_btn.min_raise_to == 420
    assert spec_btn.max_raise_to == 420
    assert spec_btn.action_mask == (True, True, False, False, False, True)
    eng.step(PokerAction.ALL_IN)

    # Short all-in did NOT increment full_raise_count or shrink last_full_raise_increment
    assert eng.full_raise_count == 1
    assert eng.last_full_raise_increment == 200
    assert eng.current_street_bet == 420

    # SB (seat 2) has NOT acted yet (-1 < 1) -> raising IS open with min_raise_to = 420 + 200 = 620!
    spec_sb = eng.legal_actions()
    assert spec_sb.actor_seat == 2
    assert spec_sb.can_raise_open is True
    assert spec_sb.min_raise_to == 620
    eng.step_raw(RawAction("fold"))

    # BB (seat 3) has NOT acted yet (-1 < 1) -> calls 420 (instead of raising)
    spec_bb = eng.legal_actions()
    assert spec_bb.actor_seat == 3
    assert spec_bb.can_raise_open is True
    assert spec_bb.min_raise_to == 620
    eng.step_raw(RawAction("check_call"))

    # Action returns to UTG (seat 0), who ALREADY acted at full_raise_count == 1!
    # UTG owes 120 to match 420, so UTG can FOLD or CALL, but CANNOT re-raise!
    spec_utg = eng.legal_actions()
    assert spec_utg.actor_seat == 0
    assert spec_utg.cost_to_call == 120
    assert spec_utg.can_raise_open is False
    assert spec_utg.action_mask == (True, True, False, False, False, False)
    with pytest.raises(ValueError):
        eng.step_raw(RawAction("raise_to", 800))
    with pytest.raises(ValueError):
        eng.step(PokerAction.ALL_IN)

    eng.step(PokerAction.CHECK_CALL)
    assert eng.street == Street.FLOP


def test_pot_bucket_rounding_deduplication_and_fold_win_board_freeze() -> None:
    """Verify exact half-up pot targets, tiny-pot bucket deduplication, and immediate fold settlement."""
    # 1) Exact half-up check on 3-way preflop (SB=50, BB=100 -> pot=150, UTG call_delta=100 -> pot_after_call=250)
    eng = PokerEngine(max_seats=3, sb=50, bb=100)
    for i in range(3):
        eng.seat_player(i, f"p{i}", 10_000)
    eng.start_hand(seed=12)
    spec = eng.legal_actions()
    # pot_after_call = 250, current_street_bet = 100, min_raise_to = 200
    # 33%: 100 + half_up(250/3 = 83.33) = 183 (< 200 -> masked out!)
    # 75%: 100 + half_up(750/4 = 187.5) = 100 + 188 = 288
    # 100%: 100 + 250 = 350
    assert spec.action_mask == (True, True, False, True, True, True)
    assert spec.bucket_targets == {
        int(PokerAction.BET_75_POT): 288,
        int(PokerAction.BET_POT): 350,
        int(PokerAction.ALL_IN): 10_000,
    }

    # Fold win preflop deals ZERO community cards
    eng.step(PokerAction.FOLD)  # UTG (seat 0) folds
    eng.step(PokerAction.FOLD)  # SB (seat 1) folds
    assert not eng.hand_in_progress
    assert eng.street == Street.PREFLOP
    assert eng.board == []
    assert eng.net_chips == {0: 0, 1: -50, 2: 50}
    assert eng.rewards_bb == {0: 0.0, 1: -0.5, 2: 0.5}

    # 2) Tiny pot deduplication (sb=1, bb=1 -> postflop pot=2, min_raise_to=1)
    tiny = PokerEngine(max_seats=2, sb=1, bb=1)
    tiny.seat_player(0, "a", 100)
    tiny.seat_player(1, "b", 100)
    tiny.start_hand(seed=5)
    tiny.step(PokerAction.CHECK_CALL)
    tiny.step(PokerAction.CHECK_CALL)
    assert tiny.street == Street.FLOP
    # pot_after_call = 2, current_street_bet = 0, min_raise_to = 1:
    # 33%: half_up(2/3) = 1 (legal)
    # 75%: half_up(6/4 = 1.5) = 2 (legal)
    # 100%: 2 (duplicate of 75% target=2 -> masked False!)
    flop_spec = tiny.legal_actions()
    assert flop_spec.action_mask == (False, True, True, True, False, True)
    assert flop_spec.bucket_targets == {
        int(PokerAction.BET_33_POT): 1,
        int(PokerAction.BET_75_POT): 2,
        int(PokerAction.ALL_IN): 99,
    }


def test_deterministic_replay_gate() -> None:
    """Identical (seed, action_sequence) produces bitwise-identical states and terminal payoffs."""
    rng = np.random.default_rng(1234)

    for seed in range(25):
        stacks = {i: int(rng.integers(250, 15_000)) for i in range(6)}
        e1 = PokerEngine(max_seats=6, sb=50, bb=100, ante=10)
        e2 = PokerEngine(max_seats=6, sb=50, bb=100, ante=10)
        for i in range(6):
            e1.seat_player(i, f"p{i}", stacks[i])
            e2.seat_player(i, f"p{i}", stacks[i])

        e1.start_hand(seed=seed)
        e2.start_hand(seed=seed)

        while e1.hand_in_progress:
            s1 = e1.legal_actions()
            s2 = e2.legal_actions()
            assert s1 == s2

            if s1.can_raise_open and rng.random() < 0.2:
                target = int(rng.integers(s1.min_raise_to, s1.max_raise_to + 1))
                raw = RawAction(kind="raise_to", raise_to=target)
                r1 = e1.step_raw(raw)
                r2 = e2.step_raw(raw)
                assert r1.discrete_action is None
            else:
                legal_idxs = [idx for idx, ok in enumerate(s1.action_mask) if ok]
                chosen = int(rng.choice(legal_idxs))
                r1 = e1.step(chosen)
                r2 = e2.step(chosen)
            assert r1 == r2

        assert not e2.hand_in_progress
        assert e1.board == e2.board
        assert e1.seats == e2.seats
        assert e1.net_chips == e2.net_chips
        assert e1.rewards_bb == e2.rewards_bb


def test_invariants_module_random_hands_gate() -> None:
    """Reusable pokerguac.eval.invariants gate checks conservation, masks, cards, and replay."""
    stats = run_random_hands_invariant_check(
        num_hands=1_000,
        seat_counts=(2, 3, 6, 9),
        seed=20260417,
        mix_raw_actions=True,
        asymmetric_stacks=True,
        ante_prob=0.25,
    )
    assert stats["all_passed"] is True
    assert stats["chip_drift"] == 0
    assert stats["num_hands"] == 1_000
    assert stats["replay_verified_hands"] == 1_000
    assert stats["raw_raises_executed"] > 0
    assert stats["ante_hands"] > 0
    assert stats["masked_true_checked"] > 0
    assert stats["masked_false_rejected"] > 0


def test_50k_random_hands_zero_sum_and_mask_compliance() -> None:
    """50,000 randomized hands across 2, 3, 6, 9 players conserve exact integer chips with mixed raw/discrete play."""
    rng = np.random.default_rng(20260417)
    table_sizes = (2, 3, 6, 9)
    hands_per_format = 12_500  # 4 * 12,500 = 50,000 hands

    t0 = time.perf_counter()
    total_hands = 0

    for n_players in table_sizes:
        eng = PokerEngine(max_seats=n_players, sb=50, bb=100, ante=0)
        for i in range(n_players):
            eng.seat_player(i, f"p{i}", 10_000)

        stack_map: dict[int, int] = {}
        for h in range(hands_per_format):
            ante = int(rng.choice((5, 10, 25))) if rng.random() < 0.2 else 0
            eng.set_blinds(sb=50, bb=100, ante=ante)

            if h % 4 == 0:
                # Asymmetric short/deep tournament stacks (15..25_000 chips)
                for i in range(n_players):
                    stack_map[i] = int(rng.integers(15, 25_000))
                eng.start_hand(reset_stacks=stack_map)
            elif h % 4 == 1 or sum(1 for s in eng.seats if s.stack > 0) < 2:
                eng.start_hand(reset_stacks=10_000)
            else:
                # Multi-hand stack carry-over mode (including bust-outs)
                eng.start_hand()

            initial_total = sum(s.initial_hand_stack for s in eng.seats)
            steps = 0

            while eng.hand_in_progress:
                steps += 1
                assert steps <= 200, "Infinite betting loop detected"

                # Every conserved chip is either in a seat stack or total_committed
                assert (
                    sum(s.stack + s.total_committed for s in eng.seats) == initial_total
                )

                # Verify mask-False actions raise ValueError (checked on every 10th hand for high throughput)
                if h % 10 == 0:
                    spec, _, _ = verify_action_mask(eng, check_true_actions=False)
                    verify_card_disjointness(eng)
                else:
                    spec = eng.legal_actions()

                # Exercise off-tree RawAction raises 15% of the time when raising is open
                if spec.can_raise_open and rng.random() < 0.15:
                    target = int(
                        rng.integers(spec.min_raise_to, spec.max_raise_to + 1)
                    )
                    eng.step_raw(RawAction(kind="raise_to", raise_to=target))
                else:
                    mask = spec.action_mask
                    legal_count = sum(mask)
                    pick = int(rng.integers(0, legal_count))
                    chosen_action = 0
                    seen = 0
                    for idx, ok in enumerate(mask):
                        if ok:
                            if seen == pick:
                                chosen_action = idx
                                break
                            seen += 1
                    eng.step(chosen_action)

            verify_hand_conservation(eng, initial_total)
            verify_card_disjointness(eng)
            total_hands += 1

    elapsed = time.perf_counter() - t0
    hands_per_sec = total_hands / elapsed
    print(f"\n[50k fuzz] {total_hands:,} hands in {elapsed:.2f}s ({hands_per_sec:,.0f} hands/sec), chip_drift=0")
    assert total_hands == 50_000
    assert hands_per_sec > 1_000
    assert elapsed < 30.0, f"50,000 hands took {elapsed:.2f}s"


def test_no_raising_when_all_opponents_all_in() -> None:
    """Covering player facing an all-in with zero other non-all-in opponents cannot raise."""
    eng = PokerEngine(max_seats=2, sb=50, bb=100)
    eng.seat_player(0, "shover", 1_000)
    eng.seat_player(1, "coverer", 5_000)
    eng.start_hand(seed=301)

    assert eng.actor_seat == 0
    eng.step(PokerAction.ALL_IN)

    assert eng.hand_in_progress
    assert eng.actor_seat == 1
    spec = eng.legal_actions()
    assert spec.cost_to_call == 900
    assert spec.can_fold is True
    assert spec.can_raise_open is False
    assert spec.min_raise_to == 0
    assert spec.max_raise_to == 0
    assert spec.action_mask == (True, True, False, False, False, False)
    assert spec.bucket_targets == {}

    with pytest.raises(ValueError):
        eng.step(PokerAction.ALL_IN)
    with pytest.raises(ValueError):
        eng.step_raw(RawAction("raise_to", 2_000))

    eng.step(PokerAction.CHECK_CALL)
    assert not eng.hand_in_progress
    assert eng.street == Street.SHOWDOWN
    verify_hand_conservation(eng, 6_000)


def test_tda_rule_42_short_bb_3handed_and_headsup_autorunout() -> None:
    """TDA Rule 42: 3-handed short-BB still prices limp at 1 BB / min-raise 2 BB; HU short-BB < SB auto-runs out."""
    # 1) 3-handed where BB has 30 (< SB 50 < BB 100): BTN must pay 1 BB (100) to limp, 2 BB (200) min-raise.
    eng = PokerEngine(max_seats=3, sb=50, bb=100)
    eng.seat_player(0, "btn", 5_000)
    eng.seat_player(1, "sb", 5_000)
    eng.seat_player(2, "short_bb", 30)
    eng.start_hand(seed=302)

    assert eng.current_street_bet == 100
    assert eng.seats[2].all_in is True
    assert eng.actor_seat == 0
    spec_btn = eng.legal_actions()
    assert spec_btn.cost_to_call == 100
    assert spec_btn.can_raise_open is True
    assert spec_btn.min_raise_to == 200

    # If BTN folds, SB already has 50 >= max_other_bet (30) and is sole non-all-in player -> immediate auto-runout
    eng.step(PokerAction.FOLD)
    assert not eng.hand_in_progress
    assert eng.street == Street.SHOWDOWN
    assert len(eng.board) == 5
    verify_hand_conservation(eng, 10_030)

    # 2) Heads-Up where BB posts 30 (< SB 50): capped at max(50, 30) = 50 -> SB already covers -> immediate auto-runout
    hu = PokerEngine(max_seats=2, sb=50, bb=100)
    hu.seat_player(0, "btn_sb", 5_000)
    hu.seat_player(1, "short_bb", 30)
    hu.start_hand(seed=303)

    assert not hu.hand_in_progress
    assert hu.street == Street.SHOWDOWN
    assert len(hu.board) == 5
    assert hu.action_history == []
    verify_hand_conservation(hu, 5_030)


def test_unseat_all_players_resets_button_seat() -> None:
    """Unseating the last occupied seat resets button_seat to None."""
    eng = PokerEngine(max_seats=4, sb=50, bb=100)
    eng.seat_player(0, "p0", 1_000)
    eng.seat_player(2, "p2", 1_000)
    eng.start_hand(seed=304)
    assert eng.button_seat == 0

    eng.step(PokerAction.FOLD)
    assert not eng.hand_in_progress

    eng.unseat_player(0)
    assert eng.button_seat == 0  # seat 2 still occupied
    eng.unseat_player(2)
    assert eng.button_seat is None  # table fully empty -> reset to None

    eng.seat_player(1, "p1", 1_000)
    eng.seat_player(3, "p3", 1_000)
    eng.start_hand(seed=305)
    assert eng.button_seat == 1


def test_bba_ante_mode_validation_and_set_blinds() -> None:
    """ante_mode defaults to 'individual', validates strictly, and toggles/preserves via set_blinds."""
    default_eng = PokerEngine(max_seats=4, sb=50, bb=100, ante=10)
    assert default_eng.ante_mode == "individual"
    assert default_eng.dead_pot == 0

    for bad_mode in ("", "BBA", "big_blind", "none", None, 123, True):
        with pytest.raises(ValueError):
            PokerEngine(sb=50, bb=100, ante=100, ante_mode=bad_mode)  # type: ignore[arg-type]

    eng = PokerEngine(max_seats=4, sb=50, bb=100, ante=100, ante_mode="bba")
    assert eng.ante_mode == "bba"
    assert eng.dead_pot == 0

    # Invalid ante_mode in set_blinds raises ValueError without mutating existing config
    with pytest.raises(ValueError):
        eng.set_blinds(sb=100, bb=200, ante=200, ante_mode="invalid")
    assert (eng.sb, eng.bb, eng.ante, eng.ante_mode) == (50, 100, 100, "bba")

    # ante_mode=None preserves current ante_mode
    eng.set_blinds(sb=100, bb=200, ante=200)
    assert (eng.sb, eng.bb, eng.ante, eng.ante_mode) == (100, 200, 200, "bba")

    # Explicit ante_mode toggles between 'individual' and 'bba'
    eng.set_blinds(sb=100, bb=200, ante=25, ante_mode="individual")
    assert (eng.sb, eng.bb, eng.ante, eng.ante_mode) == (100, 200, 25, "individual")
    eng.set_blinds(sb=150, bb=300, ante=300, ante_mode="bba")
    assert (eng.sb, eng.bb, eng.ante, eng.ante_mode) == (150, 300, 300, "bba")


def test_bba_tda_rule_17_big_blind_first_short_and_exact_stacks() -> None:
    """TDA Rule 17 Big-Blind-First handles BB < bb, bb < BB < bb+ante, and BB == bb+ante."""
    # (a) BB stack < bb (60 < 100): live BB takes all 60, 0 BBA posted
    eng_a = PokerEngine(max_seats=3, sb=50, bb=100, ante=100, ante_mode="bba")
    eng_a.seat_player(0, "btn", 5_000)
    eng_a.seat_player(1, "sb", 5_000)
    eng_a.seat_player(2, "bb_short", 60)
    eng_a.start_hand(seed=10)
    assert (eng_a.button_seat, eng_a.sb_seat, eng_a.bb_seat) == (0, 1, 2)
    bb_a = eng_a.seats[2]
    assert bb_a.street_bet == 60
    assert bb_a.total_committed == 60
    assert bb_a.dead_committed == 0
    assert bb_a.stack == 0
    assert bb_a.all_in is True
    assert eng_a.dead_pot == 0
    assert eng_a.total_pot == 110
    assert eng_a.actor_seat == 0
    assert 2 not in eng_a.pending_to_act

    # (b) bb < BB stack < bb + ante (140): live BB gets priority (100), partial BBA (40)
    eng_b = PokerEngine(max_seats=3, sb=50, bb=100, ante=100, ante_mode="bba")
    eng_b.seat_player(0, "btn", 5_000)
    eng_b.seat_player(1, "sb", 5_000)
    eng_b.seat_player(2, "bb_partial", 140)
    eng_b.start_hand(seed=11)
    bb_b = eng_b.seats[2]
    assert bb_b.street_bet == 100
    assert bb_b.total_committed == 100
    assert bb_b.dead_committed == 40
    assert bb_b.stack == 0
    assert bb_b.all_in is True
    assert eng_b.dead_pot == 40
    assert eng_b.total_pot == 190
    assert eng_b.current_street_bet == 100
    assert eng_b.actor_seat == 0
    assert 2 not in eng_b.pending_to_act
    # BTN faces cost_to_call == 100 (live BB only, NOT 140)
    assert eng_b.legal_actions().cost_to_call == 100
    # If BTN and SB both fold, BB wins full total_pot (50 + 100 + 40 = 190)
    eng_b.step(PokerAction.FOLD)
    eng_b.step(PokerAction.FOLD)
    assert not eng_b.hand_in_progress
    assert eng_b.seats[2].stack == 190
    assert eng_b.net_chips == {0: 0, 1: -50, 2: 50}
    assert sum(s.stack for s in eng_b.seats) == 10_140

    # (c) BB stack == bb + ante (200): full BB (100) + full BBA (100) -> BB all-in, pending_to_act skips BB
    eng_c = PokerEngine(max_seats=3, sb=50, bb=100, ante=100, ante_mode="bba")
    eng_c.seat_player(0, "btn", 5_000)
    eng_c.seat_player(1, "sb", 5_000)
    eng_c.seat_player(2, "bb_exact", 200)
    eng_c.start_hand(seed=12)
    bb_c = eng_c.seats[2]
    assert bb_c.street_bet == 100
    assert bb_c.total_committed == 100
    assert bb_c.dead_committed == 100
    assert bb_c.stack == 0
    assert bb_c.all_in is True
    assert eng_c.dead_pot == 100
    assert eng_c.total_pot == 250
    assert eng_c.pending_to_act == {0, 1}
    assert eng_c.actor_seat == 0

    # BTN calls 100, SB calls 50 -> BB is all-in so street closes cleanly to FLOP between BTN & SB
    eng_c.step(PokerAction.CHECK_CALL)
    assert eng_c.actor_seat == 1
    eng_c.step(PokerAction.CHECK_CALL)
    assert eng_c.hand_in_progress
    assert eng_c.street == Street.FLOP
    assert eng_c.actor_seat == 1  # SB acts first postflop
    while eng_c.hand_in_progress:
        eng_c.step(PokerAction.CHECK_CALL)
    assert sum(s.stack for s in eng_c.seats) == 10_200
    assert sum(eng_c.net_chips.values()) == 0

    # (c2) HU with BB stack == bb + ante (200): BTN/SB calls -> immediate showdown
    hu_exact = PokerEngine(max_seats=2, sb=50, bb=100, ante=100, ante_mode="bba")
    hu_exact.seat_player(0, "btn_sb", 5_000)
    hu_exact.seat_player(1, "bb_exact", 200)
    hu_exact.start_hand(seed=13)
    assert hu_exact.pending_to_act == {0}
    assert hu_exact.actor_seat == 0
    hu_exact.step(PokerAction.CHECK_CALL)
    assert not hu_exact.hand_in_progress
    assert hu_exact.street == Street.SHOWDOWN
    assert len(hu_exact.board) == 5
    assert sum(s.stack for s in hu_exact.seats) == 5_200
    assert sum(hu_exact.net_chips.values()) == 0


@pytest.mark.parametrize("table_size", [2, 3, 6, 9])
def test_bba_deep_stack_across_table_sizes_and_fold_win(table_size: int) -> None:
    """Deep-stack BBA across 2p/3p/6p/9p charges only BB, preserves live_pots, and settles fold wins."""
    eng = PokerEngine(max_seats=table_size, sb=50, bb=100, ante=100, ante_mode="bba")
    for s_idx in range(table_size):
        eng.seat_player(s_idx, f"p{s_idx}", 10_000)

    eng.start_hand(seed=200 + table_size)
    assert eng.dead_pot == 100
    assert eng.total_pot == 250  # SB 50 + BB 100 + BBA 100

    for s in eng.seats:
        if s.seat_idx == eng.bb_seat:
            assert s.street_bet == 100
            assert s.total_committed == 100
            assert s.dead_committed == 100
            assert s.stack == 9_800
        elif s.seat_idx == eng.sb_seat:
            assert s.street_bet == 50
            assert s.total_committed == 50
            assert s.dead_committed == 0
            assert s.stack == 9_950
        else:
            assert s.street_bet == 0
            assert s.total_committed == 0
            assert s.dead_committed == 0
            assert s.stack == 10_000

    live = eng.live_pots()
    assert sum(p.amount for p in live) == 250

    # Fold everyone except the first actor to verify uncontested fold win includes dead_pot
    first_actor = eng.actor_seat
    assert first_actor is not None
    eng.step_raw(RawAction("raise_to", 300))
    while eng.hand_in_progress:
        eng.step(PokerAction.FOLD)

    assert not eng.hand_in_progress
    expected_profit = 200 if table_size == 2 else 250
    assert eng.seats[first_actor].stack == 10_000 + expected_profit
    assert eng.net_chips[first_actor] == expected_profit
    assert sum(s.stack for s in eng.seats) == table_size * 10_000
    assert sum(eng.net_chips.values()) == 0


def test_bba_short_stack_all_in_wins_full_dead_pot_bb_gets_uncalled_excess() -> None:
    """Short-stack (< BB) winning showdown under BBA wins full main pot + full BBA; BB gets uncalled live excess."""
    saw_short_win = False
    saw_bb_win = False
    for seed in range(20):
        eng = PokerEngine(max_seats=2, sb=50, bb=100, ante=100, ante_mode="bba")
        eng.seat_player(0, "short_sb", 40)
        eng.seat_player(1, "deep_bb", 5_000)
        eng.start_hand(seed=seed)

        # Immediate runout because short_sb is all-in for 40 < BB=100
        assert not eng.hand_in_progress
        assert eng.street == Street.SHOWDOWN
        assert eng.dead_pot == 100
        assert eng.total_pot == 240  # 40 (SB) + 100 (BB) + 100 (BBA)
        assert eng.side_pots == [
            SidePot(amount=180, eligible_seats=(0, 1)),  # 40*2 + 100 dead_pot
            SidePot(amount=60, eligible_seats=(1,)),  # 60 uncalled live BB excess
        ]
        assert sum(s.stack for s in eng.seats) == 5_040
        assert sum(eng.net_chips.values()) == 0

        s0_score = eng.hand_scores[0]
        s1_score = eng.hand_scores[1]
        if s0_score > s1_score:
            assert eng.payouts == {0: 180, 1: 60}
            assert eng.net_chips == {0: 140, 1: -140}
            saw_short_win = True
        elif s1_score > s0_score:
            assert eng.payouts == {0: 0, 1: 240}
            assert eng.net_chips == {0: -40, 1: 40}
            saw_bb_win = True
        else:
            assert eng.payouts == {0: 90, 1: 150}
            assert eng.net_chips == {0: 50, 1: -50}

        if saw_short_win and saw_bb_win:
            break

    assert saw_short_win and saw_bb_win


def test_bba_clone_mid_hand_preserves_state_independently() -> None:
    """PokerEngine.clone() preserves ante_mode, dead_pot, and SeatState.dead_committed."""
    eng = PokerEngine(max_seats=4, sb=50, bb=100, ante=100, ante_mode="bba")
    for i in range(4):
        eng.seat_player(i, f"p{i}", 5_000)
    eng.start_hand(seed=404)
    eng.step_raw(RawAction("raise_to", 250))  # UTG raises

    cloned = eng.clone()
    assert cloned.ante_mode == "bba"
    assert cloned.dead_pot == 100
    assert cloned.total_pot == eng.total_pot
    assert cloned.bb_seat == eng.bb_seat
    assert cloned.bb_seat is not None
    assert cloned.seats[cloned.bb_seat].dead_committed == 100
    assert cloned.live_pots() == eng.live_pots()

    # Finish cloned hand independently without mutating original engine
    while cloned.hand_in_progress:
        cloned.step(PokerAction.CHECK_CALL)
    assert not cloned.hand_in_progress
    assert eng.hand_in_progress
    assert eng.dead_pot == 100
    assert eng.seats[eng.bb_seat].dead_committed == 100
    assert sum(s.stack for s in cloned.seats) == 20_000
    assert sum(cloned.net_chips.values()) == 0


def test_bba_4000_random_hands_zero_sum_fuzz() -> None:
    """4,000 randomized BBA hands across 2..9 players with asymmetric short stacks conserve exact chips."""
    rng = np.random.default_rng(20260501)
    seat_counts = (2, 3, 4, 5, 6, 7, 8, 9)
    hands_per_count = 500  # 8 * 500 = 4,000 hands

    for n_players in seat_counts:
        eng = PokerEngine(max_seats=n_players, sb=50, bb=100, ante=100, ante_mode="bba")
        for i in range(n_players):
            eng.seat_player(i, f"p{i}", 1_000)

        for h in range(hands_per_count):
            # Vary ante (including BB-sized 100 and 2xBB 200) and mix asymmetric short stacks
            ante = int(rng.choice((50, 100, 200)))
            eng.set_blinds(sb=50, bb=100, ante=ante)

            mode = h % 3
            if mode == 0:
                # Target TDA Rule 17 edge regimes: <sb, sb..bb, bb..bb+ante, ==bb+ante, deep
                choices = (25, 50, 75, 100, 140, 100 + ante, 500, 5_000)
                stack_map = {i: int(rng.choice(choices)) for i in range(n_players)}
                eng.start_hand(reset_stacks=stack_map)
            elif mode == 1:
                stack_map = {
                    i: int(rng.integers(10, 2_500)) for i in range(n_players)
                }
                eng.start_hand(reset_stacks=stack_map)
            else:
                if sum(1 for s in eng.seats if s.stack > 0) >= 2:
                    eng.start_hand()
                else:
                    eng.start_hand(reset_stacks=1_000)

            initial_total = sum(s.initial_hand_stack for s in eng.seats)
            steps = 0
            while eng.hand_in_progress:
                steps += 1
                assert steps <= 200, "Infinite betting loop detected in BBA fuzz"

                # Mid-hand chip conservation & dead_pot accounting
                assert eng.dead_pot == sum(s.dead_committed for s in eng.seats)
                assert (
                    sum(s.total_committed + s.dead_committed for s in eng.seats)
                    == eng.total_pot
                )
                assert (
                    sum(
                        s.stack + s.total_committed + s.dead_committed
                        for s in eng.seats
                    )
                    == initial_total
                )
                assert sum(p.amount for p in eng.live_pots()) == eng.total_pot

                spec = eng.legal_actions()
                if spec.can_raise_open and rng.random() < 0.15:
                    target = int(rng.integers(spec.min_raise_to, spec.max_raise_to + 1))
                    eng.step_raw(RawAction(kind="raise_to", raise_to=target))
                else:
                    legal_idxs = [idx for idx, ok in enumerate(spec.action_mask) if ok]
                    eng.step(legal_idxs[int(rng.integers(0, len(legal_idxs)))])

            # Terminal exact integer chip conservation
            assert eng.dead_pot == sum(s.dead_committed for s in eng.seats)
            assert sum(s.stack for s in eng.seats) == initial_total
            assert sum(eng.net_chips.values()) == 0
            assert sum(eng.payouts.values()) == eng.total_pot
            assert sum(p.amount for p in eng.side_pots) == eng.total_pot
