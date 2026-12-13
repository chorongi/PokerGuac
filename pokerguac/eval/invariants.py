"""Reusable invariant verification gates for the PokerGuac core NLHE engine."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from numbers import Integral
from typing import Any

import numpy as np

from pokerguac.core import (
    MAX_SEATS,
    MIN_SEATS,
    NUM_CARDS,
    NUM_DISCRETE_ACTIONS,
    ActionRecord,
    Deck,
    LegalActionSpec,
    PokerAction,
    PokerEngine,
    RawAction,
    Street,
)


def _clone_engine(engine: PokerEngine) -> PokerEngine:
    """Create a fast independent copy of ``PokerEngine`` without deepcopy overhead."""
    clone = object.__new__(PokerEngine)
    clone.max_seats = engine.max_seats
    clone.sb = engine.sb
    clone.bb = engine.bb
    clone.ante = engine.ante
    clone._clockwise_from = engine._clockwise_from
    clone.seats = [replace(seat) for seat in engine.seats]

    deck = object.__new__(Deck)
    deck._rng = engine._deck._rng
    deck._cards = engine._deck._cards.copy()
    deck._pos = engine._deck._pos
    clone._deck = deck

    clone.hand_in_progress = engine.hand_in_progress
    clone.hand_number = engine.hand_number
    clone.street = engine.street
    clone.board = engine.board.copy()
    clone.button_seat = engine.button_seat
    clone.sb_seat = engine.sb_seat
    clone.bb_seat = engine.bb_seat
    clone.actor_seat = engine.actor_seat

    clone.current_street_bet = engine.current_street_bet
    clone.last_full_raise_increment = engine.last_full_raise_increment
    clone.full_raise_count = engine.full_raise_count
    clone.last_acted_full_raise_count = engine.last_acted_full_raise_count.copy()
    clone.pending_to_act = engine.pending_to_act.copy()
    clone.action_history = engine.action_history.copy()

    clone._total_pot = engine._total_pot
    clone.side_pots = engine.side_pots.copy()
    clone.payouts = engine.payouts.copy()
    clone.hand_scores = engine.hand_scores.copy()
    clone.net_chips = engine.net_chips.copy()
    clone.rewards_bb = engine.rewards_bb.copy()
    return clone


def verify_hand_conservation(
    engine: PokerEngine,
    expected_total_chips: int | None = None,
) -> None:
    """Assert exact integer chip conservation during or at the end of a hand."""
    initial_total = sum(seat.initial_hand_stack for seat in engine.seats)
    if expected_total_chips is not None and initial_total != expected_total_chips:
        raise AssertionError(
            f"Initial stack sum {initial_total} != expected {expected_total_chips}"
        )

    committed_sum = sum(seat.total_committed for seat in engine.seats)
    if committed_sum != engine.total_pot:
        raise AssertionError(
            f"Committed sum {committed_sum} != engine.total_pot {engine.total_pot}"
        )

    if engine.hand_in_progress:
        live_total = sum(seat.stack + seat.total_committed for seat in engine.seats)
        if live_total != initial_total:
            raise AssertionError(
                f"Mid-hand chip drift: stack+committed={live_total} != initial={initial_total}"
            )
    else:
        end_total = sum(seat.stack for seat in engine.seats)
        if end_total != initial_total:
            raise AssertionError(
                f"End-hand chip drift: sum(end_stacks)={end_total} != sum(start_stacks)={initial_total}"
            )
        net_sum = sum(engine.net_chips.values())
        if net_sum != 0:
            raise AssertionError(f"sum(net_chips.values())={net_sum} != 0")
        if any(type(v) is not int for v in engine.net_chips.values()):
            raise AssertionError("net_chips values must be exact ints")
        if abs(sum(engine.rewards_bb.values())) >= 1e-12:
            raise AssertionError(
                f"rewards_bb sum {sum(engine.rewards_bb.values())} is non-zero"
            )
        payout_sum = sum(engine.payouts.values())
        if payout_sum != engine.total_pot:
            raise AssertionError(
                f"sum(payouts)={payout_sum} != total_pot={engine.total_pot}"
            )


def verify_card_disjointness(engine: PokerEngine) -> None:
    """Assert board has <= 5 unique cards and all dealt board/hole cards are valid and disjoint."""
    board = engine.board
    if len(board) > 5:
        raise AssertionError(f"Board has {len(board)} cards (expected <= 5)")
    if engine.hand_over and engine.street == Street.SHOWDOWN and len(board) != 5:
        raise AssertionError(
            f"Showdown ended with {len(board)} board cards instead of 5"
        )

    seen: set[int] = set()
    for card in board:
        if type(card) is not int or not (0 <= card < NUM_CARDS):
            raise AssertionError(f"Invalid board card {card!r}")
        if card in seen:
            raise AssertionError(f"Duplicate board card {card} in {board}")
        seen.add(card)

    for seat in engine.seats:
        if seat.hole_cards is None:
            continue
        if len(seat.hole_cards) != 2:
            raise AssertionError(
                f"Seat {seat.seat_idx} has invalid hole_cards {seat.hole_cards!r}"
            )
        for card in seat.hole_cards:
            if type(card) is not int or not (0 <= card < NUM_CARDS):
                raise AssertionError(
                    f"Seat {seat.seat_idx} has invalid hole card {card!r}"
                )
            if card in seen:
                raise AssertionError(
                    f"Card {card} duplicated across hole/board cards (seat {seat.seat_idx})"
                )
            seen.add(card)


def verify_action_mask(
    engine: PokerEngine,
    *,
    check_true_actions: bool = True,
) -> tuple[LegalActionSpec, int, int]:
    """Verify every masked-True discrete action succeeds and every masked-False action raises ValueError."""
    spec = engine.legal_actions()
    mask = spec.action_mask
    if len(mask) != NUM_DISCRETE_ACTIONS:
        raise AssertionError(f"Expected {NUM_DISCRETE_ACTIONS} mask entries, got {len(mask)}")

    if not mask[int(PokerAction.CHECK_CALL)]:
        raise AssertionError("CHECK_CALL must always be True for an active actor")
    if mask[int(PokerAction.FOLD)] != spec.can_fold:
        raise AssertionError("FOLD mask entry must equal spec.can_fold")
    if mask[int(PokerAction.ALL_IN)] != spec.can_raise_open:
        raise AssertionError("ALL_IN mask entry must equal spec.can_raise_open")

    true_checked = 0
    false_rejected = 0

    for idx in range(NUM_DISCRETE_ACTIONS):
        if mask[idx]:
            if check_true_actions:
                probe = _clone_engine(engine)
                record = probe.step(idx)
                if record.discrete_action != PokerAction(idx):
                    raise AssertionError(
                        f"Expected discrete_action {PokerAction(idx)}, got {record.discrete_action}"
                    )
                true_checked += 1
        else:
            try:
                engine.step(idx)
            except ValueError:
                false_rejected += 1
            else:
                raise AssertionError(
                    f"Masked-False discrete action {PokerAction(idx).name} did not raise ValueError"
                )

    return spec, true_checked, false_rejected


def verify_deterministic_replay(
    pre_hand_snapshot: PokerEngine,
    hand_seed: int,
    reset_stacks: int | Mapping[int, int] | None,
    actions: Sequence[int | PokerAction | RawAction],
    reference_engine: PokerEngine,
    reference_records: Sequence[ActionRecord] | None = None,
) -> None:
    """Replay ``(hand_seed, reset_stacks, actions)`` on ``pre_hand_snapshot`` and assert exact match."""
    replay = _clone_engine(pre_hand_snapshot)
    replay.start_hand(seed=hand_seed, reset_stacks=reset_stacks)

    replayed_records: list[ActionRecord] = []
    for action in actions:
        if not replay.hand_in_progress:
            raise AssertionError("Replay terminated earlier than reference hand")
        if isinstance(action, RawAction):
            rec = replay.step_raw(action)
        else:
            rec = replay.step(action)
        replayed_records.append(rec)

    if replay.hand_in_progress != reference_engine.hand_in_progress:
        raise AssertionError(
            f"Replay hand_in_progress={replay.hand_in_progress} != {reference_engine.hand_in_progress}"
        )
    if reference_records is not None and replayed_records != list(reference_records):
        raise AssertionError("Replayed ActionRecord list differs from reference")
    if replay.board != reference_engine.board:
        raise AssertionError(
            f"Replay board {replay.board} != reference {reference_engine.board}"
        )
    if replay.seats != reference_engine.seats:
        raise AssertionError("Replay seat states differ from reference")
    if replay.payouts != reference_engine.payouts:
        raise AssertionError(
            f"Replay payouts {replay.payouts} != reference {reference_engine.payouts}"
        )
    if replay.hand_scores != reference_engine.hand_scores:
        raise AssertionError(
            f"Replay hand_scores {replay.hand_scores} != reference {reference_engine.hand_scores}"
        )
    if replay.net_chips != reference_engine.net_chips:
        raise AssertionError(
            f"Replay net_chips {replay.net_chips} != reference {reference_engine.net_chips}"
        )
    if replay.rewards_bb != reference_engine.rewards_bb:
        raise AssertionError(
            f"Replay rewards_bb {replay.rewards_bb} != reference {reference_engine.rewards_bb}"
        )
    if replay.action_history != reference_engine.action_history:
        raise AssertionError("Replay action_history differs from reference")


def run_random_hands_invariant_check(
    num_hands: int,
    seat_counts: Sequence[int] = (2, 3, 6, 9),
    seed: int = 42,
    mix_raw_actions: bool = True,
    asymmetric_stacks: bool = True,
    ante_prob: float = 0.2,
) -> dict[str, Any]:
    """Run randomized hands verifying conservation, action masks, card disjointness, and replay."""
    if isinstance(num_hands, bool) or not isinstance(num_hands, Integral) or num_hands <= 0:
        raise ValueError(f"num_hands must be a positive integer, got {num_hands!r}")
    if not seat_counts:
        raise ValueError("seat_counts must be non-empty")
    validated_seats: list[int] = []
    for n in seat_counts:
        if isinstance(n, bool) or not isinstance(n, Integral) or not (MIN_SEATS <= int(n) <= MAX_SEATS):
            raise ValueError(
                f"Each seat count must be in {MIN_SEATS}..{MAX_SEATS}, got {n!r}"
            )
        validated_seats.append(int(n))
    if not (0.0 <= ante_prob <= 1.0):
        raise ValueError(f"ante_prob must be in [0.0, 1.0], got {ante_prob}")

    rng = np.random.default_rng(seed)
    engines: dict[int, PokerEngine] = {}
    for n in set(validated_seats):
        eng = PokerEngine(max_seats=n, sb=50, bb=100, ante=0)
        for idx in range(n):
            eng.seat_player(idx, f"p{idx}", 10_000)
        engines[n] = eng

    total_steps = 0
    masked_true_checked = 0
    masked_false_rejected = 0
    raw_raises_executed = 0
    ante_hands = 0

    t0 = time.perf_counter()

    for hand_idx in range(int(num_hands)):
        n_seats = validated_seats[hand_idx % len(validated_seats)]
        eng = engines[n_seats]

        ante = int(rng.choice((5, 10, 25))) if rng.random() < ante_prob else 0
        if ante > 0:
            ante_hands += 1
        eng.set_blinds(sb=50, bb=100, ante=ante)

        live_with_chips = sum(1 for seat in eng.seats if seat.stack > 0)
        reset_stacks: int | dict[int, int] | None
        if asymmetric_stacks:
            mode = hand_idx % 4
            if mode == 0:
                reset_stacks = {
                    i: int(rng.integers(15, 25_000)) for i in range(n_seats)
                }
            elif mode == 1:
                reset_stacks = 10_000
            elif mode == 2:
                reset_stacks = {
                    i: int(rng.integers(5, 600)) for i in range(n_seats)
                }
            elif live_with_chips >= 2:
                reset_stacks = None
            else:
                reset_stacks = {
                    i: int(rng.integers(100, 15_000)) for i in range(n_seats)
                }
        else:
            if hand_idx % 2 == 1 and live_with_chips >= 2:
                reset_stacks = None
            else:
                reset_stacks = 10_000

        pre_hand_snapshot = _clone_engine(eng)
        hand_seed = int(rng.integers(0, 2**31 - 1))
        eng.start_hand(seed=hand_seed, reset_stacks=reset_stacks)

        initial_total = sum(seat.initial_hand_stack for seat in eng.seats)
        verify_card_disjointness(eng)

        actions: list[int | RawAction] = []
        records: list[ActionRecord] = []
        hand_steps = 0

        while eng.hand_in_progress:
            hand_steps += 1
            if hand_steps > 200:
                raise AssertionError("Betting loop exceeded 200 steps in a single hand")

            verify_hand_conservation(eng, initial_total)
            verify_card_disjointness(eng)
            spec, t_cnt, f_cnt = verify_action_mask(eng, check_true_actions=True)
            masked_true_checked += t_cnt
            masked_false_rejected += f_cnt

            if mix_raw_actions and spec.can_raise_open and rng.random() < 0.15:
                target = int(rng.integers(spec.min_raise_to, spec.max_raise_to + 1))
                raw_act = RawAction(kind="raise_to", raise_to=target)
                rec = eng.step_raw(raw_act)
                actions.append(raw_act)
                raw_raises_executed += 1
            else:
                legal_indices = [i for i, ok in enumerate(spec.action_mask) if ok]
                chosen = legal_indices[int(rng.integers(0, len(legal_indices)))]
                rec = eng.step(chosen)
                actions.append(chosen)

            records.append(rec)
            total_steps += 1

        verify_hand_conservation(eng, initial_total)
        verify_card_disjointness(eng)
        verify_deterministic_replay(
            pre_hand_snapshot=pre_hand_snapshot,
            hand_seed=hand_seed,
            reset_stacks=reset_stacks,
            actions=actions,
            reference_engine=eng,
            reference_records=records,
        )

    elapsed = time.perf_counter() - t0
    return {
        "num_hands": int(num_hands),
        "total_steps": total_steps,
        "seat_counts": tuple(validated_seats),
        "seed": seed,
        "elapsed_sec": elapsed,
        "hands_per_sec": int(num_hands) / elapsed if elapsed > 0 else float("inf"),
        "steps_per_sec": total_steps / elapsed if elapsed > 0 else float("inf"),
        "chip_drift": 0,
        "masked_true_checked": masked_true_checked,
        "masked_false_rejected": masked_false_rejected,
        "raw_raises_executed": raw_raises_executed,
        "ante_hands": ante_hands,
        "replay_verified_hands": int(num_hands),
        "all_passed": True,
    }


__all__ = [
    "verify_hand_conservation",
    "verify_card_disjointness",
    "verify_action_mask",
    "verify_deterministic_replay",
    "run_random_hands_invariant_check",
]
