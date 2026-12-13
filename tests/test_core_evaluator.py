"""Unit, combinatorial equivalence, v1 bug-regression, and throughput tests for pokerguac.core.cards."""

from __future__ import annotations

import math
import time
from itertools import combinations, permutations

import numpy as np
import pytest

from pokerguac import CARD_DECK_DIR
from pokerguac.core.cards import (
    FLUSH_LOOKUP,
    MAX_HAND_SCORE,
    MIN_HAND_SCORE,
    NON_FLUSH_LOOKUP,
    NUM_CARDS,
    PRIMES,
    RANKS,
    SUITS,
    Deck,
    HandCategory,
    card_asset_name,
    card_from_str,
    card_rank,
    card_suit,
    card_to_pretty,
    card_to_str,
    cards_from_str,
    evaluate_7cards,
    evaluate_cards,
    hand_category,
)


def test_card_encoding_and_string_helpers() -> None:
    """Cards 0..51 map cleanly to rank=card//4, suit=card%4, strings, pretty text, and PNG assets."""
    assert RANKS == "23456789tjqka"
    assert SUITS == "cdhs"
    assert card_from_str("2c") == 0
    assert card_from_str("2C") == 0
    assert card_from_str("As") == 51
    assert card_from_str("as") == 51
    assert card_from_str("AS") == 51
    assert card_to_str(0) == "2c"
    assert card_to_str(51) == "as"
    assert card_to_pretty(0) == "2♣"
    assert card_to_pretty(51) == "A♠"
    assert card_asset_name(51) == "as.png"

    seen_strs: set[str] = set()
    for c in range(NUM_CARDS):
        assert card_rank(c) == c // 4
        assert card_suit(c) == c % 4
        s = card_to_str(c)
        seen_strs.add(s)
        assert card_from_str(s) == c
        assert card_from_str(s.upper()) == c
        assert (CARD_DECK_DIR / card_asset_name(c)).is_file()

    assert len(seen_strs) == 52
    assert cards_from_str("2c 4d, 6h 8s Tc") == [
        card_from_str("2c"),
        card_from_str("4d"),
        card_from_str("6h"),
        card_from_str("8s"),
        card_from_str("Tc"),
    ]

    for bad_str in ("", "a", "10s", "1c", "ax", "asx"):
        with pytest.raises(ValueError):
            card_from_str(bad_str)

    for bad_card in (-1, 52, 100, True):
        with pytest.raises(ValueError):
            card_to_str(bad_card)  # type: ignore[arg-type]


def test_deck_determinism_and_dealing() -> None:
    """Deck uses np.random.Generator reproducibly and deals all 52 distinct cards."""
    d1 = Deck(seed=12345)
    d2 = Deck(rng=np.random.default_rng(12345))
    d3 = Deck(seed=99999)

    assert isinstance(d1.rng, np.random.Generator)
    assert len(d1) == 52
    assert d1.remaining == 52

    hand1 = d1.deal(7)
    hand2 = d2.deal(7)
    assert hand1 == hand2
    assert all(type(c) is int for c in hand1)
    assert len(d1) == 45

    rest1 = [d1.deal_one() for _ in range(45)]
    assert len(d1) == 0
    assert sorted(hand1 + rest1) == list(range(52))
    assert d3.cards != d2.cards

    with pytest.raises(ValueError):
        d1.deal_one()
    with pytest.raises(ValueError):
        d2.deal(46)
    with pytest.raises(ValueError):
        d2.deal(-1)

    d1.reset(seed=12345)
    assert d1.deal(7) == hand2


def test_lookup_table_sizes_and_score_bijection() -> None:
    """FLUSH_LOOKUP (8192) and NON_FLUSH_LOOKUP (73,775) cover all 7,462 5-card equivalence classes."""
    assert [int(cat) for cat in HandCategory] == list(range(9))
    assert len(FLUSH_LOOKUP) == 8192
    # 6,175 (5-card) + 18,395 (6-card) + 49,205 (7-card) valid rank histograms (count[r] <= 4)
    assert len(NON_FLUSH_LOOKUP) == 6175 + 18395 + 49205

    five_bit_flush_scores = {
        FLUSH_LOOKUP[m] for m in range(8192) if m.bit_count() == 5
    }
    assert len(five_bit_flush_scores) == 1287  # 1,277 flushes + 10 straight flushes

    all_scores = set(NON_FLUSH_LOOKUP.values()) | five_bit_flush_scores
    assert min(all_scores) == MIN_HAND_SCORE == 1
    assert max(all_scores) == MAX_HAND_SCORE == 7462
    assert len(all_scores) == 7462

    # Verify worst hand (7-5-4-3-2 offsuit = 1) and best hand (Royal Flush = 7462)
    worst = cards_from_str("2c 3d 4h 5s 7c")
    royal = cards_from_str("Ts Js Qs Ks As")
    assert evaluate_cards(worst) == 1
    assert hand_category(1) == HandCategory.HIGH_CARD
    assert evaluate_cards(royal) == 7462
    assert hand_category(7462) == HandCategory.STRAIGHT_FLUSH

    with pytest.raises(ValueError):
        hand_category(0)
    with pytest.raises(ValueError):
        hand_category(7463)


def test_exact_7card_holdem_combinatorial_category_counts() -> None:
    """Verify exact 7-card Hold'em category distribution across all C(52, 7) = 133,784,560 hands in <1s."""
    t0 = time.perf_counter()

    choose4 = (1, 4, 6, 4, 1)
    choose3 = (1, 3, 3, 1)

    category_counts: dict[HandCategory, int] = {cat: 0 for cat in HandCategory}

    # Enumerate all 49,205 valid 7-card rank histograms (0 <= c_r <= 4, sum == 7).
    # For each histogram:
    #   1. Total suit assignments = prod_r C(4, c_r).
    #   2. Any 7-card hand has at most one >=5-card flush suit (5 + 5 > 7, mutually exclusive across 4 suits).
    #      For each present-rank submask F with |F| in {5, 6, 7}, count exact suit assignments where
    #      the flush suit has exact rank set F: 4 * prod_{r in F} C(3, c_r - 1) * prod_{r not in F} C(3, c_r),
    #      and score via FLUSH_LOOKUP[F].
    #   3. Remaining (total - flush_ways) assignments have no >=5-card suit and score via NON_FLUSH_LOOKUP[prod].
    counts = [0] * 13
    present_ranks: list[int] = []

    def walk(rank: int, rem: int, prime_prod: int, total_ways: int) -> None:
        min_c = max(0, rem - (12 - rank) * 4)
        max_c = min(4, rem)
        prime = PRIMES[rank]
        p_pow = prime**min_c if min_c else 1

        for c in range(min_c, max_c + 1):
            counts[rank] = c
            if c:
                present_ranks.append(rank)
            new_rem = rem - c
            new_prod = prime_prod * p_pow
            new_ways = total_ways * choose4[c]

            if new_rem == 0:
                flush_ways_total = 0
                d = len(present_ranks)
                if d >= 5:
                    for k in range(5, d + 1):
                        for flush_ranks in combinations(present_ranks, k):
                            f_mask = 0
                            for r in flush_ranks:
                                f_mask |= 1 << r
                            ways_one_suit = 1
                            for r in present_ranks:
                                cr = counts[r]
                                if (f_mask >> r) & 1:
                                    ways_one_suit *= choose3[cr - 1]
                                else:
                                    ways_one_suit *= choose3[cr] if cr <= 3 else 0
                            f_ways = 4 * ways_one_suit
                            flush_ways_total += f_ways
                            f_cat = hand_category(FLUSH_LOOKUP[f_mask])
                            category_counts[f_cat] += f_ways

                non_flush_ways = new_ways - flush_ways_total
                nf_cat = hand_category(NON_FLUSH_LOOKUP[new_prod])
                category_counts[nf_cat] += non_flush_ways
            elif rank < 12:
                walk(rank + 1, new_rem, new_prod, new_ways)

            if c:
                present_ranks.pop()
            counts[rank] = 0
            p_pow *= prime

    walk(0, 7, 1, 1)
    elapsed = time.perf_counter() - t0

    expected = {
        HandCategory.STRAIGHT_FLUSH: 41_584,
        HandCategory.FOUR_OF_A_KIND: 224_848,
        HandCategory.FULL_HOUSE: 3_473_184,
        HandCategory.FLUSH: 4_047_644,
        HandCategory.STRAIGHT: 6_180_020,
        HandCategory.THREE_OF_A_KIND: 6_461_620,
        HandCategory.TWO_PAIR: 31_433_400,
        HandCategory.ONE_PAIR: 58_627_800,
        HandCategory.HIGH_CARD: 23_294_460,
    }

    assert elapsed < 1.0, f"Analytical C(52, 7) verification took {elapsed:.3f}s (expected < 1.0s)"
    assert sum(category_counts.values()) == math.comb(52, 7) == 133_784_560
    assert category_counts == expected


def test_v1_bug_regressions() -> None:
    """Regression suite covering all 4 verified ranking bugs from PokerGuac v1."""
    # (a) K-high beats Q-J high on 2c 4d 6h 8s Tc
    board_a = cards_from_str("2c 4d 6h 8s Tc")
    k_high = evaluate_cards(cards_from_str("Kd 3s") + board_a)
    qj_high = evaluate_cards(cards_from_str("Qh Js") + board_a)
    assert hand_category(k_high) == HandCategory.HIGH_CARD
    assert hand_category(qj_high) == HandCategory.HIGH_CARD
    assert k_high > qj_high

    # (b) 9d 2c makes Straight on paired board 5c 6d 7h 7s 8c beating As Ah
    board_b = cards_from_str("5c 6d 7h 7s 8c")
    nine_straight = evaluate_cards(cards_from_str("9d 2c") + board_b)
    pocket_aces = evaluate_cards(cards_from_str("As Ah") + board_b)
    assert hand_category(nine_straight) == HandCategory.STRAIGHT
    assert hand_category(pocket_aces) == HandCategory.TWO_PAIR
    assert nine_straight > pocket_aces

    # (c) 6-high straight beats A-2-3-4-5 wheel straight (unsuited and straight-flush)
    wheel_5 = evaluate_cards(cards_from_str("Ac 2d 3h 4s 5c"))
    six_high_5 = evaluate_cards(cards_from_str("2c 3d 4h 5s 6c"))
    assert hand_category(wheel_5) == HandCategory.STRAIGHT
    assert hand_category(six_high_5) == HandCategory.STRAIGHT
    assert six_high_5 > wheel_5

    board_c = cards_from_str("2c 3d 4h 5s Kc")
    wheel_7 = evaluate_cards(cards_from_str("Ad Td") + board_c)
    six_high_7 = evaluate_cards(cards_from_str("6d 9h") + board_c)
    assert hand_category(wheel_7) == HandCategory.STRAIGHT
    assert hand_category(six_high_7) == HandCategory.STRAIGHT
    assert six_high_7 > wheel_7

    steel_wheel = evaluate_cards(cards_from_str("As 2s 3s 4s 5s 9d Kc"))
    six_sf = evaluate_cards(cards_from_str("2s 3s 4s 5s 6s 9d Kc"))
    assert hand_category(steel_wheel) == HandCategory.STRAIGHT_FLUSH
    assert hand_category(six_sf) == HandCategory.STRAIGHT_FLUSH
    assert six_sf > steel_wheel

    # (d) KKK trips beats QQQ trips
    kkk = evaluate_cards(cards_from_str("Kc Kd Kh 5d 8h Ts 3c"))
    qqq = evaluate_cards(cards_from_str("Qc Qd Qh 5d 8h Ts 3c"))
    assert hand_category(kkk) == HandCategory.THREE_OF_A_KIND
    assert hand_category(qqq) == HandCategory.THREE_OF_A_KIND
    assert kkk > qqq
    assert evaluate_cards(cards_from_str("Kc Kd Kh 4s 2c")) > evaluate_cards(
        cards_from_str("Qc Qd Qh As Kc")
    )


def test_5_6_7_card_consistency_and_validation() -> None:
    """6- and 7-card evaluations match max over 5-card subsets, are permutation-invariant, and reject duplicates."""
    rng = np.random.default_rng(2026)
    for _ in range(1_500):
        hand7 = [int(x) for x in rng.choice(52, size=7, replace=False)]
        hand6 = hand7[:6]

        expected6 = max(evaluate_cards(c5) for c5 in combinations(hand6, 5))
        expected7 = max(evaluate_cards(c5) for c5 in combinations(hand7, 5))

        assert evaluate_cards(hand6) == expected6
        assert evaluate_cards(hand7) == expected7
        assert evaluate_7cards(*hand7) == expected7

    sample = cards_from_str("As Ks Qs Js 9s Ah Ad")  # Flush + Trips Aces -> Flush wins
    expected_sample = max(evaluate_cards(c5) for c5 in combinations(sample, 5))
    assert hand_category(expected_sample) == HandCategory.FLUSH
    for perm in list(permutations(sample))[:60]:
        assert evaluate_7cards(*perm) == expected_sample

    np_sample = np.array(sample, dtype=np.int64)
    assert evaluate_cards(np_sample) == expected_sample
    assert evaluate_7cards(*np_sample) == expected_sample

    # Validation checks: wrong card count, duplicates, out-of-bounds
    with pytest.raises(ValueError):
        evaluate_cards(cards_from_str("As Ks Qs Js"))
    with pytest.raises(ValueError):
        evaluate_cards(cards_from_str("As Ks Qs Js Ts 9s 8s 7s"))
    with pytest.raises(ValueError):
        evaluate_cards(cards_from_str("As As Ks Qs Js"))
    with pytest.raises(ValueError):
        evaluate_cards(cards_from_str("As Ks Qs Js Ts 9s 9s"))
    with pytest.raises(ValueError):
        evaluate_7cards(0, 1, 2, 3, 4, 5, 5)
    with pytest.raises(ValueError):
        evaluate_7cards(-1, 1, 2, 3, 4, 5, 6)
    with pytest.raises(ValueError):
        evaluate_7cards(0, 1, 2, 3, 4, 5, 52)
    with pytest.raises(ValueError):
        evaluate_7cards(True, 1, 2, 3, 4, 5, 6)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_7cards(0, 1, 2, 3, 4, 5, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_cards([True, 1, 2, 3, 4])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        evaluate_cards([0, 1, 2, 3, 4, False])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        evaluate_cards([0, 1, 2, 3, 4, 5, True])  # type: ignore[list-item]


def test_evaluator_throughput_exceeds_50k_per_sec() -> None:
    """evaluate_7cards must exceed 50,000 7-card evaluations/sec."""
    rng = np.random.default_rng(7)
    num_hands = 100_000
    hands = [
        tuple(int(x) for x in row)
        for row in np.argsort(rng.random((num_hands, 52)), axis=1)[:, :7]
    ]

    # Warm-up
    for h in hands[:500]:
        evaluate_7cards(h[0], h[1], h[2], h[3], h[4], h[5], h[6])

    t0 = time.perf_counter()
    checksum = 0
    for c0, c1, c2, c3, c4, c5, c6 in hands:
        checksum += evaluate_7cards(c0, c1, c2, c3, c4, c5, c6)
    elapsed = time.perf_counter() - t0

    evals_per_sec = num_hands / elapsed
    assert checksum > 0
    assert evals_per_sec > 50_000, (
        f"Throughput {evals_per_sec:,.0f} evals/s below 50,000 evals/s target"
    )
