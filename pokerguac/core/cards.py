"""Integer card encoding (0..51), RNG deck, and O(1) lookup-table hand evaluator."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import copy
from enum import IntEnum
from itertools import combinations

import numpy as np

NUM_CARDS: int = 52
NUM_RANKS: int = 13
NUM_SUITS: int = 4

RANKS: str = "23456789tjqka"
SUITS: str = "cdhs"
PRETTY_SUITS: str = "♣♦♥♠"

PRIMES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)

MIN_HAND_SCORE: int = 1
MAX_HAND_SCORE: int = 7462

_RANK_TO_IDX: dict[str, int] = {ch: idx for idx, ch in enumerate(RANKS)}
_SUIT_TO_IDX: dict[str, int] = {ch: idx for idx, ch in enumerate(SUITS)}

_CARD_STRS: tuple[str, ...] = tuple(
    f"{RANKS[c // 4]}{SUITS[c % 4]}" for c in range(NUM_CARDS)
)
_CARD_PRETTY_STRS: tuple[str, ...] = tuple(
    f"{RANKS[c // 4].upper()}{PRETTY_SUITS[c % 4]}" for c in range(NUM_CARDS)
)
_CARD_ASSET_NAMES: tuple[str, ...] = tuple(f"{s}.png" for s in _CARD_STRS)


class HandCategory(IntEnum):
    """Canonical 5-card poker hand categories ordered weakest (0) to strongest (8)."""

    HIGH_CARD = 0
    ONE_PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8


def _validate_card(card: int) -> int:
    if isinstance(card, bool) or not isinstance(card, (int, np.integer)):
        raise ValueError(f"Card must be an integer in 0..51, got {card!r}")
    c = int(card)
    if not (0 <= c < NUM_CARDS):
        raise ValueError(f"Card integer out of range 0..51: {c}")
    return c


def card_rank(card: int) -> int:
    """Return rank index 0..12 ('2'..'a') for card 0..51."""
    return _validate_card(card) // 4


def card_suit(card: int) -> int:
    """Return suit index 0..3 ('c', 'd', 'h', 's') for card 0..51."""
    return _validate_card(card) % 4


def card_from_str(s: str) -> int:
    """Parse a 2-character card string (case-insensitive, e.g. 'As' or '2c') into 0..51."""
    if not isinstance(s, str):
        raise ValueError(f"Expected card string, got {s!r}")
    token = s.strip().lower()
    if len(token) != 2:
        raise ValueError(f"Invalid card string {s!r}; expected 2 characters like 'As' or '2c'")
    rank = _RANK_TO_IDX.get(token[0])
    suit = _SUIT_TO_IDX.get(token[1])
    if rank is None or suit is None:
        raise ValueError(f"Invalid card string {s!r}; valid ranks={RANKS!r}, suits={SUITS!r}")
    return rank * 4 + suit


def cards_from_str(s: str) -> list[int]:
    """Parse whitespace- or comma-separated card tokens (e.g. '2c 4d 6h 8s Tc')."""
    tokens = s.replace(",", " ").split()
    return [card_from_str(tok) for tok in tokens]


def card_to_str(card: int) -> str:
    """Format card 0..51 as lowercase 2-char string ('2c'..'as')."""
    return _CARD_STRS[_validate_card(card)]


def card_to_pretty(card: int) -> str:
    """Format card 0..51 with uppercase rank and Unicode suit ('2♣'..'A♠')."""
    return _CARD_PRETTY_STRS[_validate_card(card)]


def card_asset_name(card: int) -> str:
    """Return PNG asset filename ('2c.png'..'as.png') in assets/poker_deck/."""
    return _CARD_ASSET_NAMES[_validate_card(card)]


class Deck:
    """Standard 52-card deck backed by ``np.random.Generator``."""

    __slots__ = ("_rng", "_cards", "_pos")

    def __init__(
        self,
        seed: int | np.random.Generator | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if seed is not None and rng is not None:
            raise ValueError("Pass either 'seed' or 'rng', not both")
        source = rng if rng is not None else seed
        self._rng: np.random.Generator = (
            source if isinstance(source, np.random.Generator) else np.random.default_rng(source)
        )
        self._cards: list[int] = list(range(NUM_CARDS))
        self._pos: int = 0
        self.shuffle()

    @property
    def rng(self) -> np.random.Generator:
        """Underlying NumPy random generator."""
        return self._rng

    def shuffle(self, seed: int | None = None) -> None:
        """Reset deck to all 52 cards and shuffle in-place (optionally re-seeding)."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        arr = np.arange(NUM_CARDS, dtype=np.int64)
        self._rng.shuffle(arr)
        self._cards = arr.tolist()
        self._pos = 0

    def reset(self, seed: int | None = None) -> None:
        """Alias for ``shuffle(seed=seed)``."""
        self.shuffle(seed=seed)

    def deal(self, n: int = 1) -> list[int]:
        """Deal ``n`` cards from the top of the deck as Python ints."""
        if n < 0:
            raise ValueError(f"Cannot deal negative number of cards: {n}")
        end = self._pos + n
        if end > NUM_CARDS:
            raise ValueError(
                f"Cannot deal {n} cards; only {NUM_CARDS - self._pos} remaining in deck"
            )
        dealt = self._cards[self._pos : end]
        self._pos = end
        return dealt

    def deal_one(self) -> int:
        """Deal a single card integer from the top of the deck."""
        if self._pos >= NUM_CARDS:
            raise ValueError("Cannot deal from an empty deck")
        card = self._cards[self._pos]
        self._pos += 1
        return card

    def draw(self, n: int = 1) -> list[int]:
        """Alias for ``deal(n)``."""
        return self.deal(n)

    @property
    def remaining(self) -> int:
        """Number of undealt cards remaining in the deck."""
        return NUM_CARDS - self._pos

    @property
    def remaining_cards(self) -> list[int]:
        """Copy of undealt cards remaining in the deck."""
        return self._cards[self._pos :]

    @property
    def cards(self) -> tuple[int, ...]:
        """Full 52-card shuffled sequence for the current deal."""
        return tuple(self._cards)

    def clone(self) -> Deck:
        """Return an independent deep copy of this deck (card order, cursor, and RNG state)."""
        cloned = Deck.__new__(Deck)
        bg = self._rng.bit_generator
        try:
            new_bg = type(bg)()
            new_bg.state = bg.state
            cloned._rng = np.random.Generator(new_bg)
        except Exception:
            cloned._rng = copy.deepcopy(self._rng)
        cloned._cards = self._cards.copy()
        cloned._pos = int(self._pos)
        return cloned

    def __len__(self) -> int:
        return NUM_CARDS - self._pos


def _mask_to_prime_product(mask: int) -> int:
    prod = 1
    for r in range(NUM_RANKS):
        if (mask >> r) & 1:
            prod *= PRIMES[r]
    return prod


def _iter_rank_histograms(total_cards: int) -> Iterator[tuple[int, tuple[int, ...]]]:
    """Yield ``(prime_product, present_primes)`` for all 13-rank histograms of ``total_cards``."""
    active: list[int] = []

    def _recurse(rank: int, rem: int, prod: int) -> Iterator[tuple[int, tuple[int, ...]]]:
        min_c = max(0, rem - (12 - rank) * 4)
        max_c = min(4, rem)
        prime = PRIMES[rank]
        p_pow = prime**min_c if min_c else 1
        for count in range(min_c, max_c + 1):
            if count:
                active.append(prime)
            new_rem = rem - count
            new_prod = prod * p_pow
            if new_rem == 0:
                yield new_prod, tuple(active)
            elif rank < 12:
                yield from _recurse(rank + 1, new_rem, new_prod)
            if count:
                active.pop()
            p_pow *= prime

    yield from _recurse(0, total_cards, 1)


def _build_lookup_tables() -> tuple[tuple[int, ...], dict[int, int]]:
    """Precompute ``FLUSH_LOOKUP`` (8192) and ``NON_FLUSH_LOOKUP`` (5-, 6-, 7-card histograms).

    Equivalence-class score bands (1..7462, higher = stronger):
      - HIGH_CARD:       1 .. 1277  (1277)
      - ONE_PAIR:     1278 .. 4137  (2860)
      - TWO_PAIR:     4138 .. 4995   (858)
      - THREE_KIND:   4996 .. 5853   (858)
      - STRAIGHT:     5854 .. 5863    (10)
      - FLUSH:        5864 .. 7140  (1277)
      - FULL_HOUSE:   7141 .. 7296   (156)
      - FOUR_KIND:    7297 .. 7452   (156)
      - STRAIGHT_FL:  7453 .. 7462    (10)
    """
    # 10 straights ordered weakest (A-2-3-4-5 wheel) to strongest (T-J-Q-K-A broadway).
    straight_masks: tuple[int, ...] = (0x100F, *(0x1F << shift for shift in range(9)))
    straight_mask_set = set(straight_masks)

    # Integer value of a 5-bit rank mask orders (r1 > r2 > r3 > r4 > r5) lexicographically.
    five_bit_masks = sorted(
        sum(1 << r for r in comb) for comb in combinations(range(NUM_RANKS), 5)
    )
    non_straight_5 = [m for m in five_bit_masks if m not in straight_mask_set]

    flush_lookup = [0] * (1 << NUM_RANKS)
    for score, mask in enumerate(non_straight_5, start=5864):
        flush_lookup[mask] = score
    for score, mask in enumerate(straight_masks, start=7453):
        flush_lookup[mask] = score

    # Exact DP extension from 5-bit masks up to 13-bit masks.
    for num_bits in range(6, NUM_RANKS + 1):
        for mask in range(1 << NUM_RANKS):
            if mask.bit_count() == num_bits:
                best = 0
                bits = mask
                while bits:
                    lsb = bits & -bits
                    candidate = flush_lookup[mask ^ lsb]
                    if candidate > best:
                        best = candidate
                    bits ^= lsb
                flush_lookup[mask] = best

    non_flush: dict[int, int] = {}

    # 0. High Card: 1..1277
    for score, mask in enumerate(non_straight_5, start=1):
        non_flush[_mask_to_prime_product(mask)] = score

    # 1. One Pair: 1278..4137
    score = 1278
    for pair_r in range(NUM_RANKS):
        rem_ranks = [r for r in range(NUM_RANKS) if r != pair_r]
        pair_sq = PRIMES[pair_r] ** 2
        for k0, k1, k2 in sorted(
            combinations(rem_ranks, 3), key=lambda c: (c[2], c[1], c[0])
        ):
            non_flush[pair_sq * PRIMES[k0] * PRIMES[k1] * PRIMES[k2]] = score
            score += 1

    # 2. Two Pair: 4138..4995
    for low_p, high_p in sorted(
        combinations(range(NUM_RANKS), 2), key=lambda c: (c[1], c[0])
    ):
        pairs_prod = (PRIMES[high_p] ** 2) * (PRIMES[low_p] ** 2)
        for kicker in range(NUM_RANKS):
            if kicker != low_p and kicker != high_p:
                non_flush[pairs_prod * PRIMES[kicker]] = score
                score += 1

    # 3. Three of a Kind: 4996..5853
    for trips_r in range(NUM_RANKS):
        rem_ranks = [r for r in range(NUM_RANKS) if r != trips_r]
        trips_cube = PRIMES[trips_r] ** 3
        for k0, k1 in sorted(combinations(rem_ranks, 2), key=lambda c: (c[1], c[0])):
            non_flush[trips_cube * PRIMES[k0] * PRIMES[k1]] = score
            score += 1

    # 4. Straight: 5854..5863
    for mask in straight_masks:
        non_flush[_mask_to_prime_product(mask)] = score
        score += 1

    # 6. Full House: 7141..7296
    score = 7141
    for trips_r in range(NUM_RANKS):
        trips_cube = PRIMES[trips_r] ** 3
        for pair_r in range(NUM_RANKS):
            if pair_r != trips_r:
                non_flush[trips_cube * (PRIMES[pair_r] ** 2)] = score
                score += 1

    # 7. Four of a Kind: 7297..7452
    for quad_r in range(NUM_RANKS):
        quad_fourth = PRIMES[quad_r] ** 4
        for kicker in range(NUM_RANKS):
            if kicker != quad_r:
                non_flush[quad_fourth * PRIMES[kicker]] = score
                score += 1

    # Exact DP extension to all valid 6-card and 7-card rank histograms (0 <= count[r] <= 4).
    for total_cards in (6, 7):
        for prod, active_primes in _iter_rank_histograms(total_cards):
            best = 0
            for p in active_primes:
                candidate = non_flush[prod // p]
                if candidate > best:
                    best = candidate
            non_flush[prod] = best

    return tuple(flush_lookup), non_flush


FLUSH_LOOKUP: tuple[int, ...]
NON_FLUSH_LOOKUP: dict[int, int]
FLUSH_LOOKUP, NON_FLUSH_LOOKUP = _build_lookup_tables()

# Per-card O(1) bitfield tables:
# - _CARD_PRIME[c]: prime associated with card's rank (0..12)
# - _SUIT_INC[c]: 4-bit nibble increment (1 << (4 * suit)); adding to 0x3333 sets bit 0x8
#   in suit nibble s iff suit s appears >= 5 times (for <= 7 cards).
# - _SUIT_RANK_BIT[c]: unique 52-bit flag (1 << (suit * 13 + rank)) packing all four
#   13-bit suit rank masks AND providing O(1) duplicate-card detection (OR == SUM).
_CARD_PRIME: tuple[int, ...] = tuple(PRIMES[c // 4] for c in range(NUM_CARDS))
_SUIT_INC: tuple[int, ...] = tuple(1 << ((c % 4) * 4) for c in range(NUM_CARDS))
_SUIT_RANK_BIT: tuple[int, ...] = tuple(
    1 << ((c % 4) * NUM_RANKS + (c // 4)) for c in range(NUM_CARDS)
)
_FLUSH_SHIFT: dict[int, int] = {
    0x0008: 0,
    0x0080: 13,
    0x0800: 26,
    0x8000: 39,
}


def evaluate_7cards(
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    c4: int,
    c5: int,
    c6: int,
) -> int:
    """Evaluate a 7-card Hold'em hand in O(1) table lookups; returns 1..7462 (higher = stronger)."""
    if (
        type(c0) is not int
        or type(c1) is not int
        or type(c2) is not int
        or type(c3) is not int
        or type(c4) is not int
        or type(c5) is not int
        or type(c6) is not int
    ):
        c0 = _validate_card(c0)
        c1 = _validate_card(c1)
        c2 = _validate_card(c2)
        c3 = _validate_card(c3)
        c4 = _validate_card(c4)
        c5 = _validate_card(c5)
        c6 = _validate_card(c6)
    elif (c0 | c1 | c2 | c3 | c4 | c5 | c6) < 0:
        raise ValueError("Card integers must be in 0..51")
    try:
        b0 = _SUIT_RANK_BIT[c0]
        b1 = _SUIT_RANK_BIT[c1]
        b2 = _SUIT_RANK_BIT[c2]
        b3 = _SUIT_RANK_BIT[c3]
        b4 = _SUIT_RANK_BIT[c4]
        b5 = _SUIT_RANK_BIT[c5]
        b6 = _SUIT_RANK_BIT[c6]
    except IndexError as exc:
        raise ValueError("Card integers must be in 0..51") from exc

    mask = b0 | b1 | b2 | b3 | b4 | b5 | b6
    if mask != b0 + b1 + b2 + b3 + b4 + b5 + b6:
        raise ValueError("Duplicate cards in 7-card hand")

    suit_check = (
        0x3333
        + _SUIT_INC[c0]
        + _SUIT_INC[c1]
        + _SUIT_INC[c2]
        + _SUIT_INC[c3]
        + _SUIT_INC[c4]
        + _SUIT_INC[c5]
        + _SUIT_INC[c6]
    ) & 0x8888
    if not suit_check:
        return NON_FLUSH_LOOKUP[
            _CARD_PRIME[c0]
            * _CARD_PRIME[c1]
            * _CARD_PRIME[c2]
            * _CARD_PRIME[c3]
            * _CARD_PRIME[c4]
            * _CARD_PRIME[c5]
            * _CARD_PRIME[c6]
        ]
    return FLUSH_LOOKUP[(mask >> _FLUSH_SHIFT[suit_check]) & 0x1FFF]


def evaluate_cards(cards: Sequence[int]) -> int:
    """Evaluate a 5-, 6-, or 7-card hand in O(1) table lookups; returns 1..7462."""
    n = len(cards)
    if n == 7:
        return evaluate_7cards(
            cards[0], cards[1], cards[2], cards[3], cards[4], cards[5], cards[6]
        )
    if n == 6:
        c0, c1, c2, c3, c4, c5 = (
            cards[0],
            cards[1],
            cards[2],
            cards[3],
            cards[4],
            cards[5],
        )
        if (
            type(c0) is not int
            or type(c1) is not int
            or type(c2) is not int
            or type(c3) is not int
            or type(c4) is not int
            or type(c5) is not int
        ):
            c0 = _validate_card(c0)
            c1 = _validate_card(c1)
            c2 = _validate_card(c2)
            c3 = _validate_card(c3)
            c4 = _validate_card(c4)
            c5 = _validate_card(c5)
        elif (c0 | c1 | c2 | c3 | c4 | c5) < 0:
            raise ValueError("Card integers must be in 0..51")
        try:
            b0 = _SUIT_RANK_BIT[c0]
            b1 = _SUIT_RANK_BIT[c1]
            b2 = _SUIT_RANK_BIT[c2]
            b3 = _SUIT_RANK_BIT[c3]
            b4 = _SUIT_RANK_BIT[c4]
            b5 = _SUIT_RANK_BIT[c5]
        except IndexError as exc:
            raise ValueError("Card integers must be in 0..51") from exc
        mask = b0 | b1 | b2 | b3 | b4 | b5
        if mask != b0 + b1 + b2 + b3 + b4 + b5:
            raise ValueError("Duplicate cards in 6-card hand")
        suit_check = (
            0x3333
            + _SUIT_INC[c0]
            + _SUIT_INC[c1]
            + _SUIT_INC[c2]
            + _SUIT_INC[c3]
            + _SUIT_INC[c4]
            + _SUIT_INC[c5]
        ) & 0x8888
        if not suit_check:
            return NON_FLUSH_LOOKUP[
                _CARD_PRIME[c0]
                * _CARD_PRIME[c1]
                * _CARD_PRIME[c2]
                * _CARD_PRIME[c3]
                * _CARD_PRIME[c4]
                * _CARD_PRIME[c5]
            ]
        return FLUSH_LOOKUP[(mask >> _FLUSH_SHIFT[suit_check]) & 0x1FFF]
    if n == 5:
        c0, c1, c2, c3, c4 = cards[0], cards[1], cards[2], cards[3], cards[4]
        if (
            type(c0) is not int
            or type(c1) is not int
            or type(c2) is not int
            or type(c3) is not int
            or type(c4) is not int
        ):
            c0 = _validate_card(c0)
            c1 = _validate_card(c1)
            c2 = _validate_card(c2)
            c3 = _validate_card(c3)
            c4 = _validate_card(c4)
        elif (c0 | c1 | c2 | c3 | c4) < 0:
            raise ValueError("Card integers must be in 0..51")
        try:
            b0 = _SUIT_RANK_BIT[c0]
            b1 = _SUIT_RANK_BIT[c1]
            b2 = _SUIT_RANK_BIT[c2]
            b3 = _SUIT_RANK_BIT[c3]
            b4 = _SUIT_RANK_BIT[c4]
        except IndexError as exc:
            raise ValueError("Card integers must be in 0..51") from exc
        mask = b0 | b1 | b2 | b3 | b4
        if mask != b0 + b1 + b2 + b3 + b4:
            raise ValueError("Duplicate cards in 5-card hand")
        suit_check = (
            0x3333
            + _SUIT_INC[c0]
            + _SUIT_INC[c1]
            + _SUIT_INC[c2]
            + _SUIT_INC[c3]
            + _SUIT_INC[c4]
        ) & 0x8888
        if not suit_check:
            return NON_FLUSH_LOOKUP[
                _CARD_PRIME[c0]
                * _CARD_PRIME[c1]
                * _CARD_PRIME[c2]
                * _CARD_PRIME[c3]
                * _CARD_PRIME[c4]
            ]
        return FLUSH_LOOKUP[(mask >> _FLUSH_SHIFT[suit_check]) & 0x1FFF]
    raise ValueError(f"Expected 5, 6, or 7 cards, got {n}")


def hand_category(score: int) -> HandCategory:
    """Map an evaluator score (1..7462) to its ``HandCategory``."""
    if isinstance(score, bool) or not isinstance(score, (int, np.integer)):
        raise ValueError(f"Score must be an integer in 1..7462, got {score!r}")
    s = int(score)
    if not (MIN_HAND_SCORE <= s <= MAX_HAND_SCORE):
        raise ValueError(f"Score out of valid range 1..7462: {s}")
    if s <= 1277:
        return HandCategory.HIGH_CARD
    if s <= 4137:
        return HandCategory.ONE_PAIR
    if s <= 4995:
        return HandCategory.TWO_PAIR
    if s <= 5853:
        return HandCategory.THREE_OF_A_KIND
    if s <= 5863:
        return HandCategory.STRAIGHT
    if s <= 7140:
        return HandCategory.FLUSH
    if s <= 7296:
        return HandCategory.FULL_HOUSE
    if s <= 7452:
        return HandCategory.FOUR_OF_A_KIND
    return HandCategory.STRAIGHT_FLUSH


__all__ = [
    "NUM_CARDS",
    "NUM_RANKS",
    "NUM_SUITS",
    "RANKS",
    "SUITS",
    "PRETTY_SUITS",
    "PRIMES",
    "MIN_HAND_SCORE",
    "MAX_HAND_SCORE",
    "HandCategory",
    "FLUSH_LOOKUP",
    "NON_FLUSH_LOOKUP",
    "card_rank",
    "card_suit",
    "card_from_str",
    "cards_from_str",
    "card_to_str",
    "card_to_pretty",
    "card_asset_name",
    "Deck",
    "evaluate_7cards",
    "evaluate_cards",
    "hand_category",
]
