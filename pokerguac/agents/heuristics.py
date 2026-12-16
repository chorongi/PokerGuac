"""Strict-POMDP heuristic baseline agents operating solely on 268-dim observations."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from pokerguac.agents.base import AgentPolicy, sanitize_action_probs
from pokerguac.core.cards import HandCategory, card_rank, card_suit, evaluate_cards, hand_category
from pokerguac.core.state import PokerAction
from pokerguac.envs.encoder import ACTION_DIM

_HOLE_SLICE = slice(0, 52)
_BOARD_SLICE = slice(52, 104)
_STREET_SLICE = slice(104, 108)
_CONTEXT_START = 108
_SEATS_START = 115
_SEAT_FEATURE_DIM = 9

_CHEN_HIGH_POINTS: tuple[float, ...] = (
    1.0,  # 2
    1.5,  # 3
    2.0,  # 4
    2.5,  # 5
    3.0,  # 6
    3.5,  # 7
    4.0,  # 8
    4.5,  # 9
    5.0,  # T
    6.0,  # J
    7.0,  # Q
    8.0,  # K
    10.0,  # A
)

_CATEGORY_BOUNDS: dict[HandCategory, tuple[int, int, float, float]] = {
    HandCategory.HIGH_CARD: (1, 1277, 0.04, 0.24),
    HandCategory.ONE_PAIR: (1278, 4137, 0.27, 0.57),
    HandCategory.TWO_PAIR: (4138, 4995, 0.61, 0.74),
    HandCategory.THREE_OF_A_KIND: (4996, 5853, 0.76, 0.84),
    HandCategory.STRAIGHT: (5854, 5863, 0.85, 0.88),
    HandCategory.FLUSH: (5864, 7140, 0.89, 0.93),
    HandCategory.FULL_HOUSE: (7141, 7296, 0.94, 0.97),
    HandCategory.FOUR_OF_A_KIND: (7297, 7452, 0.98, 0.99),
    HandCategory.STRAIGHT_FLUSH: (7453, 7462, 0.995, 1.0),
}


def preflop_hand_strength(hole_cards: list[int]) -> float:
    """Compute normalized Chen-formula preflop hand strength in [0.0, 1.0]."""
    if len(hole_cards) != 2:
        return 0.0
    c0, c1 = hole_cards[0], hole_cards[1]
    r0, r1 = card_rank(c0), card_rank(c1)
    s0, s1 = card_suit(c0), card_suit(c1)

    high_r, low_r = (r0, r1) if r0 >= r1 else (r1, r0)
    score = _CHEN_HIGH_POINTS[high_r]

    if high_r == low_r:
        score = max(5.0, score * 2.0)
        if high_r >= 9:  # JJ+
            score += 0.5
    else:
        if s0 == s1:
            score += 2.0
        gap = high_r - low_r - 1
        if gap == 1:
            score -= 1.0
        elif gap == 2:
            score -= 2.0
        elif gap == 3:
            score -= 4.0
        elif gap >= 4:
            score -= 5.0

        if gap <= 1 and high_r < 10:  # Q or lower connector/1-gapper straight bonus
            score += 1.0

    # Map theoretical range [-1.5 (72o) .. 20.5 (AA)] onto [0.0, 1.0].
    return float(np.clip((score + 1.5) / 22.0, 0.0, 1.0))


def _draw_equity_bonus(hole_cards: list[int], board_cards: list[int]) -> float:
    """Estimate flush/straight draw equity bonus on Flop and Turn."""
    n_board = len(board_cards)
    if n_board not in (3, 4) or len(hole_cards) != 2:
        return 0.0

    all_cards = hole_cards + board_cards
    hole_suits = {card_suit(c) for c in hole_cards}
    suit_counts = [0, 0, 0, 0]
    for c in all_cards:
        suit_counts[card_suit(c)] += 1

    flush_bonus = 0.0
    for suit_idx in hole_suits:
        cnt = suit_counts[suit_idx]
        if cnt == 4:
            flush_bonus = max(flush_bonus, 0.18 if n_board == 3 else 0.10)
        elif cnt == 3 and n_board == 3:
            flush_bonus = max(flush_bonus, 0.03)

    hole_ranks = {card_rank(c) for c in hole_cards}
    board_ranks = {card_rank(c) for c in board_cards}
    all_ranks = hole_ranks | board_ranks

    # Include Ace as -1 for A-2-3-4-5 wheel straight draws.
    if 12 in all_ranks:
        all_ranks_wheel = all_ranks | {-1}
        hole_ranks_wheel = hole_ranks | {-1}
    else:
        all_ranks_wheel = all_ranks
        hole_ranks_wheel = hole_ranks

    completing_ranks: set[int] = set()
    for start in range(-1, 9):
        window = set(range(start, start + 5))
        present = window & all_ranks_wheel
        if len(present) == 4 and (present & hole_ranks_wheel):
            missing = next(iter(window - present))
            completing_ranks.add(12 if missing == -1 else missing)

    straight_bonus = 0.0
    if len(completing_ranks) >= 2:
        straight_bonus = 0.15 if n_board == 3 else 0.08
    elif len(completing_ranks) == 1:
        straight_bonus = 0.07 if n_board == 3 else 0.04

    return flush_bonus + straight_bonus


def postflop_hand_strength(hole_cards: list[int], board_cards: list[int]) -> float:
    """Evaluate postflop made-hand + draw strength in [0.0, 1.0]."""
    if len(hole_cards) != 2 or len(board_cards) not in (3, 4, 5):
        return preflop_hand_strength(hole_cards)

    score = evaluate_cards(hole_cards + board_cards)
    cat = hand_category(score)
    lo, hi, out_lo, out_hi = _CATEGORY_BOUNDS[cat]
    span = max(hi - lo, 1)
    frac = (score - lo) / span
    made_strength = out_lo + frac * (out_hi - out_lo)

    # Discount a board-only pair so hero doesn't overvalue playing the board.
    if cat == HandCategory.ONE_PAIR:
        r0, r1 = card_rank(hole_cards[0]), card_rank(hole_cards[1])
        board_ranks = [card_rank(c) for c in board_cards]
        if r0 != r1 and r0 not in board_ranks and r1 not in board_ranks:
            high_hole = max(r0, r1) / 12.0
            made_strength = min(made_strength, 0.18 + 0.08 * high_hole)

    draw_bonus = _draw_equity_bonus(hole_cards, board_cards)
    return float(np.clip(made_strength + draw_bonus, 0.0, 1.0))


def _decode_obs(obs_dict: Mapping[str, np.ndarray]) -> dict[str, object]:
    """Extract structured poker features strictly from the 268-dim POMDP observation."""
    obs = np.asarray(obs_dict["observation"], dtype=np.float32)
    mask = np.asarray(obs_dict["action_mask"], dtype=bool)

    hole_cards = np.flatnonzero(obs[_HOLE_SLICE] > 0.5).tolist()
    board_cards = np.flatnonzero(obs[_BOARD_SLICE] > 0.5).tolist()
    street_vec = obs[_STREET_SLICE]
    street = int(np.argmax(street_vec)) if float(street_vec.sum()) > 0.5 else 4

    num_active = max(2, int(round(float(obs[_CONTEXT_START + 0]) * 9.0)))
    total_pot_bb = float(obs[_CONTEXT_START + 1]) * 100.0
    cost_to_call_bb = float(obs[_CONTEXT_START + 4]) * 100.0
    min_raise_to_bb = float(obs[_CONTEXT_START + 5]) * 100.0
    pot_odds = float(obs[_CONTEXT_START + 6])

    hero_base = _SEATS_START
    is_btn = obs[hero_base + 3] > 0.5
    is_sb = obs[hero_base + 4] > 0.5
    is_bb = obs[hero_base + 5] > 0.5
    hero_stack_bb = float(obs[hero_base + 6]) * 100.0
    hero_street_bet_bb = float(obs[hero_base + 7]) * 100.0

    occupied_slots: list[int] = []
    btn_slot: int | None = None
    max_opp_stack_bb = 0.0
    for rel_slot in range(9):
        base = _SEATS_START + rel_slot * _SEAT_FEATURE_DIM
        if obs[base + 0] > 0.5:
            occupied_slots.append(rel_slot)
            if obs[base + 3] > 0.5:
                btn_slot = rel_slot
            if rel_slot > 0 and obs[base + 1] > 0.5:
                opp_stack = float(obs[base + 6]) * 100.0 + float(obs[base + 7]) * 100.0
                if opp_stack > max_opp_stack_bb:
                    max_opp_stack_bb = opp_stack

    num_seated = max(2, len(occupied_slots))
    effective_stack_bb = (
        min(hero_stack_bb + hero_street_bet_bb, max_opp_stack_bb)
        if max_opp_stack_bb > 0.0
        else hero_stack_bb
    )

    if btn_slot is None:
        late_position = is_btn
    elif num_seated == 2:
        # Heads-up: BTN is first to act preflop, IP postflop.
        late_position = is_btn if street > 0 else is_bb
    else:
        seats_to_btn = sum(1 for s in occupied_slots if 0 < s <= btn_slot)
        late_position = is_btn or seats_to_btn <= 1

    if is_bb:
        players_behind = 0
    elif is_sb and not is_btn:
        players_behind = 1
    elif is_btn:
        players_behind = 1 if num_seated == 2 else 2
    elif btn_slot is not None:
        seats_to_btn = sum(1 for s in occupied_slots if 0 < s <= btn_slot)
        players_behind = 2 + seats_to_btn
    else:
        players_behind = max(1, num_seated - 2)

    strength = (
        preflop_hand_strength(hole_cards)
        if street == 0 or len(board_cards) < 3
        else postflop_hand_strength(hole_cards, board_cards)
    )

    return {
        "mask": mask,
        "street": street,
        "num_active": num_active,
        "num_seated": num_seated,
        "total_pot_bb": total_pot_bb,
        "cost_to_call_bb": cost_to_call_bb,
        "min_raise_to_bb": min_raise_to_bb,
        "pot_odds": pot_odds,
        "is_btn": is_btn,
        "is_sb": is_sb,
        "is_bb": is_bb,
        "late_position": late_position,
        "players_behind": players_behind,
        "hero_stack_bb": hero_stack_bb,
        "hero_street_bet_bb": hero_street_bet_bb,
        "effective_stack_bb": effective_stack_bb,
        "strength": strength,
    }


def _distribute_over_preferred(
    mask: np.ndarray,
    preferred: list[tuple[PokerAction, float]],
    fallback_order: tuple[PokerAction, ...] = (
        PokerAction.CHECK_CALL,
        PokerAction.BET_33_POT,
        PokerAction.BET_75_POT,
        PokerAction.BET_POT,
        PokerAction.ALL_IN,
        PokerAction.FOLD,
    ),
) -> np.ndarray:
    """Assign weights to legal preferred actions, falling back cleanly if all are masked."""
    probs = np.zeros(ACTION_DIM, dtype=np.float64)
    for act, weight in preferred:
        idx = int(act)
        if mask[idx] and weight > 0.0:
            probs[idx] += weight

    if probs.sum() <= 0.0:
        for act in fallback_order:
            idx = int(act)
            if mask[idx]:
                probs[idx] = 1.0
                break
    return sanitize_action_probs(probs, mask)


class RandomLegalAgent(AgentPolicy):
    """Uniformly random baseline over legal actions."""

    def __init__(self, name: str = "RandomLegal") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        raw = np.ones(ACTION_DIM, dtype=np.float64)
        return sanitize_action_probs(raw, mask)


class CallingStationAgent(AgentPolicy):
    """Deterministic passive baseline: always CHECK_CALL (or first legal action)."""

    def __init__(self, name: str = "CallingStation") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])


class TightAggressiveAgent(AgentPolicy):
    """Positional TAG baseline: tight ranges, value-betting, pot-odds calling."""

    def __init__(self, name: str = "TAG") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        ctx = _decode_obs(obs_dict)
        mask: np.ndarray = ctx["mask"]  # type: ignore[assignment]
        street: int = ctx["street"]  # type: ignore[assignment]
        strength: float = ctx["strength"]  # type: ignore[assignment]
        total_pot_bb: float = ctx["total_pot_bb"]  # type: ignore[assignment]
        cost_to_call_bb: float = ctx["cost_to_call_bb"]  # type: ignore[assignment]
        pot_odds: float = ctx["pot_odds"]  # type: ignore[assignment]
        late_pos: bool = ctx["late_position"]  # type: ignore[assignment]
        is_btn: bool = ctx["is_btn"]  # type: ignore[assignment]
        is_sb: bool = ctx["is_sb"]  # type: ignore[assignment]
        is_bb: bool = ctx["is_bb"]  # type: ignore[assignment]
        players_behind: int = ctx["players_behind"]  # type: ignore[assignment]
        num_active: int = ctx["num_active"]  # type: ignore[assignment]
        num_seated: int = ctx["num_seated"]  # type: ignore[assignment]
        hero_street_bet_bb: float = ctx["hero_street_bet_bb"]  # type: ignore[assignment]
        eff_stack_bb: float = ctx["effective_stack_bb"]  # type: ignore[assignment]

        facing_bet = cost_to_call_bb > 1e-6

        if street == 0:
            # Positional RFI threshold (calibrates 6-Max TAG ~22/18, widens HU, tightens 9-Max).
            open_thresh = 0.238 + 0.020 * min(players_behind, 7)
            if num_seated == 2:
                open_thresh -= 0.025
            elif num_seated >= 7:
                open_thresh += 0.015

            in_steal_pos = is_btn or is_sb or players_behind <= 3
            three_bet_thresh = 0.47 - (0.03 if in_steal_pos else 0.0)
            if num_seated == 2:
                three_bet_thresh -= 0.04

            facing_raise = cost_to_call_bb > 1.05 or (
                hero_street_bet_bb > 1.05 and facing_bet
            )
            facing_3bet = (
                hero_street_bet_bb > 1.05 and facing_bet
            ) or cost_to_call_bb > 4.5

            if not facing_bet:
                # BB facing limps: iso-raise strong hands, check everything else.
                if strength >= open_thresh:
                    return _distribute_over_preferred(
                        mask,
                        [
                            (PokerAction.BET_75_POT, 0.70),
                            (PokerAction.BET_POT, 0.30),
                        ],
                    )
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

            if not facing_raise:
                # Unopened pot (raise-or-fold) or limped pot (raise or selective over-limp).
                limped_pot = total_pot_bb > 1.55
                if strength >= open_thresh:
                    return _distribute_over_preferred(
                        mask,
                        [
                            (PokerAction.BET_75_POT, 0.70),
                            (PokerAction.BET_POT, 0.30),
                        ],
                    )
                if limped_pot and strength >= 0.31 and pot_odds <= 0.35:
                    return _distribute_over_preferred(
                        mask, [(PokerAction.CHECK_CALL, 1.0)]
                    )
                return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

            # Facing a 3-bet / 4-bet or large shove.
            if facing_3bet:
                if strength >= 0.62:
                    prefs: list[tuple[PokerAction, float]] = [
                        (PokerAction.BET_POT, 0.60),
                        (PokerAction.BET_75_POT, 0.40),
                    ]
                    if eff_stack_bb <= 35.0 and strength >= 0.70:
                        prefs.append((PokerAction.ALL_IN, 0.40))
                    return _distribute_over_preferred(mask, prefs)
                if cost_to_call_bb > 0.40 * max(eff_stack_bb, 1.0):
                    if strength >= 0.52:
                        return _distribute_over_preferred(
                            mask, [(PokerAction.CHECK_CALL, 1.0)]
                        )
                    return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])
                call_vs_3b = max(0.45, 0.65 * pot_odds + 0.22)
                if strength >= call_vs_3b:
                    return _distribute_over_preferred(
                        mask, [(PokerAction.CHECK_CALL, 1.0)]
                    )
                return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

            # Facing a single preflop open raise.
            if strength >= three_bet_thresh:
                prefs = [
                    (PokerAction.BET_POT, 0.60),
                    (PokerAction.BET_75_POT, 0.40),
                ]
                if eff_stack_bb <= 25.0 and strength >= 0.72:
                    prefs.append((PokerAction.ALL_IN, 0.35))
                return _distribute_over_preferred(mask, prefs)

            pos_call_relax = 0.05 if is_bb else (0.03 if in_steal_pos else 0.0)
            if num_seated == 2:
                pos_call_relax += 0.04
            adj_call = max(
                0.37 - pos_call_relax,
                0.50 * pot_odds + 0.22 - pos_call_relax,
            )
            if strength >= adj_call and cost_to_call_bb <= 0.35 * max(eff_stack_bb, 1.0):
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])
            return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

        # Postflop (Flop / Turn / River)
        multiway_pen = 0.03 * max(0, num_active - 2)
        value_bet_thresh = 0.46 + multiway_pen
        strong_value_thresh = 0.64 + 0.5 * multiway_pen

        if not facing_bet:
            if strength >= strong_value_thresh:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_75_POT, 0.55),
                        (PokerAction.BET_POT, 0.40),
                        (PokerAction.CHECK_CALL, 0.05),
                    ],
                )
            if strength >= value_bet_thresh:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_75_POT, 0.55),
                        (PokerAction.BET_33_POT, 0.30),
                        (PokerAction.CHECK_CALL, 0.15),
                    ],
                )
            if late_pos and street == 1 and strength >= 0.36:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_33_POT, 0.45),
                        (PokerAction.CHECK_CALL, 0.55),
                    ],
                )
            return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

        # Facing a postflop bet/raise.
        if strength >= strong_value_thresh:
            prefs = [
                (PokerAction.BET_POT, 0.45),
                (PokerAction.BET_75_POT, 0.35),
                (PokerAction.CHECK_CALL, 0.20),
            ]
            if eff_stack_bb <= 25.0 or strength >= 0.85:
                prefs.append((PokerAction.ALL_IN, 0.20))
            return _distribute_over_preferred(mask, prefs)

        required_strength = pot_odds + 0.14 + multiway_pen
        if strength >= required_strength:
            return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])
        return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])


class LooseAggressiveAgent(AgentPolicy):
    """Positional LAG baseline: wider ranges, steals, c-bets, and semi-bluffs."""

    def __init__(self, name: str = "LAG") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        ctx = _decode_obs(obs_dict)
        mask: np.ndarray = ctx["mask"]  # type: ignore[assignment]
        street: int = ctx["street"]  # type: ignore[assignment]
        strength: float = ctx["strength"]  # type: ignore[assignment]
        total_pot_bb: float = ctx["total_pot_bb"]  # type: ignore[assignment]
        cost_to_call_bb: float = ctx["cost_to_call_bb"]  # type: ignore[assignment]
        pot_odds: float = ctx["pot_odds"]  # type: ignore[assignment]
        late_pos: bool = ctx["late_position"]  # type: ignore[assignment]
        is_btn: bool = ctx["is_btn"]  # type: ignore[assignment]
        is_sb: bool = ctx["is_sb"]  # type: ignore[assignment]
        is_bb: bool = ctx["is_bb"]  # type: ignore[assignment]
        players_behind: int = ctx["players_behind"]  # type: ignore[assignment]
        num_active: int = ctx["num_active"]  # type: ignore[assignment]
        num_seated: int = ctx["num_seated"]  # type: ignore[assignment]
        hero_street_bet_bb: float = ctx["hero_street_bet_bb"]  # type: ignore[assignment]
        eff_stack_bb: float = ctx["effective_stack_bb"]  # type: ignore[assignment]

        facing_bet = cost_to_call_bb > 1e-6

        if street == 0:
            # Positional RFI threshold (calibrates 6-Max LAG ~35/28, widens HU, tightens 9-Max).
            open_thresh = 0.140 + 0.018 * min(players_behind, 7)
            if num_seated == 2:
                open_thresh -= 0.015
            elif num_seated >= 7:
                open_thresh += 0.015

            in_steal_pos = is_btn or is_sb or players_behind <= 3
            three_bet_thresh = 0.38 - (0.04 if in_steal_pos else 0.0)
            if num_seated == 2:
                three_bet_thresh -= 0.01

            facing_raise = cost_to_call_bb > 1.05 or (
                hero_street_bet_bb > 1.05 and facing_bet
            )
            facing_3bet = (
                hero_street_bet_bb > 1.05 and facing_bet
            ) or cost_to_call_bb > 4.5

            if not facing_bet:
                if strength >= open_thresh:
                    return _distribute_over_preferred(
                        mask,
                        [
                            (PokerAction.BET_75_POT, 0.55),
                            (PokerAction.BET_POT, 0.30),
                            (PokerAction.BET_33_POT, 0.15),
                        ],
                    )
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

            if not facing_raise:
                limped_pot = total_pot_bb > 1.55
                if strength >= open_thresh:
                    return _distribute_over_preferred(
                        mask,
                        [
                            (PokerAction.BET_75_POT, 0.55),
                            (PokerAction.BET_POT, 0.30),
                            (PokerAction.BET_33_POT, 0.15),
                        ],
                    )
                if limped_pot and strength >= 0.25 and pot_odds <= 0.40:
                    return _distribute_over_preferred(
                        mask, [(PokerAction.CHECK_CALL, 1.0)]
                    )
                return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

            # Facing a 3-bet / 4-bet or large shove.
            if facing_3bet:
                if strength >= 0.58:
                    prefs: list[tuple[PokerAction, float]] = [
                        (PokerAction.BET_POT, 0.55),
                        (PokerAction.BET_75_POT, 0.45),
                    ]
                    if eff_stack_bb <= 35.0 and strength >= 0.68:
                        prefs.append((PokerAction.ALL_IN, 0.35))
                    return _distribute_over_preferred(mask, prefs)
                if cost_to_call_bb > 0.40 * max(eff_stack_bb, 1.0):
                    if strength >= 0.47:
                        return _distribute_over_preferred(
                            mask, [(PokerAction.CHECK_CALL, 1.0)]
                        )
                    return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])
                call_vs_3b = max(0.42, 0.65 * pot_odds + 0.18)
                if strength >= call_vs_3b:
                    return _distribute_over_preferred(
                        mask, [(PokerAction.CHECK_CALL, 1.0)]
                    )
                return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

            # Facing a single preflop open raise.
            if strength >= three_bet_thresh:
                prefs = [
                    (PokerAction.BET_POT, 0.50),
                    (PokerAction.BET_75_POT, 0.50),
                ]
                if eff_stack_bb <= 25.0 and strength >= 0.70:
                    prefs.append((PokerAction.ALL_IN, 0.35))
                return _distribute_over_preferred(mask, prefs)

            pos_call_relax = 0.05 if is_bb else (0.03 if in_steal_pos else 0.0)
            if num_seated == 2:
                pos_call_relax += 0.03
            adj_call = max(
                0.30 - pos_call_relax,
                0.50 * pot_odds + 0.14 - pos_call_relax,
            )
            if strength >= adj_call and cost_to_call_bb <= 0.35 * max(eff_stack_bb, 1.0):
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])
            return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

        # Postflop aggression & semi-bluffing.
        multiway_pen = 0.02 * max(0, num_active - 2)
        if not facing_bet:
            if strength >= 0.58 + multiway_pen:
                prefs = [
                    (PokerAction.BET_75_POT, 0.50),
                    (PokerAction.BET_POT, 0.40),
                    (PokerAction.CHECK_CALL, 0.10),
                ]
                if eff_stack_bb <= 15.0 and strength >= 0.72:
                    prefs.append((PokerAction.ALL_IN, 0.25))
                return _distribute_over_preferred(mask, prefs)

            if strength >= 0.35 + multiway_pen:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_33_POT, 0.45),
                        (PokerAction.BET_75_POT, 0.35),
                        (PokerAction.CHECK_CALL, 0.20),
                    ],
                )

            # High-frequency flop c-bet / positional stab.
            if (street == 1 or late_pos) and num_active <= 3:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_33_POT, 0.45),
                        (PokerAction.BET_75_POT, 0.15),
                        (PokerAction.CHECK_CALL, 0.40),
                    ],
                )
            return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

        # Facing a postflop bet/raise.
        if strength >= 0.62 + multiway_pen:
            prefs = [
                (PokerAction.BET_POT, 0.45),
                (PokerAction.BET_75_POT, 0.35),
                (PokerAction.CHECK_CALL, 0.20),
            ]
            if eff_stack_bb <= 16.0 or strength >= 0.80:
                prefs.append((PokerAction.ALL_IN, 0.25))
            return _distribute_over_preferred(mask, prefs)

        if strength >= pot_odds + 0.08 + multiway_pen:
            if street in (1, 2) and strength >= 0.44 and late_pos:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.CHECK_CALL, 0.65),
                        (PokerAction.BET_75_POT, 0.35),
                    ],
                )
            return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

        return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])


class NitAgent(AgentPolicy):
    """Ultra-selective Tight-Passive (Nit) baseline: small VPIP/PFR, fit-or-fold postflop."""

    def __init__(self, name: str = "Nit") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        ctx = _decode_obs(obs_dict)
        mask: np.ndarray = ctx["mask"]  # type: ignore[assignment]
        street: int = ctx["street"]  # type: ignore[assignment]
        strength: float = ctx["strength"]  # type: ignore[assignment]
        total_pot_bb: float = ctx["total_pot_bb"]  # type: ignore[assignment]
        cost_to_call_bb: float = ctx["cost_to_call_bb"]  # type: ignore[assignment]
        pot_odds: float = ctx["pot_odds"]  # type: ignore[assignment]
        is_btn: bool = ctx["is_btn"]  # type: ignore[assignment]
        is_sb: bool = ctx["is_sb"]  # type: ignore[assignment]
        is_bb: bool = ctx["is_bb"]  # type: ignore[assignment]
        players_behind: int = ctx["players_behind"]  # type: ignore[assignment]
        num_active: int = ctx["num_active"]  # type: ignore[assignment]
        num_seated: int = ctx["num_seated"]  # type: ignore[assignment]
        hero_street_bet_bb: float = ctx["hero_street_bet_bb"]  # type: ignore[assignment]
        eff_stack_bb: float = ctx["effective_stack_bb"]  # type: ignore[assignment]

        facing_bet = cost_to_call_bb > 1e-6

        if street == 0:
            # Ultra-selective Tight-Passive preflop thresholds (6-Max ~10% VPIP / ~6.5% PFR).
            open_thresh = 0.405 + 0.013 * min(players_behind, 7)
            limp_thresh = 0.289 + 0.011 * min(players_behind, 7)
            if num_seated == 2:
                open_thresh -= 0.035
                limp_thresh -= 0.010
            elif num_seated >= 7:
                open_thresh += 0.015
                limp_thresh += 0.012

            in_steal_pos = is_btn or is_sb or players_behind <= 3
            three_bet_thresh = 0.60 - (0.03 if in_steal_pos else 0.0)
            if num_seated == 2:
                three_bet_thresh -= 0.04

            facing_raise = cost_to_call_bb > 1.05 or (
                hero_street_bet_bb > 1.05 and facing_bet
            )
            facing_3bet = (
                hero_street_bet_bb > 1.05 and facing_bet
            ) or cost_to_call_bb > 4.5

            if not facing_bet:
                # BB facing limps: only iso-raise premiums, check everything else.
                if strength >= open_thresh:
                    return _distribute_over_preferred(
                        mask,
                        [
                            (PokerAction.BET_75_POT, 0.70),
                            (PokerAction.BET_POT, 0.30),
                        ],
                    )
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

            if not facing_raise:
                # Raise true premiums, passively limp/complete medium pairs & suited broadways.
                if strength >= open_thresh:
                    return _distribute_over_preferred(
                        mask,
                        [
                            (PokerAction.BET_75_POT, 0.70),
                            (PokerAction.BET_POT, 0.30),
                        ],
                    )
                if strength >= limp_thresh and pot_odds <= 0.40:
                    return _distribute_over_preferred(
                        mask, [(PokerAction.CHECK_CALL, 1.0)]
                    )
                return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

            # Facing a 3-bet / 4-bet: fold marginal hands unless KK+/AA (or QQ vs small 3-bet).
            if facing_3bet:
                if strength >= 0.80:
                    prefs: list[tuple[PokerAction, float]] = [
                        (PokerAction.BET_POT, 0.60),
                        (PokerAction.BET_75_POT, 0.40),
                    ]
                    if eff_stack_bb <= 35.0:
                        prefs.append((PokerAction.ALL_IN, 0.35))
                    return _distribute_over_preferred(mask, prefs)
                if strength >= 0.71 and cost_to_call_bb <= 0.35 * max(eff_stack_bb, 1.0):
                    return _distribute_over_preferred(
                        mask, [(PokerAction.CHECK_CALL, 1.0)]
                    )
                return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

            # Facing a single preflop open raise: 3-bet QQ+/AKs, cold-call tight range.
            if strength >= three_bet_thresh:
                prefs = [
                    (PokerAction.BET_POT, 0.60),
                    (PokerAction.BET_75_POT, 0.40),
                ]
                if eff_stack_bb <= 25.0 and strength >= 0.80:
                    prefs.append((PokerAction.ALL_IN, 0.35))
                return _distribute_over_preferred(mask, prefs)

            pos_call_relax = 0.04 if is_bb else (0.02 if in_steal_pos else 0.0)
            if num_seated == 2:
                pos_call_relax += 0.04
            adj_call = max(
                0.38 - pos_call_relax,
                0.55 * pot_odds + 0.24 - pos_call_relax,
            )
            if strength >= adj_call and cost_to_call_bb <= 0.25 * max(eff_stack_bb, 1.0):
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])
            return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

        # Postflop: risk-averse fit-or-fold, zero air bluffs, over-folds to large bets.
        multiway_pen = 0.02 * max(0, num_active - 2)
        if not facing_bet:
            if strength >= 0.78 + multiway_pen:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_75_POT, 0.55),
                        (PokerAction.BET_33_POT, 0.35),
                        (PokerAction.CHECK_CALL, 0.10),
                    ],
                )
            if strength >= 0.64 + multiway_pen:
                return _distribute_over_preferred(
                    mask,
                    [
                        (PokerAction.BET_33_POT, 0.55),
                        (PokerAction.BET_75_POT, 0.15),
                        (PokerAction.CHECK_CALL, 0.30),
                    ],
                )
            return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])

        # Facing a postflop bet/raise.
        large_bet = (cost_to_call_bb >= 0.45 * max(total_pot_bb, 1e-6)) or (
            pot_odds >= 0.24
        )
        if large_bet:
            if strength >= 0.84 + multiway_pen:
                prefs = [
                    (PokerAction.BET_75_POT, 0.45),
                    (PokerAction.BET_POT, 0.30),
                    (PokerAction.CHECK_CALL, 0.25),
                ]
                if eff_stack_bb <= 20.0 or strength >= 0.90:
                    prefs.append((PokerAction.ALL_IN, 0.20))
                return _distribute_over_preferred(mask, prefs)
            if strength >= 0.66 + multiway_pen:
                return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])
            return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])

        # Small postflop bet: call with top pair+, raise only top-of-range.
        if strength >= 0.84 + multiway_pen:
            return _distribute_over_preferred(
                mask,
                [
                    (PokerAction.BET_75_POT, 0.45),
                    (PokerAction.BET_33_POT, 0.35),
                    (PokerAction.CHECK_CALL, 0.20),
                ],
            )
        if strength >= 0.47 + multiway_pen:
            return _distribute_over_preferred(mask, [(PokerAction.CHECK_CALL, 1.0)])
        return _distribute_over_preferred(mask, [(PokerAction.FOLD, 1.0)])


ALL_HEURISTIC_KINDS: tuple[str, ...] = (
    "random",
    "calling_station",
    "nit",
    "tag",
    "lag",
)

HEURISTIC_REGISTRY: dict[str, type[AgentPolicy]] = {
    "random": RandomLegalAgent,
    "calling_station": CallingStationAgent,
    "nit": NitAgent,
    "tight_passive": NitAgent,
    "tag": TightAggressiveAgent,
    "lag": LooseAggressiveAgent,
}


def make_heuristic_agent(kind: str) -> AgentPolicy:
    """Instantiate a heuristic agent by name: 'random', 'calling_station', 'nit', 'tag', or 'lag'."""
    key = kind.strip().lower()
    agent_cls = HEURISTIC_REGISTRY.get(key)
    if agent_cls is not None:
        return agent_cls()
    raise ValueError(
        f"Unknown heuristic agent kind {kind!r}; expected one of "
        "'random', 'calling_station', 'nit', 'tight_passive', 'tag', 'lag'"
    )


__all__ = [
    "preflop_hand_strength",
    "postflop_hand_strength",
    "RandomLegalAgent",
    "CallingStationAgent",
    "NitAgent",
    "TightAggressiveAgent",
    "LooseAggressiveAgent",
    "ALL_HEURISTIC_KINDS",
    "HEURISTIC_REGISTRY",
    "make_heuristic_agent",
]
