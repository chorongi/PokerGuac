"""Universal 268-dim ego-centric POMDP encoder, dynamic action mask, and CTDE critic helper."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from pokerguac.core.cards import NUM_CARDS
from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import MAX_SEATS, NUM_DISCRETE_ACTIONS

OBS_DIM: int = 268
ACTION_DIM: int = NUM_DISCRETE_ACTIONS
HISTORY_LEN: int = 12
CTDE_OPP_CARDS_DIM: int = (MAX_SEATS - 1) * NUM_CARDS
CTDE_OBS_DIM: int = OBS_DIM + CTDE_OPP_CARDS_DIM

_HOLE_CARDS_START: int = 0
_BOARD_CARDS_START: int = 52
_STREET_START: int = 104
_CONTEXT_START: int = 108
_SEATS_START: int = 115
_SEAT_FEATURE_DIM: int = 9
_HISTORY_START: int = 196
_HISTORY_FEATURE_DIM: int = 6


def _build_obs_bounds() -> tuple[np.ndarray, np.ndarray]:
    low = np.zeros(OBS_DIM, dtype=np.float32)
    high = np.ones(OBS_DIM, dtype=np.float32)

    # Table context & pot: total_pot_bb, main_pot_bb, side_pot_bb, cost_to_call_bb, min_raise_to_bb
    high[_CONTEXT_START + 1 : _CONTEXT_START + 6] = np.inf

    # Ego-centric 9-seat state: stack, street_bet, total_committed per seat
    for rel_slot in range(MAX_SEATS):
        base = _SEATS_START + rel_slot * _SEAT_FEATURE_DIM
        high[base + 6 : base + 9] = np.inf

    # Sliding action history: chip_delta per row
    for row in range(HISTORY_LEN):
        base = _HISTORY_START + row * _HISTORY_FEATURE_DIM
        high[base + 5] = np.inf

    low.setflags(write=False)
    high.setflags(write=False)
    return low, high


OBS_LOW, OBS_HIGH = _build_obs_bounds()

CTDE_OBS_LOW: np.ndarray = np.zeros(CTDE_OBS_DIM, dtype=np.float32)
CTDE_OBS_HIGH: np.ndarray = np.concatenate(
    [OBS_HIGH, np.ones(CTDE_OPP_CARDS_DIM, dtype=np.float32)]
)
CTDE_OBS_LOW.setflags(write=False)
CTDE_OBS_HIGH.setflags(write=False)


def _validate_observer_seat(engine: PokerEngine, observer_seat: int) -> int:
    if isinstance(observer_seat, bool) or not isinstance(observer_seat, Integral):
        raise ValueError(f"observer_seat must be an integer, got {observer_seat!r}")
    seat_idx = int(observer_seat)
    if not (0 <= seat_idx < engine.max_seats):
        raise ValueError(
            f"observer_seat must be in 0..{engine.max_seats - 1}, got {seat_idx}"
        )
    return seat_idx


def encode_observation(engine: PokerEngine, observer_seat: int) -> np.ndarray:
    """Encode a strict POMDP ego-centric 268-dim float32 observation for ``observer_seat``.

    All chip/BB quantities are divided by ``100.0 * engine.bb`` (so ``1.0 == 100 BB``),
    keeping all outputs finite non-negative ``float32`` without clipping deep stacks.
    Action history rows are left-padded with zeros (right-aligned so the newest action
    is always in the final row).
    """
    seat_idx = _validate_observer_seat(engine, observer_seat)
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    bb = float(engine.bb)
    norm = 100.0 * bb
    max_seats = engine.max_seats
    observer = engine.seats[seat_idx]

    # [0:52] Private hole cards (strictly only observer's own cards).
    if observer.hole_cards is not None:
        c0, c1 = observer.hole_cards
        obs[_HOLE_CARDS_START + c0] = 1.0
        obs[_HOLE_CARDS_START + c1] = 1.0

    # [52:104] Public board cards.
    for card in engine.board:
        obs[_BOARD_CARDS_START + card] = 1.0

    # [104:108] Betting street one-hot [PREFLOP, FLOP, TURN, RIVER]; SHOWDOWN is all zeros.
    street_val = int(engine.street)
    if 0 <= street_val < 4:
        obs[_STREET_START + street_val] = 1.0

    # [108:115] Table context & pot (7 floats).
    num_active_hand_players = sum(
        1 for s in engine.seats if s.in_hand and not s.folded
    )
    pots = (
        engine.live_pots()
        if engine.hand_in_progress and engine.total_pot > 0
        else engine.side_pots
    )
    main_pot = pots[0].amount if pots else 0
    side_pot = sum(p.amount for p in pots[1:]) if len(pots) > 1 else 0

    if seat_idx == engine.actor_seat and engine.hand_in_progress:
        spec = engine.legal_actions()
        cost_to_call = spec.cost_to_call
        min_raise_to = spec.min_raise_to
    else:
        cost_to_call = (
            max(0, engine.current_street_bet - observer.street_bet)
            if observer.in_hand and not observer.folded
            else 0
        )
        min_raise_to = 0

    pot_odds = (
        float(cost_to_call) / max(float(engine.total_pot + cost_to_call), 1e-6)
        if cost_to_call > 0
        else 0.0
    )

    obs[_CONTEXT_START + 0] = num_active_hand_players / 9.0
    obs[_CONTEXT_START + 1] = engine.total_pot / norm
    obs[_CONTEXT_START + 2] = main_pot / norm
    obs[_CONTEXT_START + 3] = side_pot / norm
    obs[_CONTEXT_START + 4] = cost_to_call / norm
    obs[_CONTEXT_START + 5] = min_raise_to / norm
    obs[_CONTEXT_START + 6] = pot_odds

    # [115:196] Ego-centric 9-seat state (9 x 9 = 81 floats).
    for rel_slot in range(MAX_SEATS):
        if rel_slot >= max_seats:
            break
        base = _SEATS_START + rel_slot * _SEAT_FEATURE_DIM
        s = engine.seats[(seat_idx + rel_slot) % max_seats]
        obs[base + 0] = 1.0 if s.occupied else 0.0
        obs[base + 1] = 1.0 if (s.in_hand and not s.folded) else 0.0
        obs[base + 2] = 1.0 if s.all_in else 0.0
        obs[base + 3] = 1.0 if s.seat_idx == engine.button_seat else 0.0
        obs[base + 4] = 1.0 if s.seat_idx == engine.sb_seat else 0.0
        obs[base + 5] = 1.0 if s.seat_idx == engine.bb_seat else 0.0
        obs[base + 6] = s.stack / norm
        obs[base + 7] = s.street_bet / norm
        obs[base + 8] = (s.total_committed + s.dead_committed) / norm

    # [196:268] Sliding action history (12 x 6 = 72 floats), left-padded with zeros.
    recent = engine.action_history[-HISTORY_LEN:]
    start_row = HISTORY_LEN - len(recent)
    for i, rec in enumerate(recent):
        base = _HISTORY_START + (start_row + i) * _HISTORY_FEATURE_DIM
        rel_slot = (rec.seat - seat_idx) % max_seats
        obs[base + 0] = rel_slot / 8.0
        obs[base + 1] = float(rec.street) / 3.0
        obs[base + 2] = 1.0 if rec.kind == "fold" else 0.0
        obs[base + 3] = 1.0 if rec.kind in ("check", "call") else 0.0
        obs[base + 4] = 1.0 if rec.kind in ("bet", "raise") else 0.0
        obs[base + 5] = rec.chip_delta / norm

    return obs


def encode_action_mask(engine: PokerEngine, observer_seat: int) -> np.ndarray:
    """Return shape (6,) int8 legal action mask when ``observer_seat`` is to act, else all zeros."""
    seat_idx = _validate_observer_seat(engine, observer_seat)
    if engine.hand_in_progress and engine.actor_seat == seat_idx:
        return np.asarray(engine.legal_actions().action_mask, dtype=np.int8)
    return np.zeros(ACTION_DIM, dtype=np.int8)


def encode_obs_dict(engine: PokerEngine, observer_seat: int) -> dict[str, np.ndarray]:
    """Return ``{'observation': obs, 'action_mask': mask}`` for ``observer_seat``."""
    return {
        "observation": encode_observation(engine, observer_seat),
        "action_mask": encode_action_mask(engine, observer_seat),
    }


def encode_ctde_critic_obs(engine: PokerEngine, observer_seat: int) -> np.ndarray:
    """Encode 684-dim centralized training critic observation (268 POMDP + 8x52 opp hole cards)."""
    seat_idx = _validate_observer_seat(engine, observer_seat)
    out = np.zeros(CTDE_OBS_DIM, dtype=np.float32)
    out[:OBS_DIM] = encode_observation(engine, seat_idx)

    max_seats = engine.max_seats
    for rel_slot in range(1, MAX_SEATS):
        if rel_slot >= max_seats:
            break
        opp = engine.seats[(seat_idx + rel_slot) % max_seats]
        if opp.hole_cards is not None:
            base = OBS_DIM + (rel_slot - 1) * NUM_CARDS
            c0, c1 = opp.hole_cards
            out[base + c0] = 1.0
            out[base + c1] = 1.0

    return out


__all__ = [
    "OBS_DIM",
    "ACTION_DIM",
    "HISTORY_LEN",
    "CTDE_OPP_CARDS_DIM",
    "CTDE_OBS_DIM",
    "OBS_LOW",
    "OBS_HIGH",
    "CTDE_OBS_LOW",
    "CTDE_OBS_HIGH",
    "encode_observation",
    "encode_action_mask",
    "encode_obs_dict",
    "encode_ctde_critic_obs",
]
