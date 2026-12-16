"""Multi-way Monte Carlo showdown equity estimator and strict-POMDP EquityPotOddsAgent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from numbers import Integral

import numpy as np

from pokerguac.agents.base import AgentPolicy, sanitize_action_probs
from pokerguac.core.cards import NUM_CARDS, evaluate_7cards
from pokerguac.core.state import PokerAction
from pokerguac.envs.encoder import ACTION_DIM, OBS_DIM

_HOLE_SLICE = slice(0, 52)
_BOARD_SLICE = slice(52, 104)
_CONTEXT_START: int = 108

_FOLD_POT_ODDS_SLACK: float = 0.03
_RAISE_EDGE_THRESH: float = 0.06
_BET_EDGE_THRESH: float = 0.12


def _validate_card_id(card: int) -> int:
    if isinstance(card, bool) or not isinstance(card, (Integral, np.integer)):
        raise ValueError(f"Card must be an integer in 0..51, got {card!r}")
    c = int(card)
    if not (0 <= c < NUM_CARDS):
        raise ValueError(f"Card integer out of range 0..51: {c}")
    return c


def estimate_showdown_equity(
    hole_cards: tuple[int, int],
    board_cards: Sequence[int],
    num_opponents: int,
    num_rollouts: int = 200,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate multi-way Hold'em showdown equity in ``[0.0, 1.0]`` via unbiased Monte Carlo.

    Samples ``(5 - len(board_cards)) + 2 * num_opponents`` unseen cards without replacement
    on each rollout, evaluates Hero and all ``num_opponents`` 7-card hands via
    ``evaluate_7cards`` (1..7462, higher = stronger), and awards ``1.0`` for a sole win
    or ``1.0 / num_tied_winners`` for split-pot ties.
    """
    if len(hole_cards) != 2:
        raise ValueError(f"hole_cards must contain exactly 2 cards, got {len(hole_cards)}")
    if len(board_cards) > 5:
        raise ValueError(f"board_cards must contain 0..5 cards, got {len(board_cards)}")
    if isinstance(num_opponents, bool) or not isinstance(num_opponents, (Integral, np.integer)):
        raise ValueError(f"num_opponents must be an integer >= 1, got {num_opponents!r}")
    n_opp = int(num_opponents)
    if n_opp < 1:
        raise ValueError(f"num_opponents must be >= 1, got {n_opp}")
    if isinstance(num_rollouts, bool) or not isinstance(num_rollouts, (Integral, np.integer)):
        raise ValueError(f"num_rollouts must be an integer >= 1, got {num_rollouts!r}")
    n_roll = int(num_rollouts)
    if n_roll < 1:
        raise ValueError(f"num_rollouts must be >= 1, got {n_roll}")

    h0 = _validate_card_id(hole_cards[0])
    h1 = _validate_card_id(hole_cards[1])
    b_list = [_validate_card_id(c) for c in board_cards]

    known = {h0, h1, *b_list}
    if len(known) != 2 + len(b_list):
        raise ValueError("Duplicate cards detected across hole_cards and board_cards")

    unseen = np.array([c for c in range(NUM_CARDS) if c not in known], dtype=np.int64)
    board_needed = 5 - len(b_list)
    cards_needed = board_needed + 2 * n_opp
    if cards_needed > len(unseen):
        raise ValueError(
            f"Need {cards_needed} unseen cards for {n_opp} opponents and "
            f"{len(b_list)} board cards, but only {len(unseen)} unseen cards remain"
        )

    generator = rng if rng is not None else np.random.default_rng()
    draws: list[list[int]] = generator.permuted(
        np.broadcast_to(unseen, (n_roll, len(unseen))),
        axis=1,
    )[:, :cards_needed].tolist()

    opp_end = cards_needed
    equity_sum = 0.0

    if board_needed == 0:
        b0, b1, b2, b3, b4 = b_list[0], b_list[1], b_list[2], b_list[3], b_list[4]
        hero_score = evaluate_7cards(h0, h1, b0, b1, b2, b3, b4)
        for row in draws:
            tied_winners = 1
            hero_beaten = False
            for j in range(0, opp_end, 2):
                opp_score = evaluate_7cards(row[j], row[j + 1], b0, b1, b2, b3, b4)
                if opp_score > hero_score:
                    hero_beaten = True
                    break
                if opp_score == hero_score:
                    tied_winners += 1
            if not hero_beaten:
                equity_sum += 1.0 / tied_winners
    elif board_needed == 5:
        for row in draws:
            b0, b1, b2, b3, b4 = row[0], row[1], row[2], row[3], row[4]
            hero_score = evaluate_7cards(h0, h1, b0, b1, b2, b3, b4)
            tied_winners = 1
            hero_beaten = False
            for j in range(5, opp_end, 2):
                opp_score = evaluate_7cards(row[j], row[j + 1], b0, b1, b2, b3, b4)
                if opp_score > hero_score:
                    hero_beaten = True
                    break
                if opp_score == hero_score:
                    tied_winners += 1
            if not hero_beaten:
                equity_sum += 1.0 / tied_winners
    elif board_needed == 2:
        b0, b1, b2 = b_list[0], b_list[1], b_list[2]
        for row in draws:
            b3, b4 = row[0], row[1]
            hero_score = evaluate_7cards(h0, h1, b0, b1, b2, b3, b4)
            tied_winners = 1
            hero_beaten = False
            for j in range(2, opp_end, 2):
                opp_score = evaluate_7cards(row[j], row[j + 1], b0, b1, b2, b3, b4)
                if opp_score > hero_score:
                    hero_beaten = True
                    break
                if opp_score == hero_score:
                    tied_winners += 1
            if not hero_beaten:
                equity_sum += 1.0 / tied_winners
    elif board_needed == 1:
        b0, b1, b2, b3 = b_list[0], b_list[1], b_list[2], b_list[3]
        for row in draws:
            b4 = row[0]
            hero_score = evaluate_7cards(h0, h1, b0, b1, b2, b3, b4)
            tied_winners = 1
            hero_beaten = False
            for j in range(1, opp_end, 2):
                opp_score = evaluate_7cards(row[j], row[j + 1], b0, b1, b2, b3, b4)
                if opp_score > hero_score:
                    hero_beaten = True
                    break
                if opp_score == hero_score:
                    tied_winners += 1
            if not hero_beaten:
                equity_sum += 1.0 / tied_winners
    else:
        for row in draws:
            full_b = b_list + row[:board_needed]
            b0, b1, b2, b3, b4 = (
                full_b[0],
                full_b[1],
                full_b[2],
                full_b[3],
                full_b[4],
            )
            hero_score = evaluate_7cards(h0, h1, b0, b1, b2, b3, b4)
            tied_winners = 1
            hero_beaten = False
            for j in range(board_needed, opp_end, 2):
                opp_score = evaluate_7cards(row[j], row[j + 1], b0, b1, b2, b3, b4)
                if opp_score > hero_score:
                    hero_beaten = True
                    break
                if opp_score == hero_score:
                    tied_winners += 1
            if not hero_beaten:
                equity_sum += 1.0 / tied_winners

    return float(np.clip(equity_sum / float(n_roll), 0.0, 1.0))


def _seed_from_observation(obs: np.ndarray) -> int:
    """Derive a deterministic 64-bit unsigned seed from a contiguous float32 observation."""
    digest = hashlib.blake2b(obs.tobytes(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


class EquityPotOddsAgent(AgentPolicy):
    """Strict-POMDP Monte Carlo Showdown Equity + Pot-Odds / Fair-Share EV agent."""

    def __init__(
        self,
        num_rollouts: int = 200,
        name: str = "EquityPotOdds",
    ) -> None:
        if isinstance(num_rollouts, bool) or not isinstance(
            num_rollouts, (Integral, np.integer)
        ):
            raise ValueError(
                f"num_rollouts must be an integer >= 1, got {num_rollouts!r}"
            )
        resolved_rollouts = int(num_rollouts)
        if resolved_rollouts < 1:
            raise ValueError(f"num_rollouts must be >= 1, got {resolved_rollouts}")
        self.num_rollouts: int = resolved_rollouts
        self._name: str = str(name)

    @property
    def name(self) -> str:
        return self._name

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        """Compute deterministic strict-POMDP action probabilities from 268-dim observation."""
        obs = np.ascontiguousarray(obs_dict["observation"], dtype=np.float32)
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"Expected observation shape ({OBS_DIM},), got {obs.shape}")
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if mask.shape != (ACTION_DIM,):
            raise ValueError(
                f"Expected action_mask shape ({ACTION_DIM},), got {mask.shape}"
            )

        hole_cards = np.flatnonzero(obs[_HOLE_SLICE] > 0.5).tolist()
        board_cards = np.flatnonzero(obs[_BOARD_SLICE] > 0.5).tolist()

        num_active = max(2, min(9, int(round(float(obs[_CONTEXT_START + 0]) * 9.0))))
        pot = max(0.0, float(obs[_CONTEXT_START + 1]) * 100.0)
        call = max(0.0, float(obs[_CONTEXT_START + 4]) * 100.0)

        pot_odds = call / (pot + call) if call > 1e-6 else 0.0
        fair_share = 1.0 / float(max(2, num_active))
        num_opponents = max(1, num_active - 1)

        if (
            len(hole_cards) == 2
            and len(board_cards) <= 5
            and len(set(hole_cards) | set(board_cards)) == 2 + len(board_cards)
        ):
            obs_rng = np.random.default_rng(_seed_from_observation(obs))
            equity = estimate_showdown_equity(
                hole_cards=(hole_cards[0], hole_cards[1]),
                board_cards=board_cards,
                num_opponents=num_opponents,
                num_rollouts=self.num_rollouts,
                rng=obs_rng,
            )
        else:
            equity = fair_share

        probs = np.zeros(ACTION_DIM, dtype=np.float64)

        if call > 1e-6:
            baseline = max(pot_odds, fair_share)
            edge = equity - baseline

            if equity < pot_odds - _FOLD_POT_ODDS_SLACK:
                if mask[PokerAction.FOLD]:
                    probs[PokerAction.FOLD] = 1.0
                elif mask[PokerAction.CHECK_CALL]:
                    probs[PokerAction.CHECK_CALL] = 1.0
            elif edge < _RAISE_EDGE_THRESH:
                probs[PokerAction.CHECK_CALL] = 1.0
            else:
                # Strong equity edge over max(pot_odds, fair_share): value-raise scaled by edge.
                raise_share = float(
                    np.clip(0.50 + 1.50 * (edge - _RAISE_EDGE_THRESH), 0.50, 0.95)
                )
                call_share = 1.0 - raise_share

                raw_raises = {
                    PokerAction.BET_33_POT: max(0.05, 0.35 - 0.60 * edge),
                    PokerAction.BET_75_POT: 0.35 + 0.45 * edge,
                    PokerAction.BET_POT: 0.20 + 1.00 * edge,
                    PokerAction.ALL_IN: max(0.0, 1.50 * (edge - 0.22)),
                }
                legal_raise_sum = sum(
                    w for act, w in raw_raises.items() if mask[int(act)] and w > 0.0
                )
                if legal_raise_sum > 0.0:
                    for act, w in raw_raises.items():
                        if mask[int(act)] and w > 0.0:
                            probs[int(act)] = raise_share * (w / legal_raise_sum)
                    if mask[PokerAction.CHECK_CALL]:
                        probs[PokerAction.CHECK_CALL] = call_share
                elif mask[PokerAction.CHECK_CALL]:
                    probs[PokerAction.CHECK_CALL] = 1.0
        else:
            # Unopened / checkable pot (call == 0).
            bet_thresh = fair_share + _BET_EDGE_THRESH
            if equity < bet_thresh:
                probs[PokerAction.CHECK_CALL] = 1.0
            else:
                excess = equity - bet_thresh
                span = max(1.0 - bet_thresh, 0.15)
                norm_excess = float(np.clip(excess / span, 0.0, 1.0))

                raw_bets = {
                    PokerAction.BET_33_POT: 0.55 * (1.0 - 0.70 * norm_excess),
                    PokerAction.BET_75_POT: 0.35 + 0.15 * norm_excess,
                    PokerAction.BET_POT: 0.10 + 0.60 * norm_excess,
                }
                legal_bet_sum = sum(
                    w for act, w in raw_bets.items() if mask[int(act)] and w > 0.0
                )
                if legal_bet_sum > 0.0:
                    for act, w in raw_bets.items():
                        if mask[int(act)] and w > 0.0:
                            probs[int(act)] = w / legal_bet_sum
                elif mask[PokerAction.ALL_IN] and norm_excess >= 0.30:
                    probs[PokerAction.ALL_IN] = 0.70
                    if mask[PokerAction.CHECK_CALL]:
                        probs[PokerAction.CHECK_CALL] = 0.30
                elif mask[PokerAction.CHECK_CALL]:
                    probs[PokerAction.CHECK_CALL] = 1.0

        return sanitize_action_probs(probs, mask)


__all__ = [
    "estimate_showdown_equity",
    "EquityPotOddsAgent",
]
