"""N-seat rotational Duplicate-Deal evaluation harness for variance-reduced benchmarking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING

import numpy as np

from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import MAX_SEATS, MIN_SEATS
from pokerguac.envs.encoder import encode_obs_dict

if TYPE_CHECKING:
    from pokerguac.agents.base import AgentPolicy


@dataclass(frozen=True)
class DuplicateEvalResult:
    """Summary statistics from an N-seat rotational Duplicate-Deal evaluation."""

    candidate_name: str
    num_players: int
    num_deals: int
    total_hands: int
    bb_per_100: float
    ci_95_bb_per_100: float
    std_deal_bb_per_100: float
    per_seat_bb_per_100: tuple[float, ...]
    elapsed_sec: float


def evaluate_duplicate_deal(
    candidate: AgentPolicy,
    opponents: Sequence[AgentPolicy],
    num_players: int = 6,
    num_deals: int = 300,
    seed: int = 42,
    sb: int = 50,
    bb: int = 100,
    starting_stack: int = 10_000,
    deterministic_candidate: bool = False,
) -> DuplicateEvalResult:
    """Evaluate ``candidate`` against ``opponents`` via N-seat rotational Duplicate-Deal.

    On each deal ``k``, the exact same shuffled deck (``deal_seed``) and button position
    (``button_seat = 0``) are replayed ``num_players`` times as ``candidate`` rotates through
    every physical seat ``0 .. num_players - 1`` while ``opponents`` fill the remaining
    clockwise seats in fixed relative order.
    """
    if not (MIN_SEATS <= num_players <= MAX_SEATS):
        raise ValueError(
            f"num_players must be in {MIN_SEATS}..{MAX_SEATS}, got {num_players}"
        )
    if num_deals < 1:
        raise ValueError(f"num_deals must be >= 1, got {num_deals}")
    if len(opponents) != num_players - 1:
        raise ValueError(
            f"Expected {num_players - 1} opponents for {num_players}-player table, "
            f"got {len(opponents)}"
        )
    if starting_stack <= 0:
        raise ValueError(f"starting_stack must be > 0, got {starting_stack}")

    t0 = time.perf_counter()

    root_ss = np.random.SeedSequence(seed)
    deal_rng = np.random.default_rng(root_ss)
    seed_int = int(seed) & 0xFFFFFFFF

    engine = PokerEngine(max_seats=num_players, sb=sb, bb=bb)
    for seat_idx in range(num_players):
        engine.seat_player(seat_idx, f"seat_{seat_idx}", starting_stack)

    deal_means_bb = np.empty(num_deals, dtype=np.float64)
    seat_rewards_bb = np.empty((num_players, num_deals), dtype=np.float64)

    for deal_idx in range(num_deals):
        deal_seed = int(deal_rng.integers(0, 2**31 - 1))
        for hero_seat in range(num_players):
            seat_policies: list[AgentPolicy] = [candidate] * num_players
            for offset in range(1, num_players):
                seat_policies[(hero_seat + offset) % num_players] = opponents[offset - 1]
            seat_rngs = [
                np.random.default_rng([seed_int, deal_idx, seat_idx])
                for seat_idx in range(num_players)
            ]

            for policy in seat_policies:
                policy.reset()

            # Reset button_seat to None so start_hand consistently assigns button_seat = 0,
            # guaranteeing identical hole cards and position per physical seat across rotations.
            engine.button_seat = None
            engine.start_hand(seed=deal_seed, reset_stacks=starting_stack)

            while engine.hand_in_progress:
                actor = engine.actor_seat
                assert actor is not None
                obs_dict = encode_obs_dict(engine, actor)
                det = deterministic_candidate if actor == hero_seat else False
                action = seat_policies[actor].act(
                    obs_dict, rng=seat_rngs[actor], deterministic=det
                )
                engine.step(action)

            seat_rewards_bb[hero_seat, deal_idx] = float(engine.rewards_bb[hero_seat])

        deal_means_bb[deal_idx] = float(np.mean(seat_rewards_bb[:, deal_idx]))

    bb_per_100 = float(100.0 * np.mean(deal_means_bb))
    if num_deals > 1:
        std_deal_bb_per_100 = float(100.0 * np.std(deal_means_bb, ddof=1))
        ci_95_bb_per_100 = float(1.96 * std_deal_bb_per_100 / np.sqrt(num_deals))
    else:
        std_deal_bb_per_100 = 0.0
        ci_95_bb_per_100 = 0.0

    per_seat_bb_per_100 = tuple(
        float(100.0 * np.mean(seat_rewards_bb[s, :])) for s in range(num_players)
    )
    elapsed_sec = time.perf_counter() - t0

    return DuplicateEvalResult(
        candidate_name=candidate.name,
        num_players=num_players,
        num_deals=num_deals,
        total_hands=num_deals * num_players,
        bb_per_100=bb_per_100,
        ci_95_bb_per_100=ci_95_bb_per_100,
        std_deal_bb_per_100=std_deal_bb_per_100,
        per_seat_bb_per_100=per_seat_bb_per_100,
        elapsed_sec=elapsed_sec,
    )


__all__ = ["DuplicateEvalResult", "evaluate_duplicate_deal"]
