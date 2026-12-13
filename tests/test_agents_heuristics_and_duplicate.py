"""Tests for AgentPolicy, strict-POMDP heuristic baselines, and Duplicate-Deal evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from pokerguac.agents.base import AgentPolicy
from pokerguac.agents.heuristics import (
    CallingStationAgent,
    LooseAggressiveAgent,
    RandomLegalAgent,
    TightAggressiveAgent,
    make_heuristic_agent,
    postflop_hand_strength,
    preflop_hand_strength,
)
from pokerguac.core.cards import cards_from_str
from pokerguac.core.engine import PokerEngine
from pokerguac.envs.encoder import ACTION_DIM, encode_obs_dict
from pokerguac.eval import DuplicateEvalResult, evaluate_duplicate_deal


def test_hand_strength_ordering_and_draws() -> None:
    aa = cards_from_str("As Ad")
    aks = cards_from_str("As Ks")
    ako = cards_from_str("As Kd")
    trash = cards_from_str("7c 2d")

    assert preflop_hand_strength(aa) > preflop_hand_strength(aks)
    assert preflop_hand_strength(aks) > preflop_hand_strength(ako)
    assert preflop_hand_strength(ako) > preflop_hand_strength(trash)
    assert 0.0 <= preflop_hand_strength(trash) < preflop_hand_strength(aa) <= 1.0

    # Postflop: flush > one pair; flush draw adds equity on the flop.
    flush_hand = cards_from_str("As Ks")
    flush_board = cards_from_str("2s 7s Ts")
    pair_hand = cards_from_str("Ah Kd")
    dry_board = cards_from_str("As 7c 2d")
    draw_hand = cards_from_str("Qs Js")
    draw_board = cards_from_str("9s 4s 2d")
    no_draw_hand = cards_from_str("Qc Jd")

    assert postflop_hand_strength(flush_hand, flush_board) > postflop_hand_strength(
        pair_hand, dry_board
    )
    assert postflop_hand_strength(draw_hand, draw_board) > postflop_hand_strength(
        no_draw_hand, draw_board
    )


@pytest.mark.parametrize("kind", ["random", "calling_station", "tag", "lag"])
@pytest.mark.parametrize("num_players", [2, 6])
def test_heuristics_obey_action_mask_and_sum_to_one(
    kind: str, num_players: int
) -> None:
    agent = make_heuristic_agent(kind)
    assert isinstance(agent, AgentPolicy)

    rng = np.random.default_rng(123 + num_players)
    engine = PokerEngine(max_seats=num_players, sb=50, bb=100)
    for s in range(num_players):
        engine.seat_player(s, f"p{s}", 10_000)

    checked_steps = 0
    for hand_idx in range(15):
        engine.start_hand(seed=1000 + hand_idx, reset_stacks=10_000)
        agent.reset()
        while engine.hand_in_progress:
            actor = engine.actor_seat
            assert actor is not None
            obs_dict = encode_obs_dict(engine, actor)
            mask = obs_dict["action_mask"]

            assert agent.value_estimate(obs_dict) is None

            probs = agent.action_probs(obs_dict)
            assert probs.shape == (ACTION_DIM,)
            assert probs.dtype == np.float32
            assert np.all(np.isfinite(probs))
            assert np.isclose(float(probs.sum()), 1.0, atol=1e-5)
            assert np.all(probs[mask == 0] == 0.0)

            det_action = agent.act(obs_dict, deterministic=True)
            assert mask[det_action] == 1

            stoch_action = agent.act(obs_dict, rng=rng, deterministic=False)
            assert mask[stoch_action] == 1

            engine.step(stoch_action)
            checked_steps += 1

    assert checked_steps > 20


def test_make_heuristic_agent_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unknown heuristic agent"):
        make_heuristic_agent("unknown_bot")


@pytest.mark.parametrize("num_players", [2, 6])
def test_duplicate_deal_calling_station_self_play_exact_zero(num_players: int) -> None:
    hero = CallingStationAgent()
    opponents = [CallingStationAgent() for _ in range(num_players - 1)]

    res = evaluate_duplicate_deal(
        candidate=hero,
        opponents=opponents,
        num_players=num_players,
        num_deals=60,
        seed=42,
    )
    assert isinstance(res, DuplicateEvalResult)
    assert res.candidate_name == "CallingStation"
    assert res.num_players == num_players
    assert res.num_deals == 60
    assert res.total_hands == 60 * num_players
    assert len(res.per_seat_bb_per_100) == num_players
    assert res.bb_per_100 == pytest.approx(0.0, abs=1e-9)
    assert res.std_deal_bb_per_100 == pytest.approx(0.0, abs=1e-9)
    assert res.ci_95_bb_per_100 == pytest.approx(0.0, abs=1e-9)
    assert res.elapsed_sec > 0.0


@pytest.mark.parametrize("num_players", [2, 6])
def test_duplicate_deal_random_legal_self_play_common_random_numbers_zero(
    num_players: int,
) -> None:
    hero = RandomLegalAgent()
    opponents = [RandomLegalAgent() for _ in range(num_players - 1)]

    res = evaluate_duplicate_deal(
        candidate=hero,
        opponents=opponents,
        num_players=num_players,
        num_deals=50,
        seed=42,
    )
    assert res.bb_per_100 == pytest.approx(0.0, abs=1e-9)
    assert res.std_deal_bb_per_100 == pytest.approx(0.0, abs=1e-9)
    assert res.ci_95_bb_per_100 == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("num_players", [2, 6])
@pytest.mark.parametrize("opp_cls", [RandomLegalAgent, CallingStationAgent])
def test_tag_beats_random_and_calling_station(
    num_players: int, opp_cls: type[AgentPolicy]
) -> None:
    tag = TightAggressiveAgent()
    opponents = [opp_cls() for _ in range(num_players - 1)]

    res = evaluate_duplicate_deal(
        candidate=tag,
        opponents=opponents,
        num_players=num_players,
        num_deals=200,
        seed=77,
    )
    assert res.bb_per_100 > 10.0, (
        f"Expected TAG > +10 bb/100 vs {opp_cls.__name__} ({num_players}p), "
        f"got {res.bb_per_100:.2f} +/- {res.ci_95_bb_per_100:.2f}"
    )


def test_lag_beats_random_and_duplicate_reproducible() -> None:
    lag = LooseAggressiveAgent()
    opponents = [RandomLegalAgent() for _ in range(5)]

    res1 = evaluate_duplicate_deal(
        candidate=lag,
        opponents=opponents,
        num_players=6,
        num_deals=100,
        seed=99,
        deterministic_candidate=True,
    )
    res2 = evaluate_duplicate_deal(
        candidate=lag,
        opponents=opponents,
        num_players=6,
        num_deals=100,
        seed=99,
        deterministic_candidate=True,
    )
    assert res1.bb_per_100 > 10.0
    assert res1.bb_per_100 == pytest.approx(res2.bb_per_100, abs=1e-12)
    assert res1.per_seat_bb_per_100 == res2.per_seat_bb_per_100
