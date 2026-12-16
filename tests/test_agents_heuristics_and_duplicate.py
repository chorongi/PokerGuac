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
from pokerguac.core.state import PokerAction, RawAction, Street
from pokerguac.envs.aec_env import PokerGuacAECEnv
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


def _measure_6max_vpip_pfr(
    agent_cls: type[AgentPolicy], num_hands: int = 700, seed: int = 42
) -> tuple[float, float]:
    num_players = 6
    env = PokerGuacAECEnv(
        num_players=num_players,
        sb=50,
        bb=100,
        starting_stack=10_000,
        carry_over_stacks=False,
    )
    agents = {f"player_{i}": agent_cls() for i in range(num_players)}
    rng = np.random.default_rng(seed)

    total_player_hands = 0
    vpip_count = 0
    pfr_count = 0

    for hand_idx in range(num_hands):
        env.reset(seed=seed + hand_idx)
        for policy in agents.values():
            policy.reset()
        vpip_hand: set[str] = set()
        pfr_hand: set[str] = set()

        for agent in env.agent_iter():
            obs, _reward, term, trunc, _info = env.last()
            if term or trunc:
                env.step(None)
                continue
            street = env.engine.street
            action = agents[agent].act(obs, rng=rng)
            if street == Street.PREFLOP:
                if action in (
                    PokerAction.BET_33_POT,
                    PokerAction.BET_75_POT,
                    PokerAction.BET_POT,
                    PokerAction.ALL_IN,
                ):
                    vpip_hand.add(agent)
                    pfr_hand.add(agent)
                elif action == PokerAction.CHECK_CALL:
                    if env.engine.legal_actions().cost_to_call > 0:
                        vpip_hand.add(agent)
            env.step(action)

        total_player_hands += num_players
        vpip_count += len(vpip_hand)
        pfr_count += len(pfr_hand)

    env.close()
    return (
        100.0 * vpip_count / total_player_hands,
        100.0 * pfr_count / total_player_hands,
    )


def test_tag_and_lag_6max_vpip_pfr_calibration() -> None:
    tag_vpip, tag_pfr = _measure_6max_vpip_pfr(
        TightAggressiveAgent, num_hands=700, seed=42
    )
    lag_vpip, lag_pfr = _measure_6max_vpip_pfr(
        LooseAggressiveAgent, num_hands=700, seed=42
    )

    assert 18.0 <= tag_vpip <= 26.0, f"TAG VPIP out of range: {tag_vpip:.2f}%"
    assert tag_pfr >= 14.0, f"TAG PFR too low: {tag_pfr:.2f}%"
    assert 30.0 <= lag_vpip <= 41.0, f"LAG VPIP out of range: {lag_vpip:.2f}%"
    assert lag_pfr >= 22.0, f"LAG PFR too low: {lag_pfr:.2f}%"
    assert lag_vpip >= tag_vpip + 8.0, (
        f"Expected LAG VPIP >= TAG VPIP + 8.0, got LAG={lag_vpip:.2f}%, TAG={tag_vpip:.2f}%"
    )


def test_tag_and_lag_fold_trash_and_three_bet_aces() -> None:
    engine = PokerEngine(max_seats=6, sb=50, bb=100)
    for seat in range(6):
        engine.seat_player(seat, f"p{seat}", 10_000)
    engine.start_hand(seed=42, reset_stacks=10_000)
    engine.step_raw(RawAction(kind="raise_to", raise_to=300))

    hero = engine.actor_seat
    assert hero is not None

    engine.seats[hero].hole_cards = tuple(cards_from_str("7c 2d"))  # type: ignore[assignment]
    trash_obs = encode_obs_dict(engine, hero)
    for agent in (TightAggressiveAgent(), LooseAggressiveAgent()):
        probs = agent.action_probs(trash_obs)
        assert probs[int(PokerAction.FOLD)] == pytest.approx(1.0, abs=1e-6)

    engine.seats[hero].hole_cards = tuple(cards_from_str("As Ah"))  # type: ignore[assignment]
    aces_obs = encode_obs_dict(engine, hero)
    for agent in (TightAggressiveAgent(), LooseAggressiveAgent()):
        probs = agent.action_probs(aces_obs)
        assert probs[int(PokerAction.FOLD)] == pytest.approx(0.0, abs=1e-6)
        raise_prob = float(
            probs[int(PokerAction.BET_33_POT)]
            + probs[int(PokerAction.BET_75_POT)]
            + probs[int(PokerAction.BET_POT)]
            + probs[int(PokerAction.ALL_IN)]
        )
        assert raise_prob > 0.90
