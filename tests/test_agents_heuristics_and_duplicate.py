"""Tests for AgentPolicy, strict-POMDP heuristic baselines, and Duplicate-Deal evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from pokerguac.agents.base import AgentPolicy
from pokerguac.agents.cli import main as cli_main
from pokerguac.agents.heuristics import (
    ALL_HEURISTIC_KINDS,
    CallingStationAgent,
    HEURISTIC_REGISTRY,
    LooseAggressiveAgent,
    NitAgent,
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


@pytest.mark.parametrize(
    "kind", ["random", "calling_station", "nit", "tight_passive", "tag", "lag"]
)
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
    assert "nit" in ALL_HEURISTIC_KINDS
    assert HEURISTIC_REGISTRY["nit"] is NitAgent
    assert HEURISTIC_REGISTRY["tight_passive"] is NitAgent
    assert isinstance(make_heuristic_agent("nit"), NitAgent)
    assert isinstance(make_heuristic_agent("tight_passive"), NitAgent)
    assert make_heuristic_agent("nit").name == "Nit"

    with pytest.raises(ValueError, match="Unknown heuristic agent"):
        make_heuristic_agent("unknown_bot")


@pytest.mark.parametrize("num_players", list(range(2, 10)))
def test_nit_pomdp_action_mask_determinism_all_seats_and_variable_stacks(
    num_players: int,
) -> None:
    agent = NitAgent()
    rng = np.random.default_rng(700 + num_players)
    stacks = [1_200 + 2_700 * ((s * 3 + num_players) % 7) for s in range(num_players)]

    engine = PokerEngine(max_seats=num_players, sb=50, bb=100)
    for s in range(num_players):
        engine.seat_player(s, f"p{s}", stacks[s])

    checked_steps = 0
    for hand_idx in range(10):
        for s in range(num_players):
            engine.seats[s].stack = stacks[s]
            engine.seats[s].sitting_out = False
        engine.start_hand(seed=2000 + num_players * 31 + hand_idx)
        agent.reset()
        while engine.hand_in_progress:
            actor = engine.actor_seat
            assert actor is not None
            obs_dict = encode_obs_dict(engine, actor)
            mask = obs_dict["action_mask"]

            probs_1 = agent.action_probs(obs_dict)
            probs_2 = agent.action_probs(obs_dict)
            assert np.array_equal(probs_1, probs_2)
            assert probs_1.shape == (ACTION_DIM,)
            assert probs_1.dtype == np.float32
            assert np.all(np.isfinite(probs_1))
            assert np.isclose(float(probs_1.sum()), 1.0, atol=1e-5)
            assert np.all(probs_1[mask == 0] == 0.0)

            det_1 = agent.act(obs_dict, deterministic=True)
            det_2 = agent.act(obs_dict, deterministic=True)
            assert det_1 == det_2
            assert mask[det_1] == 1

            stoch_1 = agent.act(
                obs_dict, rng=np.random.default_rng(500 + checked_steps), deterministic=False
            )
            stoch_2 = agent.act(
                obs_dict, rng=np.random.default_rng(500 + checked_steps), deterministic=False
            )
            assert stoch_1 == stoch_2
            assert mask[stoch_1] == 1

            step_act = agent.act(obs_dict, rng=rng, deterministic=False)
            engine.step(step_act)
            checked_steps += 1

    assert checked_steps > 10


def test_nit_strict_pomdp_ignores_hidden_opponent_cards() -> None:
    engine = PokerEngine(max_seats=6, sb=50, bb=100)
    for seat in range(6):
        engine.seat_player(seat, f"p{seat}", 10_000)
    engine.start_hand(seed=42, reset_stacks=10_000)
    hero = engine.actor_seat
    assert hero is not None
    engine.seats[hero].hole_cards = tuple(cards_from_str("Qs Qd"))  # type: ignore[assignment]
    obs_a = encode_obs_dict(engine, hero)

    # Mutate another player's hidden hole cards (preserving disjointness from hero's Qs Qd).
    other = (hero + 1) % 6
    engine.seats[other].hole_cards = tuple(cards_from_str("2c 3d"))  # type: ignore[assignment]
    obs_b = encode_obs_dict(engine, hero)

    assert np.array_equal(obs_a["observation"], obs_b["observation"])
    nit = NitAgent()
    assert np.array_equal(nit.action_probs(obs_a), nit.action_probs(obs_b))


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


def test_nit_6max_vpip_pfr_calibration() -> None:
    nit_vpip, nit_pfr = _measure_6max_vpip_pfr(NitAgent, num_hands=700, seed=42)
    tag_vpip, tag_pfr = _measure_6max_vpip_pfr(
        TightAggressiveAgent, num_hands=700, seed=42
    )

    assert 8.0 <= nit_vpip <= 14.0, f"Nit VPIP out of range: {nit_vpip:.2f}%"
    assert 3.5 <= nit_pfr <= 9.5, f"Nit PFR out of range: {nit_pfr:.2f}%"
    assert nit_vpip < tag_vpip, (
        f"Expected Nit VPIP < TAG VPIP, got Nit={nit_vpip:.2f}%, TAG={tag_vpip:.2f}%"
    )
    assert nit_pfr < tag_pfr, (
        f"Expected Nit PFR < TAG PFR, got Nit={nit_pfr:.2f}%, TAG={tag_pfr:.2f}%"
    )
    assert nit_vpip > nit_pfr, (
        f"Expected Nit passive cold-call/limp gap (VPIP > PFR), got {nit_vpip:.2f}% vs {nit_pfr:.2f}%"
    )


def test_nit_postflop_overfold_and_nut_flush_call_raise() -> None:
    # Build a heads-up river spot facing a pot-sized bet (cost_to_call_bb >= 0.45 * total_pot_bb).
    engine = PokerEngine(max_seats=2, sb=50, bb=100)
    engine.seat_player(0, "p0", 10_000)
    engine.seat_player(1, "p1", 10_000)
    engine.start_hand(seed=42, reset_stacks=10_000)
    # Preflop: BTN calls, BB checks -> Flop -> check/check -> Turn -> check/check -> River
    engine.step(int(PokerAction.CHECK_CALL))
    engine.step(int(PokerAction.CHECK_CALL))
    for _ in range(2):  # Flop, Turn check-check
        engine.step(int(PokerAction.CHECK_CALL))
        engine.step(int(PokerAction.CHECK_CALL))
    assert engine.street == Street.RIVER

    # First river actor checks; second river actor bets pot.
    engine.step(int(PokerAction.CHECK_CALL))
    engine.step(int(PokerAction.BET_POT))
    hero = engine.actor_seat
    assert hero is not None

    nit = NitAgent()

    # Medium/weak one-pair facing pot-sized river bet -> over-folds 100%.
    engine.board = list(cards_from_str("Ac Kh 7c 2d 4s"))
    engine.seats[hero].hole_cards = tuple(cards_from_str("9s 9d"))  # type: ignore[assignment]
    one_pair_obs = encode_obs_dict(engine, hero)
    one_pair_probs = nit.action_probs(one_pair_obs)
    assert one_pair_probs[int(PokerAction.FOLD)] == pytest.approx(1.0, abs=1e-6)

    # Nut flush facing pot-sized river bet -> calls/raises with FOLD == 0.0.
    engine.board = list(cards_from_str("2s 7s Ts 4d 9c"))
    engine.seats[hero].hole_cards = tuple(cards_from_str("As Ks"))  # type: ignore[assignment]
    nut_flush_obs = encode_obs_dict(engine, hero)
    nut_flush_probs = nit.action_probs(nut_flush_obs)
    assert nut_flush_probs[int(PokerAction.FOLD)] == pytest.approx(0.0, abs=1e-6)
    assert float(
        nut_flush_probs[int(PokerAction.CHECK_CALL)]
        + nut_flush_probs[int(PokerAction.BET_33_POT)]
        + nut_flush_probs[int(PokerAction.BET_75_POT)]
        + nut_flush_probs[int(PokerAction.BET_POT)]
        + nut_flush_probs[int(PokerAction.ALL_IN)]
    ) == pytest.approx(1.0, abs=1e-6)


def test_nit_never_bluffs_air_and_calls_small_bet_with_top_pair() -> None:
    engine = PokerEngine(max_seats=2, sb=50, bb=100)
    engine.seat_player(0, "p0", 10_000)
    engine.seat_player(1, "p1", 10_000)
    engine.start_hand(seed=42, reset_stacks=10_000)
    # Raise preflop and call so flop pot is 600 (6 BB), making a 33% pot bet (2 BB) legal.
    engine.step(int(PokerAction.BET_POT))
    engine.step(int(PokerAction.CHECK_CALL))
    assert engine.street == Street.FLOP

    hero_check = engine.actor_seat
    assert hero_check is not None
    engine.board = list(cards_from_str("Ac 7h 2s"))
    engine.seats[hero_check].hole_cards = tuple(cards_from_str("8c 3d"))  # type: ignore[assignment]
    nit = NitAgent()
    air_probs = nit.action_probs(encode_obs_dict(engine, hero_check))
    assert air_probs[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0, abs=1e-6)

    # Villain makes a small 33% pot bet; hero holds top pair AK -> calls with FOLD == 0.0.
    engine.step(int(PokerAction.CHECK_CALL))
    engine.step(int(PokerAction.BET_33_POT))
    hero_call = engine.actor_seat
    assert hero_call is not None
    engine.seats[hero_call].hole_cards = tuple(cards_from_str("As Kd"))  # type: ignore[assignment]
    small_bet_probs = nit.action_probs(encode_obs_dict(engine, hero_call))
    assert small_bet_probs[int(PokerAction.FOLD)] == pytest.approx(0.0, abs=1e-6)
    assert small_bet_probs[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0, abs=1e-6)


def test_lag_profits_against_nit_duplicate_6max() -> None:
    lag = LooseAggressiveAgent()
    opponents = [NitAgent() for _ in range(5)]

    res = evaluate_duplicate_deal(
        candidate=lag,
        opponents=opponents,
        num_players=6,
        num_deals=200,
        seed=77,
    )
    assert res.bb_per_100 > 0.0, (
        f"Expected LAG to profit against Nit over 200 6-Max deals, "
        f"got {res.bb_per_100:+.2f} +/- {res.ci_95_bb_per_100:.2f} bb/100"
    )


def test_cli_eval_accepts_nit_agent_and_opponent() -> None:
    rc = cli_main(
        [
            "eval",
            "--agent",
            "nit",
            "--opponents",
            "nit,calling_station",
            "--num-players",
            "2",
            "--num-deals",
            "4",
        ]
    )
    assert rc == 0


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
    for agent in (TightAggressiveAgent(), LooseAggressiveAgent(), NitAgent()):
        probs = agent.action_probs(trash_obs)
        assert probs[int(PokerAction.FOLD)] == pytest.approx(1.0, abs=1e-6)

    engine.seats[hero].hole_cards = tuple(cards_from_str("As Ah"))  # type: ignore[assignment]
    aces_obs = encode_obs_dict(engine, hero)
    for agent in (TightAggressiveAgent(), LooseAggressiveAgent(), NitAgent()):
        probs = agent.action_probs(aces_obs)
        assert probs[int(PokerAction.FOLD)] == pytest.approx(0.0, abs=1e-6)
        raise_prob = float(
            probs[int(PokerAction.BET_33_POT)]
            + probs[int(PokerAction.BET_75_POT)]
            + probs[int(PokerAction.BET_POT)]
            + probs[int(PokerAction.ALL_IN)]
        )
        assert raise_prob > 0.90
