"""Tests for Monte Carlo equity, strict-POMDP EquityPotOddsAgent, and Tabular Leduc DCFR / CFR+."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pokerguac.agents.base import AgentPolicy
from pokerguac.agents.cfr_tabular import (
    LeducExploitabilityResult,
    TabularCFRPlusSolver,
    TabularDCFRSolver,
    TabularLeducCFRAgent,
    agent_to_leduc_policy_fn,
    compute_leduc_exploitability,
    decode_leduc_obs_to_info_state,
)
from pokerguac.agents.equity import EquityPotOddsAgent, estimate_showdown_equity
from pokerguac.agents.heuristics import CallingStationAgent, RandomLegalAgent
from pokerguac.agents.network import MaskedActorCritic, NeuralPolicyAgent
from pokerguac.agents.ppo_lightning import (
    LeducPassiveAgent,
    LeducRandomLegalAgent,
    evaluate_leduc_duplicate,
)
from pokerguac.core.cards import cards_from_str
from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import PokerAction, RawAction, Street
from pokerguac.envs.encoder import ACTION_DIM, encode_obs_dict
from pokerguac.envs.leduc import (
    LEDUC_ACTION_DIM,
    LEDUC_NUM_CARDS,
    LEDUC_OBS_DIM,
    LeducAECEnv,
    LeducHoldemGame,
)
from pokerguac.eval import evaluate_duplicate_deal


def test_estimate_showdown_equity_preflop_ordering_ties_and_validation() -> None:
    aa = tuple(cards_from_str("As Ad"))
    kk = tuple(cards_from_str("Ks Kd"))
    trash = tuple(cards_from_str("7c 2d"))

    eq_aa = estimate_showdown_equity(
        aa,  # type: ignore[arg-type]
        board_cards=[],
        num_opponents=1,
        num_rollouts=2500,
        rng=np.random.default_rng(101),
    )
    eq_kk = estimate_showdown_equity(
        kk,  # type: ignore[arg-type]
        board_cards=[],
        num_opponents=1,
        num_rollouts=2500,
        rng=np.random.default_rng(102),
    )
    eq_72o = estimate_showdown_equity(
        trash,  # type: ignore[arg-type]
        board_cards=[],
        num_opponents=1,
        num_rollouts=2500,
        rng=np.random.default_rng(103),
    )

    assert 0.81 <= eq_aa <= 0.89
    assert 0.78 <= eq_kk <= 0.87
    assert 0.30 <= eq_72o <= 0.40
    assert eq_aa > eq_kk > eq_72o

    # Royal flush on the board forces an exact N-way split pot (1 / (1 + num_opponents)).
    royal_board = cards_from_str("Ts Js Qs Ks As")
    low_hole = tuple(cards_from_str("2c 3d"))
    for num_opp in (1, 2, 4):
        tie_eq = estimate_showdown_equity(
            low_hole,  # type: ignore[arg-type]
            board_cards=royal_board,
            num_opponents=num_opp,
            num_rollouts=60,
            rng=np.random.default_rng(55),
        )
        assert tie_eq == pytest.approx(1.0 / float(1 + num_opp), abs=1e-12)

    with pytest.raises(ValueError, match="Duplicate cards"):
        estimate_showdown_equity(
            tuple(cards_from_str("As Ad")),  # type: ignore[arg-type]
            board_cards=cards_from_str("As Kh Qc"),
            num_opponents=1,
        )
    with pytest.raises(ValueError, match="num_opponents"):
        estimate_showdown_equity(aa, [], num_opponents=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_rollouts"):
        estimate_showdown_equity(aa, [], num_opponents=1, num_rollouts=0)  # type: ignore[arg-type]


def test_estimate_showdown_equity_nut_flush_river_and_monotonic_multiway() -> None:
    # As Ks on an unpaired spade river with no straight-flush possible is unbeatable (1.0).
    nut_flush_hole = tuple(cards_from_str("As Ks"))
    unpaired_river = cards_from_str("2s 7s Ts 4d 9c")
    for num_opp in range(1, 6):
        eq_nut = estimate_showdown_equity(
            nut_flush_hole,  # type: ignore[arg-type]
            board_cards=unpaired_river,
            num_opponents=num_opp,
            num_rollouts=300,
            rng=np.random.default_rng(200 + num_opp),
        )
        assert eq_nut == pytest.approx(1.0, abs=1e-12)

    # Multi-way preflop AA equity decreases strictly monotonically as opponents grow 1 -> 5.
    aa = tuple(cards_from_str("As Ah"))
    equities = [
        estimate_showdown_equity(
            aa,  # type: ignore[arg-type]
            board_cards=[],
            num_opponents=n_opp,
            num_rollouts=3000,
            rng=np.random.default_rng(300 + n_opp),
        )
        for n_opp in range(1, 6)
    ]
    for prev_eq, next_eq in zip(equities, equities[1:], strict=False):
        assert prev_eq > next_eq, f"Expected monotone decrease across 1..5 opps, got {equities}"
    assert equities[0] > 0.80
    assert 0.43 <= equities[-1] <= 0.56


def test_equity_pot_odds_agent_strict_pomdp_determinism_and_ev_decisions() -> None:
    engine = PokerEngine(max_seats=6, sb=50, bb=100)
    for seat in range(6):
        engine.seat_player(seat, f"p{seat}", 10_000)
    engine.start_hand(seed=42, reset_stacks=10_000)
    engine.step_raw(RawAction(kind="raise_to", raise_to=300))

    hero = engine.actor_seat
    assert hero is not None
    engine.seats[hero].hole_cards = tuple(cards_from_str("As Ah"))  # type: ignore[assignment]
    obs_a = encode_obs_dict(engine, hero)

    # Mutating a hidden opponent's hole cards must not alter POMDP obs or action_probs.
    other = (hero + 1) % 6
    engine.seats[other].hole_cards = tuple(cards_from_str("2c 3d"))  # type: ignore[assignment]
    obs_b = encode_obs_dict(engine, hero)
    assert np.array_equal(obs_a["observation"], obs_b["observation"])

    agent = EquityPotOddsAgent(num_rollouts=200)
    assert agent.name == "EquityPotOdds"
    probs_a = agent.action_probs(obs_a)
    probs_b = agent.action_probs(obs_b)
    assert np.array_equal(probs_a, probs_b)

    # Thread-safe determinism across concurrent invocations on the same observation.
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel_out = list(pool.map(agent.action_probs, [obs_a] * 12))
    for p_out in parallel_out:
        assert np.array_equal(probs_a, p_out)

    # Facing a 3 BB open: As Ah never folds and strongly value-raises; 7c 2d folds 100%.
    assert probs_a[int(PokerAction.FOLD)] == pytest.approx(0.0, abs=1e-6)
    raise_prob_aa = float(
        probs_a[int(PokerAction.BET_33_POT)]
        + probs_a[int(PokerAction.BET_75_POT)]
        + probs_a[int(PokerAction.BET_POT)]
        + probs_a[int(PokerAction.ALL_IN)]
    )
    assert raise_prob_aa > 0.50

    engine.seats[hero].hole_cards = tuple(cards_from_str("7c 2d"))  # type: ignore[assignment]
    trash_obs = encode_obs_dict(engine, hero)
    trash_probs = agent.action_probs(trash_obs)
    assert trash_probs[int(PokerAction.FOLD)] == pytest.approx(1.0, abs=1e-6)

    # Facing an all-in mask [1, 1, 0, 0, 0, 0], AA must call 100% (never fold due to masked raises).
    all_in_facing_obs = {
        "observation": obs_a["observation"].copy(),
        "action_mask": np.array([1, 1, 0, 0, 0, 0], dtype=np.int8),
    }
    all_in_probs = agent.action_probs(all_in_facing_obs)
    assert all_in_probs[int(PokerAction.FOLD)] == pytest.approx(0.0, abs=1e-6)
    assert all_in_probs[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0, abs=1e-6)

    # Unopened river spot (call == 0): nut flush value-bets 33%/75%/100% pot, busted 6-high checks.
    hu = PokerEngine(max_seats=2, sb=50, bb=100)
    hu.seat_player(0, "p0", 10_000)
    hu.seat_player(1, "p1", 10_000)
    hu.start_hand(seed=17, reset_stacks=10_000)
    hu.step(int(PokerAction.BET_POT))
    hu.step(int(PokerAction.CHECK_CALL))
    for _ in range(2):
        hu.step(int(PokerAction.CHECK_CALL))
        hu.step(int(PokerAction.CHECK_CALL))
    assert hu.street == Street.RIVER
    river_actor = hu.actor_seat
    assert river_actor is not None

    hu.board = list(cards_from_str("2s 7s Ts 4d 9c"))
    hu.seats[river_actor].hole_cards = tuple(cards_from_str("As Ks"))  # type: ignore[assignment]
    nut_probs = agent.action_probs(encode_obs_dict(hu, river_actor))
    assert float(
        nut_probs[int(PokerAction.BET_33_POT)]
        + nut_probs[int(PokerAction.BET_75_POT)]
        + nut_probs[int(PokerAction.BET_POT)]
    ) == pytest.approx(1.0, abs=1e-6)

    hu.seats[river_actor].hole_cards = tuple(cards_from_str("6h 3c"))  # type: ignore[assignment]
    air_probs = agent.action_probs(encode_obs_dict(hu, river_actor))
    assert air_probs[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("num_players", list(range(2, 10)))
def test_equity_pot_odds_agent_mask_compliance_across_2_to_9_seats_and_variable_stacks(
    num_players: int,
) -> None:
    agent = EquityPotOddsAgent(num_rollouts=64)
    rng = np.random.default_rng(900 + num_players)
    stacks = [1_000 + 3_100 * ((s * 5 + num_players) % 8) for s in range(num_players)]

    engine = PokerEngine(max_seats=num_players, sb=50, bb=100)
    for s in range(num_players):
        engine.seat_player(s, f"p{s}", stacks[s])

    checked_steps = 0
    for hand_idx in range(8):
        for s in range(num_players):
            engine.seats[s].stack = stacks[(s + hand_idx) % num_players]
        engine.start_hand(seed=4000 + num_players * 37 + hand_idx)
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

            det_act = agent.act(obs_dict, deterministic=True)
            assert det_act == agent.act(obs_dict, deterministic=True)
            assert mask[det_act] == 1

            stoch_1 = agent.act(
                obs_dict,
                rng=np.random.default_rng(1200 + checked_steps),
                deterministic=False,
            )
            stoch_2 = agent.act(
                obs_dict,
                rng=np.random.default_rng(1200 + checked_steps),
                deterministic=False,
            )
            assert stoch_1 == stoch_2
            assert mask[stoch_1] == 1

            engine.step(agent.act(obs_dict, rng=rng, deterministic=False))
            checked_steps += 1

    assert checked_steps > 10


@pytest.mark.parametrize("num_players", [2, 6])
@pytest.mark.parametrize("opp_cls", [RandomLegalAgent, CallingStationAgent])
def test_equity_pot_odds_agent_beats_random_and_calling_station_duplicate_deal(
    num_players: int,
    opp_cls: type[AgentPolicy],
) -> None:
    candidate = EquityPotOddsAgent(num_rollouts=120)
    opponents = [opp_cls() for _ in range(num_players - 1)]

    res = evaluate_duplicate_deal(
        candidate=candidate,
        opponents=opponents,
        num_players=num_players,
        num_deals=100,
        seed=77,
    )
    assert res.bb_per_100 > 25.0, (
        f"Expected EquityPotOddsAgent > +25 bb/100 vs {opp_cls.__name__} ({num_players}p), "
        f"got {res.bb_per_100:+.2f} +/- {res.ci_95_bb_per_100:.2f}"
    )


def test_leduc_obs_decode_lossless_bijection_and_exploitability_helpers() -> None:
    seen_info_states: set[str] = set()

    def walk(game: LeducHoldemGame) -> None:
        if game.is_terminal:
            return
        actor = game.current_player
        assert actor is not None
        expected = game.info_state_str(actor)
        decoded = decode_leduc_obs_to_info_state(game.encode_observation(actor))
        assert decoded == expected
        seen_info_states.add(expected)
        for act in game.legal_actions():
            nxt = game.clone()
            nxt.step(act)
            walk(nxt)

    for c0 in range(LEDUC_NUM_CARDS):
        for c1 in range(LEDUC_NUM_CARDS):
            if c1 == c0:
                continue
            for cb in range(LEDUC_NUM_CARDS):
                if cb == c0 or cb == c1:
                    continue
                walk(LeducHoldemGame().reset(cards=(c0, c1, cb)))

    assert len(seen_info_states) == 288

    # Check exact Best-Response invariants and analytical Uniform Random values on Leduc.
    exact_uniform_res = compute_leduc_exploitability(
        lambda _info_state, mask: np.where(
            mask > 0,
            1.0 / float(np.count_nonzero(mask)),
            0.0,
        )
    )
    assert exact_uniform_res.p0_ev == pytest.approx(-5.0 / 64.0, abs=1e-12)
    assert exact_uniform_res.exploitability == pytest.approx(1709.0 / 720.0, abs=1e-12)

    rand_res = compute_leduc_exploitability(
        agent_to_leduc_policy_fn(LeducRandomLegalAgent())
    )
    assert isinstance(rand_res, LeducExploitabilityResult)
    assert rand_res.p0_ev == pytest.approx(-5.0 / 64.0, abs=1e-6)
    assert rand_res.nash_conv == pytest.approx(rand_res.br_p0 + rand_res.br_p1, abs=1e-12)
    assert rand_res.exploitability == pytest.approx(0.5 * rand_res.nash_conv, abs=1e-12)
    assert rand_res.exploitability == pytest.approx(1709.0 / 720.0, abs=1e-6)
    assert rand_res.br_p0 >= rand_res.p0_ev
    assert rand_res.br_p1 >= -rand_res.p0_ev

    # Also verify LeducPassiveAgent and Leduc NeuralPolicyAgent compatibility.
    passive_res = compute_leduc_exploitability(
        agent_to_leduc_policy_fn(LeducPassiveAgent())
    )
    assert passive_res.nash_conv > 1.0
    assert passive_res.br_p0 >= passive_res.p0_ev
    assert passive_res.br_p1 >= -passive_res.p0_ev

    leduc_net = MaskedActorCritic(
        obs_dim=LEDUC_OBS_DIM,
        action_dim=LEDUC_ACTION_DIM,
        hidden_dim=64,
        num_blocks=1,
    )
    neural_agent = NeuralPolicyAgent(model=leduc_net, name="LeducNeuralInit")
    neural_res = compute_leduc_exploitability(agent_to_leduc_policy_fn(neural_agent))
    assert neural_res.nash_conv >= 0.0
    assert neural_res.exploitability == pytest.approx(0.5 * neural_res.nash_conv, abs=1e-12)
    assert neural_res.br_p0 >= neural_res.p0_ev - 1e-12
    assert neural_res.br_p1 >= -neural_res.p0_ev - 1e-12


def test_tabular_dcfr_and_cfr_plus_convergence_and_agent_round_trip() -> None:
    solver = TabularDCFRSolver(alpha=1.5, beta=0.0, gamma=2.0)
    assert solver.num_info_states == 288

    solver.solve(num_iterations=100)
    res_100 = solver.exploitability()

    solver.solve(num_iterations=400)
    res_500 = solver.exploitability()

    solver.solve(num_iterations=500)
    assert solver.iterations == 1000
    res_1000 = compute_leduc_exploitability(solver.policy_fn)

    # Monotone rapid convergence and Southey et al. (UAI 2005) exact Nash game value (-0.085606).
    assert res_1000.exploitability < res_500.exploitability < res_100.exploitability
    assert res_1000.exploitability < 0.002
    assert res_1000.nash_conv < 0.004
    assert res_1000.nash_conv >= 0.0
    assert res_1000.p0_ev == pytest.approx(-0.085606, abs=0.002)

    # Wrap solved strategy in TabularLeducCFRAgent and verify lossless 39-float obs round-trip.
    cfr_agent = solver.to_agent(name="LeducDCFR_1000")
    assert isinstance(cfr_agent, TabularLeducCFRAgent)
    assert cfr_agent.name == "LeducDCFR_1000"

    round_trip = compute_leduc_exploitability(agent_to_leduc_policy_fn(cfr_agent))
    assert round_trip.exploitability < 0.002
    assert round_trip.exploitability == pytest.approx(res_1000.exploitability, abs=1e-6)
    assert round_trip.p0_ev == pytest.approx(res_1000.p0_ev, abs=1e-6)

    # Verify CFR+ solver variant also converges below 0.002 exploitability within 1000 iterations.
    cfr_plus = TabularCFRPlusSolver()
    cfr_plus.solve(num_iterations=1000)
    res_plus = cfr_plus.exploitability()
    assert res_plus.exploitability < 0.002
    assert res_plus.p0_ev == pytest.approx(-0.085606, abs=0.002)

    # Verify TabularLeducCFRAgent acts legally in LeducAECEnv and profits vs weak Leduc baselines.
    env = LeducAECEnv()
    rng = np.random.default_rng(2026)
    for ep in range(30):
        env.reset(seed=500 + ep)
        for agent_id in env.agent_iter():
            obs_dict, _rew, term, trunc, _info = env.last()
            if term or trunc:
                env.step(None)
            else:
                probs = cfr_agent.action_probs(obs_dict)
                mask = obs_dict["action_mask"]
                assert probs.shape == (LEDUC_ACTION_DIM,)
                assert probs.dtype == np.float32
                assert np.isclose(float(probs.sum()), 1.0, atol=1e-5)
                assert np.all(probs[mask == 0] == 0.0)
                act = cfr_agent.act(obs_dict, rng=rng, deterministic=False)
                assert mask[act] == 1
                env.step(act)
    env.close()

    vs_random = evaluate_leduc_duplicate(
        candidate=cfr_agent,
        opponent=LeducRandomLegalAgent(),
        repeats=4,
        seed=42,
        deterministic_candidate=False,
    )
    vs_passive = evaluate_leduc_duplicate(
        candidate=cfr_agent,
        opponent=LeducPassiveAgent(),
        repeats=4,
        seed=42,
        deterministic_candidate=False,
    )
    assert vs_random > 0.30
    assert vs_passive > 0.20
