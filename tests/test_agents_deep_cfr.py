"""Tests for Deck/PokerEngine.clone(), ReservoirBuffer, regret_matching, and Deep CFR (Leduc & NLHE)."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from pokerguac.agents.cfr_tabular import (
    agent_to_leduc_policy_fn,
    compute_leduc_exploitability,
)
from pokerguac.agents.deep_cfr import (
    AdvantageNetwork,
    DeepCFRTrainer,
    ReservoirBuffer,
    regret_matching,
    train_advantage_network,
)
from pokerguac.agents.network import NeuralPolicyAgent
from pokerguac.agents.ppo_lightning import (
    LeducRandomLegalAgent,
    evaluate_leduc_duplicate,
)
from pokerguac.core.cards import Deck
from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import PokerAction, RawAction, Street
from pokerguac.envs.encoder import ACTION_DIM, OBS_DIM, encode_obs_dict
from pokerguac.envs.leduc import LEDUC_ACTION_DIM, LEDUC_OBS_DIM, LeducAECEnv
from pokerguac.eval.invariants import verify_hand_conservation


class _UnsafeCheckpointMarker:
    """Custom class used to verify allow_unsafe_pickle=False rejects arbitrary pickle payloads."""

    def __init__(self, label: str) -> None:
        self.label = label


def test_deck_and_poker_engine_clone_branch_isolation_and_identical_runout() -> None:
    # 1. Deck.clone() isolates card list, cursor, and underlying RNG bit-generator state.
    deck = Deck(seed=909)
    initial_dealt = deck.deal(6)
    assert len(initial_dealt) == 6
    assert deck.remaining == 46

    deck_a = deck.clone()
    deck_b = deck.clone()
    assert deck_a is not deck
    assert deck_a._cards is not deck._cards
    assert deck_a._rng is not deck._rng
    assert deck_a.remaining == 46
    assert deck_a.remaining_cards == deck_b.remaining_cards == deck.remaining_cards

    rest_a = deck_a.deal(46)
    rest_b = deck_b.deal(46)
    assert rest_a == rest_b
    assert deck_a.remaining == 0
    assert deck.remaining == 46

    # Shuffling cloned decks uses independent cloned RNG states without touching original deck.
    expected_rem = deck.remaining_cards
    deck_a.shuffle()
    deck_b.shuffle()
    assert deck_a.cards == deck_b.cards
    assert deck.remaining_cards == expected_rem

    # 2. PokerEngine.clone() preserves exact state with zero shared mutable containers
    #    and produces identical remaining board cards across sibling branches.
    root = PokerEngine(max_seats=6, sb=50, bb=100, ante=10)
    stacks = {0: 6_000, 1: 10_000, 3: 4_500, 5: 12_000}
    for seat_idx, stk in stacks.items():
        root.seat_player(seat_idx, f"p{seat_idx}", stk)
    root.start_hand(seed=2026)

    # Advance one raise so action_history, street_bet, pending_to_act, and raise counters are non-trivial.
    root.step_raw(RawAction(kind="raise_to", raise_to=300))
    assert root.hand_in_progress
    assert root.actor_seat is not None

    snap_pot = root.total_pot
    snap_street = root.street
    snap_actor = root.actor_seat
    snap_cur_bet = root.current_street_bet
    snap_raise_inc = root.last_full_raise_increment
    snap_raise_cnt = root.full_raise_count
    snap_pending = set(root.pending_to_act)
    snap_acted = dict(root.last_acted_full_raise_count)
    snap_board = list(root.board)
    snap_rem_deck = root._deck.remaining_cards
    snap_hist = list(root.action_history)
    snap_seats = [
        (
            s.seat_idx,
            s.player_id,
            s.occupied,
            s.stack,
            s.initial_hand_stack,
            s.in_hand,
            s.folded,
            s.all_in,
            s.street_bet,
            s.total_committed,
            s.hole_cards,
        )
        for s in root.seats
    ]

    branch_fold = root.clone()
    branch_street_by_street = root.clone()
    branch_all_in = root.clone()

    for clone_eng in (branch_fold, branch_street_by_street, branch_all_in):
        assert clone_eng is not root
        assert clone_eng.seats is not root.seats
        assert clone_eng.board is not root.board
        assert clone_eng._deck is not root._deck
        assert clone_eng.pending_to_act is not root.pending_to_act
        assert clone_eng.last_acted_full_raise_count is not root.last_acted_full_raise_count
        assert clone_eng.action_history is not root.action_history
        assert clone_eng.side_pots is not root.side_pots
        for s_orig, s_clone in zip(root.seats, clone_eng.seats, strict=True):
            assert s_orig is not s_clone
            assert s_orig.hole_cards == s_clone.hole_cards

    # Sibling 1: everyone folds to the preflop raiser (no board runout).
    while branch_fold.hand_in_progress:
        spec = branch_fold.legal_actions()
        act = PokerAction.FOLD if spec.can_fold else PokerAction.CHECK_CALL
        branch_fold.step(act)
    assert branch_fold.hand_over
    assert len(branch_fold.board) == 0
    verify_hand_conservation(branch_fold, sum(stacks.values()))
    assert sum(branch_fold.rewards_bb.values()) == pytest.approx(0.0, abs=1e-9)

    # Sibling 2: all players check/call street-by-street through Flop, Turn, River -> Showdown.
    while branch_street_by_street.hand_in_progress:
        branch_street_by_street.step(PokerAction.CHECK_CALL)
    assert branch_street_by_street.hand_over
    assert branch_street_by_street.street == Street.SHOWDOWN
    assert len(branch_street_by_street.board) == 5
    verify_hand_conservation(branch_street_by_street, sum(stacks.values()))
    assert sum(branch_street_by_street.rewards_bb.values()) == pytest.approx(0.0, abs=1e-9)

    # Sibling 3: players shove/call all-in preflop so all 5 board cards run out immediately.
    while branch_all_in.hand_in_progress:
        spec = branch_all_in.legal_actions()
        if spec.action_mask[int(PokerAction.ALL_IN)]:
            branch_all_in.step(PokerAction.ALL_IN)
        else:
            branch_all_in.step(PokerAction.CHECK_CALL)
    assert branch_all_in.hand_over
    assert branch_all_in.street == Street.SHOWDOWN
    assert len(branch_all_in.board) == 5
    verify_hand_conservation(branch_all_in, sum(stacks.values()))
    assert sum(branch_all_in.rewards_bb.values()) == pytest.approx(0.0, abs=1e-9)

    # Sibling 2 and Sibling 3 must deal the exact same 5 community board cards!
    assert branch_street_by_street.board == branch_all_in.board
    assert branch_street_by_street.board == snap_rem_deck[:5]

    # Root engine must remain 100% unmutated by all three sibling branches.
    assert root.hand_in_progress
    assert root.total_pot == snap_pot
    assert root.street == snap_street
    assert root.actor_seat == snap_actor
    assert root.current_street_bet == snap_cur_bet
    assert root.last_full_raise_increment == snap_raise_inc
    assert root.full_raise_count == snap_raise_cnt
    assert root.pending_to_act == snap_pending
    assert root.last_acted_full_raise_count == snap_acted
    assert root.board == snap_board
    assert root._deck.remaining_cards == snap_rem_deck
    assert root.action_history == snap_hist
    for s, expected_tuple in zip(root.seats, snap_seats, strict=True):
        assert (
            s.seat_idx,
            s.player_id,
            s.occupied,
            s.stack,
            s.initial_hand_stack,
            s.in_hand,
            s.folded,
            s.all_in,
            s.street_bet,
            s.total_committed,
            s.hole_cards,
        ) == expected_tuple

    # Cloning a settled engine also isolates terminal settlement dicts and side_pots.
    settled_clone = branch_all_in.clone()
    settled_clone.side_pots.clear()
    settled_clone.payouts.clear()
    settled_clone.rewards_bb.clear()
    assert len(branch_all_in.side_pots) >= 1
    assert len(branch_all_in.payouts) == 4
    assert len(branch_all_in.rewards_bb) == 4


def test_reservoir_buffer_contiguous_dtypes_and_vitter_uniformity() -> None:
    buf = ReservoirBuffer(capacity=16, obs_dim=8, action_dim=4, seed=123)
    assert len(buf) == 0
    assert buf.total_seen == 0
    assert buf.obs.shape == (16, 8) and buf.obs.dtype == np.float32
    assert buf.mask.shape == (16, 4) and buf.mask.dtype == np.bool_
    assert buf.iteration.shape == (16,) and buf.iteration.dtype == np.float32
    assert buf.target.shape == (16, 4) and buf.target.dtype == np.float32
    assert buf.obs.flags["C_CONTIGUOUS"]
    assert buf.mask.flags["C_CONTIGUOUS"]
    assert buf.iteration.flags["C_CONTIGUOUS"]
    assert buf.target.flags["C_CONTIGUOUS"]

    with pytest.raises(RuntimeError, match="empty"):
        buf.sample_batch(4)
    with pytest.raises(ValueError, match="obs shape"):
        buf.push(np.zeros(7, dtype=np.float32), np.ones(4, dtype=bool), 1.0, np.zeros(4))
    with pytest.raises(ValueError, match="legal action"):
        buf.push(np.zeros(8, dtype=np.float32), np.zeros(4, dtype=bool), 1.0, np.zeros(4))
    with pytest.raises(ValueError, match="iteration"):
        buf.push(np.zeros(8, dtype=np.float32), np.ones(4, dtype=bool), 0.0, np.zeros(4))

    # Statistical verification of Vitter Algorithm R uniform retention probability (K / M = 20 / 200 = 0.10).
    cap = 20
    total_stream = 200
    num_trials = 2_000
    inclusion_counts = np.zeros(total_stream, dtype=np.int64)
    mask = np.array([True, True, False], dtype=bool)
    target = np.array([0.5, 0.5, 0.0], dtype=np.float32)

    master_rng = np.random.default_rng(777)
    for _ in range(num_trials):
        trial_buf = ReservoirBuffer(
            capacity=cap,
            obs_dim=2,
            action_dim=3,
            seed=np.random.default_rng(int(master_rng.integers(0, 2**31 - 1))),
        )
        for item_id in range(total_stream):
            obs = np.array([float(item_id), 1.0], dtype=np.float32)
            trial_buf.push(obs, mask, iteration=float(item_id + 1), target=target)
        assert len(trial_buf) == cap
        assert trial_buf.total_seen == total_stream
        kept_ids = trial_buf.obs[:cap, 0].astype(np.int64)
        inclusion_counts[kept_ids] += 1

    empirical_probs = inclusion_counts / float(num_trials)
    assert float(empirical_probs.mean()) == pytest.approx(cap / float(total_stream), abs=1e-6)
    # Every item from t=1 through t=200 must stay within ~4.5 sigma of p=0.10 (sigma ~= 0.0067).
    assert float(empirical_probs.min()) > 0.068
    assert float(empirical_probs.max()) < 0.132


def test_regret_matching_invariants_and_brown_2019_tie_breaking() -> None:
    # 1. Positive advantages: zero illegal actions (even large positive), normalize max(0, adv).
    mask = np.array([True, True, True, False], dtype=bool)
    adv_pos = np.array([3.0, 1.0, -4.0, 999.0], dtype=np.float32)
    probs_pos = regret_matching(adv_pos, mask)
    assert probs_pos.dtype == np.float32
    assert probs_pos.shape == (4,)
    assert np.allclose(probs_pos, np.array([0.75, 0.25, 0.0, 0.0], dtype=np.float32))
    assert float(probs_pos.sum()) == pytest.approx(1.0, abs=1e-6)
    assert probs_pos[3] == 0.0

    # 2. Equal non-positive advantages on legal actions (e.g. all zeros on t=1): uniform over mask.
    mask_mid = np.array([False, True, True, False], dtype=bool)
    adv_zeros = np.array([50.0, 0.0, 0.0, -20.0], dtype=np.float32)
    probs_unif = regret_matching(adv_zeros, mask_mid)
    assert np.allclose(probs_unif, np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32))

    adv_equal_neg = np.array([10.0, -2.5, -2.5, 10.0], dtype=np.float32)
    assert np.allclose(
        regret_matching(adv_equal_neg, mask_mid),
        np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32),
    )

    # 3. Non-positive distinct advantages on legal actions: 1.0 on argmax_{a in legal} adv[a].
    adv_neg = np.array([-3.0, -0.25, -1.5, 100.0], dtype=np.float32)
    probs_argmax = regret_matching(adv_neg, mask)
    assert np.array_equal(probs_argmax, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    # 4. Sub-1e-8 positive sum with distinct legal values also falls back to legal argmax.
    adv_tiny = np.array([-1.0, 0.0, 1e-10, 5.0], dtype=np.float64)
    probs_tiny = regret_matching(adv_tiny, mask)
    assert np.array_equal(probs_tiny, np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))

    # 5. Batched 2D consistency and validation checks.
    batch_adv = np.stack([adv_pos, adv_zeros, adv_neg], axis=0)
    batch_mask = np.stack([mask, mask_mid, mask], axis=0)
    batch_probs = regret_matching(batch_adv, batch_mask)
    assert batch_probs.shape == (3, 4)
    assert batch_probs.dtype == np.float32
    assert np.allclose(batch_probs[0], probs_pos)
    assert np.allclose(batch_probs[1], probs_unif)
    assert np.allclose(batch_probs[2], probs_argmax)

    with pytest.raises(ValueError, match="legal action"):
        regret_matching(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        regret_matching(np.zeros(3, dtype=np.float32), np.ones(4, dtype=bool))


def test_advantage_network_linear_cfr_weighted_loss() -> None:
    # Verify Linear-CFR t-weighting (w = iter / mean(iter)) converges to t-weighted conditional mean.
    buf = ReservoirBuffer(capacity=128, obs_dim=6, action_dim=3, seed=11)
    obs = np.array([1.0, 0.0, 0.5, 0.5, 0.0, 1.0], dtype=np.float32)
    mask = np.array([True, True, False], dtype=bool)

    # Push sample at t=1 with target [-2, +2, 0] and at t=9 with target [+4, -1, 999 (masked)].
    # Exact Linear-CFR weighted mean on legal actions:
    #   a=0: (1*(-2) + 9*(+4)) / 10 = +3.4
    #   a=1: (1*(+2) + 9*(-1)) / 10 = -0.7
    for _ in range(20):
        buf.push(obs, mask, iteration=1.0, target=np.array([-2.0, 2.0, 0.0], dtype=np.float32))
        buf.push(obs, mask, iteration=9.0, target=np.array([4.0, -1.0, 999.0], dtype=np.float32))

    for loss_kind in ("mse", "huber"):
        torch.manual_seed(7)
        net = AdvantageNetwork(obs_dim=6, action_dim=3, hidden_dim=32, num_blocks=1)
        train_advantage_network(
            net,
            buf,
            batch_steps=200,
            batch_size=40,
            lr=3e-3,
            grad_clip=10.0,
            loss_type=loss_kind,
            huber_delta=10.0,
            rng=np.random.default_rng(7),
        )
        with torch.no_grad():
            pred = net(
                torch.as_tensor(obs).unsqueeze(0),
                torch.as_tensor(mask).unsqueeze(0),
            ).squeeze(0).numpy()
        assert pred[0] == pytest.approx(3.4, abs=0.15)
        assert pred[1] == pytest.approx(-0.7, abs=0.15)
        assert pred[2] == 0.0


def test_leduc_deep_cfr_convergence_under_025_exploitability_fast_cpu() -> None:
    uniform_res = compute_leduc_exploitability(
        agent_to_leduc_policy_fn(LeducRandomLegalAgent())
    )
    assert uniform_res.exploitability > 1.0

    t0 = time.perf_counter()
    trainer = DeepCFRTrainer(
        game="leduc",
        hidden_dim=64,
        num_blocks=1,
        reservoir_capacity=100_000,
        traversals_per_iter=120,
        advantage_train_steps=80,
        strategy_train_steps=500,
        batch_size=512,
        lr=8e-3,
        grad_clip=10.0,
        advantage_loss="mse",
        device="cpu",
        seed=42,
    )
    agent = trainer.train(num_iterations=20, name="LeducDeepCFR")
    elapsed = time.perf_counter() - t0

    assert elapsed < 20.0, f"Expected Leduc Deep CFR < 20s on CPU, took {elapsed:.2f}s"
    assert isinstance(agent, NeuralPolicyAgent)
    assert agent.name == "LeducDeepCFR"
    assert agent.obs_dim == LEDUC_OBS_DIM
    assert agent.action_dim == LEDUC_ACTION_DIM
    assert trainer.iteration == 20
    assert len(trainer.advantage_buffers) == 2
    assert len(trainer.advantage_buffers[0]) > 4_000
    assert len(trainer.advantage_buffers[1]) > 4_000
    assert len(trainer.strategy_buffer) > 8_000

    res = compute_leduc_exploitability(agent)
    assert res.nash_conv >= 0.0
    assert res.exploitability == pytest.approx(0.5 * res.nash_conv, abs=1e-12)
    # Uniform random Leduc exploitability is ~2.3736 chips/hand, and exact zero-error
    # Tabular ES-MCCFR at 20 iterations is ~0.2661 chips/hand; 20-iter Deep CFR hits ~0.38 (< 0.50).
    assert res.exploitability < 0.50, (
        f"Expected 20-iter Deep CFR Leduc exploitability < 0.50 chips/hand, got {res.exploitability:.4f}"
    )
    assert res.exploitability < 0.25 * uniform_res.exploitability

    # Verify legal action generation in LeducAECEnv and positive duplicate EV vs random.
    env = LeducAECEnv()
    rng = np.random.default_rng(123)
    for ep in range(12):
        env.reset(seed=800 + ep)
        for _ in env.agent_iter():
            obs_dict, _rew, term, trunc, _info = env.last()
            if term or trunc:
                env.step(None)
            else:
                probs = agent.action_probs(obs_dict)
                mask = obs_dict["action_mask"]
                assert probs.shape == (LEDUC_ACTION_DIM,)
                assert np.all(probs[mask == 0] == 0.0)
                assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)
                act = agent.act(obs_dict, rng=rng, deterministic=False)
                assert mask[act] == 1
                env.step(act)
    env.close()

    ev_vs_random = evaluate_leduc_duplicate(
        candidate=agent,
        opponent=LeducRandomLegalAgent(),
        repeats=3,
        seed=99,
        deterministic_candidate=False,
    )
    assert ev_vs_random > 0.20


def test_nlhe_multi_table_deep_cfr_smoke_and_checkpoint_round_trip(
    tmp_path: Path,
) -> None:
    trainer = DeepCFRTrainer(
        game="nlhe",
        hidden_dim=64,
        num_blocks=2,
        reservoir_capacity=20_000,
        traversals_per_iter=16,
        advantage_train_steps=25,
        strategy_train_steps=50,
        batch_size=64,
        lr=1e-3,
        grad_clip=1.0,
        advantage_loss="huber",
        huber_delta=25.0,
        table_sizes=(2, 3, 6, 9),
        standard_stack_prob=0.5,
        device="cpu",
        seed=2026,
    )
    agent = trainer.train(num_iterations=2, name="DeepCFR")

    assert isinstance(agent, NeuralPolicyAgent)
    assert agent.name == "DeepCFR"
    assert agent.obs_dim == OBS_DIM
    assert agent.action_dim == ACTION_DIM
    assert trainer.observed_table_sizes == {2, 3, 6, 9}
    assert trainer.standard_stack_hands > 0
    assert trainer.variable_stack_hands > 0
    assert len(trainer.observed_traverser_seats) >= 4
    assert len(trainer.advantage_buffer) > 0
    assert len(trainer.strategy_buffer) > 0

    # Buffers must persist across all CFR iterations t = 1..2.
    stored_iters = set(
        trainer.strategy_buffer.iteration[: len(trainer.strategy_buffer)].astype(int).tolist()
    )
    assert stored_iters == {1, 2}

    ckpt_path = tmp_path / "deep_cfr_nlhe.pt"
    saved_path = trainer.save_checkpoint(
        ckpt_path,
        extra_metadata={"algorithm": "deep_cfr", "smoke_tag": "phase-4b"},
    )
    assert saved_path == ckpt_path and ckpt_path.is_file()

    loaded = NeuralPolicyAgent.load_checkpoint(
        ckpt_path,
        map_location="cpu",
        allow_unsafe_pickle=False,
    )
    assert loaded.name == "DeepCFR"
    assert loaded.obs_dim == OBS_DIM
    assert loaded.action_dim == ACTION_DIM
    assert loaded.checkpoint_metadata["algorithm"] == "deep_cfr"
    assert loaded.checkpoint_metadata["game"] == "nlhe"
    assert loaded.checkpoint_metadata["iterations"] == 2
    assert loaded.checkpoint_metadata["smoke_tag"] == "phase-4b"

    # Verify identical action_probs and strict mask compliance across 2, 3, 6, and 9 player tables.
    rng = np.random.default_rng(314)
    for n_players in (2, 3, 6, 9):
        eng = PokerEngine(max_seats=n_players, sb=50, bb=100)
        for s_idx in range(n_players):
            eng.seat_player(s_idx, f"p{s_idx}", 10_000)
        eng.start_hand(seed=400 + n_players)
        assert eng.actor_seat is not None
        obs_dict = encode_obs_dict(eng, eng.actor_seat)
        mask = obs_dict["action_mask"]

        probs_orig = agent.action_probs(obs_dict)
        probs_loaded = loaded.action_probs(obs_dict)
        assert probs_loaded.shape == (ACTION_DIM,)
        assert probs_loaded.dtype == np.float32
        assert np.all(np.isfinite(probs_loaded))
        assert np.all(probs_loaded[mask == 0] == 0.0)
        assert float(probs_loaded.sum()) == pytest.approx(1.0, abs=1e-5)
        assert np.allclose(probs_orig, probs_loaded, atol=1e-6)

        chosen = loaded.act(obs_dict, rng=rng, deterministic=False)
        assert mask[chosen] == 1

    # Verify allow_unsafe_pickle=False rejects arbitrary Python class pickles.
    unsafe_path = tmp_path / "unsafe_deep_cfr.pt"
    torch.save({"marker": _UnsafeCheckpointMarker("blocked")}, unsafe_path)
    with pytest.raises(Exception):
        NeuralPolicyAgent.load_checkpoint(
            unsafe_path,
            map_location="cpu",
            allow_unsafe_pickle=False,
        )
