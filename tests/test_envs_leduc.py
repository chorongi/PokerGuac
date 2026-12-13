"""Rule, CFR info-state, zero-sum, and PettingZoo API tests for Leduc Hold'em."""

from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.test import api_test

import pokerguac.envs as envs_pkg
from pokerguac.envs import LeducAECEnv, LeducHoldemGame
from pokerguac.envs.leduc import (
    LEDUC_ACTION_DIM,
    LEDUC_OBS_DIM,
    LeducAction,
    leduc_hand_strength,
)

# Card encoding: 0,1 = J; 2,3 = Q; 4,5 = K.
J0, J1 = 0, 1
Q0, Q1 = 2, 3
K0, K1 = 4, 5


def test_leduc_exports_and_pettingzoo_api_test() -> None:
    """Re-exports exist and official PettingZoo 1.28 api_test passes."""
    expected_exports = [
        "OBS_DIM",
        "ACTION_DIM",
        "CTDE_OBS_DIM",
        "encode_observation",
        "encode_action_mask",
        "encode_obs_dict",
        "encode_ctde_critic_obs",
        "PokerGuacAECEnv",
        "PokerGuacGymEnv",
        "LeducHoldemGame",
        "LeducAECEnv",
    ]
    for name in expected_exports:
        assert hasattr(envs_pkg, name), f"Missing export {name} in pokerguac.envs"

    env = LeducAECEnv()
    api_test(env, num_cycles=50)


def test_leduc_hand_strength_and_pair_beats_high_card() -> None:
    """Pair with board beats any unpaired high card; ties split pot cleanly (0 net)."""
    assert leduc_hand_strength(J0, J1) > leduc_hand_strength(K0, J1)
    assert leduc_hand_strength(K0, K1) > leduc_hand_strength(Q0, Q1)
    assert leduc_hand_strength(Q0, Q1) > leduc_hand_strength(J0, J1)
    assert leduc_hand_strength(K0, J1) > leduc_hand_strength(Q0, J1)
    assert leduc_hand_strength(Q0, J1) > leduc_hand_strength(J0, K1)

    # P0 has J0, P1 has K0, board is J1 -> P0 makes pair of Jacks and beats K high.
    game = LeducHoldemGame()
    game.reset(cards=(J0, K0, J1))
    # Round 1: check, check (ante 1 each).
    game.step(LeducAction.CHECK_CALL)
    game.step(LeducAction.CHECK_CALL)
    assert game.board_card == J1
    # Round 2: P0 bets 4, P1 calls 4 -> total committed = 5 each.
    game.step(LeducAction.BET_RAISE)
    done, payoffs = game.step(LeducAction.CHECK_CALL)
    assert done is True
    assert game.winner == 0
    assert payoffs == [5.0, -5.0]

    # Tie (same rank J0 vs J1, board K0) splits pot -> 0.0 net reward each.
    game.reset(cards=(J0, J1, K0))
    game.step(LeducAction.BET_RAISE)  # P0 bets 2 (committed: [3, 1])
    game.step(LeducAction.CHECK_CALL)  # P1 calls 2 (committed: [3, 3])
    game.step(LeducAction.BET_RAISE)  # P0 bets 4 (committed: [7, 3])
    done, payoffs = game.step(LeducAction.CHECK_CALL)  # P1 calls 4 (committed: [7, 7])
    assert done is True
    assert game.winner is None
    assert payoffs == [0.0, 0.0]


def test_leduc_fold_awards_pot_and_rejects_illegal_fold() -> None:
    """Folding forfeits committed chips to the opponent; folding when checking is illegal."""
    game = LeducHoldemGame()
    game.reset(cards=(J0, K0, Q0))

    # Not facing a bet -> FOLD is masked out and raises ValueError.
    mask0 = game.action_mask()
    assert mask0.tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="Illegal Leduc action"):
        game.step(LeducAction.FOLD)

    # P0 bets 2 (committed [3, 1]), P1 raises +2 (committed [3, 5]), P0 folds -> loses 3.
    game.step(LeducAction.BET_RAISE)
    game.step(LeducAction.BET_RAISE)
    done, payoffs = game.step(LeducAction.FOLD)
    assert done is True
    assert game.winner == 1
    assert payoffs == [-3.0, 3.0]


def test_leduc_max_two_raises_per_round_enforcement() -> None:
    """Maximum 2 bet/raise actions per round; Round 2 resets raise counter to 0."""
    game = LeducHoldemGame()
    game.reset(cards=(Q0, K0, K1))

    # Round 1: P0 check -> P1 bet (1) -> P0 raise (2) -> P1 capped.
    game.step(LeducAction.CHECK_CALL)
    assert game.action_mask().tolist() == [0, 1, 1]
    game.step(LeducAction.BET_RAISE)
    assert game.raises_this_round == 1
    assert game.action_mask().tolist() == [1, 1, 1]
    game.step(LeducAction.BET_RAISE)
    assert game.raises_this_round == 2
    assert game.action_mask().tolist() == [1, 1, 0]
    with pytest.raises(ValueError, match="Illegal Leduc action"):
        game.step(LeducAction.BET_RAISE)

    # P1 calls to advance to Round 2; raises reset to 0 and bet size becomes 4.
    done, _ = game.step(LeducAction.CHECK_CALL)
    assert done is False
    assert game.round_idx == 1
    assert game.raises_this_round == 0
    assert game.bets == [5, 5]
    assert game.action_mask().tolist() == [0, 1, 1]

    # Round 2: P0 bet (+4) -> P1 raise (+4) -> P0 capped.
    game.step(LeducAction.BET_RAISE)
    game.step(LeducAction.BET_RAISE)
    assert game.raises_this_round == 2
    assert game.action_mask().tolist() == [1, 1, 0]
    done, payoffs = game.step(LeducAction.CHECK_CALL)
    assert done is True
    assert game.bets == [13, 13]
    assert payoffs == [-13.0, 13.0]  # P1 has pair of K, P0 has Q high


def test_leduc_info_state_str_tree_and_pomdp_invariance() -> None:
    """Verify exact 288 CFR info states and zero opponent/future-board leakage."""
    # 1. POMDP invariance: Round 1 info_state_str must ignore opponent card & hidden board.
    g_a = LeducHoldemGame().reset(cards=(J0, Q0, K0))
    g_b = LeducHoldemGame().reset(cards=(J0, K1, Q1))
    assert g_a.info_state_str(0) == g_b.info_state_str(0)
    assert np.array_equal(g_a.encode_observation(0), g_b.encode_observation(0))

    # Same rank dealt to both players at root still yields distinct per-player info states.
    g_same = LeducHoldemGame().reset(cards=(J0, J1, K0))
    assert g_same.info_state_str(0) != g_same.info_state_str(1)

    # 2. Traverse full game tree across all canonical rank triples (with valid card counts).
    # Standard Leduc has 144 decision info states per player = 288 total.
    p0_info_states: set[str] = set()
    p1_info_states: set[str] = set()
    info_to_obs: dict[str, np.ndarray] = {}

    def walk(state: LeducHoldemGame) -> None:
        if state.is_terminal:
            return
        actor = state.current_player
        assert actor is not None
        key = state.info_state_str(actor)
        obs = state.encode_observation(actor)
        if key in info_to_obs:
            # Same info state must map to the exact same observation vector.
            assert np.array_equal(info_to_obs[key], obs)
        else:
            info_to_obs[key] = obs.copy()

        if actor == 0:
            p0_info_states.add(key)
        else:
            p1_info_states.add(key)

        for action in state.legal_actions():
            nxt = state.clone()
            nxt.step(action)
            walk(nxt)

    # Enumerate every valid (c0, c1, cb) card triple in 0..5.
    for c0 in range(6):
        for c1 in range(6):
            if c1 == c0:
                continue
            for cb in range(6):
                if cb == c0 or cb == c1:
                    continue
                walk(LeducHoldemGame().reset(cards=(c0, c1, cb)))

    assert len(p0_info_states) == 144
    assert len(p1_info_states) == 144
    assert len(p0_info_states | p1_info_states) == 288
    assert p0_info_states.isdisjoint(p1_info_states)

    # Different info states must produce distinct lossless observations.
    unique_obs = {tuple(obs.tolist()) for obs in info_to_obs.values()}
    assert len(unique_obs) == 288


def test_leduc_zero_sum_over_5000_random_games() -> None:
    """Run 5,000 random games across LeducHoldemGame & LeducAECEnv verifying zero-sum & masks."""
    rng = np.random.default_rng(2025)
    game = LeducHoldemGame(seed=1)

    for idx in range(2_500):
        game.reset(seed=idx)
        while not game.is_terminal:
            actor = game.current_player
            assert actor in (0, 1)
            mask = game.action_mask()
            assert mask.dtype == np.int8 and mask.shape == (LEDUC_ACTION_DIM,)
            legal = np.flatnonzero(mask)
            assert len(legal) >= 2
            obs = game.encode_observation(actor)
            assert obs.dtype == np.float32 and obs.shape == (LEDUC_OBS_DIM,)
            assert np.all((obs >= 0.0) & (obs <= 1.0))
            act = int(rng.choice(legal))
            game.step(act)
        assert abs(sum(game.payoffs)) < 1e-9
        assert abs(game.payoffs[0]) <= 13.0

    env = LeducAECEnv(render_mode="ansi")
    for idx in range(2_500):
        env.reset(seed=10_000 + idx)
        rendered = env.render()
        assert isinstance(rendered, str) and "Leduc Round=" in rendered
        ep_rewards: dict[str, float] = {a: 0.0 for a in env.possible_agents}
        for agent in env.agent_iter():
            obs, reward, term, trunc, _ = env.last()
            assert env.observation_space(agent).contains(obs)
            ep_rewards[agent] += float(reward)
            if term or trunc:
                env.step(None)
            else:
                legal = np.flatnonzero(obs["action_mask"])
                env.step(int(rng.choice(legal)))
        assert env.agents == []
        assert abs(sum(ep_rewards.values())) < 1e-9
    env.close()
