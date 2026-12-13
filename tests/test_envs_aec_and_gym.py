"""Compliance, zero-sum, determinism, and 100k-step gates for AEC and Gym envs."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import api_test

from pokerguac.core import PokerAction, RawAction
from pokerguac.envs.aec_env import PokerGuacAECEnv
from pokerguac.envs.gym_env import PokerGuacGymEnv


@pytest.mark.parametrize("num_players", [2, 6, 9])
def test_pettingzoo_api_compliance(num_players: int) -> None:
    """Official PettingZoo 1.28 api_test passes for 2p, 6p, and 9p tables."""
    env = PokerGuacAECEnv(num_players=num_players)
    api_test(env, num_cycles=50)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_players": 2, "sb": 50, "bb": 100, "ante": 0, "starting_stack": 50},
        {"num_players": 3, "sb": 50, "bb": 100, "ante": 50, "starting_stack": 50},
    ],
)
def test_aec_immediate_autorunout_and_dead_step_loop(kwargs: dict[str, int]) -> None:
    """Short stacks all-in from blinds/antes on reset() execute clean dead-agent removal."""
    env = PokerGuacAECEnv(**kwargs)
    env.reset(seed=7)

    n = kwargs["num_players"]
    assert len(env.agents) == n
    assert all(env.terminations[a] for a in env.agents)

    collected_rewards: dict[str, float] = {}
    for agent in env.agent_iter():
        obs, reward, terminated, truncated, _info = env.last()
        assert env.observation_space(agent).contains(obs)
        assert terminated is True
        assert truncated is False
        collected_rewards[agent] = reward
        env.step(None)

    assert env.agents == []
    assert set(collected_rewards.keys()) == {f"player_{i}" for i in range(n)}
    assert abs(sum(collected_rewards.values())) < 1e-9


def test_aec_variable_stack_range_carry_over_and_step_raw() -> None:
    """Verify stack_range_bb bounds, carry_over_stacks, render, and step_raw equivalence."""
    env_var = PokerGuacAECEnv(
        num_players=4,
        sb=50,
        bb=100,
        stack_range_bb=(10, 250),
        render_mode="ansi",
    )
    env_var.reset(seed=99)
    for seat_idx in range(4):
        init_stack = env_var.engine.seats[seat_idx].initial_hand_stack
        assert 10 * 100 <= init_stack <= 250 * 100
    rendered = env_var.render()
    assert isinstance(rendered, str) and "Hand #1" in rendered
    env_var.close()

    # Carry-over stacks preserves chip conservation across hands.
    env_carry = PokerGuacAECEnv(
        num_players=3, sb=50, bb=100, starting_stack=1_000, carry_over_stacks=True
    )
    env_carry.reset(seed=11)
    for agent in env_carry.agent_iter():
        obs, _rew, term, trunc, _info = env_carry.last()
        action = None if (term or trunc) else int(np.flatnonzero(obs["action_mask"])[0])
        env_carry.step(action)
    total_after_hand_1 = sum(env_carry.engine.seats[i].stack for i in range(3))
    assert total_after_hand_1 == 3_000

    env_carry.reset(seed=12)
    assert sum(env_carry.engine.seats[i].initial_hand_stack for i in range(3)) == 3_000

    # step_raw matches discrete step bit-for-bit.
    e_disc = PokerGuacAECEnv(num_players=6)
    e_raw = PokerGuacAECEnv(num_players=6)
    e_disc.reset(seed=321)
    e_raw.reset(seed=321)

    active = e_disc.agent_selection
    spec = e_disc.engine.legal_actions()
    target = spec.bucket_targets[int(PokerAction.BET_POT)]
    e_disc.step(PokerAction.BET_POT)
    e_raw.step_raw(RawAction(kind="raise_to", raise_to=target))

    assert e_disc.agent_selection == e_raw.agent_selection
    obs_d = e_disc.observe(e_disc.agent_selection)
    obs_r = e_raw.observe(e_raw.agent_selection)
    assert np.array_equal(obs_d["observation"], obs_r["observation"])
    assert np.array_equal(obs_d["action_mask"], obs_r["action_mask"])
    assert active != e_disc.agent_selection


def test_gymnasium_check_env_and_multiformat_variable_stacks() -> None:
    """Gymnasium env_checker passes for 6p and multi-table (2,3,6,9) + 10-250 BB."""
    env_6p = PokerGuacGymEnv(num_players=6)
    check_env(env_6p)

    env_multi = PokerGuacGymEnv(
        num_players=(2, 3, 6, 9),
        stack_range_bb=(10, 250),
        randomize_hero_seat=True,
        render_mode="ansi",
    )
    check_env(env_multi)

    seen_table_sizes: set[int] = set()
    seen_hero_seats: set[int] = set()
    for ep in range(40):
        obs, info = env_multi.reset(seed=1000 + ep)
        assert env_multi.observation_space.contains(obs)
        mask_bool = env_multi.action_masks()
        assert mask_bool.dtype == np.bool_
        assert mask_bool.shape == (6,)
        assert np.array_equal(mask_bool, obs["action_mask"].astype(bool))
        assert mask_bool.any()

        n = info["num_players"]
        assert n in (2, 3, 6, 9)
        seen_table_sizes.add(n)
        seen_hero_seats.add(info["hero_seat"])

        for s in range(n):
            init_stack = env_multi.engine.seats[s].initial_hand_stack
            assert 10 * 100 <= init_stack <= 250 * 100

        rendered = env_multi.render()
        assert isinstance(rendered, str) and "HERO" in rendered

        terminated = False
        truncated = False
        while not (terminated or truncated):
            legal = np.flatnonzero(env_multi.action_masks())
            act = int(legal[0])
            obs, reward, terminated, truncated, info = env_multi.step(act)
            assert env_multi.observation_space.contains(obs)
            assert info["illegal_action_fallback"] is False
            if not terminated:
                assert reward == 0.0
                assert env_multi.action_masks().any()
            else:
                assert truncated is False
                assert abs(sum(env_multi.engine.rewards_bb.values())) < 1e-9
                assert reward == pytest.approx(
                    env_multi.engine.rewards_bb[env_multi.hero_seat]
                )

    assert seen_table_sizes == {2, 3, 6, 9}
    assert len(seen_hero_seats) > 1
    env_multi.close()


def test_gym_pluggable_opponent_policies_and_strict_mask() -> None:
    """Verify callable (1-arg & 2-arg), list of opponent policies, and strict masking."""
    # 1-arg dict callable
    def check_call_policy(obs_dict: dict[str, np.ndarray]) -> int:
        assert obs_dict["action_mask"][1] == 1
        return int(PokerAction.CHECK_CALL)

    # 2-arg (obs, mask) callable
    def aggressive_policy(obs: np.ndarray, mask: np.ndarray) -> int:
        assert obs.shape == (268,)
        for a in (PokerAction.BET_POT, PokerAction.BET_75_POT, PokerAction.CHECK_CALL):
            if mask[int(a)] == 1:
                return int(a)
        return int(np.flatnonzero(mask)[0])

    env_single = PokerGuacGymEnv(num_players=3, opponent_policies=check_call_policy)
    obs, _ = env_single.reset(seed=42)
    assert env_single.observation_space.contains(obs)

    env_list = PokerGuacGymEnv(
        num_players=3,
        opponent_policies=[check_call_policy, aggressive_policy],
        strict_action_mask=True,
    )
    obs, _ = env_list.reset(seed=42)
    mask = env_list.action_masks()
    illegal = [i for i in range(6) if not mask[i]]
    if illegal:
        with pytest.raises(ValueError, match="Illegal action"):
            env_list.step(illegal[0])


def test_100k_step_action_mask_compliance_and_zero_sum_gate() -> None:
    """100,000-step Action-Mask Compliance & Zero-Sum Gate across 2p, 6p, and 9p."""
    rng = np.random.default_rng(2025)
    step_budgets = {2: 34_000, 6: 33_000, 9: 33_000}
    total_live_steps = 0
    total_hands = 0

    for num_players, target_steps in step_budgets.items():
        env = PokerGuacAECEnv(
            num_players=num_players,
            stack_range_bb=(10, 250),
        )
        steps_for_format = 0
        hand_seed = 0

        while steps_for_format < target_steps:
            env.reset(seed=num_players * 1_000_000 + hand_seed)
            hand_seed += 1
            hand_rewards: dict[str, float] = {a: 0.0 for a in env.agents}

            for agent in env.agent_iter():
                obs, reward, terminated, truncated, _info = env.last()
                assert env.observation_space(agent).contains(obs)
                hand_rewards[agent] += float(reward)

                if terminated or truncated:
                    env.step(None)
                else:
                    mask = obs["action_mask"]
                    assert mask.shape == (6,)
                    assert mask.dtype == np.int8
                    legal = np.flatnonzero(mask)
                    assert len(legal) >= 1
                    assert int(PokerAction.CHECK_CALL) in legal

                    action = int(legal[int(rng.integers(0, len(legal)))])
                    env.step(action)
                    steps_for_format += 1
                    total_live_steps += 1

            assert env.agents == []
            assert abs(sum(hand_rewards.values())) < 1e-9
            assert abs(sum(env.engine.rewards_bb.values())) < 1e-9
            total_hands += 1

    assert total_live_steps >= 100_000
    assert total_hands > 1_000


def test_deterministic_seed_and_action_replay() -> None:
    """Identical seed + action sequences yield bitwise-identical obs, masks, and rewards."""
    rng = np.random.default_rng(777)

    # 1) AECEnv replay across multiple hands.
    for num_players in (2, 6, 9):
        env_a = PokerGuacAECEnv(num_players=num_players, stack_range_bb=(10, 250))
        env_b = PokerGuacAECEnv(num_players=num_players, stack_range_bb=(10, 250))

        for hand_idx in range(5):
            seed = 500 + hand_idx
            env_a.reset(seed=seed)
            env_b.reset(seed=seed)

            while env_a.agents:
                agent_a = env_a.agent_selection
                agent_b = env_b.agent_selection
                assert agent_a == agent_b

                obs_a, rew_a, term_a, trunc_a, _ = env_a.last()
                obs_b, rew_b, term_b, trunc_b, _ = env_b.last()

                assert np.array_equal(obs_a["observation"], obs_b["observation"])
                assert np.array_equal(obs_a["action_mask"], obs_b["action_mask"])
                assert rew_a == rew_b
                assert term_a == term_b
                assert trunc_a == trunc_b

                if term_a or trunc_a:
                    action: int | None = None
                else:
                    legal = np.flatnonzero(obs_a["action_mask"])
                    action = int(legal[int(rng.integers(0, len(legal)))])

                env_a.step(action)
                env_b.step(action)

            assert env_b.agents == []

    # 2) GymEnv replay across multi-table + variable stacks.
    gym_a = PokerGuacGymEnv(num_players=(2, 6, 9), stack_range_bb=(10, 250))
    gym_b = PokerGuacGymEnv(num_players=(2, 6, 9), stack_range_bb=(10, 250))

    for ep in range(10):
        seed = 900 + ep
        obs_a, info_a = gym_a.reset(seed=seed)
        obs_b, info_b = gym_b.reset(seed=seed)
        assert info_a == info_b
        assert np.array_equal(obs_a["observation"], obs_b["observation"])
        assert np.array_equal(obs_a["action_mask"], obs_b["action_mask"])

        done = False
        while not done:
            legal = np.flatnonzero(obs_a["action_mask"])
            act = int(legal[int(rng.integers(0, len(legal)))])
            obs_a, rew_a, term_a, trunc_a, info_a = gym_a.step(act)
            obs_b, rew_b, term_b, trunc_b, info_b = gym_b.step(act)

            assert np.array_equal(obs_a["observation"], obs_b["observation"])
            assert np.array_equal(obs_a["action_mask"], obs_b["action_mask"])
            assert rew_a == rew_b
            assert term_a == term_b
            assert trunc_a == trunc_b
            assert info_a == info_b
            done = term_a or trunc_a


def test_gym_button_rotation_and_monotonic_hand_number() -> None:
    """With randomize_hero_seat=False, button_seat rotates and hand_number is monotonic."""
    env = PokerGuacGymEnv(num_players=6, randomize_hero_seat=False)
    seen_buttons: set[int] = set()

    for ep in range(36):
        _obs, info = env.reset(seed=400 + ep)
        assert info["hero_seat"] == 0
        assert info["hand_number"] == ep + 1
        assert info["button_seat"] == env.engine.button_seat
        assert 0 <= info["button_seat"] < 6
        seen_buttons.add(info["button_seat"])

    assert len(seen_buttons) >= 4

    # Explicit button_seat option sets engine.button_seat directly.
    for target_btn in range(6):
        _obs, info = env.reset(seed=999, options={"button_seat": target_btn})
        assert info["button_seat"] == target_btn
        assert env.engine.button_seat == target_btn
        assert info["hand_number"] == 37 + target_btn

    with pytest.raises(ValueError, match="button_seat"):
        env.reset(options={"button_seat": 6})
    with pytest.raises(ValueError, match="button_seat"):
        env.reset(options={"button_seat": -1})


def test_gym_agent_policy_always_fold_walk_telemetry_and_fallback() -> None:
    """AgentPolicy objects with .act(obs, rng=...) and .reset() avoid dead masks and track walks."""

    class AlwaysFoldWithRng:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.saw_rng = False

        def reset(self) -> None:
            self.reset_calls += 1

        def act(
            self, obs_dict: dict[str, np.ndarray], rng: np.random.Generator | None = None
        ) -> int:
            if rng is not None:
                self.saw_rng = True
            if obs_dict["action_mask"][int(PokerAction.FOLD)] == 1:
                return int(PokerAction.FOLD)
            return int(PokerAction.CHECK_CALL)

    class AlwaysFoldNoRng:
        def reset(self, required_arg: int) -> None:
            raise AssertionError("Should not call reset() when it has required args")

        def act(self, obs_dict: dict[str, np.ndarray]) -> int:
            if obs_dict["action_mask"][int(PokerAction.FOLD)] == 1:
                return int(PokerAction.FOLD)
            return int(PokerAction.CHECK_CALL)

    for n_players in (2, 6):
        policy_rng = AlwaysFoldWithRng()
        env = PokerGuacGymEnv(
            num_players=n_players,
            opponent_policies=policy_rng,
            randomize_hero_seat=False,
        )

        saw_redeal = False
        saw_walk_reward = False
        for ep in range(30):
            obs, info = env.reset(seed=500 + ep, options={"hero_seat": 1})
            assert env.engine.hand_in_progress is True
            assert env.engine.actor_seat == 1
            assert obs["action_mask"].any()
            assert env.action_masks().any()
            assert info["redeals"] >= 0
            if info["redeals"] > 0:
                saw_redeal = True
                assert info["walk_rewards_bb"] > 0.0
                saw_walk_reward = True

            legal = np.flatnonzero(env.action_masks())
            _obs2, _rew, term, trunc, _info2 = env.step(int(legal[0]))
            assert term is True
            assert trunc is False

        assert policy_rng.reset_calls >= 30
        assert policy_rng.saw_rng is True
        assert saw_redeal is True
        assert saw_walk_reward is True

    # Also verify AgentPolicy without rng parameter and reset(required_arg) is accepted & works.
    env_no_rng = PokerGuacGymEnv(
        num_players=2,
        opponent_policies=[AlwaysFoldNoRng()],
        randomize_hero_seat=False,
    )
    obs, info = env_no_rng.reset(seed=12, options={"hero_seat": 1})
    assert env_no_rng.engine.hand_in_progress is True
    assert env_no_rng.engine.actor_seat == 1
    assert obs["action_mask"].any()

    # Guaranteed RuntimeError when every deal forces immediate all-in (no live hero decision).
    env_allin = PokerGuacGymEnv(
        num_players=2,
        sb=50,
        bb=100,
        starting_stack=50,
        opponent_policies=AlwaysFoldWithRng(),
    )
    with pytest.raises(RuntimeError, match="No live hero decision"):
        env_allin.reset(seed=7)


def test_aec_max_seats_validation_and_table_reset_info() -> None:
    """PokerGuacAECEnv rejects max_seats < num_players and exposes infos[a]['table_reset']."""
    with pytest.raises(ValueError, match="max_seats"):
        PokerGuacAECEnv(num_players=6, max_seats=2)

    # Carry-over stacks: initial reset -> True; solvent continuation -> False; <2 solvent -> True.
    env_solvent = PokerGuacAECEnv(
        num_players=2, sb=50, bb=100, starting_stack=1_000, carry_over_stacks=True
    )
    env_solvent.reset(seed=1)
    assert all(env_solvent.infos[a]["table_reset"] is True for a in env_solvent.agents)
    for agent in env_solvent.agent_iter():
        obs, _r, term, trunc, info = env_solvent.last()
        assert info["table_reset"] is True
        if term or trunc:
            env_solvent.step(None)
        else:
            env_solvent.step(int(PokerAction.FOLD) if obs["action_mask"][0] else int(PokerAction.CHECK_CALL))

    env_solvent.reset(seed=2)
    assert all(env_solvent.infos[a]["table_reset"] is False for a in env_solvent.agents)

    # Force bust-out in hand 1 so < 2 solvent players remain on second reset().
    env_bust = PokerGuacAECEnv(
        num_players=2, sb=50, bb=100, starting_stack=200, carry_over_stacks=True
    )
    env_bust.reset(seed=10)
    assert all(env_bust.infos[a]["table_reset"] is True for a in env_bust.agents)
    for _agent in env_bust.agent_iter():
        obs, _r, term, trunc, _info = env_bust.last()
        if term or trunc:
            env_bust.step(None)
        elif obs["action_mask"][int(PokerAction.ALL_IN)] == 1:
            env_bust.step(int(PokerAction.ALL_IN))
        else:
            env_bust.step(int(PokerAction.CHECK_CALL))

    assert sum(1 for i in range(2) if env_bust.engine.seats[i].stack > 0) < 2
    env_bust.reset(seed=11)
    assert all(env_bust.infos[a]["table_reset"] is True for a in env_bust.agents)
    assert all(env_bust.engine.seats[i].initial_hand_stack == 200 for i in range(2))

