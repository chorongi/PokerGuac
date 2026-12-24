"""Tests for universal 268-dim POMDP encoder, CTDE critic helper, and visual protocol."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from pokerguac.core import PokerAction, PokerEngine, RawAction, Street
from pokerguac.envs.encoder import (
    ACTION_DIM,
    CTDE_OBS_DIM,
    CTDE_OBS_HIGH,
    CTDE_OBS_LOW,
    CTDE_OPP_CARDS_DIM,
    HISTORY_LEN,
    OBS_DIM,
    OBS_HIGH,
    OBS_LOW,
    encode_action_mask,
    encode_ctde_critic_obs,
    encode_obs_dict,
    encode_observation,
)
from pokerguac.envs.visual import (
    DEFAULT_VIEWPORT,
    VisualAction,
    VisualActionType,
    VisualObservation,
    VisualPokerEnvProtocol,
)


def _setup_engine(max_seats: int, stack: int = 10_000, seed: int = 42) -> PokerEngine:
    engine = PokerEngine(max_seats=max_seats, sb=50, bb=100, ante=0)
    for i in range(max_seats):
        engine.seat_player(i, f"p{i}", stack)
    engine.start_hand(seed=seed)
    return engine


def test_encoder_constants_shapes_dtypes_and_deep_stack_bounds() -> None:
    """Constants, array shapes/dtypes, and Gymnasium Box containment hold even at 250+ BB."""
    assert OBS_DIM == 268
    assert ACTION_DIM == 6
    assert HISTORY_LEN == 12
    assert CTDE_OPP_CARDS_DIM == 8 * 52
    assert CTDE_OBS_DIM == 684

    obs_space = gym.spaces.Box(low=OBS_LOW, high=OBS_HIGH, dtype=np.float32)
    ctde_space = gym.spaces.Box(low=CTDE_OBS_LOW, high=CTDE_OBS_HIGH, dtype=np.float32)

    # 250 BB deep stacks (25,000 chips at bb=100)
    engine = _setup_engine(max_seats=9, stack=25_000, seed=7)
    actor = engine.actor_seat
    assert actor is not None

    # Hero raises pot, ensuring deep values populate pot, min_raise_to, bets, and history.
    engine.step(PokerAction.BET_POT)
    next_actor = engine.actor_seat
    assert next_actor is not None

    for seat in range(engine.max_seats):
        d = encode_obs_dict(engine, seat)
        obs = d["observation"]
        mask = d["action_mask"]
        ctde = encode_ctde_critic_obs(engine, seat)

        assert obs.shape == (268,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert np.all(obs >= 0.0)
        assert obs_space.contains(obs)

        assert mask.shape == (6,)
        assert mask.dtype == np.int8
        if seat == next_actor:
            assert np.array_equal(
                mask, np.asarray(engine.legal_actions().action_mask, dtype=np.int8)
            )
        else:
            assert np.array_equal(mask, np.zeros(6, dtype=np.int8))

        assert ctde.shape == (684,)
        assert ctde.dtype == np.float32
        assert np.array_equal(ctde[:268], obs)
        assert ctde_space.contains(ctde)

    # Seat stack in relative slot 0 for actor who has 250 BB (2.5 in 100-BB units)
    obs_other = encode_observation(engine, (actor + 1) % 9)
    # Check deep stack > 2.0 (200+ BB) is preserved without clipping
    assert obs_other[115 + 6] == pytest.approx(2.5)


def test_pomdp_anti_leak_invariance_and_ctde_opp_cards() -> None:
    """Changing opponent hole cards NEVER changes encode_observation, only CTDE critic tail."""
    engine = _setup_engine(max_seats=6, stack=10_000, seed=123)
    hero = 2
    opp = 5

    # Advance a couple of actions so board/pot/history are non-trivial.
    for _ in range(6):
        if not engine.hand_in_progress:
            break
        mask = engine.legal_actions().action_mask
        engine.step(PokerAction.CHECK_CALL if mask[1] else PokerAction.FOLD)

    baseline_obs = encode_observation(engine, hero)
    baseline_ctde = encode_ctde_critic_obs(engine, hero)

    # Pick two disjoint cards not on board or hero's hand to assign to opponent.
    used = set(engine.board)
    for s in engine.seats:
        if s.hole_cards is not None:
            used.update(s.hole_cards)
    unused = [c for c in range(52) if c not in used]
    assert len(unused) >= 2
    engine.seats[opp].hole_cards = (unused[0], unused[1])

    mutated_obs = encode_observation(engine, hero)
    mutated_ctde = encode_ctde_critic_obs(engine, hero)

    assert np.array_equal(baseline_obs, mutated_obs)
    assert np.array_equal(mutated_ctde[:OBS_DIM], mutated_obs)
    assert not np.array_equal(baseline_ctde[OBS_DIM:], mutated_ctde[OBS_DIM:])

    rel_slot = (opp - hero) % engine.max_seats
    slot_start = OBS_DIM + (rel_slot - 1) * 52
    opp_slice = mutated_ctde[slot_start : slot_start + 52]
    assert opp_slice.sum() == pytest.approx(2.0)
    assert opp_slice[unused[0]] == 1.0
    assert opp_slice[unused[1]] == 1.0


@pytest.mark.parametrize("max_seats", [2, 6, 9])
def test_egocentric_rotation_and_zero_padding(max_seats: int) -> None:
    """Seat block [115:196] rotates ego-centrically and zero-pads unused slots for 2p/6p/9p."""
    engine = _setup_engine(max_seats=max_seats, stack=10_000, seed=99)

    for observer in range(max_seats):
        obs = encode_observation(engine, observer)

        # Own hole cards in [0:52]
        c0, c1 = engine.seats[observer].hole_cards  # type: ignore[misc]
        assert obs[:52].sum() == pytest.approx(2.0)
        assert obs[c0] == 1.0 and obs[c1] == 1.0

        # Street is PREFLOP -> [1, 0, 0, 0]
        assert np.array_equal(obs[104:108], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        # Verify each occupied relative slot and unused slot zero-padding.
        for rel_slot in range(9):
            base = 115 + rel_slot * 9
            chunk = obs[base : base + 9]
            if rel_slot >= max_seats:
                assert np.array_equal(chunk, np.zeros(9, dtype=np.float32))
            else:
                seat_idx = (observer + rel_slot) % max_seats
                s = engine.seats[seat_idx]
                assert chunk[0] == float(s.occupied)
                assert chunk[1] == float(s.in_hand and not s.folded)
                assert chunk[2] == float(s.all_in)
                assert chunk[3] == float(seat_idx == engine.button_seat)
                assert chunk[4] == float(seat_idx == engine.sb_seat)
                assert chunk[5] == float(seat_idx == engine.bb_seat)
                assert chunk[6] == pytest.approx(s.stack / 10_000.0)
                assert chunk[7] == pytest.approx(s.street_bet / 10_000.0)
                assert chunk[8] == pytest.approx(s.total_committed / 10_000.0)

        # Verify CTDE tail zero-padding for unused opponent slots.
        ctde = encode_ctde_critic_obs(engine, observer)
        for rel_slot in range(1, 9):
            slot_start = OBS_DIM + (rel_slot - 1) * 52
            opp_chunk = ctde[slot_start : slot_start + 52]
            if rel_slot >= max_seats:
                assert np.array_equal(opp_chunk, np.zeros(52, dtype=np.float32))
            else:
                assert opp_chunk.sum() == pytest.approx(2.0)


def test_raw_action_vs_discrete_step_history_compatibility() -> None:
    """Discrete step() and Web/Visual step_raw() produce identical encoded observations."""
    e_disc = _setup_engine(max_seats=6, stack=10_000, seed=555)
    e_raw = _setup_engine(max_seats=6, stack=10_000, seed=555)

    # 1) Pot raise preflop -> discrete vs raw exact target
    spec = e_disc.legal_actions()
    raise_target = spec.bucket_targets[int(PokerAction.BET_POT)]
    e_disc.step(PokerAction.BET_POT)
    e_raw.step_raw(RawAction(kind="raise_to", raise_to=raise_target))

    # 2) Fold next seat
    e_disc.step(PokerAction.FOLD)
    e_raw.step_raw(RawAction(kind="fold"))

    # 3) Call next seat
    e_disc.step(PokerAction.CHECK_CALL)
    e_raw.step_raw(RawAction(kind="check_call"))

    for seat in range(6):
        assert np.array_equal(
            encode_observation(e_disc, seat), encode_observation(e_raw, seat)
        )
        assert np.array_equal(
            encode_action_mask(e_disc, seat), encode_action_mask(e_raw, seat)
        )


def test_live_pots_side_pot_showdown_and_sliding_history_overflow() -> None:
    """Mid-hand live_pots, post-hand SHOWDOWN zeros, and >12 action history sliding window."""
    engine = PokerEngine(max_seats=3, sb=50, bb=100, ante=0)
    engine.seat_player(0, "short", 300)
    engine.seat_player(1, "mid", 1_000)
    engine.seat_player(2, "deep", 2_000)
    engine.start_hand(seed=17)

    # Create a side pot mid-hand: button(0) shoves 300, sb(1) raises to 800, bb(2) calls 800.
    assert engine.actor_seat == 0
    engine.step(PokerAction.ALL_IN)
    assert engine.actor_seat == 1
    engine.step_raw(RawAction(kind="raise_to", raise_to=800))
    assert engine.actor_seat == 2
    engine.step(PokerAction.CHECK_CALL)

    # Now on FLOP with main pot = 900 (3*300) and side pot = 1000 (2*500).
    assert engine.hand_in_progress
    assert engine.street == Street.FLOP
    obs_flop = encode_observation(engine, 1)
    assert np.array_equal(obs_flop[104:108], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    assert obs_flop[108] == pytest.approx(3.0 / 9.0)
    assert obs_flop[109] == pytest.approx(1_900.0 / 10_000.0)
    assert obs_flop[110] == pytest.approx(900.0 / 10_000.0)
    assert obs_flop[111] == pytest.approx(1_000.0 / 10_000.0)

    # Verify >12 action history sliding window on a fresh 6-max hand.
    h_engine = _setup_engine(max_seats=6, stack=10_000, seed=31)
    actions_taken = 0
    while h_engine.hand_in_progress and actions_taken < 15:
        h_engine.step(PokerAction.CHECK_CALL)
        actions_taken += 1

    assert len(h_engine.action_history) >= 13
    obs_hist = encode_observation(h_engine, 0)
    last_rec = h_engine.action_history[-1]
    # Right-aligned: newest action is in row 11 ([262:268]).
    newest_row = obs_hist[196 + 11 * 6 : 196 + 12 * 6]
    assert newest_row[0] == pytest.approx(((last_rec.seat - 0) % 6) / 8.0)
    assert newest_row[1] == pytest.approx(float(last_rec.street) / 3.0)
    assert newest_row[3] == 1.0  # check/call

    # Run hand to completion and verify SHOWDOWN street zeros and zero action mask.
    while h_engine.hand_in_progress:
        h_engine.step(PokerAction.CHECK_CALL)

    assert not h_engine.hand_in_progress
    assert h_engine.street == Street.SHOWDOWN
    obs_end = encode_observation(h_engine, 0)
    assert np.array_equal(obs_end[104:108], np.zeros(4, dtype=np.float32))
    assert np.array_equal(encode_action_mask(h_engine, 0), np.zeros(6, dtype=np.int8))


def test_invalid_observer_seat_raises() -> None:
    """Out-of-range or non-integer observer_seat raises ValueError."""
    engine = _setup_engine(max_seats=6)
    for bad in (-1, 6, 9, True):
        with pytest.raises(ValueError):
            encode_observation(engine, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            encode_action_mask(engine, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            encode_ctde_critic_obs(engine, bad)  # type: ignore[arg-type]


def test_visual_protocol_contract() -> None:
    """Phase 6 visual protocol enums, dataclasses, and Protocol runtime checks."""
    assert DEFAULT_VIEWPORT == (1280, 800)
    expected_actions = {
        "click",
        "double_click",
        "move",
        "mouse_down",
        "mouse_up",
        "drag",
        "type_text",
        "key",
        "wait",
        "screenshot",
    }
    assert {a.value for a in VisualActionType} == expected_actions

    act = VisualAction(action_type=VisualActionType.CLICK, x=640, y=400)
    assert act.button == "left"
    with pytest.raises(FrozenInstanceError):
        act.x = 100  # type: ignore[misc]

    frame = np.zeros((800, 1280, 3), dtype=np.uint8)
    vobs = VisualObservation(
        rgb_pixels=frame,
        viewport=DEFAULT_VIEWPORT,
        step_idx=3,
        shot_clock_remaining_ms=12_500,
    )
    assert vobs.rgb_pixels.shape == (800, 1280, 3)
    assert vobs.rgb_pixels.dtype == np.uint8

    class DummyVisualEnv:
        @property
        def viewport(self) -> tuple[int, int]:
            return DEFAULT_VIEWPORT

        def reset(self, *, seed: int | None = None) -> VisualObservation:
            return VisualObservation(rgb_pixels=self.screenshot(), step_idx=0)

        def step(
            self, action: VisualAction
        ) -> tuple[VisualObservation, float, bool, bool, dict[str, Any]]:
            return VisualObservation(rgb_pixels=self.screenshot(), step_idx=1), 0.0, False, False, {}

        def screenshot(self) -> np.ndarray:
            return np.zeros((800, 1280, 3), dtype=np.uint8)

        def close(self) -> None:
            return None

    env = DummyVisualEnv()
    assert isinstance(env, VisualPokerEnvProtocol)
    assert env.viewport == (1280, 800)
    assert env.reset(seed=1).rgb_pixels.shape == (800, 1280, 3)


def test_encoder_268_dim_bba_mode_bounds_and_dead_commitment() -> None:
    """268-dim encoder preserves finite bounds and counts dead_committed in total hand investment under BBA."""
    obs_space = gym.spaces.Box(low=OBS_LOW, high=OBS_HIGH, dtype=np.float32)
    ctde_space = gym.spaces.Box(low=CTDE_OBS_LOW, high=CTDE_OBS_HIGH, dtype=np.float32)

    engine = PokerEngine(max_seats=6, sb=50, bb=100, ante=100, ante_mode="bba")
    stacks = {0: 10_000, 1: 10_000, 2: 140, 3: 10_000, 4: 10_000, 5: 10_000}
    for idx, st in stacks.items():
        engine.seat_player(idx, f"p{idx}", st)
    engine.start_hand(seed=77)
    # BTN=0, SB=1, BB=2 (140 -> 100 live BB + 40 dead BBA, stack=0, all_in=True)
    assert engine.bb_seat == 2
    assert engine.dead_pot == 40
    assert engine.total_pot == 190

    norm = 100.0 * engine.bb
    for observer in range(6):
        d = encode_obs_dict(engine, observer)
        obs = d["observation"]
        ctde = encode_ctde_critic_obs(engine, observer)
        assert obs.shape == (268,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert obs_space.contains(obs)
        assert ctde_space.contains(ctde)

        # Table context: total_pot == 190, main_pot == 140 (50*2 + 40 dead_pot), side_pot == 50 (uncalled BB)
        assert obs[109] == pytest.approx(190.0 / norm)
        assert obs[110] == pytest.approx(140.0 / norm)
        assert obs[111] == pytest.approx(50.0 / norm)

        # Check BB seat features from observer's ego-centric perspective
        rel_bb = (2 - observer) % 6
        base_bb = 115 + rel_bb * 9
        bb_seat = engine.seats[2]
        assert obs[base_bb + 2] == 1.0  # all_in
        assert obs[base_bb + 5] == 1.0  # is_bb
        assert obs[base_bb + 6] == pytest.approx(0.0)  # stack == 0
        assert obs[base_bb + 7] == pytest.approx(100.0 / norm)  # live street_bet == 100
        # Total hand investment includes dead_committed == initial_hand_stack - stack == 140
        assert obs[base_bb + 8] == pytest.approx(
            (bb_seat.initial_hand_stack - bb_seat.stack) / norm
        )
        assert obs[base_bb + 8] == pytest.approx(140.0 / norm)

    # Play out hand to showdown and verify encoder remains finite and within bounds at every step
    while engine.hand_in_progress:
        actor = engine.actor_seat
        assert actor is not None
        obs = encode_observation(engine, actor)
        assert obs.shape == (268,)
        assert np.all(np.isfinite(obs))
        assert obs_space.contains(obs)
        engine.step(PokerAction.CHECK_CALL)

    end_obs = encode_observation(engine, 0)
    assert end_obs.shape == (268,)
    assert np.all(np.isfinite(end_obs))
    assert obs_space.contains(end_obs)
