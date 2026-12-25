"""Live Docker integration tests for Phase 6 Stage 2b ``PokerGuacVisualEnv`` (1280x800 Xvfb/Chromium)."""

from __future__ import annotations

from typing import Any

import httpx
import numpy as np
import pytest

import pokerguac.envs.visual as visual_pkg
from pokerguac.envs.visual import (
    DEFAULT_VIEWPORT,
    PokerGuacVisualEnv,
    VisualAction,
    VisualActionType,
    VisualObservation,
    VisualPokerEnvProtocol,
)

SERVER_URL = "http://127.0.0.1:18080"
SANDBOX_UDS_PATH = ".docker-run/sandbox.sock"
ADMIN_TOKEN = "pokerguac-docker-admin-token"


def _click_control(env: PokerGuacVisualEnv, control_id: str) -> tuple[VisualObservation, float, bool, bool, dict[str, Any]]:
    controls = env.visible_controls()
    assert control_id in controls, f"Expected visible control {control_id!r}, found {sorted(controls)}"
    box = controls[control_id]
    assert not box["disabled"], f"Control {control_id!r} is disabled"
    return env.step(
        VisualAction(
            action_type=VisualActionType.CLICK,
            x=int(box["center_x"]),
            y=int(box["center_y"]),
        )
    )


def _fetch_session_ground_truth(session_id: str) -> dict[str, Any]:
    with httpx.Client(base_url=SERVER_URL, timeout=10.0) as client:
        resp = client.get(
            f"/api/admin/sessions/{session_id}/ground_truth",
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        resp.raise_for_status()
        return dict(resp.json())


def test_sandbox_airgap_anticheat_and_frame_contract() -> None:
    """Test 1: Verify Docker air-gap, 512MB /dev/shm, zero token/checkpoint leakage, and 1280x800 uint8 RGB frames."""
    for symbol in (
        "DEFAULT_VIEWPORT",
        "VisualActionType",
        "VisualAction",
        "VisualObservation",
        "VisualPokerEnvProtocol",
        "PokerGuacVisualEnv",
    ):
        assert hasattr(visual_pkg, symbol), f"Missing visual export: {symbol}"

    with httpx.Client(
        transport=httpx.HTTPTransport(uds=SANDBOX_UDS_PATH),
        base_url="http://sandbox",
        timeout=10.0,
    ) as sbx_client:
        health = sbx_client.get("/health").json()

    assert health["ok"] is True
    assert health["viewport"] == [1280, 800]
    shm_mb = float(health["shm_total_mb"])
    assert 480.0 <= shm_mb <= 544.0, f"Expected ~512MB /dev/shm in agent-sandbox, got {shm_mb}MB"

    with PokerGuacVisualEnv(
        server_url=SERVER_URL,
        sandbox_uds_path=SANDBOX_UDS_PATH,
        admin_token=ADMIN_TOKEN,
    ) as env:
        assert isinstance(env, VisualPokerEnvProtocol)
        assert env.viewport == DEFAULT_VIEWPORT == (1280, 800)

        audit = env.security_audit()
        assert audit["ok"] is True, f"Sandbox security audit failed: {audit}"
        assert audit["external_internet_blocked"] is True
        assert audit["external_internet_reachable"] is False
        assert audit["has_admin_token_env"] is False
        assert audit["checkpoints_present"] is False
        assert audit["engine_code_present"] is False
        assert audit["admin_endpoint_denied"] is True
        assert audit["admin_probe_status_code"] in (401, 403)

        obs = env.reset(seed=42)
        assert isinstance(obs, VisualObservation)
        assert obs.viewport == (1280, 800)
        assert obs.step_idx == 0
        assert obs.shot_clock_remaining_ms is None
        assert obs.rgb_pixels.shape == (800, 1280, 3)
        assert obs.rgb_pixels.dtype == np.uint8
        assert float(obs.rgb_pixels.std()) > 15.0

        direct_frame = env.screenshot()
        assert direct_frame.shape == (800, 1280, 3)
        assert direct_frame.dtype == np.uint8

        for bad_action in (
            VisualAction(VisualActionType.CLICK, x=-1, y=100),
            VisualAction(VisualActionType.CLICK, x=1280, y=100),
            VisualAction(VisualActionType.CLICK, x=100, y=-1),
            VisualAction(VisualActionType.CLICK, x=100, y=800),
            VisualAction(VisualActionType.DRAG, x=100, y=100, end_x=1280, end_y=100),
            VisualAction(VisualActionType.DRAG, x=100, y=100, end_x=200, end_y=800),
        ):
            with pytest.raises(ValueError, match="out of bounds"):
                env.step(bad_action)


def test_single_table_gui_primitives_determinism_and_zero_sum() -> None:
    """Test 2: Verify protocol conformance, deterministic seed=42 reset, CLICK/DRAG/KEY+TYPE_TEXT+Enter, and zero-sum reward_bb."""
    with PokerGuacVisualEnv(
        server_url=SERVER_URL,
        sandbox_uds_path=SANDBOX_UDS_PATH,
        admin_token=ADMIN_TOKEN,
        game_format="single_table",
        num_players=6,
        human_seat=0,
    ) as env:
        assert isinstance(env, VisualPokerEnvProtocol)

        # 1. Deterministic reset(seed=42): identical hero cards, POMDP masking, hitbox layout, and RGB pixels.
        obs_a = env.reset(seed=42)
        cs_a = env.client_state()
        ctrls_a = env.visible_controls()

        hero_cards_a = cs_a["seats"][0]["hole_cards"]
        assert isinstance(hero_cards_a, list) and len(hero_cards_a) == 2
        for seat in cs_a["seats"]:
            if seat["occupied"] and not seat["is_human"]:
                assert seat["hole_cards"] is None

        # Perturb cursor before resetting again with seed=42 to verify strict visual determinism.
        env.step(VisualAction(VisualActionType.MOVE, x=640, y=400))
        obs_b = env.reset(seed=42)
        cs_b = env.client_state()
        ctrls_b = env.visible_controls()

        assert cs_b["seats"][0]["hole_cards"] == hero_cards_a
        assert ctrls_a == ctrls_b
        assert np.array_equal(obs_a.rgb_pixels, obs_b.rgb_pixels)

        # 2. Hand A: Exercise slider DRAG -> CLICK #btn-raise-submit -> preset/check-call CLICKs to completion.
        slider = ctrls_b["bet-slider"]
        bet_input_before = int(ctrls_b["bet-input"]["value"])
        assert not slider["disabled"]

        drag_start_x = int(slider["x"]) + 6
        drag_end_x = int(slider["x"]) + int(slider["width"] * 0.35)
        drag_y = int(slider["center_y"])
        obs_drag, r_drag, term_drag, trunc_drag, info_drag = env.step(
            VisualAction(
                action_type=VisualActionType.DRAG,
                x=drag_start_x,
                y=drag_y,
                end_x=drag_end_x,
                end_y=drag_y,
            )
        )
        assert obs_drag.rgb_pixels.shape == (800, 1280, 3)
        assert r_drag == 0.0 and term_drag is False and trunc_drag is False
        assert info_drag["gui_latency_ms"] > 0.0
        bet_input_after_drag = int(env.visible_controls()["bet-input"]["value"])
        assert bet_input_after_drag > bet_input_before

        obs, reward, terminated, truncated, info = _click_control(env, "btn-raise-submit")
        assert info["state_advanced"] is True

        while not terminated and not truncated:
            controls = env.visible_controls()
            if "btn-bet-33" in controls and not controls["btn-bet-33"]["disabled"]:
                obs, reward, terminated, truncated, info = _click_control(env, "btn-bet-33")
            else:
                obs, reward, terminated, truncated, info = _click_control(env, "btn-check-call")

        assert terminated is True and truncated is False
        assert env.session_id is not None
        gt_a = _fetch_session_ground_truth(env.session_id)
        assert reward == pytest.approx(float(gt_a["rewards_bb"]["0"]))
        assert info["reward_bb"] == pytest.approx(reward)
        assert sum(float(v) for v in gt_a["rewards_bb"].values()) == pytest.approx(0.0, abs=1e-9)
        assert sum(int(v) for v in gt_a["net_chips"].values()) == 0

        # 3. Hand B: Exercise 'b' KEY + TYPE_TEXT + 'Enter' KEY on numeric bet input, then complete hand.
        env.reset(seed=42)
        env.step(VisualAction(action_type=VisualActionType.KEY, key="b"))
        env.step(VisualAction(action_type=VisualActionType.TYPE_TEXT, text="450"))
        assert env.visible_controls()["bet-input"]["value"] == "450"

        obs, reward, terminated, truncated, info = env.step(
            VisualAction(action_type=VisualActionType.KEY, key="Enter")
        )
        assert info["state_advanced"] is True
        human_actions = [a for a in env.client_state()["action_history"] if a["is_human"]]
        assert human_actions and human_actions[-1]["kind"] == "raise"
        assert human_actions[-1]["street_total"] == 450

        while not terminated and not truncated:
            obs, reward, terminated, truncated, info = _click_control(env, "btn-check-call")

        assert terminated is True and truncated is False
        assert env.session_id is not None
        gt_b = _fetch_session_ground_truth(env.session_id)
        assert reward == pytest.approx(float(gt_b["rewards_bb"]["0"]))
        assert sum(float(v) for v in gt_b["rewards_bb"].values()) == pytest.approx(0.0, abs=1e-9)

        # 4. Hand C: Unseeded reset reuses session via admin reset; exercise CLICK on #btn-fold (or check-call).
        reused_sid = env.session_id
        env.reset()
        assert env.session_id == reused_sid
        controls_c = env.visible_controls()
        target_btn = "btn-fold" if not controls_c["btn-fold"]["disabled"] else "btn-check-call"
        obs, reward, terminated, truncated, info = _click_control(env, target_btn)
        while not terminated and not truncated:
            controls_c = env.visible_controls()
            nxt = "btn-fold" if not controls_c["btn-fold"]["disabled"] else "btn-check-call"
            obs, reward, terminated, truncated, info = _click_control(env, nxt)

        assert terminated is True and truncated is False
        gt_c = _fetch_session_ground_truth(reused_sid)
        assert reward == pytest.approx(float(gt_c["rewards_bb"]["0"]))
        assert sum(float(v) for v in gt_c["rewards_bb"].values()) == pytest.approx(0.0, abs=1e-9)


def test_multi_table_18_player_tournament_layout_navigation_pomdp_and_round() -> None:
    """Test 3: Verify 18-player 9-Max BBA 1280x800 layout bounds, pixel & q/r table cycling, POMDP masking, and round completion."""
    with PokerGuacVisualEnv(
        server_url=SERVER_URL,
        sandbox_uds_path=SANDBOX_UDS_PATH,
        admin_token=ADMIN_TOKEN,
        game_format="tournament",
        num_players=18,
        max_seats=9,
        tournament_episode_mode="single_round",
    ) as env:
        assert isinstance(env, VisualPokerEnvProtocol)
        assert env.num_players == 18

        obs = env.reset(seed=77)
        assert obs.rgb_pixels.shape == (800, 1280, 3)
        assert obs.rgb_pixels.dtype == np.uint8

        # 1. Verify 1280x800 layout without clipping across all visible action & navigation controls.
        controls = env.visible_controls()
        required_controls = {
            "btn-fold",
            "btn-check-call",
            "btn-bet-33",
            "btn-bet-75",
            "btn-bet-pot",
            "btn-all-in",
            "bet-slider",
            "bet-input",
            "btn-raise-submit",
            "btn-prev-table",
            "btn-next-table",
            "tourn-table-tab-0",
            "tourn-table-tab-1",
        }
        assert required_controls.issubset(controls.keys())
        for ctrl_id, box in controls.items():
            x0, y0 = int(box["x"]), int(box["y"])
            x1, y1 = x0 + int(box["width"]), y0 + int(box["height"])
            assert int(box["width"]) > 0 and int(box["height"]) > 0, f"Zero-area control {ctrl_id}: {box}"
            assert 0 <= x0 and x1 <= 1280, f"Horizontal clipping on {ctrl_id}: x0={x0}, x1={x1}"
            assert 0 <= y0 and y1 <= 800, f"Vertical clipping on {ctrl_id}: y0={y0}, y1={y1}"
            assert 0 <= int(box["center_x"]) < 1280 and 0 <= int(box["center_y"]) < 800

        cs_home = env.client_state()
        assert cs_home["viewed_table"]["ante_mode"] == "bba"
        home_tid = int(cs_home["viewed_table_id"])
        home_human_seat = cs_home["human_status"]["seat_idx"]
        assert home_tid == cs_home["human_status"]["table_id"]
        other_tid = 1 - home_tid

        def _assert_strict_pomdp(client_state: dict[str, Any], *, expect_hero_here: bool) -> None:
            assert client_state["reveal_all_cards"] is False
            assert "seed" not in str(client_state).lower()
            vt = client_state["viewed_table"]
            seats = vt["seats"]
            is_showdown = (not vt["hand_in_progress"]) and (vt["street"]["name"] == "SHOWDOWN")
            visible_card_seats = [s["seat_idx"] for s in seats if s["hole_cards"] is not None]
            if expect_hero_here and vt["hand_in_progress"]:
                assert visible_card_seats == [home_human_seat]
            else:
                expected_public = [
                    s["seat_idx"]
                    for s in seats
                    if is_showdown and s["in_hand"] and not s["folded"]
                ]
                assert visible_card_seats == expected_public
                folded_or_hidden = [s for s in seats if s["occupied"] and s["seat_idx"] not in expected_public]
                assert len(folded_or_hidden) >= 7
                assert all(s["hole_cards"] is None for s in folded_or_hidden)

        _assert_strict_pomdp(cs_home, expect_hero_here=True)

        # 2. Exercise pixel CLICK on #btn-next-table and #btn-prev-table.
        _, _, term, trunc, info_next_click = _click_control(env, "btn-next-table")
        assert not term and not trunc
        assert info_next_click["state_advanced"] is True
        assert info_next_click["viewed_table_id"] == other_tid
        assert info_next_click["telemetry_counters"]["table_peeks"] >= 1
        _assert_strict_pomdp(env.client_state(), expect_hero_here=False)

        _, _, term, trunc, info_prev_click = _click_control(env, "btn-prev-table")
        assert not term and not trunc
        assert info_prev_click["state_advanced"] is True
        assert info_prev_click["viewed_table_id"] == home_tid
        _assert_strict_pomdp(env.client_state(), expect_hero_here=True)

        # 3. Exercise Option A 'r' (clockwise) and 'q' (counter-clockwise) KEY navigation.
        _, _, term, trunc, info_r = env.step(VisualAction(action_type=VisualActionType.KEY, key="r"))
        assert not term and not trunc
        assert info_r["state_advanced"] is True
        assert info_r["viewed_table_id"] == other_tid
        _assert_strict_pomdp(env.client_state(), expect_hero_here=False)

        _, _, term, trunc, info_q = env.step(VisualAction(action_type=VisualActionType.KEY, key="q"))
        assert not term and not trunc
        assert info_q["state_advanced"] is True
        assert info_q["viewed_table_id"] == home_tid
        _assert_strict_pomdp(env.client_state(), expect_hero_here=True)

        # 4. Complete the tournament round via GUI pixel clicks on Hero's table.
        terminated = False
        truncated = False
        reward = 0.0
        info: dict[str, Any] = {}
        while not terminated and not truncated:
            cur_controls = env.visible_controls()
            if "btn-fold" in cur_controls and not cur_controls["btn-fold"]["disabled"]:
                _, reward, terminated, truncated, info = _click_control(env, "btn-fold")
            else:
                _, reward, terminated, truncated, info = _click_control(env, "btn-check-call")

        assert terminated is True and truncated is False
        assert info["status"] in ("round_complete", "completed")
        assert info["telemetry_counters"]["actions_submitted"] >= 1
        assert info["telemetry_counters"]["table_peeks"] >= 4
        assert reward == pytest.approx(float(info["reward_bb"]))


def test_shot_clock_truncation_and_full_tournament_reward_modes() -> None:
    """Verify shot_clock_remaining_ms observation, max_visual_steps truncation, and full_tournament terminal ROI reward."""
    with PokerGuacVisualEnv(
        server_url=SERVER_URL,
        sandbox_uds_path=SANDBOX_UDS_PATH,
        admin_token=ADMIN_TOKEN,
        game_format="single_table",
        num_players=2,
        shot_clock_sec=20.0,
        max_visual_steps=2,
    ) as short_env:
        obs0 = short_env.reset(seed=11, human_seat=1)
        assert short_env.human_seat == 1
        assert obs0.shot_clock_remaining_ms is not None and 0 < obs0.shot_clock_remaining_ms <= 20_000

        obs1, r1, term1, trunc1, info1 = short_env.step(VisualAction(VisualActionType.MOVE, x=100, y=100))
        assert obs1.step_idx == 1 and info1["step_idx"] == 1
        assert r1 == 0.0 and term1 is False and trunc1 is False

        obs2, r2, term2, trunc2, info2 = short_env.step(VisualAction(VisualActionType.SCREENSHOT))
        assert obs2.step_idx == 2 and info2["step_idx"] == 2
        assert r2 == 0.0 and term2 is False and trunc2 is True

    with PokerGuacVisualEnv(
        server_url=SERVER_URL,
        sandbox_uds_path=SANDBOX_UDS_PATH,
        admin_token=ADMIN_TOKEN,
        game_format="tournament",
        num_players=2,
        starting_stack=300,
        rebuy_max_level=0,
        max_rebuys_per_player=0,
        tournament_episode_mode="full_tournament",
        max_visual_steps=40,
    ) as full_env:
        full_env.reset(seed=99)
        terminated = False
        truncated = False
        reward = 0.0
        info: dict[str, Any] = {}
        while not terminated and not truncated:
            ctrls = full_env.visible_controls()
            if "btn-all-in" in ctrls and not ctrls["btn-all-in"]["disabled"]:
                _, reward, terminated, truncated, info = _click_control(full_env, "btn-all-in")
            elif "btn-check-call" in ctrls and not ctrls["btn-check-call"]["disabled"]:
                _, reward, terminated, truncated, info = _click_control(full_env, "btn-check-call")
            elif "btn-next-hand" in ctrls and not ctrls["btn-next-hand"]["disabled"]:
                _, reward, terminated, truncated, info = _click_control(full_env, "btn-next-hand")
            else:
                break

        assert terminated is True and truncated is False
        assert info["status"] == "completed"
        assert info["finish_place"] in (1, 2)
        assert reward == pytest.approx(float(info["net_profit"]) / 100.0)

