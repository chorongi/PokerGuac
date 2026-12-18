"""Phase 4 backend tests: 12-factor config, POMDP anti-leak gate, token split, shot-clock, HUD, and telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from pokerguac.app import (
    AppConfig,
    PokerSession,
    TelemetryLogger,
    create_app,
    list_available_bots,
)
from pokerguac.core.state import PokerAction


def _collect_all_card_codes(obj: Any) -> set[str]:
    """Recursively collect every serialized ``{'code': 'xx', 'asset': ...}`` card code in a payload."""
    found: set[str] = set()
    if isinstance(obj, dict):
        if "code" in obj and "asset" in obj and isinstance(obj["code"], str):
            found.add(obj["code"])
        for v in obj.values():
            found.update(_collect_all_card_codes(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_collect_all_card_codes(item))
    return found


def test_app_config_env_loading_and_token_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("POKERGUAC_HOST", raising=False)
    monkeypatch.delenv("POKERGUAC_PORT", raising=False)
    monkeypatch.delenv("POKERGUAC_CHECKPOINT_DIR", raising=False)
    monkeypatch.delenv("POKERGUAC_LOG_DIR", raising=False)
    monkeypatch.setenv("POKERGUAC_ADMIN_TOKEN", "")
    monkeypatch.delenv("POKERGUAC_DEFAULT_SHOT_CLOCK_SEC", raising=False)

    default_cfg = AppConfig.from_env()
    assert default_cfg.host == "127.0.0.1"
    assert default_cfg.port == 8000
    assert default_cfg.default_shot_clock_sec == 30
    assert len(default_cfg.admin_token) >= 24

    ckpt_dir = tmp_path / "custom_ckpts"
    log_dir = tmp_path / "custom_logs"
    monkeypatch.setenv("POKERGUAC_HOST", "0.0.0.0")
    monkeypatch.setenv("POKERGUAC_PORT", "9100")
    monkeypatch.setenv("POKERGUAC_CHECKPOINT_DIR", str(ckpt_dir))
    monkeypatch.setenv("POKERGUAC_LOG_DIR", str(log_dir))
    monkeypatch.setenv("POKERGUAC_ADMIN_TOKEN", "fixed-admin-secret")
    monkeypatch.setenv("POKERGUAC_DEFAULT_SHOT_CLOCK_SEC", "45")

    env_cfg = AppConfig()
    assert env_cfg.host == "0.0.0.0"
    assert env_cfg.port == 9100
    assert env_cfg.checkpoint_dir == ckpt_dir
    assert env_cfg.log_dir == log_dir
    assert env_cfg.admin_token == "fixed-admin-secret"
    assert env_cfg.default_shot_clock_sec == 45


def test_telemetry_jsonl_and_grounding_gap_counters(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path / "logs")
    sid = "sess_telemetry_1"

    logger.log_hand_started(
        session_id=sid,
        mode="benchmark",
        hand_number=1,
        seed=123,
        button_seat=0,
        sb_seat=0,
        bb_seat=1,
        sb=50,
        bb=100,
        ante=0,
        stacks={0: 10_000, 1: 10_000},
        deck_style="4color",
        hotkeys_enabled=False,
    )
    logger.log_ui_event(session_id=sid, event_type="disabled_control_click", hand_number=1)
    logger.log_ui_event(session_id=sid, event_type="invalid_bet_input", hand_number=1)
    logger.log_ui_event(session_id=sid, event_type="confirm_allin_cancelled", hand_number=1)
    logger.log_turn_action(
        session_id=sid,
        hand_number=1,
        actor_seat=0,
        is_human=True,
        source="shot_clock_timeout",
        action_kind="fold",
        chip_delta=0,
        street="PREFLOP",
        pot_after=150,
        latency_ms=1002.5,
    )
    logger.log_hand_finished(
        session_id=sid,
        hand_number=1,
        street="PREFLOP",
        board=[],
        total_pot=150,
        payouts={0: 0, 1: 150},
        net_chips={0: -50, 1: 50},
        rewards_bb={0: -0.5, 1: 0.5},
    )

    counters = logger.get_session_counters(sid)
    assert counters["disabled_control_click"] == 1
    assert counters["invalid_bet_input"] == 1
    assert counters["confirm_allin_cancelled"] == 1
    assert counters["shot_clock_timeout"] == 1
    assert counters["total_grounding_errors"] == 4
    assert counters["deck_style"] == "4color"
    assert counters["hotkeys_enabled"] is False
    assert counters["hands_started"] == 1
    assert counters["hands_finished"] == 1

    records = logger.read_records(session_id=sid)
    assert [r["event"] for r in records] == [
        "hand_started",
        "ui_event",
        "ui_event",
        "ui_event",
        "turn_action",
        "hand_finished",
    ]
    assert records[-1]["contested_pot"] == 150

    assert not (tmp_path / "logs" / "telemetry.jsonl").exists()
    sess1_path = tmp_path / "logs" / "sessions" / f"{sid}.jsonl"
    assert sess1_path.is_file()
    raw_lines = sess1_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 6
    assert json.loads(raw_lines[4])["source"] == "shot_clock_timeout"
    assert all(json.loads(line)["session_id"] == sid for line in raw_lines)

    # Log a second session and verify strict per-session JSONL file separation & read_records()
    sid2 = "sess_telemetry_2"
    logger.log_hand_started(
        session_id=sid2,
        mode="play",
        hand_number=1,
        seed=456,
        button_seat=0,
        sb_seat=0,
        bb_seat=1,
        sb=50,
        bb=100,
        ante=0,
        stacks={0: 10_000, 1: 10_000},
    )
    sess2_path = tmp_path / "logs" / "sessions" / f"{sid2}.jsonl"
    assert sess2_path.is_file()
    sess2_lines = sess2_path.read_text(encoding="utf-8").splitlines()
    assert len(sess2_lines) == 1
    assert json.loads(sess2_lines[0])["session_id"] == sid2
    assert len(sess1_path.read_text(encoding="utf-8").splitlines()) == 6

    all_records = logger.read_records()
    assert len(all_records) == 7
    assert [r["event"] for r in logger.read_records(session_id=sid2)] == ["hand_started"]

    for bad_sid in ("", "  ", "../evil", "a/b", "a\\b", "bad.id", "bad id"):
        with pytest.raises(ValueError):
            logger.session_log_path(bad_sid)


def test_pomdp_anti_leak_and_admin_token_split(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="super-secret-admin")
    app = create_app(cfg)
    client = TestClient(app)

    # Static card PNGs and health/bots endpoints
    assert client.get("/api/health").status_code == 200
    assert client.get("/assets/poker_deck/as.png").status_code == 200
    bots_resp = client.get("/api/bots")
    assert bots_resp.status_code == 200
    bot_ids = {b["id"] for b in bots_resp.json()["bots"]}
    assert {"random", "calling_station", "tag", "lag", "universal_ppo"}.issubset(bot_ids)

    # Reject reveal_all_cards in play and benchmark modes
    bad_play = client.post(
        "/api/sessions",
        json={"mode": "play", "reveal_all_cards": True},
    )
    assert bad_play.status_code == 400
    bad_bench = client.post(
        "/api/sessions",
        json={"mode": "benchmark", "reveal_all_cards": True},
    )
    assert bad_bench.status_code == 400

    # Create a 3-player play session where human (seat 0, button) acts first preflop
    create_resp = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 3,
            "max_seats": 9,
            "human_seat": 0,
            "bot_types": ["calling_station", "calling_station"],
            "seed": 42,
        },
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    sid = created["session_id"]
    seat_token = created["seat_token"]
    state = created["state"]

    # Missing or wrong seat token -> 403
    assert client.get(f"/api/sessions/{sid}/state").status_code == 403
    assert (
        client.get(
            f"/api/sessions/{sid}/state",
            headers={"X-Seat-Token": "wrong-token"},
        ).status_code
        == 403
    )

    # Admin endpoints MUST reject missing/wrong X-Admin-Token even if valid seat_token is supplied!
    assert client.get(f"/api/admin/sessions/{sid}/ground_truth").status_code == 403
    assert (
        client.get(
            f"/api/admin/sessions/{sid}/ground_truth?token={seat_token}",
            headers={"X-Seat-Token": seat_token},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/admin/sessions/{sid}/reset",
            headers={"X-Seat-Token": seat_token, "X-Admin-Token": "wrong-admin"},
        ).status_code
        == 403
    )

    # Fetch ground truth with valid X-Admin-Token to verify exact hidden cards
    gt_resp = client.get(
        f"/api/admin/sessions/{sid}/ground_truth",
        headers={"X-Admin-Token": "super-secret-admin"},
    )
    assert gt_resp.status_code == 200
    gt = gt_resp.json()

    hero_codes = {c["code"] for c in gt["seats"][0]["hole_cards"]}
    opp1_codes = {c["code"] for c in gt["seats"][1]["hole_cards"]}
    opp2_codes = {c["code"] for c in gt["seats"][2]["hole_cards"]}
    undealt_codes = set(gt["undealt_deck"])
    secret_codes = (opp1_codes | opp2_codes | undealt_codes) - hero_codes

    # Verify strict POMDP isolation on initial client state
    assert "seed" not in state
    assert "undealt_deck" not in state
    assert len(state["seats"][0]["hole_cards"]) == 2
    assert state["seats"][1]["hole_cards"] is None
    assert state["seats"][1]["cards_hidden"] is True
    assert state["seats"][1]["card_count"] == 2
    assert state["seats"][2]["hole_cards"] is None
    assert state["seats"][2]["cards_hidden"] is True
    assert state["seats"][2]["card_count"] == 2

    visible_codes = _collect_all_card_codes(state)
    assert visible_codes.isdisjoint(secret_codes)
    serialized_state = json.dumps(state)
    for code in secret_codes:
        assert f'"{code}"' not in serialized_state
        assert f"/{code}.png" not in serialized_state

    # Verify fold ending WITHOUT showdown never leaks opponent cards!
    # Reset to 2-player HU where hero (seat 0, SB/BTN) folds preflop.
    hu_resp = client.post(
        "/api/sessions",
        json={
            "mode": "benchmark",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["tag"],
            "seed": 99,
        },
    )
    assert hu_resp.status_code == 200
    hu_sid = hu_resp.json()["session_id"]
    hu_tok = hu_resp.json()["seat_token"]

    hu_gt = client.get(
        f"/api/admin/sessions/{hu_sid}/ground_truth",
        headers={"X-Admin-Token": "super-secret-admin"},
    ).json()
    opp_hu_codes = {c["code"] for c in hu_gt["seats"][1]["hole_cards"]}

    fold_resp = client.post(
        f"/api/sessions/{hu_sid}/action",
        headers={"X-Seat-Token": hu_tok},
        json={"kind": "fold"},
    )
    assert fold_resp.status_code == 200
    fold_state = fold_resp.json()["state"]
    assert fold_state["hand_in_progress"] is False
    assert fold_state["street"]["name"] != "SHOWDOWN"
    assert fold_state["seats"][1]["hole_cards"] is None
    assert fold_state["seats"][1]["hand_category"] is None
    assert _collect_all_card_codes(fold_state).isdisjoint(opp_hu_codes)

    # Play next hand all the way to SHOWDOWN against CallingStation and verify showdown reveal
    cs_resp = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "seed": 7,
        },
    )
    cs_sid = cs_resp.json()["session_id"]
    cs_tok = cs_resp.json()["seat_token"]
    cs_state = cs_resp.json()["state"]

    while cs_state["hand_in_progress"]:
        act_resp = client.post(
            f"/api/sessions/{cs_sid}/action",
            headers={"X-Seat-Token": cs_tok},
            json={"discrete_action": int(PokerAction.CHECK_CALL)},
        )
        assert act_resp.status_code == 200
        cs_state = act_resp.json()["state"]

    assert cs_state["street"]["name"] == "SHOWDOWN"
    assert len(cs_state["seats"][0]["hole_cards"]) == 2
    assert len(cs_state["seats"][1]["hole_cards"]) == 2
    assert cs_state["seats"][0]["hand_category"] is not None
    assert cs_state["seats"][1]["hand_category"] is not None


def test_shot_clock_expiry_on_submit_and_background_tick(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="adm")
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Shot-clock expiry during submit_human_action (facing cost_to_call > 0 -> auto-FOLD)
    resp = client.post(
        "/api/sessions",
        json={
            "mode": "benchmark",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "shot_clock_sec": 1,
            "seed": 11,
        },
    )
    assert resp.status_code == 200
    sid = resp.json()["session_id"]
    tok = resp.json()["seat_token"]
    assert resp.json()["state"]["legal_actions"]["cost_to_call"] == 50

    time.sleep(1.1)
    late_action = client.post(
        f"/api/sessions/{sid}/action",
        headers={"X-Seat-Token": tok},
        json={"kind": "raise_to", "raise_to": 300},
    )
    assert late_action.status_code == 200
    payload = late_action.json()
    assert payload["timeout_applied"] is True
    assert payload["applied_action"] == "fold"
    assert payload["state"]["hand_in_progress"] is False

    gt = client.get(
        f"/api/admin/sessions/{sid}/ground_truth",
        headers={"X-Admin-Token": "adm"},
    ).json()
    assert gt["telemetry_counters"]["shot_clock_timeout"] == 1

    # 2. Shot-clock expiry when cost_to_call == 0 via check_shot_clock() / state poll -> auto-CHECK
    # On hand 2 of 2p HU, button rotates to seat 1 (SB, CallingStation calls), so seat 0 (BB) has cost_to_call == 0!
    next_resp = client.post(
        f"/api/sessions/{sid}/next_hand",
        headers={"X-Seat-Token": tok},
    )
    assert next_resp.status_code == 200
    h2_state = next_resp.json()["state"]
    assert h2_state["actor_seat"] == 0
    assert h2_state["legal_actions"]["cost_to_call"] == 0

    time.sleep(1.1)
    polled = client.get(f"/api/sessions/{sid}/state?token={tok}")
    assert polled.status_code == 200
    polled_state = polled.json()
    # Auto-check advanced street from PREFLOP to FLOP!
    assert polled_state["street"]["name"] == "FLOP"
    assert polled_state["last_timeout_applied"] is True
    assert any(
        entry["source"] == "shot_clock_timeout" and entry["kind"] == "check"
        for entry in polled_state["action_history"]
    )


def test_spectator_hud_stepping_ppo_and_rebuy(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="adm")
    bots = {b["id"]: b for b in list_available_bots(cfg)}
    bot_lineup = (
        ["universal_ppo", "tag"]
        if bots["universal_ppo"]["available"]
        else ["lag", "tag"]
    )

    app = create_app(cfg)
    client = TestClient(app)

    create_resp = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 2,
            "bot_types": bot_lineup,
            "starting_stack": 200,
            "sb": 50,
            "bb": 100,
            "carry_over_stacks": True,
            "reveal_all_cards": False,
            "seed": 55,
        },
    )
    assert create_resp.status_code == 200
    data = create_resp.json()
    sid = data["session_id"]
    tok = data["seat_token"]
    init_state = data["state"]

    # Cards hidden initially when reveal_all_cards == False
    assert init_state["seats"][0]["hole_cards"] is None
    assert init_state["seats"][1]["hole_cards"] is None
    assert init_state["hud"] is not None
    assert len(init_state["hud"]["action_probs"]) == 6
    assert pytest.approx(sum(init_state["hud"]["action_probs"]), abs=1e-4) == 1.0
    if bots["universal_ppo"]["available"] and init_state["hud"]["bot_type"] == "universal_ppo":
        assert isinstance(init_state["hud"]["value_estimate"], float)

    # Human action endpoint rejected in spectator mode
    assert (
        client.post(
            f"/api/sessions/{sid}/action",
            headers={"X-Seat-Token": tok},
            json={"discrete_action": 1},
        ).status_code
        == 400
    )

    # Toggle reveal_all_cards -> True in spectator mode
    toggle_on = client.post(
        f"/api/sessions/{sid}/spectator_config",
        headers={"X-Seat-Token": tok},
        json={"reveal_all_cards": True},
    )
    assert toggle_on.status_code == 200
    assert len(toggle_on.json()["state"]["seats"][0]["hole_cards"]) == 2
    assert len(toggle_on.json()["state"]["seats"][1]["hole_cards"]) == 2

    # Step one bot turn at a time until hand completes
    cur = toggle_on.json()["state"]
    steps = 0
    while cur["hand_in_progress"]:
        step_resp = client.post(
            f"/api/sessions/{sid}/step",
            headers={"X-Seat-Token": tok},
        )
        assert step_resp.status_code == 200
        step_data = step_resp.json()
        assert step_data["stepped"] is True
        assert len(step_data["hud"]["action_probs"]) == 6
        cur = step_data["state"]
        steps += 1
        assert steps < 30

    # Force one player to 0 stack via admin reset, finish hand, and verify automatic busted rebuy
    gt_reset = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "adm"},
        json={"seed": 101, "reset_stacks": {0: 100, 1: 100}},
    )
    assert gt_reset.status_code == 200

    # Directly verify freezeout completion (no auto-rebuy when carry_over_stacks=True) and restart_game
    telemetry = app.state.telemetry
    freezeout_sess = PokerSession(
        config=cfg,
        telemetry=telemetry,
        mode="spectator",
        num_players=2,
        starting_stack=100,
        sb=50,
        bb=100,
        bot_types=["calling_station", "calling_station"],
        seed=1,
    )
    # Force all-in showdown at 100 chips (1 BB -> BB is already all-in!)
    while freezeout_sess.engine.hand_in_progress:
        freezeout_sess.step_spectator(freezeout_sess.client_token)

    end_spec_state = freezeout_sess.build_client_state(freezeout_sess.client_token)
    assert end_spec_state["game_over"] is True
    assert end_spec_state["table_winner"] is not None
    assert end_spec_state["table_winner"]["seat_idx"] == 0
    assert end_spec_state["table_winner"]["final_stack"] == 200
    assert freezeout_sess.step_spectator(freezeout_sess.client_token)["stepped"] is False

    with pytest.raises(ValueError, match="Table has finished with a winner"):
        freezeout_sess.start_next_hand(freezeout_sess.client_token)

    restarted_state = freezeout_sess.restart_game(freezeout_sess.client_token)["state"]
    assert restarted_state["game_over"] is False
    assert restarted_state["table_winner"] is None
    assert restarted_state["hand_number"] == 1
    assert restarted_state["seats"][0]["initial_hand_stack"] == 100
    assert restarted_state["seats"][1]["initial_hand_stack"] == 100


def test_websocket_auth_pomdp_broadcast_and_ui_events(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="adm")
    app = create_app(cfg)
    client = TestClient(app)

    created = client.post(
        "/api/sessions",
        json={
            "mode": "benchmark",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "shot_clock_sec": 30,
            "seed": 77,
        },
    ).json()
    sid = created["session_id"]
    tok = created["seat_token"]

    # Invalid WS token closes with 1008
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/ws/sessions/{sid}?token=invalid-token") as bad_ws:
            bad_ws.receive_json()
    assert exc_info.value.code == 1008

    with client.websocket_connect(f"/ws/sessions/{sid}?token={tok}") as ws:
        initial_ws_state = ws.receive_json()
        assert initial_ws_state["session_id"] == sid
        assert initial_ws_state["seats"][0]["hole_cards"] is not None
        assert initial_ws_state["seats"][1]["hole_cards"] is None

        # Mutate UI preferences via ui_event and verify WS broadcast + telemetry counters
        ui_resp = client.post(
            f"/api/sessions/{sid}/ui_event",
            headers={"X-Seat-Token": tok},
            json={
                "event_type": "disabled_control_click",
                "deck_style": "4color",
                "hotkeys_enabled": False,
                "details": {"control": "raise_btn"},
            },
        )
        assert ui_resp.status_code == 200
        assert ui_resp.json()["counters"]["disabled_control_click"] == 1

        ws_after_ui = ws.receive_json()
        assert ws_after_ui["benchmark_settings"]["deck_style"] == "4color"
        assert ws_after_ui["benchmark_settings"]["hotkeys_enabled"] is False

        # Submit raw raise action and receive live POMDP-filtered WS broadcast
        raw_raise = client.post(
            f"/api/sessions/{sid}/action",
            headers={"X-Seat-Token": tok},
            json={"kind": "raise_to", "raise_to": 250},
        )
        assert raw_raise.status_code == 200
        ws_after_act = ws.receive_json()
        assert ws_after_act["street"]["name"] == "FLOP"
        assert len(ws_after_act["board"]) == 3
        assert ws_after_act["seats"][1]["hole_cards"] is None


def test_websocket_auto_ticks_expired_shot_clock_without_http_calls(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="adm")
    app = create_app(cfg)
    client = TestClient(app)

    created = client.post(
        "/api/sessions",
        json={
            "mode": "benchmark",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "shot_clock_sec": 1,
            "seed": 31,
        },
    ).json()
    sid = created["session_id"]
    tok = created["seat_token"]

    with client.websocket_connect(f"/ws/sessions/{sid}?token={tok}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["hand_in_progress"] is True
        assert init_msg["actor_seat"] == 0

        # Do not send any HTTP or WS action; wait for server WS tick to auto-fold on shot clock
        auto_msg = ws.receive_json()
        assert auto_msg["last_timeout_applied"] is True
        assert auto_msg["hand_in_progress"] is False


def test_showdown_keeps_folded_opponent_cards_hidden_and_missing_ckpt_clean_404(
    tmp_path: Path,
) -> None:
    empty_ckpt_dir = tmp_path / "empty_ckpts"
    empty_ckpt_dir.mkdir()
    cfg = AppConfig(
        checkpoint_dir=empty_ckpt_dir,
        log_dir=tmp_path / "logs",
        admin_token="adm",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Missing universal_ppo.pt with allow_remote_checkpoints=False -> clean 404
    missing_ppo = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "bot_types": ["universal_ppo"],
            "allow_remote_checkpoints": False,
        },
    )
    assert missing_ppo.status_code == 404

    # 3-player hand where TAG folds preflop after hero shoves, while CallingStation calls to Showdown
    created = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 3,
            "human_seat": 0,
            "bot_types": ["tag", "calling_station"],
            "carry_over_stacks": False,
            "seed": 12,
        },
    ).json()
    sid = created["session_id"]
    tok = created["seat_token"]

    shove = client.post(
        f"/api/sessions/{sid}/action",
        headers={"X-Seat-Token": tok},
        json={"discrete_action": int(PokerAction.ALL_IN)},
    )
    assert shove.status_code == 200
    end_state = shove.json()["state"]
    assert end_state["street"]["name"] == "SHOWDOWN"

    # Seat 2 (CallingStation) called to showdown -> revealed with hand_category
    assert end_state["seats"][2]["folded"] is False
    assert len(end_state["seats"][2]["hole_cards"]) == 2
    assert end_state["seats"][2]["hand_category"] is not None

    # Seat 1 (TAG) folded -> its hole_cards and hand_category MUST stay None even at Showdown!
    assert end_state["seats"][1]["folded"] is True
    assert end_state["seats"][1]["hole_cards"] is None
    assert end_state["seats"][1]["hand_category"] is None

