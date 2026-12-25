"""Phase 4 integration, offline container-readiness, security, and 50-hand POMDP anti-leak tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from pokerguac.agents.network import NeuralPolicyAgent
from pokerguac.agents.registry import DEFAULT_CHECKPOINT_NAME
from pokerguac.app import (
    AppConfig,
    create_app,
    list_available_bots,
)
from pokerguac.app.config import write_admin_token_file
from pokerguac.app.server import STATIC_DIR
from pokerguac.core.cards import card_from_str, card_to_pretty, cards_from_str
from pokerguac.core.state import PokerAction, RawAction

_FORBIDDEN_EXTERNAL_RE = re.compile(
    r"(?:https?://|localhost|127\.0\.0\.1)",
    re.IGNORECASE,
)


def _collect_all_card_codes(obj: Any) -> set[str]:
    """Recursively collect every serialized card ``code`` field in a JSON payload."""
    found: set[str] = set()
    if isinstance(obj, dict):
        if "code" in obj and "asset" in obj and isinstance(obj["code"], str):
            found.add(obj["code"])
        for val in obj.values():
            found.update(_collect_all_card_codes(val))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_collect_all_card_codes(item))
    return found


def _assert_no_pomdp_leak(
    raw_text: str,
    client_state: dict[str, Any],
    ground_truth: dict[str, Any],
    *,
    hero_seat: int = 0,
) -> None:
    """Verify exact hero/board fidelity and zero leakage of opponent/undealt cards."""
    assert "undealt_deck" not in client_state
    assert "seed" not in client_state
    assert '"undealt_deck"' not in raw_text

    assert client_state["board"] == ground_truth["board"]

    gt_hero_cards = ground_truth["seats"][hero_seat]["hole_cards"]
    assert client_state["seats"][hero_seat]["hole_cards"] == gt_hero_cards

    is_showdown = (
        not ground_truth["hand_in_progress"]
        and ground_truth["street"]["name"] == "SHOWDOWN"
    )

    secret_codes: set[str] = set(ground_truth["undealt_deck"])
    secret_pretty: set[str] = {
        card_to_pretty(card_from_str(c)) for c in ground_truth["undealt_deck"]
    }

    for gt_seat in ground_truth["seats"]:
        idx = gt_seat["seat_idx"]
        if idx == hero_seat:
            continue
        client_seat = client_state["seats"][idx]
        revealed_at_showdown = (
            is_showdown and gt_seat["in_hand"] and not gt_seat["folded"]
        )
        if revealed_at_showdown:
            assert client_seat["hole_cards"] == gt_seat["hole_cards"]
            assert client_seat["cards_hidden"] is False
            assert client_seat["hand_category"] is not None
        else:
            assert client_seat["hole_cards"] is None
            assert client_seat["hand_category"] is None
            if gt_seat["hole_cards"] is not None:
                for card_obj in gt_seat["hole_cards"]:
                    secret_codes.add(card_obj["code"])
                    secret_pretty.add(card_obj["pretty"])

    # Remove any cards legitimately visible to the client (hero + board + showdown winners)
    visible_codes = _collect_all_card_codes(client_state)
    assert visible_codes.isdisjoint(secret_codes)

    for code in secret_codes:
        assert f'"{code}"' not in raw_text
        assert f"/{code}.png" not in raw_text
    for pretty in secret_pretty:
        assert pretty not in raw_text


def test_static_assets_and_offline_container_readiness_gate(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="offline-gate-admin")
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Core HTML, CSS, JS, bundled fonts, and card deck PNGs all serve 200 OK
    font_files = sorted((STATIC_DIR / "fonts").glob("*.ttf"))
    assert len(font_files) >= 1, "Expected bundled .ttf fonts under pokerguac/app/static/fonts/"

    required_paths = [
        "/",
        "/static/styles.css",
        "/static/app.js",
        *[f"/static/fonts/{f.name}" for f in font_files],
        "/assets/poker_deck/as.png",
        "/assets/poker_deck/back.png",
    ]
    for path in required_paths:
        resp = client.get(path)
        assert resp.status_code == 200, f"Expected 200 OK for {path}, got {resp.status_code}"
        assert len(resp.content) > 0, f"Expected non-empty body for {path}"

    index_html = client.get("/").text
    assert 'data-testid="app-shell"' in index_html
    assert 'data-testid="bet-slider"' in index_html
    assert 'data-testid="bet-input"' in index_html
    assert 'data-testid="bot-policy-hud"' in index_html
    assert 'data-testid="winner-modal"' in index_html
    assert 'data-testid="btn-download-history"' in index_html
    assert 'data-testid="btn-refresh-game"' in index_html

    # 2. Scan all static files for external CDN links or hardcoded localhost/127.0.0.1 URLs
    text_suffixes = {".html", ".css", ".js", ".svg", ".json", ".txt"}
    scanned_files = 0
    for file_path in sorted(STATIC_DIR.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() in text_suffixes:
            scanned_files += 1
            text = file_path.read_text(encoding="utf-8")
            match = _FORBIDDEN_EXTERNAL_RE.search(text)
            assert match is None, (
                f"Forbidden external/localhost reference {match.group(0)!r} found in {file_path}"
            )

    assert scanned_files >= 3


def test_pomdp_anti_leak_50_hand_fuzz_across_2p_6p_9p_http_and_ws(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="fuzz-admin-token")
    app = create_app(cfg)
    client = TestClient(app)

    table_plan: tuple[tuple[int, int], ...] = (
        (2, 17),
        (6, 17),
        (9, 16),
    )
    total_hands = sum(cnt for _, cnt in table_plan)
    assert total_hands == 50

    saw_fold_end = False
    saw_showdown = False
    saw_postflop = False
    checked_hands = 0

    for num_players, num_hands in table_plan:
        create_resp = client.post(
            "/api/sessions",
            json={
                "mode": "play",
                "num_players": num_players,
                "max_seats": 9,
                "human_seat": 0,
                "bot_types": ["calling_station", "tag", "lag", "calling_station"],
                "starting_stack": 10_000,
                "sb": 50,
                "bb": 100,
                "seed": 1000 + num_players,
            },
        )
        assert create_resp.status_code == 200
        created = create_resp.json()
        sid = created["session_id"]
        seat_token = created["seat_token"]

        with client.websocket_connect(f"/ws/sessions/{sid}?token={seat_token}") as ws:
            init_ws_text = ws.receive_text()
            init_ws_state = json.loads(init_ws_text)
            assert init_ws_state["session_id"] == sid

            last_state: dict[str, Any] = init_ws_state
            for hand_idx in range(num_hands):
                if hand_idx > 0:
                    advance_endpoint = (
                        f"/api/sessions/{sid}/restart"
                        if last_state.get("game_over")
                        else f"/api/sessions/{sid}/next_hand"
                    )
                    nh_resp = client.post(
                        advance_endpoint,
                        headers={"X-Seat-Token": seat_token},
                    )
                    assert nh_resp.status_code == 200

                steps = 0
                while True:
                    state_resp = client.get(
                        f"/api/sessions/{sid}/state",
                        headers={"X-Seat-Token": seat_token},
                    )
                    assert state_resp.status_code == 200
                    http_raw = state_resp.text
                    http_state = state_resp.json()
                    last_state = http_state

                    ws.send_json({"type": "sync"})
                    ws_raw = ws.receive_text()
                    ws_state = json.loads(ws_raw)
                    # Drain any trailing broadcast until synced to current state_version
                    while ws_state["state_version"] < http_state["state_version"]:
                        ws_raw = ws.receive_text()
                        ws_state = json.loads(ws_raw)

                    gt_resp = client.get(
                        f"/api/admin/sessions/{sid}/ground_truth",
                        headers={"X-Admin-Token": "fuzz-admin-token"},
                    )
                    assert gt_resp.status_code == 200
                    gt = gt_resp.json()

                    _assert_no_pomdp_leak(http_raw, http_state, gt, hero_seat=0)
                    _assert_no_pomdp_leak(ws_raw, ws_state, gt, hero_seat=0)

                    if http_state["street"]["name"] in ("FLOP", "TURN", "RIVER"):
                        saw_postflop = True

                    if not http_state["hand_in_progress"]:
                        if http_state["street"]["name"] == "SHOWDOWN":
                            saw_showdown = True
                        else:
                            saw_fold_end = True
                        break

                    legal = http_state["legal_actions"]
                    assert legal is not None

                    # Alternate strategies across hands to hit folds, check/calls, raises, and shoves
                    strategy = hand_idx % 4
                    if strategy == 0 and legal["can_fold"]:
                        payload: dict[str, Any] = {"discrete_action": int(PokerAction.FOLD)}
                    elif strategy == 1 and legal["can_raise_open"] and steps == 0:
                        target = min(legal["max_raise_to"], legal["min_raise_to"] + 100)
                        payload = {"kind": "raise_to", "raise_to": target}
                    elif strategy == 2 and legal["action_mask"][int(PokerAction.ALL_IN)]:
                        payload = {"discrete_action": int(PokerAction.ALL_IN)}
                    else:
                        payload = {"discrete_action": int(PokerAction.CHECK_CALL)}

                    act_resp = client.post(
                        f"/api/sessions/{sid}/action",
                        headers={"X-Seat-Token": seat_token},
                        json=payload,
                    )
                    assert act_resp.status_code == 200
                    steps += 1
                    assert steps < 40

                checked_hands += 1

    assert checked_hands == 50
    assert saw_fold_end, "Fuzz test should exercise fold-ended non-showdown hands"
    assert saw_showdown, "Fuzz test should exercise Showdown card reveals"
    assert saw_postflop, "Fuzz test should exercise postflop streets"


def test_capability_token_separation_gate(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="admin-cap-secret")
    app = create_app(cfg)
    client = TestClient(app)

    created = client.post(
        "/api/sessions",
        json={"mode": "play", "num_players": 2, "human_seat": 0, "seed": 21},
    ).json()
    sid = created["session_id"]
    seat_token = created["seat_token"]

    # Admin endpoints without X-Admin-Token -> 403
    assert client.get(f"/api/admin/sessions/{sid}/ground_truth").status_code == 403
    assert client.post(f"/api/admin/sessions/{sid}/reset", json={"seed": 1}).status_code == 403

    # Admin endpoints with seat_token masquerading as X-Admin-Token -> 403
    assert (
        client.get(
            f"/api/admin/sessions/{sid}/ground_truth",
            headers={"X-Admin-Token": seat_token},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/admin/sessions/{sid}/reset",
            headers={"X-Admin-Token": seat_token},
            json={"seed": 1},
        ).status_code
        == 403
    )

    # Seat endpoints with missing or invalid seat_token -> 401/403
    for invalid_headers in ({}, {"X-Seat-Token": "invalid-seat-token"}, {"X-Seat-Token": "admin-cap-secret"}):
        assert client.get(f"/api/sessions/{sid}/state", headers=invalid_headers).status_code in (401, 403)
        assert (
            client.post(
                f"/api/sessions/{sid}/action",
                headers=invalid_headers,
                json={"discrete_action": int(PokerAction.CHECK_CALL)},
            ).status_code
            in (401, 403)
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/next_hand",
                headers=invalid_headers,
            ).status_code
            in (401, 403)
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/ui_event",
                headers=invalid_headers,
                json={"event_type": "disabled_control_click"},
            ).status_code
            in (401, 403)
        )

    # Admin endpoints succeed exclusively with the valid admin_token
    assert (
        client.get(
            f"/api/admin/sessions/{sid}/ground_truth",
            headers={"X-Admin-Token": "admin-cap-secret"},
        ).status_code
        == 200
    )


def test_play_mode_multi_hand_discrete_and_raw_actions(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="play-admin")
    bots = {b["id"]: b for b in list_available_bots(cfg)}
    bot_lineup = (
        ["universal_ppo", "tag", "lag", "calling_station"]
        if bots["universal_ppo"]["available"]
        else ["tag", "lag", "calling_station", "random"]
    )

    app = create_app(cfg)
    client = TestClient(app)

    create_resp = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 6,
            "max_seats": 9,
            "human_seat": 0,
            "bot_types": bot_lineup,
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "seed": 314,
        },
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    sid = created["session_id"]
    tok = created["seat_token"]
    state = created["state"]
    assert state["hand_number"] == 1
    assert state["mode"] == "play"

    # Hand 1: submit an invalid out-of-bounds RawAction raise_to (400), then valid raise_to + finish
    used_raw_raise = False
    tested_invalid_raw = False
    while state["hand_in_progress"]:
        legal = state["legal_actions"]
        assert legal is not None
        if not tested_invalid_raw and legal["can_raise_open"]:
            bad_resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"kind": "raise_to", "raise_to": legal["max_raise_to"] + 500},
            )
            assert bad_resp.status_code == 400
            tested_invalid_raw = True
        if not used_raw_raise and legal["can_raise_open"]:
            target = min(legal["max_raise_to"], legal["min_raise_to"] + 50)
            resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"kind": "raise_to", "raise_to": target},
            )
            used_raw_raise = True
        else:
            resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"discrete_action": int(PokerAction.CHECK_CALL)},
            )
        assert resp.status_code == 200
        state = resp.json()["state"]

    assert used_raw_raise, "Expected human seat to exercise RawAction raise_to in Hand 1"
    assert state["hand_over"] is True
    assert sum(s["stack"] for s in state["seats"] if s["occupied"]) == 60_000

    # Hand 2 via next_hand + raw_action nested payload + discrete bet/check_call
    nh_resp = client.post(f"/api/sessions/{sid}/next_hand", headers={"X-Seat-Token": tok})
    assert nh_resp.status_code == 200
    state = nh_resp.json()["state"]
    assert state["hand_number"] == 2

    used_nested_raw = False
    while state["hand_in_progress"]:
        legal = state["legal_actions"]
        assert legal is not None
        if not used_nested_raw and legal["can_raise_open"]:
            target = min(legal["max_raise_to"], legal["min_raise_to"] + 150)
            resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"raw_action": {"kind": "raise_to", "raise_to": target}},
            )
            used_nested_raw = True
        elif legal["action_mask"][int(PokerAction.BET_75_POT)]:
            resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"discrete_action": int(PokerAction.BET_75_POT)},
            )
        else:
            resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"discrete_action": int(PokerAction.CHECK_CALL)},
            )
        assert resp.status_code == 200
        state = resp.json()["state"]

    assert state["hand_over"] is True
    assert sum(s["stack"] for s in state["seats"] if s["occupied"]) == 60_000


def test_spectator_mode_hud_and_reveal_toggle(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="spec-admin")
    bots = {b["id"]: b for b in list_available_bots(cfg)}
    has_ppo = bots["universal_ppo"]["available"]
    lineup = ["universal_ppo", "tag"] if has_ppo else ["tag", "lag"]

    app = create_app(cfg)
    client = TestClient(app)

    resp = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 2,
            "bot_types": lineup,
            "reveal_all_cards": False,
            "seed": 88,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    sid = data["session_id"]
    tok = data["seat_token"]
    assert data["spectator_token"] == tok

    init_state = data["state"]
    assert init_state["reveal_all_cards"] is False
    assert init_state["seats"][0]["hole_cards"] is None
    assert init_state["seats"][1]["hole_cards"] is None

    # Toggle reveal_all_cards ON -> both seats become visible
    rev_on = client.post(
        f"/api/sessions/{sid}/spectator_config",
        headers={"X-Seat-Token": tok},
        json={"reveal_all_cards": True},
    )
    assert rev_on.status_code == 200
    rev_state = rev_on.json()["state"]
    assert rev_state["reveal_all_cards"] is True
    assert len(rev_state["seats"][0]["hole_cards"]) == 2
    assert len(rev_state["seats"][1]["hole_cards"]) == 2

    # Toggle reveal_all_cards OFF -> cards re-masked while hand in progress
    rev_off = client.post(
        f"/api/sessions/{sid}/spectator_config",
        headers={"X-Seat-Token": tok},
        json={"reveal_all_cards": False},
    )
    assert rev_off.status_code == 200
    assert rev_off.json()["state"]["seats"][0]["hole_cards"] is None
    assert rev_off.json()["state"]["seats"][1]["hole_cards"] is None

    # Step through the entire hand checking live HUD action_probs & neural value_estimate
    saw_neural_value = False
    cur_state = rev_off.json()["state"]
    steps = 0
    while cur_state["hand_in_progress"]:
        step_resp = client.post(
            f"/api/sessions/{sid}/step",
            headers={"X-Seat-Token": tok},
        )
        assert step_resp.status_code == 200
        step_body = step_resp.json()
        assert step_body["stepped"] is True
        hud = step_body["hud"]
        assert hud is not None
        assert len(hud["action_probs"]) == 6
        assert pytest.approx(sum(hud["action_probs"]), abs=1e-4) == 1.0
        if has_ppo and hud["bot_type"] == "universal_ppo":
            assert isinstance(hud["value_estimate"], float)
            saw_neural_value = True
        cur_state = step_body["state"]
        steps += 1
        assert steps < 40

    if has_ppo:
        assert saw_neural_value, "Expected at least one Universal PPO turn with float value_estimate"


def test_benchmark_deterministic_reset_shot_clock_and_jsonl_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    log_dir = tmp_path / "bench_logs"
    monkeypatch.setenv("POKERGUAC_LOG_DIR", str(log_dir))
    monkeypatch.setenv("POKERGUAC_ADMIN_TOKEN", "bench-admin-secret")

    app = create_app()
    client = TestClient(app)

    create_resp = client.post(
        "/api/sessions",
        json={
            "mode": "benchmark",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "shot_clock_sec": 1,
            "deck_style": "2color",
            "hotkeys_enabled": True,
            "seed": 777,
        },
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    sid = created["session_id"]
    tok = created["seat_token"]
    assert created["state"]["benchmark_settings"]["viewport"] == "1280x800"

    # 1. Deterministic admin reset(seed=12345) produces identical deals
    reset1 = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "bench-admin-secret"},
        json={"seed": 12345, "reset_stacks": 10_000, "button_seat": 0, "reset_telemetry_counters": True},
    )
    assert reset1.status_code == 200
    gt1 = reset1.json()

    reset2 = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "bench-admin-secret"},
        json={"seed": 12345, "reset_stacks": 10_000, "button_seat": 0, "reset_telemetry_counters": True},
    )
    assert reset2.status_code == 200
    gt2 = reset2.json()

    assert gt1["seats"][0]["hole_cards"] == gt2["seats"][0]["hole_cards"]
    assert gt1["seats"][1]["hole_cards"] == gt2["seats"][1]["hole_cards"]
    assert gt1["undealt_deck"] == gt2["undealt_deck"]

    # 2. UI events update grounding-gap counters
    for evt_payload in (
        {"event_type": "disabled_control_click", "details": {"control": "btn-bet-33"}},
        {"event_type": "invalid_bet_input", "details": {"raw_value": "999999"}},
        {"event_type": "confirm_allin_cancelled", "details": {"payload": {"discrete_action": 5}}},
        {"event_type": "deck_style", "deck_style": "4color"},
        {"event_type": "hotkeys_enabled", "hotkeys_enabled": False},
    ):
        ui_resp = client.post(
            f"/api/sessions/{sid}/ui_event",
            headers={"X-Seat-Token": tok},
            json=evt_payload,
        )
        assert ui_resp.status_code == 200

    # 3. Shot-clock expiry auto-folds when cost_to_call > 0 (Seat 0 is SB/BTN on hand with button_seat=0)
    time.sleep(1.15)
    poll1 = client.get(f"/api/sessions/{sid}/state", headers={"X-Seat-Token": tok})
    assert poll1.status_code == 200
    s1 = poll1.json()
    assert s1["last_timeout_applied"] is True
    assert s1["hand_in_progress"] is False
    assert any(
        e["source"] == "shot_clock_timeout" and e["kind"] == "fold"
        for e in s1["action_history"]
    )

    # 4. Next hand: button rotates to Seat 1 (CallingStation calls -> Seat 0 BB faces cost_to_call == 0)
    # Shot-clock expiry auto-checks to FLOP!
    nh = client.post(f"/api/sessions/{sid}/next_hand", headers={"X-Seat-Token": tok})
    assert nh.status_code == 200
    assert nh.json()["state"]["legal_actions"]["cost_to_call"] == 0

    time.sleep(1.15)
    poll2 = client.get(f"/api/sessions/{sid}/state", headers={"X-Seat-Token": tok})
    assert poll2.status_code == 200
    s2 = poll2.json()
    assert s2["last_timeout_applied"] is True
    assert s2["street"]["name"] == "FLOP"
    assert any(
        e["source"] == "shot_clock_timeout" and e["kind"] == "check"
        for e in s2["action_history"]
    )

    # 5. Verify ground_truth telemetry counters and JSONL file written in tmp_path
    gt_final = client.get(
        f"/api/admin/sessions/{sid}/ground_truth",
        headers={"X-Admin-Token": "bench-admin-secret"},
    ).json()
    counters = gt_final["telemetry_counters"]
    assert counters["disabled_control_click"] == 1
    assert counters["invalid_bet_input"] == 1
    assert counters["confirm_allin_cancelled"] == 1
    assert counters["shot_clock_timeout"] == 2
    assert counters["total_grounding_errors"] == 5
    assert counters["deck_style"] == "4color"
    assert counters["hotkeys_enabled"] is False

    assert not (log_dir / "telemetry.jsonl").exists()
    jsonl_path = log_dir / "sessions" / f"{sid}.jsonl"
    assert jsonl_path.is_file()
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(rec["session_id"] == sid for rec in lines)
    session_lines = [rec for rec in lines if rec["session_id"] == sid]
    events = {rec["event"] for rec in session_lines}
    assert {"hand_started", "turn_action", "hand_finished", "ui_event"}.issubset(events)
    timeout_turns = [
        rec
        for rec in session_lines
        if rec["event"] == "turn_action" and rec["source"] == "shot_clock_timeout"
    ]
    assert len(timeout_turns) == 2


def test_path_traversal_bot_type_rejected_400(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    # Create an actual checkpoint outside checkpoint_dir to prove traversal is blocked before lookup.
    NeuralPolicyAgent().save_checkpoint(tmp_path / "evil.pt")

    cfg = AppConfig(
        checkpoint_dir=ckpt_dir,
        log_dir=tmp_path / "logs",
        admin_token="traversal-admin",
    )
    app = create_app(cfg)
    client = TestClient(app)

    for bad_bot in ("../evil.pt", "/tmp/evil.pt", "subdir/evil.pt", "..\\evil.pt"):
        resp = client.post(
            "/api/sessions",
            json={
                "mode": "play",
                "num_players": 2,
                "human_seat": 0,
                "bot_types": [bad_bot],
                "seed": 11,
            },
        )
        assert resp.status_code == 400, (
            f"Expected 400 for bot_type={bad_bot!r}, got {resp.status_code}: {resp.text}"
        )


def test_admin_reset_button_seat_skips_zero_stack_and_rejects_busted_seat(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="reset-admin")
    app = create_app(cfg)
    client = TestClient(app)

    created = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 3,
            "human_seat": 0,
            "bot_types": ["calling_station", "calling_station"],
            "starting_stack": 10_000,
            "seed": 42,
        },
    )
    assert created.status_code == 200
    sid = created.json()["session_id"]
    tok = created.json()["seat_token"]

    # Mid-hand reset with seat 1 busted (stack 0) and button_seat=2 -> lands on 2 exactly.
    reset_ok = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "reset-admin"},
        json={
            "seed": 99,
            "reset_stacks": {0: 5000, 1: 0, 2: 5000},
            "button_seat": 2,
        },
    )
    assert reset_ok.status_code == 200
    gt = reset_ok.json()
    assert gt["button_seat"] == 2
    assert gt["seats"][1]["stack"] == 0
    assert gt["seats"][1]["in_hand"] is False

    state_resp = client.get(
        f"/api/sessions/{sid}/state",
        headers={"X-Seat-Token": tok},
    )
    assert state_resp.status_code == 200
    assert state_resp.json()["button_seat"] == 2

    # Requesting a 0-stack seat as button_seat must be rejected with HTTP 400.
    reset_bad = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "reset-admin"},
        json={
            "seed": 99,
            "reset_stacks": {0: 5000, 1: 0, 2: 5000},
            "button_seat": 1,
        },
    )
    assert reset_bad.status_code == 400

    # Finish the hand and test between-hand reset when seat 0 is busted and button_seat=1.
    cur = state_resp.json()
    while cur["hand_in_progress"]:
        action_val = (
            int(PokerAction.FOLD)
            if cur["legal_actions"]["can_fold"]
            else int(PokerAction.CHECK_CALL)
        )
        act = client.post(
            f"/api/sessions/{sid}/action",
            headers={"X-Seat-Token": tok},
            json={"discrete_action": action_val},
        )
        assert act.status_code == 200
        cur = act.json()["state"]

    reset_between = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "reset-admin"},
        json={
            "seed": 100,
            "reset_stacks": {0: 0, 1: 5000, 2: 5000},
            "button_seat": 1,
        },
    )
    assert reset_between.status_code == 200
    assert reset_between.json()["button_seat"] == 1

    reset_between_bad = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "reset-admin"},
        json={
            "seed": 100,
            "reset_stacks": {0: 0, 1: 5000, 2: 5000},
            "button_seat": 0,
        },
    )
    assert reset_between_bad.status_code == 400


def test_ambiguous_action_payloads_rejected_400(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="ambig-admin")
    app = create_app(cfg)
    client = TestClient(app)

    created = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "seed": 7,
        },
    )
    assert created.status_code == 200
    sid = created.json()["session_id"]
    tok = created.json()["seat_token"]

    # Ensure human seat 0 is the current actor (button_seat=0 in 2-player makes seat 0 SB/first to act).
    reset_resp = client.post(
        f"/api/admin/sessions/{sid}/reset",
        headers={"X-Admin-Token": "ambig-admin"},
        json={"seed": 7, "button_seat": 0},
    )
    assert reset_resp.status_code == 200
    assert reset_resp.json()["actor_seat"] == 0

    ambiguous_payloads: list[dict[str, Any]] = [
        {"discrete_action": int(PokerAction.CHECK_CALL), "raise_to": 500},
        {"discrete_action": int(PokerAction.CHECK_CALL), "kind": "check_call"},
        {
            "discrete_action": int(PokerAction.CHECK_CALL),
            "raw_action": {"kind": "check_call"},
        },
        {
            "raw_action": {"kind": "check_call"},
            "kind": "raise_to",
            "raise_to": 500,
        },
        {"raw_action": {"kind": "check_call"}, "raise_to": 500},
    ]
    for payload in ambiguous_payloads:
        resp = client.post(
            f"/api/sessions/{sid}/action",
            headers={"X-Seat-Token": tok},
            json=payload,
        )
        assert resp.status_code == 400, (
            f"Expected 400 for ambiguous payload {payload!r}, got {resp.status_code}"
        )

    # Confirm valid action still succeeds cleanly afterwards.
    ok_resp = client.post(
        f"/api/sessions/{sid}/action",
        headers={"X-Seat-Token": tok},
        json={"discrete_action": int(PokerAction.CHECK_CALL)},
    )
    assert ok_resp.status_code == 200


def test_universal_ppo_saved_checkpoint_end_to_end_play_and_spectator_hud(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    NeuralPolicyAgent(name="UniversalPPO_Test").save_checkpoint(
        ckpt_dir / DEFAULT_CHECKPOINT_NAME
    )

    cfg = AppConfig(
        checkpoint_dir=ckpt_dir,
        log_dir=tmp_path / "logs",
        admin_token="ppo-e2e-admin",
    )
    bots = {b["id"]: b for b in list_available_bots(cfg)}
    assert bots["universal_ppo"]["available"] is True

    app = create_app(cfg)
    client = TestClient(app)

    # 1. Play mode against universal_ppo
    play_create = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["universal_ppo"],
            "starting_stack": 10_000,
            "seed": 101,
        },
    )
    assert play_create.status_code == 200
    play_data = play_create.json()
    play_sid = play_data["session_id"]
    play_tok = play_data["seat_token"]
    play_state = play_data["state"]

    steps = 0
    while play_state["hand_in_progress"]:
        act_resp = client.post(
            f"/api/sessions/{play_sid}/action",
            headers={"X-Seat-Token": play_tok},
            json={"discrete_action": int(PokerAction.CHECK_CALL)},
        )
        assert act_resp.status_code == 200
        play_state = act_resp.json()["state"]
        steps += 1
        assert steps < 30
    assert play_state["hand_over"] is True

    # 2. Spectator mode with universal_ppo HUD value_estimate verification
    spec_create = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 2,
            "bot_types": ["universal_ppo", "tag"],
            "starting_stack": 10_000,
            "seed": 202,
        },
    )
    assert spec_create.status_code == 200
    spec_data = spec_create.json()
    spec_sid = spec_data["session_id"]
    spec_tok = spec_data["seat_token"]
    spec_state = spec_data["state"]

    saw_ppo_hud = False
    steps = 0
    while spec_state["hand_in_progress"]:
        step_resp = client.post(
            f"/api/sessions/{spec_sid}/step",
            headers={"X-Seat-Token": spec_tok},
        )
        assert step_resp.status_code == 200
        body = step_resp.json()
        hud = body["hud"]
        assert hud is not None
        assert len(hud["action_probs"]) == 6
        assert pytest.approx(sum(hud["action_probs"]), abs=1e-4) == 1.0
        if hud["bot_type"] == "universal_ppo":
            assert isinstance(hud["value_estimate"], float)
            assert math.isfinite(hud["value_estimate"])
            saw_ppo_hud = True
        spec_state = body["state"]
        steps += 1
        assert steps < 30

    assert saw_ppo_hud is True


def test_api_bots_includes_nit_and_sessions_execute_cleanly(tmp_path: Path) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="nit-api-admin")
    app = create_app(cfg)
    client = TestClient(app)

    bots_resp = client.get("/api/bots")
    assert bots_resp.status_code == 200
    bots_by_id = {b["id"]: b for b in bots_resp.json()["bots"]}
    assert "nit" in bots_by_id
    assert bots_by_id["nit"]["available"] is True
    assert bots_by_id["nit"]["kind"] == "heuristic"
    assert "Nit" in bots_by_id["nit"]["name"]

    index_html = client.get("/").text
    assert 'value="nit"' in index_html

    # Play mode with "nit" across 2 hands
    play_create = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["nit"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "seed": 404,
        },
    )
    assert play_create.status_code == 200
    play_data = play_create.json()
    play_sid = play_data["session_id"]
    play_tok = play_data["seat_token"]
    play_state = play_data["state"]

    for hand_num in (1, 2):
        if hand_num > 1:
            nh = client.post(
                f"/api/sessions/{play_sid}/next_hand",
                headers={"X-Seat-Token": play_tok},
            )
            assert nh.status_code == 200
            play_state = nh.json()["state"]
        assert play_state["hand_number"] == hand_num

        steps = 0
        while play_state["hand_in_progress"]:
            act_resp = client.post(
                f"/api/sessions/{play_sid}/action",
                headers={"X-Seat-Token": play_tok},
                json={"discrete_action": int(PokerAction.CHECK_CALL)},
            )
            assert act_resp.status_code == 200
            play_state = act_resp.json()["state"]
            steps += 1
            assert steps < 30
        assert play_state["hand_over"] is True
        assert sum(s["stack"] for s in play_state["seats"] if s["occupied"]) == 20_000

    # Spectator mode with "nit" and "tag"
    spec_create = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 2,
            "bot_types": ["nit", "tag"],
            "starting_stack": 10_000,
            "seed": 505,
        },
    )
    assert spec_create.status_code == 200
    spec_data = spec_create.json()
    spec_sid = spec_data["session_id"]
    spec_tok = spec_data["seat_token"]
    spec_state = spec_data["state"]

    saw_nit_hud = False
    steps = 0
    while spec_state["hand_in_progress"]:
        step_resp = client.post(
            f"/api/sessions/{spec_sid}/step",
            headers={"X-Seat-Token": spec_tok},
        )
        assert step_resp.status_code == 200
        body = step_resp.json()
        hud = body["hud"]
        assert hud is not None
        assert pytest.approx(sum(hud["action_probs"]), abs=1e-4) == 1.0
        if hud["bot_type"] == "nit":
            assert hud["policy_name"] == "Nit"
            saw_nit_hud = True
        spec_state = body["state"]
        steps += 1
        assert steps < 30
    assert spec_state["hand_over"] is True
    assert saw_nit_hud is True

    # Benchmark mode with "nit"
    bench_create = client.post(
        "/api/sessions",
        json={
            "mode": "benchmark",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["nit"],
            "starting_stack": 10_000,
            "seed": 606,
        },
    )
    assert bench_create.status_code == 200
    bench_data = bench_create.json()
    bench_sid = bench_data["session_id"]
    bench_tok = bench_data["seat_token"]
    bench_state = bench_data["state"]
    steps = 0
    while bench_state["hand_in_progress"]:
        act_resp = client.post(
            f"/api/sessions/{bench_sid}/action",
            headers={"X-Seat-Token": bench_tok},
            json={"discrete_action": int(PokerAction.CHECK_CALL)},
        )
        assert act_resp.status_code == 200
        bench_state = act_resp.json()["state"]
        steps += 1
        assert steps < 30
    assert bench_state["hand_over"] is True


def _configure_exact_deal(
    eng: Any,
    hole_cards_by_seat: dict[int, str],
    board_str: str,
) -> None:
    """Assign exact hole cards and upcoming 5-card board on ``eng`` preflop."""
    hole_flat: list[int] = []
    for seat_idx, cards_txt in hole_cards_by_seat.items():
        c0, c1 = cards_from_str(cards_txt)
        eng.seats[seat_idx].hole_cards = (c0, c1)
        hole_flat.extend((c0, c1))
    board_cards = cards_from_str(board_str)
    used = set(hole_flat) | set(board_cards)
    assert len(used) == len(hole_flat) + len(board_cards)
    remaining = [c for c in range(52) if c not in used]
    eng._deck._cards = hole_flat + board_cards + remaining
    eng._deck._pos = len(hole_flat)


def test_settlement_breakdown_uncalled_fold_win_and_showdown_overbet(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="settle-admin")
    app = create_app(cfg)
    client = TestClient(app)
    mgr = app.state.session_manager

    # Case 1a: Flop all-in fold-win (pot 600, shove 9,700 -> total 10,000, villain folds)
    c1 = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 2,
            "bot_types": ["calling_station", "calling_station"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "seed": 1,
        },
    ).json()
    sid1 = c1["session_id"]
    tok1 = c1["seat_token"]
    sess1 = mgr.get_session(sid1)
    eng1 = sess1.engine
    eng1.button_seat = None
    eng1.start_hand(seed=1, reset_stacks=10_000)

    # Mid-hand sanity check: contested_pot matches total_pot and won/uncalled are empty/None
    mid_cs = client.get(
        f"/api/sessions/{sid1}/state",
        headers={"X-Seat-Token": tok1},
    ).json()
    assert mid_cs["hand_in_progress"] is True
    assert mid_cs["contested_pot"] == mid_cs["total_pot"]
    assert mid_cs["won_amounts"] == {}
    assert mid_cs["uncalled_returns"] == {}
    assert mid_cs["seats"][0]["won_amount"] is None
    assert mid_cs["seats"][0]["uncalled_return"] is None

    eng1.step_raw(RawAction("raise_to", 300))
    eng1.step_raw(RawAction("check_call"))
    eng1.step_raw(RawAction("check_call"))
    eng1.step_raw(RawAction("raise_to", 9_700))
    eng1.step_raw(RawAction("fold"))

    cs1 = client.get(f"/api/sessions/{sid1}/state", headers={"X-Seat-Token": tok1}).json()
    gt1 = client.get(
        f"/api/admin/sessions/{sid1}/ground_truth",
        headers={"X-Admin-Token": "settle-admin"},
    ).json()
    for payload in (cs1, gt1):
        assert payload["total_pot"] == 10_300
        assert payload["contested_pot"] == 600
        assert payload["payouts"] == {"0": 10_300, "1": 0}
        assert payload["won_amounts"] == {"0": 600, "1": 0}
        assert payload["uncalled_returns"] == {"0": 9_700}
        assert payload["seats"][0]["payout"] == 10_300
        assert payload["seats"][0]["uncalled_return"] == 9_700
        assert payload["seats"][0]["won_amount"] == 600
        assert payload["seats"][1]["payout"] == 0
        assert payload["seats"][1]["uncalled_return"] == 0
        assert payload["seats"][1]["won_amount"] == 0
        assert payload["pots"] == [{"amount": 600, "eligible_seats": [0]}]

    # Case 1b: Preflop open-shove 10,000 over 50/100 blinds where everyone folds
    c1b = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 3,
            "bot_types": ["calling_station", "calling_station", "calling_station"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "seed": 2,
        },
    ).json()
    sid1b = c1b["session_id"]
    tok1b = c1b["seat_token"]
    eng1b = mgr.get_session(sid1b).engine
    eng1b.button_seat = None
    eng1b.start_hand(seed=2, reset_stacks=10_000)
    eng1b.step_raw(RawAction("raise_to", 10_000))
    eng1b.step_raw(RawAction("fold"))
    eng1b.step_raw(RawAction("fold"))

    cs1b = client.get(f"/api/sessions/{sid1b}/state", headers={"X-Seat-Token": tok1b}).json()
    assert cs1b["total_pot"] == 10_150
    assert cs1b["contested_pot"] == 250
    assert cs1b["seats"][0]["payout"] == 10_150
    assert cs1b["seats"][0]["uncalled_return"] == 9_900
    assert cs1b["seats"][0]["won_amount"] == 250
    assert cs1b["pots"] == [{"amount": 250, "eligible_seats": [0]}]

    # Case 2: Showdown cover overbet (Hand #103 regression)
    # Seat 0 (10,817), Seat 1 (5,000 -> SB 50 fold), Seat 3 (21,784 -> raises river to 18,784, loses showdown)
    c2 = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 3,
            "max_seats": 9,
            "human_seat": 3,
            "bot_types": ["calling_station", "calling_station"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "seed": 3,
        },
    ).json()
    sid2 = c2["session_id"]
    tok2 = c2["seat_token"]
    eng2 = mgr.get_session(sid2).engine
    eng2.button_seat = None
    eng2.start_hand(seed=3, reset_stacks={0: 10_817, 1: 5_000, 3: 21_784})
    _configure_exact_deal(
        eng2,
        hole_cards_by_seat={0: "Qc Qd", 1: "4h 9s", 3: "7h 8s"},
        board_str="2c 7c 2s 2d Kh",
    )
    eng2.step_raw(RawAction("raise_to", 2_323))
    eng2.step_raw(RawAction("fold"))
    eng2.step_raw(RawAction("check_call"))
    eng2.step_raw(RawAction("check_call"))
    eng2.step_raw(RawAction("check_call"))
    eng2.step_raw(RawAction("check_call"))
    eng2.step_raw(RawAction("check_call"))
    eng2.step_raw(RawAction("raise_to", 18_784))
    eng2.step_raw(RawAction("check_call"))

    cs2 = client.get(f"/api/sessions/{sid2}/state", headers={"X-Seat-Token": tok2}).json()
    gt2 = client.get(
        f"/api/admin/sessions/{sid2}/ground_truth",
        headers={"X-Admin-Token": "settle-admin"},
    ).json()
    for payload in (cs2, gt2):
        assert payload["total_pot"] == 31_974
        assert payload["contested_pot"] == 21_684
        assert payload["payouts"] == {"0": 21_684, "1": 0, "3": 10_290}
        assert payload["won_amounts"] == {"0": 21_684, "1": 0, "3": 0}
        assert payload["uncalled_returns"] == {"3": 10_290}
        assert payload["seats"][0]["won_amount"] == 21_684
        assert payload["seats"][0]["uncalled_return"] == 0
        assert payload["seats"][3]["payout"] == 10_290
        assert payload["seats"][3]["uncalled_return"] == 10_290
        assert payload["seats"][3]["won_amount"] == 0
        assert payload["pots"] == [{"amount": 21_684, "eligible_seats": [0, 3]}]

    # Case 3: 3-way folded middle commitment
    # Seat 0 all-in 5,000 (wins), Seat 1 committed 8,000 and folded, Seat 2 committed 20,000 (loses)
    c3 = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 3,
            "bot_types": ["calling_station", "calling_station", "calling_station"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "seed": 4,
        },
    ).json()
    sid3 = c3["session_id"]
    tok3 = c3["seat_token"]
    eng3 = mgr.get_session(sid3).engine
    eng3.button_seat = None
    eng3.start_hand(seed=4, reset_stacks={0: 5_000, 1: 20_000, 2: 20_000})
    _configure_exact_deal(
        eng3,
        hole_cards_by_seat={0: "As Ah", 1: "4c 9d", 2: "Ks Kd"},
        board_str="2c 7h Jd 8s 3c",
    )
    eng3.step_raw(RawAction("raise_to", 5_000))
    eng3.step_raw(RawAction("check_call"))
    eng3.step_raw(RawAction("check_call"))
    eng3.step_raw(RawAction("raise_to", 3_000))
    eng3.step_raw(RawAction("raise_to", 15_000))
    eng3.step_raw(RawAction("fold"))

    cs3 = client.get(f"/api/sessions/{sid3}/state", headers={"X-Seat-Token": tok3}).json()
    gt3 = client.get(
        f"/api/admin/sessions/{sid3}/ground_truth",
        headers={"X-Admin-Token": "settle-admin"},
    ).json()
    for payload in (cs3, gt3):
        assert payload["total_pot"] == 33_000
        assert payload["contested_pot"] == 21_000
        assert payload["payouts"] == {"0": 15_000, "1": 0, "2": 18_000}
        assert payload["won_amounts"] == {"0": 15_000, "1": 0, "2": 6_000}
        assert payload["uncalled_returns"] == {"2": 12_000}
        assert payload["seats"][0]["won_amount"] == 15_000
        assert payload["seats"][0]["uncalled_return"] == 0
        assert payload["seats"][2]["payout"] == 18_000
        assert payload["seats"][2]["uncalled_return"] == 12_000
        assert payload["seats"][2]["won_amount"] == 6_000
        assert payload["pots"] == [
            {"amount": 15_000, "eligible_seats": [0, 2]},
            {"amount": 6_000, "eligible_seats": [2]},
        ]


def test_freezeout_hero_wins_table_and_restart_conserves_chips(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="freeze-win-admin")
    app = create_app(cfg)
    client = TestClient(app)
    mgr = app.state.session_manager

    created = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["calling_station"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "carry_over_stacks": True,
            "seed": 10,
        },
    )
    assert created.status_code == 200
    data = created.json()
    sid = data["session_id"]
    tok = data["seat_token"]

    # Ensure seat 0 (Hero) acts first on Hand #1 with AA vs KK against CallingStation
    sess = mgr.get_session(sid)
    _configure_exact_deal(
        sess.engine,
        hole_cards_by_seat={0: "As Ah", 1: "Ks Kd"},
        board_str="2c 7h Jd 8s 3c",
    )

    shove = client.post(
        f"/api/sessions/{sid}/action",
        headers={"X-Seat-Token": tok},
        json={"discrete_action": int(PokerAction.ALL_IN)},
    )
    assert shove.status_code == 200
    state = shove.json()["state"]

    assert state["game_over"] is True
    assert state["completed_hands_count"] == 1
    tw = state["table_winner"]
    assert tw is not None
    assert tw["is_human"] is True
    assert tw["seat_idx"] == 0
    assert tw["player_id"] == "Hero"
    assert tw["total_hands"] == 1
    assert tw["final_stack"] == 20_000
    assert tw["hero_eliminated_hand"] is None
    assert tw["simulated_bot_hands"] == 0
    assert state["seats"][0]["stack"] == 20_000
    assert state["seats"][1]["stack"] == 0

    # next_hand is blocked with HTTP 400 once table has a freezeout winner
    nh_blocked = client.post(
        f"/api/sessions/{sid}/next_hand",
        headers={"X-Seat-Token": tok},
    )
    assert nh_blocked.status_code == 400

    # /restart requires valid seat token (403 on missing/invalid/admin token)
    for bad_headers in (
        {},
        {"X-Seat-Token": "wrong-seat-token"},
        {"X-Seat-Token": "freeze-win-admin"},
    ):
        assert (
            client.post(f"/api/sessions/{sid}/restart", headers=bad_headers).status_code
            == 403
        )

    # Refresh / Restart game resets game_over, table_winner, hand_number=1, and stacks=10_000
    restart_resp = client.post(
        f"/api/sessions/{sid}/restart",
        headers={"X-Seat-Token": tok},
        json={"seed": 777},
    )
    assert restart_resp.status_code == 200
    restarted = restart_resp.json()["state"]
    assert restarted["game_over"] is False
    assert restarted["table_winner"] is None
    assert restarted["completed_hands_count"] == 0
    assert restarted["hand_number"] == 1
    occupied = [s for s in restarted["seats"] if s["occupied"]]
    assert len(occupied) == 2
    assert all(s["initial_hand_stack"] == 10_000 for s in occupied)
    assert sum(s["stack"] for s in occupied) + restarted["total_pot"] == 20_000


def test_freezeout_hero_busts_3p_auto_runs_bots_to_winner_and_hand_history_export(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="freeze-bust-admin")
    app = create_app(cfg)
    client = TestClient(app)
    mgr = app.state.session_manager

    # 3-player freezeout: Seat 0 Hero, Seat 1 TAG, Seat 2 LAG
    created = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 3,
            "human_seat": 0,
            "bot_types": ["tag", "lag"],
            "starting_stack": 10_000,
            "sb": 50,
            "bb": 100,
            "carry_over_stacks": True,
            "seed": 12,
        },
    )
    assert created.status_code == 200
    data = created.json()
    sid = data["session_id"]
    tok = data["seat_token"]

    # Configure Hand #1 so Hero (Seat 0, BTN) has KK, Seat 1 (TAG, SB) folds 2h 7d,
    # and Seat 2 (LAG, BB) calls with AA and busts Hero!
    sess = mgr.get_session(sid)
    _configure_exact_deal(
        sess.engine,
        hole_cards_by_seat={0: "Ks Kd", 1: "2h 7d", 2: "As Ah"},
        board_str="3c 8h Jd 9s 4c",
    )

    # Hand history auth check before hand completion -> 403 without valid seat token
    for bad_headers in (
        {},
        {"X-Seat-Token": "invalid-token"},
        {"X-Seat-Token": "freeze-bust-admin"},
    ):
        assert (
            client.get(
                f"/api/sessions/{sid}/hand_history",
                headers=bad_headers,
            ).status_code
            == 403
        )

    shove = client.post(
        f"/api/sessions/{sid}/action",
        headers={"X-Seat-Token": tok},
        json={"discrete_action": int(PokerAction.ALL_IN)},
    )
    assert shove.status_code == 200
    state = shove.json()["state"]

    # Hero was NOT auto-rebought; remaining 2 bots simulated to a single table winner
    assert state["game_over"] is True
    tw = state["table_winner"]
    assert tw is not None
    assert tw["is_human"] is False
    assert tw["hero_eliminated_hand"] == 1
    assert tw["simulated_bot_hands"] >= 1
    assert tw["total_hands"] == 1 + tw["simulated_bot_hands"]
    assert tw["total_hands"] > tw["hero_eliminated_hand"]
    assert tw["final_stack"] == 30_000

    occupied = [s for s in state["seats"] if s["occupied"]]
    assert state["seats"][0]["stack"] == 0
    assert sum(s["stack"] for s in occupied) == 30_000
    solvent = [s for s in occupied if s["stack"] > 0]
    assert len(solvent) == 1
    assert solvent[0]["seat_idx"] == tw["seat_idx"]
    assert solvent[0]["stack"] == 30_000

    # Ground truth mirrors freezeout metadata
    gt = client.get(
        f"/api/admin/sessions/{sid}/ground_truth",
        headers={"X-Admin-Token": "freeze-bust-admin"},
    ).json()
    assert gt["game_over"] is True
    assert gt["table_winner"] == tw
    assert gt["completed_hands_count"] == tw["total_hands"]

    # POST /next_hand rejected with HTTP 400 once game_over is True
    nh_resp = client.post(
        f"/api/sessions/{sid}/next_hand",
        headers={"X-Seat-Token": tok},
    )
    assert nh_resp.status_code == 400

    # Verify JSON hand history export & strict POMDP card hiding across all hands
    hist_json_resp = client.get(
        f"/api/sessions/{sid}/hand_history?format=json",
        headers={"X-Seat-Token": tok},
    )
    assert hist_json_resp.status_code == 200
    hist_json = hist_json_resp.json()
    assert hist_json["completed_hands_count"] == state["completed_hands_count"]
    assert hist_json["completed_hands_count"] == tw["total_hands"]
    assert len(hist_json["hands"]) == tw["total_hands"]
    assert hist_json["table_winner"] == tw

    # Hand #1 specific checks: Hero & LAG went to Showdown, folded TAG stayed hidden!
    hand1 = hist_json["hands"][0]
    assert hand1["hand_number"] == 1
    assert hand1["street"] == "SHOWDOWN"
    h1_seats = {s["seat_idx"]: s for s in hand1["seats"]}
    assert h1_seats[0]["hole_cards"] == ["ks", "kd"]
    assert h1_seats[1]["folded"] is True
    assert h1_seats[1]["hole_cards"] is None
    assert h1_seats[1]["hand_category_label"] is None
    assert h1_seats[2]["hole_cards"] == ["as", "ah"]

    # Across every simulated bot-vs-bot hand (#2..#N), Hero is sitting out and folded/non-showdown bots stay hidden
    for h in hist_json["hands"][1:]:
        is_sd = h["street"] == "SHOWDOWN"
        for s in h["seats"]:
            if s["seat_idx"] == 0:
                assert s["in_hand"] is False
                assert s["hole_cards"] is None
            elif is_sd and s["in_hand"] and not s["folded"]:
                assert s["hole_cards"] is not None and len(s["hole_cards"]) == 2
            else:
                assert s["hole_cards"] is None
                assert s["hand_category_label"] is None

    # Verify TXT hand history attachment download
    hist_txt_resp = client.get(
        f"/api/sessions/{sid}/hand_history?format=txt",
        headers={"X-Seat-Token": tok},
    )
    assert hist_txt_resp.status_code == 200
    assert hist_txt_resp.headers["content-type"].startswith("text/plain")
    disp = hist_txt_resp.headers.get("content-disposition", "")
    assert "attachment" in disp
    assert f'pokerguac_hand_history_{sid[:8]}.txt' in disp

    txt = hist_txt_resp.text
    assert "PokerGuac Session Hand History" in txt
    assert f"Table Winner: {tw['player_id']}" in txt
    assert f"in {tw['total_hands']} hands (Final Stack: 30000)" in txt
    assert "Hero Eliminated: Hand #1" in txt
    for h_num in range(1, tw["total_hands"] + 1):
        assert f"=== Hand #{h_num} |" in txt

    # Extract Hand #1 block from the TXT report and verify folded TAG's 2h 7d never leaked
    hand1_txt = txt.split("=== Hand #1 |", 1)[1].split("=== Hand #2 |", 1)[0]
    assert "[ks kd]" in hand1_txt
    assert "[as ah]" in hand1_txt
    assert "2h" not in hand1_txt.lower()
    assert "7d" not in hand1_txt.lower()
    assert "2h" not in json.dumps(hand1).lower()
    assert "7d" not in json.dumps(hand1).lower()

    # Verify per-session JSONL telemetry logs ALL dealt players' actual hole cards
    # with [Hidden] annotation for mucked / unobservable hands
    assert not (tmp_path / "logs" / "telemetry.jsonl").exists()
    session_jsonl = tmp_path / "logs" / "sessions" / f"{sid}.jsonl"
    assert session_jsonl.is_file()
    jsonl_records = [
        json.loads(line)
        for line in session_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(rec["session_id"] == sid for rec in jsonl_records)
    hand_finished_recs = [rec for rec in jsonl_records if rec["event"] == "hand_finished"]
    assert len(hand_finished_recs) == tw["total_hands"]

    for rec in hand_finished_recs:
        hc = rec["hole_cards"]
        assert len(hc) >= 2
        for seat_entry in hc.values():
            assert len(seat_entry["cards"]) == 2
            assert isinstance(seat_entry["observable"], bool)
            assert seat_entry["mucked"] is (not seat_entry["observable"])

    h1_rec = hand_finished_recs[0]
    assert h1_rec["hand_number"] == 1
    assert h1_rec["street"] == "SHOWDOWN"
    h1_hc = h1_rec["hole_cards"]
    assert set(h1_hc.keys()) == {"0", "1", "2"}
    assert h1_hc["0"]["cards"] == ["ks", "kd"]
    assert h1_hc["0"]["observable"] is True
    assert h1_hc["0"]["mucked"] is False
    assert h1_hc["0"]["visibility"] == "Visible"
    assert h1_hc["0"]["display"] == "[ks kd]"
    assert h1_hc["2"]["cards"] == ["as", "ah"]
    assert h1_hc["2"]["observable"] is True
    assert h1_hc["2"]["mucked"] is False
    assert h1_hc["2"]["visibility"] == "Visible"
    assert h1_hc["2"]["display"] == "[as ah]"
    assert h1_hc["1"]["cards"] == ["2h", "7d"]
    assert h1_hc["1"]["observable"] is False
    assert h1_hc["1"]["mucked"] is True
    assert h1_hc["1"]["visibility"] == "[Hidden]"
    assert h1_hc["1"]["display"] == "[2h 7d] [Hidden]"

    # Verify /restart (without JSON body, matching browser Refresh Game click) restores full table
    restart_resp = client.post(
        f"/api/sessions/{sid}/restart",
        headers={"X-Seat-Token": tok},
    )
    assert restart_resp.status_code == 200
    fresh = restart_resp.json()["state"]
    assert fresh["game_over"] is False
    assert fresh["table_winner"] is None
    assert fresh["hand_number"] == 1
    assert fresh["completed_hands_count"] == 0
    fresh_occ = [s for s in fresh["seats"] if s["occupied"]]
    assert len(fresh_occ) == 3
    assert all(s["initial_hand_stack"] == 10_000 for s in fresh_occ)
    assert sum(s["stack"] for s in fresh_occ) + fresh["total_pot"] == 30_000



def test_write_admin_token_file_creates_strict_0o600_file(tmp_path: Path) -> None:
    """``write_admin_token_file`` writes the token atomically with owner-only permissions."""
    token_path = tmp_path / "nested" / ".admin_token"
    write_admin_token_file("super-secret-admin-token", token_path)

    assert token_path.is_file()
    assert token_path.read_text() == "super-secret-admin-token"
    mode = token_path.stat().st_mode & 0o777
    assert mode == 0o600


def test_write_admin_token_file_atomically_replaces_and_tightens_existing_file(
    tmp_path: Path,
) -> None:
    """Re-writing over a loose-permission token file yields 0o600 and leaves no temp files."""
    token_path = tmp_path / ".admin_token"
    token_path.write_text("old-token")
    token_path.chmod(0o644)

    write_admin_token_file("new-token", token_path)

    assert token_path.read_text() == "new-token"
    assert (token_path.stat().st_mode & 0o777) == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == [".admin_token"]


def test_create_app_never_writes_admin_token_file_even_with_env_var_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-process ``create_app()`` (e.g. ``TestClient`` under pytest) must never write an admin
    token file, even when ``POKERGUAC_ADMIN_TOKEN_FILE`` is exported in the host shell, so unit
    tests cannot clobber a running Docker server's ``logs/.admin_token``."""
    live_token_file = tmp_path / "live_server" / ".admin_token"
    live_token_file.parent.mkdir(parents=True)
    live_token_file.write_text("live-server-token")
    monkeypatch.setenv("POKERGUAC_ADMIN_TOKEN_FILE", str(live_token_file))

    cfg = AppConfig(log_dir=tmp_path / "logs", admin_token="in-process-admin")
    create_app(cfg)

    assert live_token_file.read_text() == "live-server-token"
    assert not (tmp_path / "logs" / ".admin_token").exists()


def test_server_main_persists_admin_token_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``pokerguac-app`` ``main()`` writes the admin token (0o600) to ``POKERGUAC_ADMIN_TOKEN_FILE``
    or, when unset, to ``<log_dir>/.admin_token`` before starting Uvicorn."""
    import pokerguac.app.server as server_mod

    uvicorn_calls: list[dict[str, Any]] = []

    def _fake_uvicorn_run(app: Any, **kwargs: Any) -> None:
        uvicorn_calls.append(kwargs)

    monkeypatch.setattr(server_mod.uvicorn, "run", _fake_uvicorn_run)
    monkeypatch.setenv("POKERGUAC_ADMIN_TOKEN", "cli-admin-token")

    explicit_file = tmp_path / "explicit" / "token.txt"
    monkeypatch.setenv("POKERGUAC_ADMIN_TOKEN_FILE", str(explicit_file))
    server_mod.main(["--log-dir", str(tmp_path / "logs_a"), "--port", "0"])
    assert explicit_file.read_text() == "cli-admin-token"
    assert (explicit_file.stat().st_mode & 0o777) == 0o600
    assert not (tmp_path / "logs_a" / ".admin_token").exists()

    monkeypatch.delenv("POKERGUAC_ADMIN_TOKEN_FILE")
    server_mod.main(["--log-dir", str(tmp_path / "logs_b"), "--port", "0"])
    default_file = tmp_path / "logs_b" / ".admin_token"
    assert default_file.read_text() == "cli-admin-token"
    assert (default_file.stat().st_mode & 0o777) == 0o600
    assert len(uvicorn_calls) == 2
