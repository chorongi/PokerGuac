"""End-to-end FastAPI/WebSocket tests, security gates, and telemetry checks for Phase 5 tournaments."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from pokerguac.app import AppConfig, create_app
from pokerguac.app.server import STATIC_DIR
from pokerguac.core.cards import card_to_str, cards_from_str
from pokerguac.core.state import PokerAction

_FORBIDDEN_EXTERNAL_RE = re.compile(r"(?:https?://|localhost|127\.0\.0\.1)", re.IGNORECASE)


def _assert_no_seed_anywhere(obj: Any, path: str = "root") -> None:
    """Recursively assert zero 'seed'-like keys exist anywhere in a JSON payload."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert "seed" not in str(k).lower(), f"Forbidden seed key {k!r} at {path}"
            _assert_no_seed_anywhere(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_seed_anywhere(item, f"{path}[{idx}]")


def _play_human_step(client: TestClient, tid: str, tok: str, state: dict[str, Any], *, prefer_all_in: bool = True) -> dict[str, Any]:
    if state["status"] == "round_complete":
        resp = client.post(f"/api/tournaments/{tid}/next_round", headers={"X-Seat-Token": tok})
        assert resp.status_code == 200, resp.text
        return resp.json()["state"]

    assert state["status"] == "in_round"
    hs = state["human_status"]
    if state["viewed_table_id"] != hs["table_id"]:
        vt = client.post(f"/api/tournaments/{tid}/view_table", headers={"X-Seat-Token": tok}, json={"table_id": hs["table_id"]})
        assert vt.status_code == 200, vt.text
        state = vt.json()["state"]

    legal = state["viewed_table"]["legal_actions"]
    assert legal is not None
    mask = legal["action_mask"]
    if prefer_all_in and mask[int(PokerAction.ALL_IN)]:
        payload: dict[str, Any] = {"discrete_action": int(PokerAction.ALL_IN)}
    elif prefer_all_in and legal["can_raise_open"]:
        payload = {"kind": "raise_to", "raise_to": legal["max_raise_to"]}
    else:
        payload = {"discrete_action": int(PokerAction.CHECK_CALL)}

    resp = client.post(f"/api/tournaments/{tid}/action", headers={"X-Seat-Token": tok}, json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()["state"]


def _force_human_loss_deal(app: Any, tid: str) -> None:
    """Deterministically deal Hero 2c 3d vs opponent pocket pairs preflop so Hero busts cleanly."""
    mgr = app.state.tournament_manager.get_tournament(tid).manager
    htid, hseat = mgr.human_table_id, mgr.human_seat
    if htid is None or hseat is None:
        return
    eng = mgr.tables[htid]
    if not eng.hand_in_progress or len(eng.board) != 0:
        return
    opp_hands = ("As Ah", "Ks Kd", "Qs Qd", "Js Jd", "Ts Td", "9s 9d", "8s 8d", "7s 7d")
    hero_cards = tuple(cards_from_str("2c 3d"))
    eng.seats[hseat].hole_cards = hero_cards  # type: ignore[assignment]
    used = set(hero_cards)
    opp_idx = 0
    for s in eng.seats:
        if s.in_hand and not s.folded and s.seat_idx != hseat:
            pair = tuple(cards_from_str(opp_hands[opp_idx]))
            s.hole_cards = pair  # type: ignore[assignment]
            used.update(pair)
            opp_idx += 1
    board_cards = cards_from_str("Ac Kh Qh Jc 9h")
    used.update(board_cards)
    remaining = [c for c in range(52) if c not in used]
    for s in eng.seats:
        if s.in_hand and s.folded:
            s.hole_cards = (remaining.pop(), remaining.pop())
    hole_flat = [c for s in eng.seats if s.in_hand and s.hole_cards is not None for c in s.hole_cards]
    eng._deck._cards = hole_flat + board_cards + remaining
    eng._deck._pos = len(hole_flat)


def _drive_until_rebuy_or_finish(
    client: TestClient,
    tid: str,
    tok: str,
    state: dict[str, Any],
    *,
    app: Any = None,
    max_steps: int = 80,
) -> dict[str, Any]:
    for _ in range(max_steps):
        if state["status"] in ("awaiting_human_rebuy", "completed") or state["human_status"]["eliminated"]:
            return state
        if app is not None and state["status"] == "in_round":
            _force_human_loss_deal(app, tid)
        state = _play_human_step(client, tid, tok, state, prefer_all_in=True)
    raise AssertionError(f"Tournament did not reach target state within {max_steps} steps")


def test_tournament_creation_and_zero_seed_exposure_gate(tmp_path: Path) -> None:
    app = create_app(AppConfig(log_dir=tmp_path / "logs", admin_token="tourn-zero-seed-admin"))
    client = TestClient(app)

    # Unexpected 'seed' field rejected (422) on creation and next_round.
    assert client.post("/api/tournaments", json={"mode": "tournament", "num_players": 18, "max_seats": 9, "seed": 42}).status_code == 422

    create_resp = client.post(
        "/api/tournaments",
        json={"mode": "tournament", "num_players": 18, "max_seats": 9, "starting_stack": 10_000, "buy_in": 100, "hands_per_level": 10, "bot_lineup": ["tag", "lag", "nit", "calling_station"]},
    )
    assert create_resp.status_code == 200, create_resp.text
    created = create_resp.json()
    _assert_no_seed_anywhere(created, "create_resp")
    assert '"seed"' not in create_resp.text.lower()

    tid, tok, state = created["tournament_id"], created["seat_token"], created["state"]
    assert state["session_kind"] == "tournament" and len(state["tables_overview"]) == 2
    assert client.post(f"/api/tournaments/{tid}/next_round", headers={"X-Seat-Token": tok}, json={"seed": 999}).status_code == 422

    get_state = client.get(f"/api/tournaments/{tid}/state", headers={"X-Seat-Token": tok})
    assert get_state.status_code == 200
    _assert_no_seed_anywhere(get_state.json(), "get_state")
    assert '"seed"' not in get_state.text.lower()

    with client.websocket_connect(f"/ws/tournaments/{tid}?token={tok}") as ws:
        ws_raw = ws.receive_text()
        ws_state = json.loads(ws_raw)
        assert ws_state["tournament_id"] == tid
        _assert_no_seed_anywhere(ws_state, "ws_init")
        assert '"seed"' not in ws_raw.lower()
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

        _play_human_step(client, tid, tok, state, prefer_all_in=False)
        ws.send_json({"type": "sync"})
        ws_sync_raw = ws.receive_text()
        _assert_no_seed_anywhere(json.loads(ws_sync_raw), "ws_sync")
        assert '"seed"' not in ws_sync_raw.lower()

    hist_json = client.get(f"/api/tournaments/{tid}/history?format=json", headers={"X-Seat-Token": tok})
    assert hist_json.status_code == 200
    _assert_no_seed_anywhere(hist_json.json(), "history_json")
    assert '"seed"' not in hist_json.text.lower()

    hist_txt = client.get(f"/api/tournaments/{tid}/history?format=txt", headers={"X-Seat-Token": tok})
    assert hist_txt.status_code == 200 and "PokerGuac Multi-Table Tournament History" in hist_txt.text
    assert "seed" not in hist_txt.text.lower()


def test_capability_token_and_strict_pomdp_cross_table_peeking_gate(tmp_path: Path) -> None:
    app = create_app(AppConfig(log_dir=tmp_path / "logs", admin_token="tourn-pomdp-admin"))
    client = TestClient(app)

    created = client.post(
        "/api/tournaments",
        json={"mode": "tournament", "num_players": 18, "max_seats": 9, "starting_stack": 10_000, "bot_lineup": ["calling_station", "tag", "lag"]},
    ).json()
    tid, tok, state = created["tournament_id"], created["seat_token"], created["state"]

    rest_calls = [
        ("GET", f"/api/tournaments/{tid}/state", None),
        ("POST", f"/api/tournaments/{tid}/action", {"discrete_action": int(PokerAction.CHECK_CALL)}),
        ("POST", f"/api/tournaments/{tid}/next_round", None),
        ("POST", f"/api/tournaments/{tid}/view_table", {"table_id": 0}),
        ("POST", f"/api/tournaments/{tid}/rebuy", {"accept": True}),
        ("POST", f"/api/tournaments/{tid}/simulate_to_finish", {}),
        ("POST", f"/api/tournaments/{tid}/step", {}),
        ("POST", f"/api/tournaments/{tid}/spectator_config", {"reveal_all_cards": False}),
        ("GET", f"/api/tournaments/{tid}/history", None),
    ]
    for bad_hdrs in ({}, {"X-Seat-Token": "wrong-token"}, {"X-Seat-Token": "tourn-pomdp-admin"}):
        for method, path, payload in rest_calls:
            resp = client.request(method, path, headers=bad_hdrs, json=payload)
            assert resp.status_code in (401, 403), f"{method} {path} -> {resp.status_code}"

    for ws_path in (f"/ws/tournaments/{tid}", f"/ws/tournaments/{tid}?token=wrong-token"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(ws_path) as ws:
                ws.receive_text()

    # Active human sees ONLY their own 2 hole cards on human_table_id.
    mgr = app.state.tournament_manager.get_tournament(tid).manager
    htid, hseat = state["human_status"]["table_id"], state["human_status"]["seat_idx"]
    assert htid is not None and hseat is not None
    for s_view in state["viewed_table"]["seats"]:
        if not s_view["occupied"] or not s_view["in_hand"]:
            continue
        if s_view["seat_idx"] == hseat:
            raw_pair = mgr.tables[htid].seats[hseat].hole_cards
            assert raw_pair is not None and [c["code"] for c in s_view["hole_cards"]] == [card_to_str(raw_pair[0]), card_to_str(raw_pair[1])]
        else:
            assert s_view["hole_cards"] is None and s_view["cards_hidden"] is True

    # Peeking ANOTHER table masks unrevealed/folded/mucked cards & disables legal_actions.
    other_tid = next(t["table_id"] for t in state["tables_overview"] if t["table_id"] != htid)
    peek_resp = client.post(f"/api/tournaments/{tid}/view_table", headers={"X-Seat-Token": tok}, json={"table_id": other_tid})
    assert peek_resp.status_code == 200
    peek_vt = peek_resp.json()["state"]["viewed_table"]
    assert peek_vt["table_id"] == other_tid and peek_vt["legal_actions"] is None and peek_vt["human_seat"] is None

    is_showdown = (not peek_vt["hand_in_progress"]) and peek_vt["street"]["name"] == "SHOWDOWN"
    for s_view in peek_vt["seats"]:
        if not s_view["occupied"] or not s_view["in_hand"] or s_view["folded"] or not is_showdown:
            assert s_view["hole_cards"] is None
        else:
            assert s_view["hole_cards"] is not None

    # reveal_all_cards=true strictly rejected (403) in mode='tournament'.
    assert client.post(f"/api/tournaments/{tid}/spectator_config", headers={"X-Seat-Token": tok}, json={"reveal_all_cards": True}).status_code == 403


def test_interactive_rebuy_cap_unlimited_rebalance_and_post_bust_flows(tmp_path: Path) -> None:
    app = create_app(AppConfig(log_dir=tmp_path / "logs", admin_token="tourn-flow-admin"))
    client = TestClient(app)

    # A. Default max_rebuys_per_player=2 cap + rebalance/break move tracking + post-bust next_round & simulate_to_finish.
    c1 = client.post(
        "/api/tournaments",
        json={"mode": "tournament", "num_players": 12, "max_seats": 6, "starting_stack": 200, "buy_in": 100, "hands_per_level": 4, "rebuy_max_level": 6, "max_rebuys_per_player": 2, "allow_bot_rebuys": True, "human_unlimited_rebuys": False, "bot_lineup": ["lag", "calling_station"]},
    ).json()
    tid1, tok1, st1 = c1["tournament_id"], c1["seat_token"], c1["state"]

    for expected_rb in (1, 2):
        st1 = _drive_until_rebuy_or_finish(client, tid1, tok1, st1, app=app)
        assert st1["status"] == "awaiting_human_rebuy" and st1["rebuy_info"]["human_can_rebuy_now"] is True
        prev_rb, prev_pool = st1["rebuy_info"]["total_rebuys"], st1["prize_pool"]["total_prize_pool"]

        rb_resp = client.post(f"/api/tournaments/{tid1}/rebuy", headers={"X-Seat-Token": tok1}, json={"accept": True})
        assert rb_resp.status_code == 200, rb_resp.text
        st1 = rb_resp.json()["state"]
        assert st1["status"] == "round_complete" and st1["human_status"]["stack"] == 200
        assert st1["human_status"]["rebuys_used"] == expected_rb
        assert st1["rebuy_info"]["total_rebuys"] == prev_rb + 1
        assert st1["prize_pool"]["total_prize_pool"] == prev_pool + 100
        assert st1["latest_human_move"] is not None and st1["latest_human_move"]["reason"] == "rebuy"

    # 3rd bust hits max_rebuys_per_player=2 cap -> eliminated directly.
    st1 = _drive_until_rebuy_or_finish(client, tid1, tok1, st1, app=app)
    assert st1["status"] != "awaiting_human_rebuy" and st1["human_status"]["eliminated"] is True and st1["human_status"]["rebuys_used"] == 2

    if st1["status"] == "round_complete":
        prev_rnd = st1["round_number"]
        nr = client.post(f"/api/tournaments/{tid1}/next_round", headers={"X-Seat-Token": tok1})
        assert nr.status_code == 200 and nr.json()["state"]["round_number"] == prev_rnd + 1

    fin1 = client.post(f"/api/tournaments/{tid1}/simulate_to_finish", headers={"X-Seat-Token": tok1}, json={"max_rounds": 2000}).json()["state"]
    assert fin1["status"] == "completed" and fin1["champion"] is not None
    assert any(m["reason"] == "rebuy" for m in fin1["recent_moves"])
    assert sum(r["payout"] for r in fin1["standings"]) == fin1["prize_pool"]["total_prize_pool"] == 100 * (12 + fin1["rebuy_info"]["total_rebuys"])

    # B. human_unlimited_rebuys=True allows >2 human re-buys, then decline -> simulate_to_finish.
    c2 = client.post(
        "/api/tournaments",
        json={"mode": "tournament", "num_players": 12, "max_seats": 6, "starting_stack": 200, "buy_in": 100, "hands_per_level": 4, "rebuy_max_level": 6, "max_rebuys_per_player": 2, "allow_bot_rebuys": True, "human_unlimited_rebuys": True, "bot_lineup": ["lag", "calling_station"]},
    ).json()
    tid2, tok2, st2 = c2["tournament_id"], c2["seat_token"], c2["state"]
    assert st2["rebuy_info"]["human_unlimited_rebuys"] is True

    for rb_num in (1, 2, 3):
        st2 = _drive_until_rebuy_or_finish(client, tid2, tok2, st2, app=app)
        assert st2["status"] == "awaiting_human_rebuy"
        st2 = client.post(f"/api/tournaments/{tid2}/rebuy", headers={"X-Seat-Token": tok2}, json={"accept": True}).json()["state"]
        assert st2["human_status"]["rebuys_used"] == rb_num

    st2 = _drive_until_rebuy_or_finish(client, tid2, tok2, st2, app=app)
    assert st2["status"] == "awaiting_human_rebuy"
    st2 = client.post(f"/api/tournaments/{tid2}/rebuy", headers={"X-Seat-Token": tok2}, json={"accept": False}).json()["state"]
    assert st2["human_status"]["eliminated"] is True and st2["human_status"]["rebuys_used"] == 3

    fin2 = client.post(f"/api/tournaments/{tid2}/simulate_to_finish", headers={"X-Seat-Token": tok2}).json()["state"]
    assert fin2["status"] == "completed" and sum(r["payout"] for r in fin2["standings"]) == fin2["prize_pool"]["total_prize_pool"]


def test_tournament_spectator_mode_and_jsonl_telemetry(tmp_path: Path) -> None:
    log_dir = tmp_path / "tourn_logs"
    app = create_app(AppConfig(log_dir=log_dir, admin_token="tourn-spec-admin"))
    client = TestClient(app)

    created = client.post(
        "/api/tournaments",
        json={"mode": "tournament_spectator", "num_players": 18, "max_seats": 9, "starting_stack": 1_500, "hands_per_level": 4, "max_rebuys_per_player": 1, "bot_lineup": ["tag", "lag", "calling_station"], "reveal_all_cards": False},
    )
    assert created.status_code == 200, created.text
    tid, tok, st = created.json()["tournament_id"], created.json()["seat_token"], created.json()["state"]
    assert st["mode"] == "tournament_spectator" and st["human_status"]["is_present"] is False and st["reveal_all_cards"] is False
    assert all(s["hole_cards"] is None for s in st["viewed_table"]["seats"] if s["occupied"] and s["in_hand"])
    assert client.post(f"/api/tournaments/{tid}/action", headers={"X-Seat-Token": tok}, json={"discrete_action": int(PokerAction.CHECK_CALL)}).status_code == 400

    # Toggle reveal_all_cards ON -> visible, OFF -> masked.
    st_on = client.post(f"/api/tournaments/{tid}/spectator_config", headers={"X-Seat-Token": tok}, json={"reveal_all_cards": True}).json()["state"]
    assert st_on["reveal_all_cards"] is True
    in_hand_on = [s for s in st_on["viewed_table"]["seats"] if s["occupied"] and s["in_hand"]]
    assert len(in_hand_on) >= 2 and all(s["hole_cards"] is not None and len(s["hole_cards"]) == 2 for s in in_hand_on)

    st_off = client.post(f"/api/tournaments/{tid}/spectator_config", headers={"X-Seat-Token": tok}, json={"reveal_all_cards": False}).json()["state"]
    assert all(s["hole_cards"] is None for s in st_off["viewed_table"]["seats"] if s["occupied"] and s["in_hand"])

    assert len(st["tables_overview"]) == 2
    initial_tid = st["viewed_table_id"]
    switched_to_tid: int | None = None
    step_st = st
    for _ in range(300):
        if step_st["status"] != "in_round":
            break
        payload: dict[str, Any] = (
            {"table_id": step_st["viewed_table_id"]}
            if step_st["viewed_table"]["hand_in_progress"]
            else {"table_id": step_st["viewed_table_id"] if switched_to_tid is None else None}
        )
        was_finished = not step_st["viewed_table"]["hand_in_progress"]
        step_resp = client.post(f"/api/tournaments/{tid}/step", headers={"X-Seat-Token": tok}, json=payload)
        assert step_resp.status_code == 200 and step_resp.json()["stepped"] is True
        step_st = step_resp.json()["state"]
        if was_finished:
            assert step_st["viewed_table_id"] != initial_tid
            assert step_st["viewed_table"]["table_id"] == step_st["viewed_table_id"]
            switched_to_tid = step_st["viewed_table_id"]
    assert switched_to_tid is not None
    assert step_st["status"] == "round_complete"
    assert all(not t["hand_in_progress"] for t in step_st["tables_overview"])

    fin_state = client.post(f"/api/tournaments/{tid}/simulate_to_finish", headers={"X-Seat-Token": tok}, json={"max_rounds": 2000}).json()["state"]
    assert fin_state["status"] == "completed" and fin_state["champion"] is not None
    assert sum(r["payout"] for r in fin_state["standings"]) == fin_state["prize_pool"]["total_prize_pool"]

    jsonl_path = log_dir / "tournaments" / f"{tid}.jsonl"
    assert jsonl_path.is_file()
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {"tournament_created", "round_started", "turn_action", "table_hand_finished", "table_move", "tournament_completed"}.issubset({r["event_type"] for r in records})
    assert any(r.get("reason") in ("rebalance", "table_break") for r in records if r["event_type"] == "table_move")
    for rec in records:
        assert rec["tournament_id"] == tid
        _assert_no_seed_anywhere(rec, "jsonl_record")


def test_offline_static_tournament_controls_and_benchmark_non_regression(tmp_path: Path) -> None:
    app = create_app(AppConfig(log_dir=tmp_path / "logs", admin_token="static-tourn-admin"))
    client = TestClient(app)

    index_html = client.get("/").text
    for marker in (
        'value="tournament"',
        'value="tournament_spectator"',
        'value="benchmark"',
        'data-testid="tournament-strip"',
        'data-testid="tourn-table-bar"',
        'id="btn-prev-table"',
        'id="btn-next-table"',
        'id="tourn-table-pills"',
        '<span class="hotkey-hint">Q</span>',
        '<span class="hotkey-hint">R</span>',
        '<span class="hotkey-hint">B</span>',
        'data-testid="tournament-standings-panel"',
        'data-testid="tournament-rebuy-modal"',
        'data-testid="tournament-bust-modal"',
        'data-testid="tournament-results-modal"',
    ):
        assert marker in index_html

    app_js = client.get("/static/app.js").text
    for js_marker in (
        "/api/tournaments",
        "/ws/tournaments/",
        "/ui_event",
        "urlBenchmarkMode",
        "cycleTournamentTable",
        'key === "q"',
        'key === "r"',
        'key === "b"',
    ):
        assert js_marker in app_js

    styles_css = client.get("/static/styles.css").text
    for css_marker in (".tournament-strip", "#btn-prev-table", "#btn-next-table", ".app-shell.benchmark-mode .tournament-strip"):
        assert css_marker in styles_css

    for file_path in sorted(STATIC_DIR.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in {".html", ".css", ".js", ".svg", ".json", ".txt"}:
            assert _FORBIDDEN_EXTERNAL_RE.search(file_path.read_text(encoding="utf-8")) is None

    bench = client.post("/api/sessions", json={"mode": "benchmark", "num_players": 2, "human_seat": 0, "seed": 55})
    assert bench.status_code == 200 and bench.json()["state"]["benchmark_settings"]["viewport"] == "1280x800"


def test_admin_tournament_creation_deterministic_seed_and_ground_truth(tmp_path: Path) -> None:
    admin_tok = "phase6-admin-secret"
    app = create_app(AppConfig(log_dir=tmp_path / "logs", admin_token=admin_tok))
    client = TestClient(app)

    # Public endpoint still rejects 'seed' with 422
    pub_seed = client.post("/api/tournaments", json={"mode": "tournament", "num_players": 18, "seed": 12345})
    assert pub_seed.status_code == 422

    # Admin create requires X-Admin-Token
    payload = {
        "mode": "tournament",
        "num_players": 18,
        "max_seats": 9,
        "starting_stack": 10_000,
        "bot_lineup": ["tag", "lag", "nit", "calling_station"],
        "seed": 424242,
        "card_style": "four_color",
        "hotkeys_enabled": False,
        "confirm_allin_modal": True,
    }
    for bad_hdrs in ({}, {"X-Admin-Token": "wrong-admin"}):
        assert client.post("/api/admin/tournaments", headers=bad_hdrs, json=payload).status_code in (401, 403)

    r1 = client.post("/api/admin/tournaments", headers={"X-Admin-Token": admin_tok}, json=payload)
    r2 = client.post("/api/admin/tournaments", headers={"X-Admin-Token": admin_tok}, json=payload)
    assert r1.status_code == 200, r1.text
    assert r2.status_code == 200, r2.text
    assert '"seed"' not in r1.text.lower() and '"seed"' not in r2.text.lower()

    d1, d2 = r1.json(), r2.json()
    _assert_no_seed_anywhere(d1, "admin_create_1")
    _assert_no_seed_anywhere(d2, "admin_create_2")

    # Deterministic round-1 deals across identical admin seeds
    s1, s2 = d1["state"], d2["state"]
    assert s1["viewed_table"]["table_id"] == s2["viewed_table"]["table_id"]
    assert s1["viewed_table"]["button_seat"] == s2["viewed_table"]["button_seat"]
    assert [
        (seat["seat_idx"], seat["player_id"], seat["hole_cards"], seat["stack"])
        for seat in s1["viewed_table"]["seats"]
    ] == [
        (seat["seat_idx"], seat["player_id"], seat["hole_cards"], seat["stack"])
        for seat in s2["viewed_table"]["seats"]
    ]
    assert s1["benchmark_settings"]["card_style"] == "four_color"
    assert s1["benchmark_settings"]["hotkeys_enabled"] is False
    assert s1["benchmark_settings"]["confirm_allin_modal"] is True

    # GET /api/admin/tournaments/{id}/ground_truth requires X-Admin-Token
    tid1 = d1["tournament_id"]
    for bad_hdrs in ({}, {"X-Admin-Token": "wrong-admin"}, {"X-Admin-Token": d1["seat_token"]}):
        assert client.get(f"/api/admin/tournaments/{tid1}/ground_truth", headers=bad_hdrs).status_code in (401, 403)

    gt_resp = client.get(f"/api/admin/tournaments/{tid1}/ground_truth", headers={"X-Admin-Token": admin_tok})
    assert gt_resp.status_code == 200, gt_resp.text
    assert '"seed"' not in gt_resp.text.lower()
    gt = gt_resp.json()
    _assert_no_seed_anywhere(gt, "admin_gt")
    assert gt["tournament_id"] == tid1
    assert gt["telemetry_counters"]["ui_events"] == 0
    assert gt["benchmark_settings"]["card_style"] == "four_color"


def test_tournament_ui_event_increments_counter_and_logs_seed_free_jsonl(tmp_path: Path) -> None:
    admin_tok = "phase6-ui-admin"
    log_dir = tmp_path / "logs"
    app = create_app(AppConfig(log_dir=log_dir, admin_token=admin_tok))
    client = TestClient(app)

    created = client.post(
        "/api/admin/tournaments",
        headers={"X-Admin-Token": admin_tok},
        json={"mode": "tournament", "num_players": 18, "max_seats": 9, "seed": 777, "bot_lineup": ["tag", "lag"]},
    ).json()
    tid, tok = created["tournament_id"], created["seat_token"]

    assert client.post(f"/api/tournaments/{tid}/ui_event", json={"event_type": "table_cycle", "details": {"delta": 1}}).status_code in (401, 403)

    ui1 = client.post(
        f"/api/tournaments/{tid}/ui_event",
        headers={"X-Seat-Token": tok},
        json={"event_type": "table_cycle", "details": {"delta": 1, "from_table_id": 0, "to_table_id": 1}},
    )
    assert ui1.status_code == 200, ui1.text
    assert ui1.json()["ok"] is True
    assert ui1.json()["telemetry_counters"]["ui_events"] == 1

    ui2 = client.post(
        f"/api/tournaments/{tid}/ui_event",
        headers={"X-Seat-Token": tok},
        json={"event_type": "card_style", "details": {"card_style": "four_color"}},
    )
    assert ui2.status_code == 200, ui2.text
    assert ui2.json()["mutated"] is True
    assert ui2.json()["telemetry_counters"]["ui_events"] == 2

    gt = client.get(f"/api/admin/tournaments/{tid}/ground_truth", headers={"X-Admin-Token": admin_tok}).json()
    assert gt["telemetry_counters"]["ui_events"] == 2
    assert gt["benchmark_settings"]["card_style"] == "four_color"

    jsonl_path = log_dir / "tournaments" / f"{tid}.jsonl"
    assert jsonl_path.is_file()
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ui_records = [r for r in records if r["event_type"] == "ui_event"]
    assert len(ui_records) == 2
    assert [r["ui_event_type"] for r in ui_records] == ["table_cycle", "card_style"]
    for rec in records:
        _assert_no_seed_anywhere(rec, "jsonl_ui_record")

