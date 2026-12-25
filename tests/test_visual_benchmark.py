"""Phase 6 Stage 3c tests: CUA adapter wire contracts, redaction, live Docker benchmarks, and CLI."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
import pytest

from pokerguac.envs.visual import (
    DEFAULT_VIEWPORT,
    AnthropicComputerUseAdapter,
    OpenAIResponsesComputerUseAdapter,
    OpenRouterVLMAdapter,
    ScriptedGUIBaseline,
    VisualActionType,
    VisualObservation,
    VisualSingleTableReport,
    VisualTournamentReport,
    build_visual_agent,
    evaluate_visual_single_table,
    evaluate_visual_tournament,
)
from pokerguac.envs.visual.cli import visual_eval_main
from pokerguac.envs.visual.env import (
    resolve_admin_token,
    resolve_sandbox_uds_path,
    resolve_server_url,
)


@dataclass(frozen=True)
class LiveDockerTarget:
    """Host-side endpoints of the running poker-server + agent-sandbox Docker stack."""

    server_url: str
    sandbox_uds_path: str
    admin_token: str


@pytest.fixture(scope="module")
def live_docker() -> LiveDockerTarget:
    """Resolve live Docker endpoints at test time; skip when the stack or admin token is unavailable."""
    server_url = resolve_server_url()
    sandbox_uds_path = str(resolve_sandbox_uds_path())
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=sandbox_uds_path),
            base_url="http://sandbox",
            timeout=5.0,
        ) as sbx_client:
            sbx_client.get("/health").raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        pytest.skip(f"agent-sandbox UDS {sandbox_uds_path} unreachable: {exc}")
    try:
        with httpx.Client(base_url=server_url, timeout=5.0) as srv_client:
            srv_client.get("/api/health").raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        pytest.skip(f"poker-server {server_url} not running: {exc}")
    try:
        admin_token = resolve_admin_token()
    except RuntimeError as exc:
        pytest.skip(f"No admin token available: {exc}")
    return LiveDockerTarget(
        server_url=server_url,
        sandbox_uds_path=sandbox_uds_path,
        admin_token=admin_token,
    )


def _make_obs(step_idx: int = 0, *, viewport: tuple[int, int] = DEFAULT_VIEWPORT) -> VisualObservation:
    w, h = viewport
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = (step_idx * 37) % 256
    frame[:, :, 1] = 42
    frame[:, :, 2] = 128
    return VisualObservation(rgb_pixels=frame, viewport=viewport, step_idx=step_idx)


def _decode_png_bytes(b64_data: str) -> Image.Image:
    raw = base64.b64decode(b64_data)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    return Image.open(io.BytesIO(raw))


def _count_anthropic_images(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        for blk in msg.get("content", []):
            if blk.get("type") == "image":
                total += 1
            elif blk.get("type") == "tool_result":
                total += sum(1 for sub in blk.get("content", []) if sub.get("type") == "image")
    return total


def test_anthropic_cua_wire_contract_loop_pruning_actions_and_redaction() -> None:
    """Verify Anthropic /v1/messages headers, 1280x800 tool schema, tool_use/tool_result loop, pruning, and redaction."""
    captured: list[tuple[httpx.Headers, dict[str, Any]]] = []
    secret = "sk-ant-secret-999111"

    responses: list[dict[str, Any]] = [
        {
            "id": "msg_0",
            "content": [
                {"type": "tool_use", "id": "tu_0", "name": "computer", "input": {"action": "left_click", "coordinate": [1500, -5]}},
                {"type": "tool_use", "id": "tu_1", "name": "computer", "input": {"action": "double_click", "coordinate": [320, 240]}},
                {"type": "tool_use", "id": "tu_2", "name": "computer", "input": {"action": "left_click_drag", "start_coordinate": [100, 700], "coordinate": [450, 700]}},
            ],
        },
        {
            "id": "msg_1",
            "content": [
                {"type": "tool_use", "id": "tu_3", "name": "computer", "input": {"action": "type", "text": "450"}},
                {"type": "tool_use", "id": "tu_4", "name": "computer", "input": {"action": "key", "text": "q"}},
                {"type": "tool_use", "id": "tu_5", "name": "computer", "input": {"action": "key", "text": "r"}},
                {"type": "tool_use", "id": "tu_6", "name": "computer", "input": {"action": "key", "text": "b"}},
            ],
        },
        {
            "id": "msg_2",
            "content": [
                {"type": "tool_use", "id": "tu_7", "name": "computer", "input": {"action": "wait", "duration": 0.25}},
                {"type": "tool_use", "id": "tu_8", "name": "computer", "input": {"action": "screenshot"}},
                {"type": "tool_use", "id": "tu_8b", "name": "computer", "input": {"action": "scroll", "coordinate": [640, 400], "scroll_direction": "up", "scroll_amount": 3}},
                {"type": "tool_use", "id": "tu_8c", "name": "computer", "input": {"action": "scroll", "scroll_direction": "left", "scroll_amount": 2}},
            ],
        },
        {"id": "msg_3", "content": [{"type": "tool_use", "id": "tu_9", "name": "computer", "input": {"action": "wait", "duration_ms": 100}}]},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.headers, body))
        idx = len(captured) - 1
        return httpx.Response(200, json=responses[idx])

    adapter = AnthropicComputerUseAdapter(
        api_key=secret,
        max_history_images=2,
        transport=httpx.MockTransport(handler),
    )
    adapter.reset_episode("tournament", DEFAULT_VIEWPORT)

    acts0 = adapter.act(_make_obs(0))
    assert [(a.action_type, a.x, a.y, a.end_x, a.end_y) for a in acts0] == [
        (VisualActionType.CLICK, 1279, 0, None, None),
        (VisualActionType.DOUBLE_CLICK, 320, 240, None, None),
        (VisualActionType.DRAG, 100, 700, 450, 700),
    ]

    acts1 = adapter.act(_make_obs(1))
    assert [(a.action_type, a.text, a.key) for a in acts1] == [
        (VisualActionType.TYPE_TEXT, "450", None),
        (VisualActionType.KEY, None, "q"),
        (VisualActionType.KEY, None, "r"),
        (VisualActionType.KEY, None, "b"),
    ]

    acts2 = adapter.act(_make_obs(2))
    assert [(a.action_type, a.x, a.y, a.key, a.duration_ms) for a in acts2] == [
        (VisualActionType.WAIT, None, None, None, 250),
        (VisualActionType.SCREENSHOT, None, None, None, None),
        (VisualActionType.MOVE, 640, 400, None, None),
        (VisualActionType.KEY, None, None, "PageUp", None),
        (VisualActionType.KEY, None, None, "ArrowLeft", None),
    ]
    assert adapter._map_tool_input({"action": "scroll", "scroll_direction": "down"})[0].key == "PageDown"
    assert adapter._map_tool_input({"action": "scroll", "scroll_direction": "right"})[0].key == "ArrowRight"

    acts3 = adapter.act(_make_obs(3))
    assert acts3[0].action_type == VisualActionType.WAIT and acts3[0].duration_ms == 100

    # Headers & schema on Turn 0
    h0, b0 = captured[0]
    assert h0["x-api-key"] == secret
    assert h0["anthropic-beta"] == "computer-use-2025-01-24"
    assert h0["anthropic-version"] == "2023-06-01"
    assert b0["tools"] == [
        {"type": "computer_20250124", "name": "computer", "display_width_px": 1280, "display_height_px": 800}
    ]
    img_blk = b0["messages"][0]["content"][1]
    assert img_blk["type"] == "image" and img_blk["source"]["media_type"] == "image/png"
    with _decode_png_bytes(img_blk["source"]["data"]) as im:
        assert im.size == (1280, 800)

    # Turn 1 must send tool_result blocks matching all 3 tool_use ids with screenshot only on last
    _, b1 = captured[1]
    tr_blocks = b1["messages"][-1]["content"]
    assert [blk["tool_use_id"] for blk in tr_blocks] == ["tu_0", "tu_1", "tu_2"]
    assert tr_blocks[0]["content"] == [{"type": "text", "text": "ok"}]
    assert tr_blocks[1]["content"] == [{"type": "text", "text": "ok"}]
    assert tr_blocks[2]["content"][0]["type"] == "image"

    # History image pruning respected on every turn
    for _, body in captured:
        assert _count_anthropic_images(body["messages"]) <= 2

    # Strict API-key redaction on HTTP errors & request errors
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"}, request=request)

    err_adapter = AnthropicComputerUseAdapter(
        api_key=secret,
        base_url=f"https://api.anthropic.com/{secret}",
        transport=httpx.MockTransport(err_handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        err_adapter.act(_make_obs(0))
    msg = str(exc_info.value)
    assert "401" in msg and "[REDACTED]" in msg and secret not in msg

    def req_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"upstream failed for {secret}", request=request)

    req_err_adapter = AnthropicComputerUseAdapter(api_key=secret, transport=httpx.MockTransport(req_err_handler))
    with pytest.raises(RuntimeError) as exc_info2:
        req_err_adapter.act(_make_obs(0))
    assert "[REDACTED]" in str(exc_info2.value) and secret not in str(exc_info2.value)


def test_openai_responses_cua_wire_contract_batched_single_safety_and_redaction() -> None:
    """Verify gpt-6.1-terra default, /v1/responses schema, batched+single actions, safety acks, and redaction."""
    captured: list[tuple[httpx.Headers, dict[str, Any]]] = []
    secret = "sk-openai-terra-secret-777"

    responses: list[dict[str, Any]] = [
        {
            "id": "resp_0",
            "output": [
                {
                    "type": "computer_call",
                    "call_id": "call_0",
                    "pending_safety_checks": [{"id": "sc_1", "code": "malicious_instructions", "message": "check"}],
                    "actions": [
                        {"type": "click", "x": 640, "y": 400, "button": "left"},
                        {"type": "drag", "path": [{"x": 200, "y": 600}, {"x": 350, "y": 600}]},
                        {"type": "keypress", "keys": ["q"]},
                        {"type": "keypress", "keys": ["r"]},
                        {"type": "keypress", "keys": ["CTRL", "A"]},
                    ],
                }
            ],
        },
        {
            "id": "resp_1",
            "output": [
                {
                    "type": "computer_call",
                    "call_id": "call_1",
                    "pending_safety_checks": [{"id": "sc_2", "code": "check_one", "message": "one"}],
                    "action": {"type": "type", "text": "250"},
                },
                {
                    "type": "computer_call",
                    "call_id": "call_2",
                    "pending_safety_checks": [{"id": "sc_3", "code": "check_two", "message": "two"}],
                    "action": {"type": "wait", "duration_ms": 300},
                },
            ],
        },
        {
            "id": "resp_2",
            "output": [
                {
                    "type": "computer_call",
                    "call_id": "call_3",
                    "action": {"type": "screenshot"},
                }
            ],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.headers, body))
        return httpx.Response(200, json=responses[len(captured) - 1])

    adapter = OpenAIResponsesComputerUseAdapter(api_key=secret, transport=httpx.MockTransport(handler))
    assert adapter.model == "gpt-6.1-terra"
    assert adapter.name == "openai:gpt-6.1-terra"
    adapter.reset_episode("single_table", (1024, 768))
    assert (adapter.display_width, adapter.display_height) == (1024, 768)
    adapter.reset_episode("tournament", DEFAULT_VIEWPORT)
    assert (adapter.display_width, adapter.display_height) == DEFAULT_VIEWPORT

    acts0 = adapter.act(_make_obs(0))
    assert [(a.action_type, a.x, a.y, a.end_x, a.end_y, a.key) for a in acts0] == [
        (VisualActionType.CLICK, 640, 400, None, None, None),
        (VisualActionType.DRAG, 200, 600, 350, 600, None),
        (VisualActionType.KEY, None, None, None, None, "q"),
        (VisualActionType.KEY, None, None, None, None, "r"),
        (VisualActionType.KEY, None, None, None, None, "Control+a"),
    ]

    acts1 = adapter.act(_make_obs(1))
    assert [(a.action_type, a.text, a.duration_ms) for a in acts1] == [
        (VisualActionType.TYPE_TEXT, "250", None),
        (VisualActionType.WAIT, None, 300),
    ]

    acts2 = adapter.act(_make_obs(2))
    assert [a.action_type for a in acts2] == [VisualActionType.SCREENSHOT]

    h0, b0 = captured[0]
    assert h0["authorization"] == f"Bearer {secret}"
    assert b0["model"] == "gpt-6.1-terra"
    assert b0["tools"] == [
        {"type": "computer_use", "display_width": 1280, "display_height": 800, "environment": "browser"}
    ]
    turn0_img = b0["input"][0]["content"][1]
    assert turn0_img["type"] == "input_image"
    assert turn0_img["image_url"].startswith("data:image/png;base64,")
    with _decode_png_bytes(turn0_img["image_url"].split(",", 1)[1]) as im:
        assert im.size == (1280, 800)

    # Turn 1 must carry previous_response_id + computer_call_output with acknowledged_safety_checks
    _, b1 = captured[1]
    assert b1["previous_response_id"] == "resp_0"
    cco = b1["input"][0]
    assert cco["type"] == "computer_call_output"
    assert cco["call_id"] == "call_0"
    assert cco["acknowledged_safety_checks"] == [{"id": "sc_1", "code": "malicious_instructions", "message": "check"}]
    assert cco["output"]["type"] == "computer_screenshot"
    assert cco["output"]["image_url"].startswith("data:image/png;base64,")

    # Turn 2 must carry previous_response_id + BOTH computer_call_output items (call_1 and call_2) with their safety checks
    _, b2 = captured[2]
    assert b2["previous_response_id"] == "resp_1"
    assert len(b2["input"]) == 2
    assert b2["input"][0]["type"] == "computer_call_output"
    assert b2["input"][0]["call_id"] == "call_1"
    assert b2["input"][0]["acknowledged_safety_checks"] == [{"id": "sc_2", "code": "check_one", "message": "one"}]
    assert b2["input"][0]["output"]["type"] == "computer_screenshot"
    assert b2["input"][1]["type"] == "computer_call_output"
    assert b2["input"][1]["call_id"] == "call_2"
    assert b2["input"][1]["acknowledged_safety_checks"] == [{"id": "sc_3", "code": "check_two", "message": "two"}]
    assert b2["input"][1]["output"]["type"] == "computer_screenshot"

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"}, request=request)

    err_adapter = OpenAIResponsesComputerUseAdapter(
        api_key=secret,
        base_url=f"https://api.openai.com/v1/{secret}",
        transport=httpx.MockTransport(err_handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        err_adapter.act(_make_obs(0))
    assert "500" in str(exc_info.value) and "[REDACTED]" in str(exc_info.value) and secret not in str(exc_info.value)


def test_openrouter_vlm_wire_contract_fenced_json_coord_spaces_and_redaction() -> None:
    """Verify /v1/chat/completions PNG payload, fenced JSON parsing, pixel & norm1000 scaling, and redaction."""
    captured: list[dict[str, Any]] = []
    secret = "sk-or-v1-secret-555"

    fenced_reply = (
        "Let me click the center button:\n"
        "```json\n"
        '{"actions": [{"action_type": "click", "x": 500, "y": 500}, {"action_type": "key", "key": "q"}]}\n'
        "```"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {secret}"
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": fenced_reply}}]})

    pixel_adapter = OpenRouterVLMAdapter(api_key=secret, coord_space="pixel", transport=httpx.MockTransport(handler))
    pixel_adapter.reset_episode("single_table", DEFAULT_VIEWPORT)
    px_acts = pixel_adapter.act(_make_obs(0))
    assert [(a.action_type, a.x, a.y, a.key) for a in px_acts] == [
        (VisualActionType.CLICK, 500, 500, None),
        (VisualActionType.KEY, None, None, "q"),
    ]

    norm_adapter = OpenRouterVLMAdapter(api_key=secret, coord_space="norm1000", transport=httpx.MockTransport(handler))
    norm_adapter.reset_episode("single_table", DEFAULT_VIEWPORT)
    norm_acts = norm_adapter.act(_make_obs(1))
    assert [(a.action_type, a.x, a.y, a.key) for a in norm_acts] == [
        (VisualActionType.CLICK, 640, 400, None),
        (VisualActionType.KEY, None, None, "q"),
    ]

    sys_prompt = captured[0]["messages"][0]["content"]
    assert "end_x" in sys_prompt and "end_y" in sys_prompt

    img_url = captured[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")
    with _decode_png_bytes(img_url.split(",", 1)[1]) as im:
        assert im.size == (1280, 800)

    # Malformed VLM outputs must gracefully fall back to WAIT(250ms) instead of raising
    malformed_reply = json.dumps(
        {
            "actions": [
                {"action_type": "drag", "x": 100, "y": 200},
                {"action_type": "click", "x": 100},
                {"action_type": "click", "x": "not-a-number", "y": 200},
                {"action_type": "key", "key": ""},
                {"action_type": "wait", "duration_ms": "abc"},
            ]
        }
    )

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"choices": [{"message": {"content": malformed_reply}}]})

    bad_adapter = OpenRouterVLMAdapter(api_key=secret, transport=httpx.MockTransport(malformed_handler))
    bad_adapter.reset_episode("single_table", DEFAULT_VIEWPORT)
    fallback_acts = bad_adapter.act(_make_obs(2))
    assert len(fallback_acts) == 1
    assert fallback_acts[0].action_type == VisualActionType.WAIT and fallback_acts[0].duration_ms == 250
    assert bad_adapter._parse_action_item({"action_type": "key", "text": "q"}) is not None
    assert bad_adapter._parse_action_item({"action_type": "key", "text": "q"}).key == "q"  # type: ignore[union-attr]

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden", request=request)

    err_adapter = OpenRouterVLMAdapter(
        api_key=secret,
        base_url=f"https://openrouter.ai/api/v1/{secret}",
        transport=httpx.MockTransport(err_handler),
    )
    with pytest.raises(RuntimeError) as exc_info:
        err_adapter.act(_make_obs(0))
    assert "403" in str(exc_info.value) and "[REDACTED]" in str(exc_info.value) and secret not in str(exc_info.value)


def test_live_docker_evaluate_visual_single_table_and_tournament(live_docker: LiveDockerTarget) -> None:
    """Run rotational single-table and peeking multi-table tournament benchmarks against live Docker stack."""
    st_agent = build_visual_agent("scripted", seed=11)
    st_report = evaluate_visual_single_table(
        st_agent,
        num_deals=1,
        num_players=2,
        rotate_seats=True,
        opponents=("calling_station",),
        base_seed=4200,
        max_visual_steps=40,
        server_url=live_docker.server_url,
        sandbox_uds_path=live_docker.sandbox_uds_path,
        admin_token=live_docker.admin_token,
    )
    assert isinstance(st_report, VisualSingleTableReport)
    assert st_report.total_hands == 2
    assert st_report.completed_hands == 2
    assert st_report.completion_rate == pytest.approx(1.0)
    assert st_report.mean_visual_steps_per_hand >= 1.0
    assert st_report.mean_gui_latency_ms > 0.0
    assert "scripted_gui_baseline" in st_report.format_summary()

    t_agent = ScriptedGUIBaseline(peek_tables=True, simulate_to_finish=True, seed=7, raise_prob=0.5, fold_prob=0.2)
    t_report = evaluate_visual_tournament(
        t_agent,
        num_tournaments=1,
        num_players=12,
        max_seats=9,
        opponents=("tag", "lag", "calling_station"),
        base_seed=9100,
        hands_per_level=1,
        rebuy_max_level=0,
        max_rebuys_per_player=0,
        allow_bot_rebuys=False,
        max_visual_steps=200,
        server_url=live_docker.server_url,
        sandbox_uds_path=live_docker.sandbox_uds_path,
        admin_token=live_docker.admin_token,
    )
    assert isinstance(t_report, VisualTournamentReport)
    assert t_report.num_tournaments == 1
    assert t_report.completed_tournaments == 1
    assert t_report.total_table_peeks >= 1
    assert t_report.mean_visual_steps >= 1.0
    assert t_report.mean_step_latency_ms > 0.0
    assert "Visual Tournament (9-max BBA)" in t_report.format_summary()


def test_live_docker_visual_eval_cli_single_table_and_tournament_json(
    live_docker: LiveDockerTarget, tmp_path: Path
) -> None:
    """Invoke pokerguac-visual-eval CLI in both modes with --output-json and validate JSON scorecards."""
    st_json = tmp_path / "single_table_report.json"
    rc1 = visual_eval_main(
        [
            "--adapter", "scripted",
            "--format", "single_table",
            "--num-deals", "1",
            "--players", "2",
            "--opponents", "calling_station",
            "--seed", "5100",
            "--max-visual-steps", "40",
            "--server-url", live_docker.server_url,
            "--sandbox-uds", live_docker.sandbox_uds_path,
            "--admin-token", live_docker.admin_token,
            "--output-json", str(st_json),
        ]
    )
    assert rc1 == 0
    st_data = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_data["agent_name"] == "scripted_gui_baseline"
    assert st_data["total_hands"] == 2
    assert st_data["completed_hands"] == 2
    assert "bb_per_100" in st_data and "ci_95_bb_per_100" in st_data

    t_json = tmp_path / "tournament_report.json"
    rc2 = visual_eval_main(
        [
            "--adapter", "scripted",
            "--format", "tournament",
            "--num-tournaments", "1",
            "--players", "12",
            "--max-seats", "9",
            "--opponents", "tag,lag,calling_station",
            "--hands-per-level", "1",
            "--rebuy-max-level", "0",
            "--max-rebuys", "0",
            "--no-bot-rebuys",
            "--seed", "6200",
            "--max-visual-steps", "200",
            "--server-url", live_docker.server_url,
            "--sandbox-uds", live_docker.sandbox_uds_path,
            "--admin-token", live_docker.admin_token,
            "--output-json", str(t_json),
        ]
    )
    assert rc2 == 0
    t_data = json.loads(t_json.read_text(encoding="utf-8"))
    assert t_data["agent_name"] == "scripted_gui_baseline"
    assert t_data["num_tournaments"] == 1
    assert t_data["completed_tournaments"] == 1
    assert t_data["num_players"] == 12
    assert t_data["max_seats"] == 9
    assert "roi_pct" in t_data and "win_pct_1st" in t_data and "itm_pct" in t_data
