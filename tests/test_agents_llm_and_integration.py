"""Tests for SymbolicLLMAgent, HTTP backends, package exports, CLI Deep CFR/eval, and Web App baselines."""

from __future__ import annotations

from email.message import Message
import io
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

from fastapi.testclient import TestClient
import numpy as np
import pytest

import pokerguac.agents as agents_pkg
from pokerguac.agents import (
    AdvantageNetwork,
    AnthropicMessagesBackend,
    DeepCFRTrainer,
    EquityPotOddsAgent,
    LLMBackend,
    MaskedActorCritic,
    NeuralPolicyAgent,
    OfflineHeuristicLLMBackend,
    OpenAICompatibleBackend,
    ReservoirBuffer,
    SymbolicLLMAgent,
    SymbolicLLMStats,
    TabularCFRPlusSolver,
    TabularDCFRSolver,
    TabularLeducCFRAgent,
    compute_leduc_exploitability,
    estimate_showdown_equity,
    format_symbolic_poker_prompt,
    parse_symbolic_llm_action,
)
from pokerguac.agents.cli import main as cli_main
from pokerguac.app import AppConfig, PokerSession, create_app
import pokerguac.app.session as session_mod
from pokerguac.core.cards import cards_from_str
from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import PokerAction, RawAction
from pokerguac.envs.encoder import ACTION_DIM, OBS_DIM, encode_obs_dict


def test_agents_package_exports_new_baselines() -> None:
    expected = (
        "estimate_showdown_equity",
        "EquityPotOddsAgent",
        "TabularDCFRSolver",
        "TabularCFRPlusSolver",
        "TabularLeducCFRAgent",
        "compute_leduc_exploitability",
        "ReservoirBuffer",
        "AdvantageNetwork",
        "DeepCFRTrainer",
        "SymbolicLLMStats",
        "LLMBackend",
        "AnthropicMessagesBackend",
        "OpenAICompatibleBackend",
        "OfflineHeuristicLLMBackend",
        "SymbolicLLMAgent",
        "format_symbolic_poker_prompt",
        "parse_symbolic_llm_action",
    )
    for sym in expected:
        assert hasattr(agents_pkg, sym), f"Missing export {sym!r} in pokerguac.agents"
        assert sym in agents_pkg.__all__


def test_format_symbolic_poker_prompt_strict_pomdp_anti_leak() -> None:
    engine = PokerEngine(max_seats=6, sb=50, bb=100)
    for seat_idx in range(6):
        engine.seat_player(seat_idx, f"p{seat_idx}", 10_000)
    engine.start_hand(seed=17, reset_stacks=10_000)

    # Advance into flop with some action history and revealed board cards.
    engine.step_raw(RawAction(kind="raise_to", raise_to=300))
    actor = engine.actor_seat
    assert actor is not None

    engine.seats[actor].hole_cards = tuple(cards_from_str("As Kd"))  # type: ignore[assignment]
    obs_before = encode_obs_dict(engine, actor)
    prompt_before = format_symbolic_poker_prompt(obs_before)

    # Mutate all opponents' hidden hole cards inside PokerEngine.
    for seat in engine.seats:
        if seat.occupied and seat.seat_idx != actor:
            seat.hole_cards = tuple(cards_from_str("2c 3d"))  # type: ignore[assignment]

    obs_after = encode_obs_dict(engine, actor)
    prompt_after = format_symbolic_poker_prompt(obs_after)

    assert prompt_before == prompt_after
    assert "Street: PREFLOP" in prompt_before
    assert "Hero Hole Cards: As Kd" in prompt_before
    assert "Revealed Board Cards: (none)" in prompt_before
    assert "Pot (BB):" in prompt_before
    assert "Cost to Call (BB):" in prompt_before
    assert "Pot Odds (%):" in prompt_before
    assert "Effective Stack (BB):" in prompt_before
    assert "Relative Seat Table State:" in prompt_before
    assert "Sliding Action History:" in prompt_before
    assert "Legal Actions:" in prompt_before
    assert "CHECK_CALL" in prompt_before
    assert '{"action": "<ACTION_NAME>", "reasoning": "<short rationale>"}' in prompt_before
    assert "2c" not in prompt_before and "3d" not in prompt_before


def test_parse_symbolic_llm_action_valid_fenced_illegal_and_malformed() -> None:
    mask_facing_bet = np.array([1, 1, 0, 1, 1, 1], dtype=bool)

    # 1. Valid direct JSON
    act_id, parsed_ok, illegal = parse_symbolic_llm_action(
        '{"action": "BET_75_POT", "reasoning": "Value bet top pair."}',
        mask_facing_bet,
    )
    assert (act_id, parsed_ok, illegal) == (int(PokerAction.BET_75_POT), True, False)

    # 2. Markdown code-fenced JSON with surrounding commentary
    fenced = (
        "Let's analyze pot odds first.\n"
        "```json\n"
        '{"action": "CHECK_CALL", "reasoning": "Good price to call."}\n'
        "```\n"
        "Done."
    )
    act_id, parsed_ok, illegal = parse_symbolic_llm_action(fenced, mask_facing_bet)
    assert (act_id, parsed_ok, illegal) == (int(PokerAction.CHECK_CALL), True, False)

    # 3. Illegal action (BET_33_POT is masked out) -> fallback to CHECK_CALL
    act_id, parsed_ok, illegal = parse_symbolic_llm_action(
        '{"action": "BET_33_POT", "reasoning": "Small raise"}',
        mask_facing_bet,
    )
    assert (act_id, parsed_ok, illegal) == (int(PokerAction.CHECK_CALL), True, True)

    # 4. Illegal action when CHECK_CALL is ALSO masked out -> fallback to first legal action
    mask_no_call = np.array([1, 0, 0, 0, 0, 1], dtype=bool)
    act_id, parsed_ok, illegal = parse_symbolic_llm_action(
        '{"action": "CHECK_CALL", "reasoning": "Try call"}',
        mask_no_call,
    )
    assert (act_id, parsed_ok, illegal) == (int(PokerAction.FOLD), True, True)

    # 5. Malformed non-JSON response -> parsed_ok=False, fallback to CHECK_CALL
    act_id, parsed_ok, illegal = parse_symbolic_llm_action(
        "I think I should go all-in here maybe?",
        mask_facing_bet,
    )
    assert (act_id, parsed_ok, illegal) == (int(PokerAction.CHECK_CALL), False, False)

    # 6. Unknown action token inside JSON -> parsed_ok=False
    act_id, parsed_ok, illegal = parse_symbolic_llm_action(
        '{"action": "DO_BACKFLIP", "reasoning": "oops"}',
        mask_facing_bet,
    )
    assert (act_id, parsed_ok, illegal) == (int(PokerAction.CHECK_CALL), False, False)


def test_symbolic_llm_agent_telemetry_and_offline_backend() -> None:
    class _ScriptedBackend:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
            self.prompts: list[str] = []

        def complete(self, prompt: str) -> str:
            self.prompts.append(prompt)
            return self._responses.pop(0)

    engine = PokerEngine(max_seats=2, sb=50, bb=100)
    engine.seat_player(0, "p0", 10_000)
    engine.seat_player(1, "p1", 10_000)
    engine.start_hand(seed=99, reset_stacks=10_000)
    assert engine.actor_seat is not None
    obs = encode_obs_dict(engine, engine.actor_seat)
    mask = obs["action_mask"]

    # Find one illegal action for this state to trigger illegal_attempts.
    illegal_idx = int(np.flatnonzero(mask == 0)[0]) if np.any(mask == 0) else 0
    illegal_name = PokerAction(illegal_idx).name

    scripted = _ScriptedBackend(
        [
            '{"action": "CHECK_CALL", "reasoning": "Call preflop"}',
            f'{{"action": "{illegal_name}", "reasoning": "Try illegal"}}',
            "NOT VALID JSON AT ALL",
        ]
    )
    assert isinstance(scripted, LLMBackend)

    agent = SymbolicLLMAgent(backend=scripted)
    assert agent.name == "SymbolicLLM"

    p1 = agent.action_probs(obs)
    assert p1[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0)

    p2 = agent.action_probs(obs)
    assert np.all(p2[mask == 0] == 0.0)
    assert float(p2.sum()) == pytest.approx(1.0)

    p3 = agent.action_probs(obs)
    assert p3[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0)

    assert agent.stats.calls == 3
    assert agent.stats.valid_parses == 2
    assert agent.stats.illegal_attempts == 1
    assert agent.stats.fallbacks == 2
    assert agent.stats.total_latency_ms >= 0.0
    assert len(scripted.prompts) == 3

    # OfflineHeuristicLLMBackend works end-to-end with zero network calls.
    offline_agent = SymbolicLLMAgent()
    assert isinstance(offline_agent.backend, OfflineHeuristicLLMBackend)
    offline_probs = offline_agent.action_probs(obs)
    assert offline_probs.shape == (ACTION_DIM,)
    assert np.all(offline_probs[mask == 0] == 0.0)
    assert float(offline_probs.sum()) == pytest.approx(1.0)
    assert offline_agent.stats.calls == 1
    assert offline_agent.stats.valid_parses == 1
    assert offline_agent.stats.illegal_attempts == 0
    assert offline_agent.stats.fallbacks == 0


def test_http_llm_backends_mocked_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_requests: list[dict[str, Any]] = []

    class _FakeResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResponse:
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8")) if req.data else {}
        captured_requests.append(
            {
                "url": req.full_url,
                "headers": headers,
                "body": body,
                "timeout": timeout,
            }
        )
        if "anthropic" in req.full_url:
            return _FakeResponse(
                {
                    "content": [
                        {"type": "text", "text": '{"action": "BET_POT", "reasoning": "Value"}'}
                    ]
                }
            )
        return _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"action": "CHECK_CALL", "reasoning": "Pot control"}'
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    anthropic = AnthropicMessagesBackend(
        api_key="sk-ant-test-key",
        model="claude-test-model",
    )
    ant_out = anthropic.complete("Prompt A")
    assert '"BET_POT"' in ant_out
    assert captured_requests[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert captured_requests[0]["headers"]["x-api-key"] == "sk-ant-test-key"
    assert captured_requests[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert captured_requests[0]["body"]["model"] == "claude-test-model"
    assert captured_requests[0]["body"]["messages"][0]["content"] == "Prompt A"

    openai_backend = OpenAICompatibleBackend(
        api_key="sk-openai-test-key",
        model="gpt-test-model",
        base_url="https://openrouter.example/api/v1",
    )
    oai_out = openai_backend.complete("Prompt B")
    assert '"CHECK_CALL"' in oai_out
    assert captured_requests[1]["url"] == "https://openrouter.example/api/v1/chat/completions"
    assert captured_requests[1]["headers"]["authorization"] == "Bearer sk-openai-test-key"
    assert captured_requests[1]["body"]["model"] == "gpt-test-model"
    assert captured_requests[1]["body"]["messages"][1]["content"] == "Prompt B"


def test_cli_train_deep_cfr_and_eval_baselines(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    deep_cfr_ckpt = tmp_path / "deep_cfr.pt"
    rc_train = cli_main(
        [
            "train",
            "--algo",
            "deep_cfr",
            "--game",
            "nlhe",
            "--iterations",
            "2",
            "--traversals-per-iter",
            "4",
            "--advantage-steps",
            "4",
            "--strategy-steps",
            "8",
            "--buffer-size",
            "256",
            "--minibatch-size",
            "16",
            "--hidden-dim",
            "32",
            "--num-blocks",
            "1",
            "--table-formats",
            "2",
            "--device",
            "cpu",
            "--output",
            str(deep_cfr_ckpt),
        ]
    )
    assert rc_train == 0
    assert deep_cfr_ckpt.is_file()
    loaded = NeuralPolicyAgent.load_checkpoint(deep_cfr_ckpt, map_location="cpu")
    assert loaded.checkpoint_metadata["algorithm"] == "deep_cfr"

    # Evaluate equity baseline via CLI
    rc_eq = cli_main(
        [
            "eval",
            "--agent",
            "equity",
            "--opponents",
            "random,nit",
            "--num-players",
            "2",
            "--num-deals",
            "4",
        ]
    )
    assert rc_eq == 0

    # Evaluate deep_cfr checkpoint and symbolic_llm via CLI
    rc_dcfr = cli_main(
        [
            "eval",
            "--agent",
            "deep_cfr",
            "--checkpoint",
            str(deep_cfr_ckpt),
            "--opponents",
            "symbolic_llm",
            "--num-players",
            "2",
            "--num-deals",
            "4",
            "--no-allow-remote",
        ]
    )
    assert rc_dcfr == 0

    # Leduc Deep CFR train + --leduc-exploitability CLI mode
    leduc_ckpt = tmp_path / "leduc_deep_cfr.pt"
    rc_leduc_train = cli_main(
        [
            "train",
            "--algo",
            "deep_cfr",
            "--game",
            "leduc",
            "--iterations",
            "2",
            "--traversals-per-iter",
            "10",
            "--advantage-steps",
            "5",
            "--strategy-steps",
            "10",
            "--buffer-size",
            "512",
            "--minibatch-size",
            "32",
            "--hidden-dim",
            "32",
            "--num-blocks",
            "1",
            "--device",
            "cpu",
            "--output",
            str(leduc_ckpt),
        ]
    )
    assert rc_leduc_train == 0
    assert leduc_ckpt.is_file()

    capsys.readouterr()
    rc_exp = cli_main(
        [
            "eval",
            "--agent",
            "deep_cfr",
            "--checkpoint",
            str(leduc_ckpt),
            "--leduc-exploitability",
            "--no-allow-remote",
        ]
    )
    assert rc_exp == 0
    exp_stdout = capsys.readouterr().out
    assert "NashConv=" in exp_stdout
    assert "exploitability=" in exp_stdout


def test_fastapi_bots_and_play_spectator_sessions_with_new_baselines(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = tmp_path / "logs"

    cfg = AppConfig(
        checkpoint_dir=ckpt_dir,
        log_dir=log_dir,
        admin_token="test-admin-token",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Before deep_cfr.pt exists: equity and symbolic_llm are available, deep_cfr is not.
    bots_before = {b["id"]: b for b in client.get("/api/bots").json()["bots"]}
    assert bots_before["equity"]["available"] is True
    assert bots_before["symbolic_llm"]["available"] is True
    assert bots_before["deep_cfr"]["available"] is False

    # Index HTML exposes the new preset options.
    html = client.get("/").text
    assert 'value="deep_cfr"' in html
    assert 'value="equity"' in html
    assert 'value="symbolic_llm"' in html

    # Save a valid temporary deep_cfr.pt checkpoint.
    dcfr_agent = NeuralPolicyAgent(
        model=MaskedActorCritic(obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=32, num_blocks=1),
        device="cpu",
        name="DeepCFR",
    )
    dcfr_agent.save_checkpoint(ckpt_dir / "deep_cfr.pt", metadata={"algorithm": "deep_cfr"})

    bots_after = {b["id"]: b for b in client.get("/api/bots").json()["bots"]}
    assert bots_after["deep_cfr"]["available"] is True

    # 1. Play session vs equity, deep_cfr, and symbolic_llm
    play_resp = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 4,
            "human_seat": 0,
            "bot_types": ["equity", "deep_cfr", "symbolic_llm"],
            "seed": 123,
            "allow_remote_checkpoints": False,
        },
    )
    assert play_resp.status_code == 200, play_resp.text
    play_data = play_resp.json()
    sid = play_data["session_id"]
    token = play_data["seat_token"]
    play_state = play_data["state"]
    assert play_state["seats"][1]["bot_type"] == "equity"
    assert play_state["seats"][2]["bot_type"] == "deep_cfr"
    assert play_state["seats"][3]["bot_type"] == "symbolic_llm"

    if play_state["hand_in_progress"] and play_state["actor_seat"] == 0:
        act_resp = client.post(
            f"/api/sessions/{sid}/action",
            headers={"X-Seat-Token": token},
            json={"discrete_action": int(PokerAction.CHECK_CALL)},
        )
        assert act_resp.status_code == 200, act_resp.text

    # 2. Spectator session with HUD across equity, deep_cfr, and symbolic_llm
    spec_resp = client.post(
        "/api/sessions",
        json={
            "mode": "spectator",
            "num_players": 3,
            "bot_types": ["equity", "deep_cfr", "symbolic_llm"],
            "seed": 456,
            "allow_remote_checkpoints": False,
        },
    )
    assert spec_resp.status_code == 200, spec_resp.text
    spec_data = spec_resp.json()
    spec_sid = spec_data["session_id"]
    spec_token = spec_data["seat_token"]

    observed_bot_types: set[str] = set()
    for _ in range(12):
        st = client.get(
            f"/api/sessions/{spec_sid}/state",
            headers={"X-Seat-Token": spec_token},
        ).json()
        if not st["hand_in_progress"]:
            break
        step_res = client.post(
            f"/api/sessions/{spec_sid}/step",
            headers={"X-Seat-Token": spec_token},
        )
        assert step_res.status_code == 200, step_res.text
        hud = step_res.json()["hud"]
        assert hud is not None
        observed_bot_types.add(hud["bot_type"])
        probs = np.asarray(hud["action_probs"], dtype=float)
        mask = np.asarray(hud["action_mask"], dtype=bool)
        assert np.all(probs[~mask] == 0.0)
        assert float(probs.sum()) == pytest.approx(1.0, abs=1e-4)

    assert len(observed_bot_types) >= 2


def test_symbolic_llm_backend_error_fallback_redaction_and_session_survival(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret_key = "sk-super-secret-api-key-999"

    engine = PokerEngine(max_seats=2, sb=50, bb=100)
    engine.seat_player(0, "p0", 10_000)
    engine.seat_player(1, "p1", 10_000)
    engine.start_hand(seed=77, reset_stacks=10_000)
    assert engine.actor_seat is not None
    obs = encode_obs_dict(engine, engine.actor_seat)
    mask = np.asarray(obs["action_mask"], dtype=bool)

    # 1. HTTP 429 HTTPError fallback with CHECK_CALL legal
    def _raise_http_429(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        hdrs = Message()
        hdrs["x-echo-key"] = secret_key
        raise urllib.error.HTTPError(
            url=f"{req.full_url}?key={secret_key}",
            code=429,
            msg=f"Rate limit exceeded for key {secret_key}",
            hdrs=hdrs,
            fp=io.BytesIO(f"error for {secret_key}".encode("utf-8")),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_http_429)

    ant_backend = AnthropicMessagesBackend(api_key=secret_key, model="claude-test")
    agent_429 = SymbolicLLMAgent(backend=ant_backend)
    probs_429 = agent_429.action_probs(obs)
    assert agent_429.stats.calls == 1
    assert agent_429.stats.backend_errors == 1
    assert agent_429.stats.fallbacks == 1
    assert agent_429.stats.valid_parses == 0
    assert agent_429.last_response == ""
    assert probs_429[int(PokerAction.CHECK_CALL)] == pytest.approx(1.0)
    assert np.all(probs_429[~mask] == 0.0)

    # With fallback_on_error=False, exception re-raises with zero API-key leakage.
    strict_ant = SymbolicLLMAgent(backend=ant_backend, fallback_on_error=False)
    with pytest.raises(Exception) as exc_http:
        strict_ant.action_probs(obs)
    assert secret_key not in str(exc_http.value)
    assert secret_key not in repr(exc_http.value)
    assert exc_http.value.__cause__ is None

    # 2. TimeoutError fallback when CHECK_CALL is masked out -> first legal action
    def _raise_timeout(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        raise TimeoutError(f"timed out contacting upstream with {secret_key}")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_timeout)

    oai_backend = OpenAICompatibleBackend(api_key=secret_key, model="gpt-test")
    agent_timeout = SymbolicLLMAgent(backend=oai_backend)
    no_call_mask = np.array([1, 0, 0, 0, 0, 1], dtype=bool)
    obs_no_call = {
        "observation": obs["observation"].copy(),
        "action_mask": no_call_mask,
    }
    probs_timeout = agent_timeout.action_probs(obs_no_call)
    assert agent_timeout.stats.calls == 1
    assert agent_timeout.stats.backend_errors == 1
    assert agent_timeout.stats.fallbacks == 1
    assert agent_timeout.last_response == ""
    assert probs_timeout[int(PokerAction.FOLD)] == pytest.approx(1.0)
    assert np.all(probs_timeout[~no_call_mask] == 0.0)

    strict_oai = SymbolicLLMAgent(backend=oai_backend, fallback_on_error=False)
    with pytest.raises(TimeoutError) as exc_to:
        strict_oai.action_probs(obs)
    assert secret_key not in str(exc_to.value)
    assert secret_key not in repr(exc_to.value)

    # 3. Unexpected JSON / URLError payloads never echo raw proxy payloads or API keys
    class _FakeResp:
        def __init__(self, payload: Any) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _bad_json_payload(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        return _FakeResp({"error": {"message": f"proxy rejected {secret_key}"}, "code": 502})

    monkeypatch.setattr(urllib.request, "urlopen", _bad_json_payload)
    with pytest.raises(ValueError) as exc_json_ant:
        ant_backend.complete("prompt")
    assert secret_key not in str(exc_json_ant.value)
    assert "type=dict" in str(exc_json_ant.value)
    assert "['code', 'error']" in str(exc_json_ant.value)

    with pytest.raises(ValueError) as exc_json_oai:
        oai_backend.complete("prompt")
    assert secret_key not in str(exc_json_oai.value)
    assert "type=dict" in str(exc_json_oai.value)
    assert "['code', 'error']" in str(exc_json_oai.value)

    def _raise_url_err(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        raise urllib.error.URLError(f"tunnel failed for bearer {secret_key}")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_url_err)
    with pytest.raises(RuntimeError) as exc_url:
        oai_backend.complete("prompt")
    assert secret_key not in str(exc_url.value)
    assert "[REDACTED]" in str(exc_url.value)

    # 4. Mid-hand PokerSession / FastAPI survival without HTTP 500 on live HTTP 429 errors
    monkeypatch.setenv("POKERGUAC_LLM_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", secret_key)
    monkeypatch.setattr(urllib.request, "urlopen", _raise_http_429)

    cfg = AppConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        admin_token="adm",
    )
    app = create_app(cfg)
    client = TestClient(app)

    create_resp = client.post(
        "/api/sessions",
        json={
            "mode": "play",
            "num_players": 2,
            "human_seat": 0,
            "bot_types": ["symbolic_llm"],
            "seed": 31,
            "allow_remote_checkpoints": False,
        },
    )
    assert create_resp.status_code == 200, create_resp.text
    sess_data = create_resp.json()
    sid = sess_data["session_id"]
    tok = sess_data["seat_token"]
    state = sess_data["state"]

    # Step human through the hand while SymbolicLLM encounters 429 on every bot turn
    for _ in range(10):
        if not state["hand_in_progress"]:
            break
        if state["actor_seat"] == 0:
            act_resp = client.post(
                f"/api/sessions/{sid}/action",
                headers={"X-Seat-Token": tok},
                json={"discrete_action": int(PokerAction.CHECK_CALL)},
            )
            assert act_resp.status_code == 200, act_resp.text
            state = act_resp.json()["state"]

    session_obj = app.state.session_manager.get_session(sid)
    bot_policy = session_obj.seat_policies[1]
    assert isinstance(bot_policy, SymbolicLLMAgent)
    assert bot_policy.stats.backend_errors >= 1
    assert bot_policy.stats.fallbacks >= 1


def test_poker_session_invokes_llm_backend_once_per_bot_decision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    complete_calls = 0

    class _CountingBackend:
        def complete(self, prompt: str) -> str:
            nonlocal complete_calls
            complete_calls += 1
            return '{"action": "CHECK_CALL", "reasoning": "Single call check."}'

    orig_load_bot = session_mod.load_bot_policy

    def _patched_load_bot(
        bot_type: str,
        config: AppConfig,
        *,
        allow_remote: bool = False,
        policy_cache: dict[str, Any] | None = None,
    ) -> Any:
        if bot_type.strip().lower() == "symbolic_llm":
            return SymbolicLLMAgent(backend=_CountingBackend())
        return orig_load_bot(
            bot_type,
            config,
            allow_remote=allow_remote,
            policy_cache=policy_cache,
        )

    monkeypatch.setattr(session_mod, "load_bot_policy", _patched_load_bot)

    cfg = AppConfig(
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        admin_token="adm",
    )
    app = create_app(cfg)
    telemetry = app.state.telemetry

    # 1. Play mode: every bot turn calls complete() strictly once.
    play_sess = PokerSession(
        config=cfg,
        telemetry=telemetry,
        mode="play",
        num_players=2,
        human_seat=0,
        bot_types=["symbolic_llm"],
        seed=88,
        allow_remote_checkpoints=False,
    )
    while play_sess.engine.hand_in_progress:
        if play_sess.engine.actor_seat == 0:
            play_sess.submit_human_action(
                play_sess.client_token,
                discrete_action=int(PokerAction.CHECK_CALL),
            )
    bot_turns_play = sum(
        1 for entry in play_sess._hand_action_entries if not entry["is_human"]
    )
    assert bot_turns_play >= 2
    assert complete_calls == bot_turns_play

    # 2. Spectator mode: across a complete hand, complete() is called once per bot decision.
    complete_calls = 0
    spec_sess = PokerSession(
        config=cfg,
        telemetry=telemetry,
        mode="spectator",
        num_players=2,
        bot_types=["symbolic_llm", "symbolic_llm"],
        seed=89,
        allow_remote_checkpoints=False,
    )
    while spec_sess.engine.hand_in_progress:
        spec_sess.step_spectator(spec_sess.client_token)
    bot_turns_spec = len(spec_sess._hand_action_entries)
    assert bot_turns_spec >= 2
    assert complete_calls == bot_turns_spec


def test_cli_eval_tabular_cfr_routes_to_leduc_and_rejects_nlhe_opponents(
    capsys: pytest.CaptureFixture[str],
) -> None:
    capsys.readouterr()
    rc = cli_main(
        [
            "eval",
            "--agent",
            "tabular_cfr",
            "--num-deals",
            "60",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Leduc Duplicate Report" in out
    assert "LeducRandomLegal" in out
    assert "LeducPassive" in out

    with pytest.raises(ValueError, match="3-action Leduc"):
        cli_main(
            [
                "eval",
                "--agent",
                "tabular_cfr",
                "--opponents",
                "nit,tag",
            ]
        )
