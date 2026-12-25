"""Phase 6 Computer-Use model adapters and deterministic GUI baseline."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import io
import json
import os
import random
import re
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import httpx
import numpy as np
from PIL import Image

from pokerguac.envs.visual.protocol import DEFAULT_VIEWPORT, VisualAction, VisualActionType, VisualObservation

if TYPE_CHECKING:
    from pokerguac.envs.visual.env import PokerGuacVisualEnv

_ENV_SECRET_NAMES: tuple[str, ...] = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_KEY_ALIASES: dict[str, str] = {
    "ctrl": "Control", "control": "Control", "control_l": "Control", "control_r": "Control", "alt": "Alt",
    "option": "Alt", "shift": "Shift", "meta": "Meta", "super": "Meta", "cmd": "Meta", "command": "Meta",
    "win": "Meta", "return": "Enter", "enter": "Enter", "kp_enter": "Enter", "esc": "Escape", "escape": "Escape",
    "backspace": "Backspace", "tab": "Tab", "space": "Space", "spacebar": "Space", "delete": "Delete", "del": "Delete",
    "up": "ArrowUp", "arrowup": "ArrowUp", "arrow_up": "ArrowUp", "down": "ArrowDown", "arrowdown": "ArrowDown",
    "arrow_down": "ArrowDown", "left": "ArrowLeft", "arrowleft": "ArrowLeft", "arrow_left": "ArrowLeft",
    "right": "ArrowRight", "arrowright": "ArrowRight", "arrow_right": "ArrowRight", "pageup": "PageUp",
    "page_up": "PageUp", "prior": "PageUp", "pagedown": "PageDown", "page_down": "PageDown", "next": "PageDown",
    "home": "Home", "end": "End",
}


@runtime_checkable
class VisualComputerUseAgent(Protocol):
    """Protocol implemented by Phase 6 visual poker agents and model adapters."""

    @property
    def name(self) -> str: ...

    def reset_episode(
        self, game_format: Literal["single_table", "tournament"] = "single_table", viewport: tuple[int, int] = DEFAULT_VIEWPORT
    ) -> None: ...

    def act(self, obs: VisualObservation, *, env: PokerGuacVisualEnv | None = None) -> list[VisualAction]: ...


def encode_obs_png_base64(obs: VisualObservation) -> str:
    """Encode a ``VisualObservation`` RGB frame as a base64 PNG string."""
    arr = np.asarray(obs.rgb_pixels)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
    img = Image.fromarray(arr)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def clamp_xy(x: int | float, y: int | float, viewport: tuple[int, int] = DEFAULT_VIEWPORT) -> tuple[int, int]:
    """Clamp ``(x, y)`` pixel coordinates into ``[0, width - 1] x [0, height - 1]``."""
    w, h = max(1, int(viewport[0])), max(1, int(viewport[1]))
    return max(0, min(w - 1, int(round(float(x))))), max(0, min(h - 1, int(round(float(y)))))


def _redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    out = str(text)
    candidates = [s.strip() for s in extra_secrets if isinstance(s, str) and s.strip()]
    candidates.extend(v for k in _ENV_SECRET_NAMES if (v := os.environ.get(k, "").strip()))
    for secret in candidates:
        if secret in out:
            out = out.replace(secret, "[REDACTED]")
    return out


def _normalize_key_chord(raw: str | Sequence[str]) -> str:
    if isinstance(raw, str):
        if raw == " ":
            return "Space"
        tokens = [tok.strip() for tok in raw.split("+") if tok.strip()]
    else:
        tokens = [str(tok).strip() for tok in raw if str(tok).strip()]
    if not tokens:
        return "Enter"
    has_mod, mapped = len(tokens) > 1, []
    for idx, tok in enumerate(tokens):
        if (alias := _KEY_ALIASES.get(tok.lower())) is not None:
            mapped.append(alias)
        elif has_mod and idx == len(tokens) - 1 and len(tok) == 1 and tok.isalpha():
            mapped.append(tok.lower())
        else:
            mapped.append(tok)
    return "+".join(mapped)


def _build_task_instructions(game_format: Literal["single_table", "tournament"], viewport: tuple[int, int]) -> str:
    w, h = int(viewport[0]), int(viewport[1])
    base = (
        f"You are playing No-Limit Texas Hold'em Poker in a {w}x{h} browser GUI. "
        "Inspect the screenshot carefully and use GUI actions to play profitably.\n"
        "- Poker buttons: Fold [F], Check/Call [C], 33% Pot [1], 75% Pot [2], Pot [3], All-In [A].\n"
        "- Custom bet: click or press [B] for bet input, enter amount, then click Raise To or press Enter.\n"
        "- Confirm All-In modal: Confirm All-In / Cancel. Between hands/rounds: click Next Hand or Next Round."
    )
    if game_format == "tournament":
        return (
            f"{base}\n"
            "- Tournament navigation: Prev [Q] / Next [R] table buttons (or hotkeys Q/R) and Return to My Table.\n"
            "- Tournament modals: Re-buy (Re-buy / Decline) and Post-Bust "
            "(Simulate to Finish / Spectate Remaining, plus banner Next Round / Simulate to Finish)."
        )
    return base


def _extract_json_dict(response_text: str) -> dict[str, Any] | None:
    text = response_text.strip()
    if not text:
        return None
    candidates = [m.group(1).strip() for m in _FENCE_RE.finditer(text) if m.group(1).strip()] + [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = cand.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(cand[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = cand.find("{", idx + 1)
    return None


def _has_xy(seq: object) -> bool:
    return isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)) and len(seq) >= 2


def _map_button(raw: object) -> Literal["left", "right", "middle"]:
    val = str(raw or "left").strip().lower()
    return "right" if val == "right" else ("middle" if val in ("wheel", "middle") else "left")


class _BaseHTTPAdapter:
    """Shared HTTP client lifecycle, key resolution, and secret-redacted POST helper."""

    def __init__(
        self, *, api_key: str | None = None, timeout: float = 60.0,
        client: httpx.Client | None = None, transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(transport=transport, timeout=float(timeout))
        self._game_format: Literal["single_table", "tournament"] = "single_table"
        self._viewport: tuple[int, int] = DEFAULT_VIEWPORT

    def _resolve_key(self, env_names: Sequence[str]) -> str:
        key = self.api_key.strip() if self.api_key is not None else ""
        if not key:
            for name in env_names:
                if val := os.environ.get(name, "").strip():
                    key = val
                    break
        if not key:
            raise RuntimeError(f"{' or '.join(env_names)} is not configured")
        return key

    def _post_json(self, url: str, *, headers: Mapping[str, str], payload: Mapping[str, Any], label: str, api_key: str) -> dict[str, Any]:
        try:
            resp = self._client.post(url, headers=dict(headers), json=dict(payload))
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise RuntimeError(f"{label} HTTP error (status={status}): {_redact_secrets(str(exc), (api_key,))}") from None
        except httpx.RequestError as exc:
            raise RuntimeError(f"{label} request error: {_redact_secrets(str(exc), (api_key,))}") from None
        try:
            data = resp.json()
        except ValueError:
            raise RuntimeError(f"{label} returned invalid JSON payload") from None
        if not isinstance(data, dict):
            raise RuntimeError(f"{label} returned unexpected payload type: {type(data).__name__}")
        return data

    def reset_episode(
        self, game_format: Literal["single_table", "tournament"] = "single_table", viewport: tuple[int, int] = DEFAULT_VIEWPORT
    ) -> None:
        self._game_format, self._viewport = game_format, (int(viewport[0]), int(viewport[1]))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> _BaseHTTPAdapter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AnthropicComputerUseAdapter(_BaseHTTPAdapter):
    """Native Anthropic Messages API computer-use adapter."""

    def __init__(
        self, *, model: str = "claude-sonnet-4-5", api_key: str | None = None, base_url: str = "https://api.anthropic.com",
        beta_header: str = "computer-use-2025-01-24", tool_version: str = "computer_20250124", max_tokens: int = 1024,
        max_history_images: int = 6, timeout: float = 60.0, client: httpx.Client | None = None, transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(api_key=api_key, timeout=timeout, client=client, transport=transport)
        self.model, self.base_url, self.beta_header, self.tool_version = model, base_url.rstrip("/"), beta_header, tool_version
        self.max_tokens, self.max_history_images = max(1, int(max_tokens)), max(1, int(max_history_images))
        self._messages: list[dict[str, Any]] = []
        self._pending_tool_use_ids: list[str] = []

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    def reset_episode(
        self, game_format: Literal["single_table", "tournament"] = "single_table", viewport: tuple[int, int] = DEFAULT_VIEWPORT
    ) -> None:
        super().reset_episode(game_format, viewport)
        self._messages.clear()
        self._pending_tool_use_ids.clear()

    @staticmethod
    def _count_images(messages: Sequence[Mapping[str, Any]]) -> int:
        count = 0
        for msg in messages:
            for blk in msg.get("content", ()) if isinstance(msg.get("content"), list) else ():
                if isinstance(blk, Mapping) and blk.get("type") == "image":
                    count += 1
                elif isinstance(blk, Mapping) and blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                    count += sum(1 for sub in blk["content"] if isinstance(sub, Mapping) and sub.get("type") == "image")
        return count

    def _prune_history(self) -> None:
        while self._count_images(self._messages) > self.max_history_images and len(self._messages) > 3:
            del self._messages[1:3]
        if self._count_images(self._messages) > self.max_history_images and self._messages:
            if isinstance(c0 := self._messages[0].get("content"), list):
                self._messages[0]["content"] = [b for b in c0 if not (isinstance(b, Mapping) and b.get("type") == "image")]

    def _map_tool_input(self, inp: Mapping[str, Any]) -> list[VisualAction]:
        act, vp, coord = str(inp.get("action", "")).strip().lower(), self._viewport, inp.get("coordinate")
        xy = clamp_xy(coord[0], coord[1], vp) if _has_xy(coord) else None
        if act in ("left_click", "right_click", "middle_click") and xy:
            return [VisualAction(VisualActionType.CLICK, x=xy[0], y=xy[1], button=_map_button(act.split("_", 1)[0]))]
        if act == "double_click" and xy:
            return [VisualAction(VisualActionType.DOUBLE_CLICK, x=xy[0], y=xy[1])]
        if act == "triple_click" and xy:
            return [VisualAction(VisualActionType.DOUBLE_CLICK, x=xy[0], y=xy[1]), VisualAction(VisualActionType.CLICK, x=xy[0], y=xy[1])]
        if act == "mouse_move" and xy:
            return [VisualAction(VisualActionType.MOVE, x=xy[0], y=xy[1])]
        if act in ("left_mouse_down", "left_mouse_up"):
            kind = VisualActionType.MOUSE_DOWN if act == "left_mouse_down" else VisualActionType.MOUSE_UP
            return [VisualAction(kind, x=xy[0] if xy else None, y=xy[1] if xy else None, button="left")]
        if act == "left_click_drag" and xy:
            start = inp.get("start_coordinate")
            sx, sy = clamp_xy(start[0], start[1], vp) if _has_xy(start) else xy
            return [VisualAction(VisualActionType.DRAG, x=sx, y=sy, end_x=xy[0], end_y=xy[1], button="left")]
        if act == "type":
            return [VisualAction(VisualActionType.TYPE_TEXT, x=xy[0] if xy else None, y=xy[1] if xy else None, text=str(inp.get("text", "")))]
        if act in ("key", "hold_key"):
            return [VisualAction(VisualActionType.KEY, key=_normalize_key_chord(str(inp.get("text") or inp.get("key") or "")))]
        if act == "wait":
            ms = int(inp["duration_ms"]) if "duration_ms" in inp else int(round(float(inp.get("duration", 0.5)) * 1000))
            return [VisualAction(VisualActionType.WAIT, duration_ms=max(0, ms))]
        if act == "scroll":
            out = [VisualAction(VisualActionType.MOVE, x=xy[0], y=xy[1])] if xy else []
            direction = str(inp.get("scroll_direction", "down")).strip().lower()
            key_map = {"up": "PageUp", "down": "PageDown", "left": "ArrowLeft", "right": "ArrowRight"}
            return out + [VisualAction(VisualActionType.KEY, key=key_map.get(direction, "PageDown"))]
        return [VisualAction(VisualActionType.SCREENSHOT)] if act == "screenshot" else []

    def act(self, obs: VisualObservation, *, env: PokerGuacVisualEnv | None = None) -> list[VisualAction]:
        del env
        api_key = self._resolve_key(("ANTHROPIC_API_KEY",))
        img_block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encode_obs_png_base64(obs)}}
        if not self._messages:
            self._messages.append({"role": "user", "content": [{"type": "text", "text": _build_task_instructions(self._game_format, self._viewport)}, img_block]})
        elif self._pending_tool_use_ids:
            last_idx = len(self._pending_tool_use_ids) - 1
            results = [{"type": "tool_result", "tool_use_id": tid, "content": [img_block] if i == last_idx else [{"type": "text", "text": "ok"}]} for i, tid in enumerate(self._pending_tool_use_ids)]
            self._messages.append({"role": "user", "content": results})
            self._pending_tool_use_ids.clear()
        else:
            msg = {"role": "user", "content": [{"type": "text", "text": "Updated screenshot. Take the next action."}, img_block]}
            self._messages[-1 if self._messages[-1].get("role") == "user" else len(self._messages):] = [msg]

        self._prune_history()
        w, h = self._viewport
        url = self.base_url if self.base_url.endswith("/v1/messages") else f"{self.base_url}/v1/messages"
        data = self._post_json(
            url,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "anthropic-beta": self.beta_header, "content-type": "application/json"},
            payload={"model": self.model, "max_tokens": self.max_tokens, "tools": [{"type": self.tool_version, "name": "computer", "display_width_px": w, "display_height_px": h}], "messages": self._messages},
            label="Anthropic Messages API", api_key=api_key,
        )
        blocks = data.get("content", [])
        if not isinstance(blocks, list):
            raise RuntimeError("Anthropic Messages API response missing content list")
        self._messages.append({"role": "assistant", "content": blocks})
        actions, new_ids = [], []
        for blk in blocks:
            if isinstance(blk, Mapping) and blk.get("type") == "tool_use" and blk.get("name") == "computer":
                if "id" in blk:
                    new_ids.append(str(blk["id"]))
                if isinstance(blk.get("input"), Mapping):
                    actions.extend(self._map_tool_input(blk["input"]))
        self._pending_tool_use_ids = new_ids
        return actions or [VisualAction(VisualActionType.WAIT, duration_ms=200)]


class OpenAIResponsesComputerUseAdapter(_BaseHTTPAdapter):
    """Native OpenAI Responses API CUA adapter (supports ``gpt-6.1-terra`` & preview)."""

    def __init__(
        self, *, model: str = "gpt-6.1-terra", api_key: str | None = None, base_url: str = "https://api.openai.com/v1",
        tool_type: str = "computer_use", display_width: int = DEFAULT_VIEWPORT[0], display_height: int = DEFAULT_VIEWPORT[1],
        environment: str = "browser", reasoning_effort: str | None = None, timeout: float = 60.0,
        client: httpx.Client | None = None, transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(api_key=api_key, timeout=timeout, client=client, transport=transport)
        self.model, self.base_url, self.tool_type = model, base_url.rstrip("/"), tool_type
        self.display_width, self.display_height = int(display_width), int(display_height)
        self.environment, self.reasoning_effort = environment, reasoning_effort
        self._viewport = (self.display_width, self.display_height)
        self._previous_response_id: str | None = None
        self._pending_calls: list[tuple[str, list[dict[str, Any]]]] = []

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    def reset_episode(
        self, game_format: Literal["single_table", "tournament"] = "single_table", viewport: tuple[int, int] = DEFAULT_VIEWPORT
    ) -> None:
        super().reset_episode(game_format, viewport)
        self.display_width, self.display_height = self._viewport
        self._previous_response_id = None
        self._pending_calls.clear()

    def _map_cua_action(self, act: Mapping[str, Any]) -> list[VisualAction]:
        kind, vp = str(act.get("type", "")).strip().lower(), self._viewport
        if kind in ("click", "double_click", "move"):
            x, y = clamp_xy(act.get("x", 0), act.get("y", 0), vp)
            if kind == "click":
                return [VisualAction(VisualActionType.CLICK, x=x, y=y, button=_map_button(act.get("button")))]
            return [VisualAction(VisualActionType.DOUBLE_CLICK if kind == "double_click" else VisualActionType.MOVE, x=x, y=y)]
        if kind == "drag":
            path = act.get("path")
            if _has_xy(path):
                sx, sy = clamp_xy(path[0].get("x", 0), path[0].get("y", 0), vp)
                ex, ey = clamp_xy(path[-1].get("x", 0), path[-1].get("y", 0), vp)
            else:
                sx, sy = clamp_xy(act.get("start_x", act.get("x", 0)), act.get("start_y", act.get("y", 0)), vp)
                ex, ey = clamp_xy(act.get("end_x", sx), act.get("end_y", sy), vp)
            return [VisualAction(VisualActionType.DRAG, x=sx, y=sy, end_x=ex, end_y=ey, button="left")]
        if kind == "keypress":
            keys = act.get("keys")
            return [VisualAction(VisualActionType.KEY, key=_normalize_key_chord(keys if isinstance(keys, (str, Sequence)) else ["Enter"]))]
        if kind == "type":
            return [VisualAction(VisualActionType.TYPE_TEXT, text=str(act.get("text", "")))]
        if kind == "wait":
            ms = int(act["duration_ms"]) if "duration_ms" in act else int(round(float(act.get("duration", 0.5)) * 1000))
            return [VisualAction(VisualActionType.WAIT, duration_ms=max(0, ms))]
        if kind == "screenshot":
            return [VisualAction(VisualActionType.SCREENSHOT)]
        if kind == "scroll":
            out = [VisualAction(VisualActionType.MOVE, x=clamp_xy(act["x"], act["y"], vp)[0], y=clamp_xy(act["x"], act["y"], vp)[1])] if "x" in act and "y" in act else []
            sy_val, sx_val = float(act.get("scroll_y", 0)), float(act.get("scroll_x", 0))
            key = ("PageDown" if sy_val >= 0 else "PageUp") if abs(sy_val) >= abs(sx_val) else ("ArrowRight" if sx_val >= 0 else "ArrowLeft")
            return out + [VisualAction(VisualActionType.KEY, key=key)]
        return []

    def act(self, obs: VisualObservation, *, env: PokerGuacVisualEnv | None = None) -> list[VisualAction]:
        del env
        api_key = self._resolve_key(("OPENAI_API_KEY",))
        data_url = f"data:image/png;base64,{encode_obs_png_base64(obs)}"
        payload: dict[str, Any] = {
            "model": self.model,
            "tools": [{"type": self.tool_type, "display_width": self.display_width, "display_height": self.display_height, "environment": self.environment}],
        }
        if self.reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if self._previous_response_id is None:
            payload["input"] = [{"role": "user", "content": [{"type": "input_text", "text": _build_task_instructions(self._game_format, self._viewport)}, {"type": "input_image", "image_url": data_url}]}]
        elif self._pending_calls:
            payload["previous_response_id"] = self._previous_response_id
            payload["input"] = [
                {
                    "type": "computer_call_output",
                    "call_id": call_id,
                    "acknowledged_safety_checks": list(safety_checks),
                    "output": {"type": "computer_screenshot", "image_url": data_url},
                }
                for call_id, safety_checks in self._pending_calls
            ]
        else:
            payload["previous_response_id"] = self._previous_response_id
            payload["input"] = [{"role": "user", "content": [{"type": "input_text", "text": "Updated screenshot. Execute next action."}, {"type": "input_image", "image_url": data_url}]}]

        url = self.base_url if self.base_url.endswith("/responses") else f"{self.base_url}/responses"
        data = self._post_json(url, headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json"}, payload=payload, label="OpenAI Responses API", api_key=api_key)
        if isinstance(data.get("id"), str):
            self._previous_response_id = data["id"]
        next_pending_calls: list[tuple[str, list[dict[str, Any]]]] = []
        actions: list[VisualAction] = []
        for item in data.get("output", []) if isinstance(data.get("output"), list) else ():
            if not isinstance(item, Mapping) or item.get("type") != "computer_call":
                continue
            if item.get("call_id") is not None:
                raw_checks = item.get("pending_safety_checks")
                checks = [dict(c) for c in raw_checks if isinstance(c, Mapping)] if isinstance(raw_checks, list) else []
                next_pending_calls.append((str(item["call_id"]), checks))
            subs = item.get("actions") if isinstance(item.get("actions"), list) else ([item["action"]] if isinstance(item.get("action"), Mapping) else ())
            for sub in subs:
                if isinstance(sub, Mapping):
                    actions.extend(self._map_cua_action(sub))
        self._pending_calls = next_pending_calls
        return actions or [VisualAction(VisualActionType.WAIT, duration_ms=200)]


class OpenRouterVLMAdapter(_BaseHTTPAdapter):
    """OpenRouter / OpenAI-compatible Multimodal Chat Completions VLM adapter."""

    def __init__(
        self, *, model: str = "qwen/qwen2.5-vl-72b-instruct", api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1", coord_space: Literal["pixel", "norm1000"] = "pixel",
        max_tokens: int = 512, temperature: float = 0.0, timeout: float = 60.0,
        client: httpx.Client | None = None, transport: httpx.BaseTransport | None = None,
    ) -> None:
        if coord_space not in ("pixel", "norm1000"):
            raise ValueError(f"coord_space must be 'pixel' or 'norm1000', got {coord_space!r}")
        super().__init__(api_key=api_key, timeout=timeout, client=client, transport=transport)
        self.model, self.base_url = model, base_url.rstrip("/")
        self.coord_space: Literal["pixel", "norm1000"] = coord_space
        self.max_tokens, self.temperature = max(1, int(max_tokens)), float(temperature)
        self._step_history: list[str] = []

    @property
    def name(self) -> str:
        return f"openrouter:{self.model}"

    def reset_episode(
        self, game_format: Literal["single_table", "tournament"] = "single_table", viewport: tuple[int, int] = DEFAULT_VIEWPORT
    ) -> None:
        super().reset_episode(game_format, viewport)
        self._step_history.clear()

    def _scale_xy(self, x: int | float, y: int | float) -> tuple[int, int]:
        if self.coord_space == "norm1000":
            return clamp_xy((float(x) / 1000.0) * self._viewport[0], (float(y) / 1000.0) * self._viewport[1], self._viewport)
        return clamp_xy(x, y, self._viewport)

    def _parse_action_item(self, item: Mapping[str, Any]) -> VisualAction | None:
        raw = str(item.get("action_type") or item.get("type") or item.get("action") or "").strip().lower()
        aliases = {"right_click": ("click", "right"), "middle_click": ("click", "middle"), "left_click": ("click", "left"), "type": ("type_text", "left"), "keypress": ("key", "left"), "left_mouse_down": ("mouse_down", "left"), "left_mouse_up": ("mouse_up", "left"), "left_click_drag": ("drag", "left")}
        raw, btn = aliases.get(raw, (raw, "left"))
        if item.get("button") in ("left", "right", "middle"):
            btn = item["button"]
        try:
            kind = VisualActionType(raw)
        except ValueError:
            return None
        try:
            x, y = self._scale_xy(item["x"], item["y"]) if item.get("x") is not None and item.get("y") is not None else (None, None)
            ex, ey = self._scale_xy(item["end_x"], item["end_y"]) if item.get("end_x") is not None and item.get("end_y") is not None else (None, None)
            duration_ms = int(item["duration_ms"]) if item.get("duration_ms") is not None else None
        except (TypeError, ValueError, OverflowError):
            return None
        if kind in (VisualActionType.CLICK, VisualActionType.DOUBLE_CLICK, VisualActionType.MOVE, VisualActionType.MOUSE_DOWN, VisualActionType.MOUSE_UP):
            if x is None or y is None:
                return None
        elif kind == VisualActionType.DRAG:
            if x is None or y is None or ex is None or ey is None:
                return None
        key_val: str | None = None
        if kind == VisualActionType.KEY:
            raw_key = item.get("key") or item.get("text")
            if raw_key is None or raw_key == "" or (isinstance(raw_key, str) and raw_key != " " and not raw_key.strip()) or (isinstance(raw_key, Sequence) and not isinstance(raw_key, (str, bytes)) and len(raw_key) == 0):
                return None
            key_val = _normalize_key_chord(raw_key if isinstance(raw_key, (str, Sequence)) else str(raw_key))
        elif item.get("key"):
            raw_k = item["key"]
            key_val = _normalize_key_chord(raw_k if isinstance(raw_k, (str, Sequence)) else str(raw_k))
        return VisualAction(
            kind, x=x, y=y, end_x=ex, end_y=ey, button=btn,  # type: ignore[arg-type]
            text=str(item["text"]) if item.get("text") is not None else None,
            key=key_val,
            duration_ms=duration_ms,
        )

    def act(self, obs: VisualObservation, *, env: PokerGuacVisualEnv | None = None) -> list[VisualAction]:
        del env
        api_key = self._resolve_key(("OPENROUTER_API_KEY", "OPENAI_API_KEY"))
        coord_desc = "normalized [0..1000] x [0..1000]" if self.coord_space == "norm1000" else f"pixel [0..{self._viewport[0] - 1}] x [0..{self._viewport[1] - 1}]"
        sys_prompt = f"{_build_task_instructions(self._game_format, self._viewport)}\n" + f'Respond ONLY with valid JSON using {coord_desc} coordinates: {{"actions": [{{"action_type": "click|double_click|move|drag|type_text|key|wait|screenshot", "x": <int>, "y": <int>, "end_x": <optional int for drag>, "end_y": <optional int for drag>, "text": <optional str>, "key": <optional str>}}]}}'
        hist = "Recent steps: " + " | ".join(self._step_history[-6:]) if self._step_history else "Episode start."
        data_url = f"data:image/png;base64,{encode_obs_png_base64(obs)}"
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        data = self._post_json(
            url, headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json"},
            payload={"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature, "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": [{"type": "text", "text": f"Step {obs.step_idx}. {hist}"}, {"type": "image_url", "image_url": {"url": data_url}}]}]},
            label="OpenRouter VLM API", api_key=api_key,
        )
        content_text, choices = "", data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            raw_c = (choices[0].get("message") or {}).get("content")
            content_text = raw_c if isinstance(raw_c, str) else ("\n".join(str(b.get("text", "")) for b in raw_c if isinstance(b, Mapping)) if isinstance(raw_c, list) else "")
        parsed = _extract_json_dict(content_text)
        items = (parsed.get("actions") if isinstance(parsed.get("actions"), list) else [parsed]) if parsed else []
        actions = [a for e in items if isinstance(e, Mapping) and (a := self._parse_action_item(e)) is not None]
        if not actions:
            self._step_history.append(f"s{obs.step_idx}:wait(fallback)")
            return [VisualAction(VisualActionType.WAIT, duration_ms=250)]
        self._step_history.append(f"s{obs.step_idx}:" + ",".join(f"{a.action_type}({a.x},{a.y})" for a in actions[:2]))
        return actions


class ScriptedGUIBaseline:
    """Zero-API-cost deterministic GUI baseline driven strictly by ``env.visible_controls()``."""

    def __init__(
        self, *, accept_rebuys: bool = False, peek_tables: bool = False, simulate_to_finish: bool = True,
        seed: int = 0, raise_prob: float = 0.25, fold_prob: float = 0.10,
    ) -> None:
        self.accept_rebuys, self.peek_tables, self.simulate_to_finish = bool(accept_rebuys), bool(peek_tables), bool(simulate_to_finish)
        self.seed, self.raise_prob = int(seed), max(0.0, min(1.0, float(raise_prob)))
        self.fold_prob = max(0.0, min(1.0 - self.raise_prob, float(fold_prob)))
        self._game_format: Literal["single_table", "tournament"] = "single_table"
        self._viewport: tuple[int, int] = DEFAULT_VIEWPORT
        self._rng, self._peeked_this_round = random.Random(self.seed), False

    @property
    def name(self) -> str:
        return "scripted_gui_baseline"

    def reset_episode(
        self, game_format: Literal["single_table", "tournament"] = "single_table", viewport: tuple[int, int] = DEFAULT_VIEWPORT
    ) -> None:
        self._game_format, self._viewport = game_format, (int(viewport[0]), int(viewport[1]))
        self._rng, self._peeked_this_round = random.Random(self.seed), False

    def _click_if_enabled(self, controls: Mapping[str, Any], ctrl_id: str) -> list[VisualAction] | None:
        entry = controls.get(ctrl_id)
        if not isinstance(entry, Mapping) or bool(entry.get("disabled", False)) or "center_x" not in entry or "center_y" not in entry:
            return None
        x, y = clamp_xy(entry["center_x"], entry["center_y"], self._viewport)
        return [VisualAction(VisualActionType.CLICK, x=x, y=y, button="left")]

    def act(self, obs: VisualObservation, *, env: PokerGuacVisualEnv | None = None) -> list[VisualAction]:
        del obs
        if env is None:
            raise ValueError("ScriptedGUIBaseline requires env to inspect visible_controls()")
        controls = env.visible_controls()
        if act := self._click_if_enabled(controls, "btn-confirm-allin"):
            return act
        for rid in (("btn-tourn-rebuy-accept", "btn-tourn-rebuy-decline") if self.accept_rebuys else ("btn-tourn-rebuy-decline", "btn-tourn-rebuy-accept")):
            if act := self._click_if_enabled(controls, rid):
                self._peeked_this_round = False
                return act
        if act := self._click_if_enabled(controls, "btn-tourn-sim-finish" if self.simulate_to_finish else "btn-tourn-spectate-rest"):
            return act
        if self.simulate_to_finish and (act := self._click_if_enabled(controls, "btn-strip-sim-finish")):
            return act
        for next_id in ("btn-strip-next-round", "btn-next-hand", "btn-spectator-next-hand"):
            if act := self._click_if_enabled(controls, next_id):
                self._peeked_this_round = False
                return act
        if act := self._click_if_enabled(controls, "btn-return-my-table"):
            return act
        if self._game_format == "tournament" and self.peek_tables and not self._peeked_this_round:
            if act := self._click_if_enabled(controls, "btn-next-table"):
                self._peeked_this_round = True
                return act
        raise_btns = [b for b in ("btn-bet-33", "btn-bet-75", "btn-bet-pot") if self._click_if_enabled(controls, b)]
        call_act, fold_act = self._click_if_enabled(controls, "btn-check-call"), self._click_if_enabled(controls, "btn-fold")
        if call_act or raise_btns or fold_act:
            roll = self._rng.random()
            call_label = str((controls.get("btn-check-call") or {}).get("label", "")).strip().lower()
            if fold_act and not call_label.startswith("check") and roll < self.fold_prob:
                return fold_act
            if raise_btns and roll < self.fold_prob + self.raise_prob:
                return self._click_if_enabled(controls, raise_btns[self._rng.randrange(len(raise_btns))]) or [VisualAction(VisualActionType.WAIT, duration_ms=150)]
            return call_act or (self._click_if_enabled(controls, raise_btns[0]) if raise_btns else None) or fold_act  # type: ignore[return-value]
        return self._click_if_enabled(controls, "btn-step-turn") or [VisualAction(VisualActionType.WAIT, duration_ms=150)]


def build_visual_agent(adapter: str, model: str | None = None, **kwargs: Any) -> VisualComputerUseAgent:
    """Factory for Phase 6 visual computer-use agents and baselines."""
    key = adapter.strip().lower()
    if key in ("scripted", "scripted_gui", "baseline"):
        return ScriptedGUIBaseline(**kwargs)
    registry: dict[str, type[AnthropicComputerUseAdapter | OpenAIResponsesComputerUseAdapter | OpenRouterVLMAdapter]] = {
        "anthropic": AnthropicComputerUseAdapter, "claude": AnthropicComputerUseAdapter,
        "openai": OpenAIResponsesComputerUseAdapter, "openai_responses": OpenAIResponsesComputerUseAdapter,
        "responses": OpenAIResponsesComputerUseAdapter, "cua": OpenAIResponsesComputerUseAdapter,
        "openrouter": OpenRouterVLMAdapter, "vlm": OpenRouterVLMAdapter,
    }
    if (cls := registry.get(key)) is None:
        raise ValueError(f"Unknown visual adapter: {adapter!r}")
    if model is not None:
        kwargs.setdefault("model", model)
    return cls(**kwargs)


__all__ = [
    "VisualComputerUseAgent", "encode_obs_png_base64", "clamp_xy",
    "AnthropicComputerUseAdapter", "OpenAIResponsesComputerUseAdapter", "OpenRouterVLMAdapter",
    "ScriptedGUIBaseline", "build_visual_agent",
]
