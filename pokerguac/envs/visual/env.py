"""Concrete Playwright/Xvfb Docker-sandboxed visual poker environment (Phase 6 Stage 2b)."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import io
import math
from numbers import Integral, Real
import os
from pathlib import Path
import time
from typing import Any, Literal

import httpx
import numpy as np
from PIL import Image

from pokerguac import REPO_ROOT
from pokerguac.envs.visual.protocol import (
    DEFAULT_VIEWPORT,
    VisualAction,
    VisualActionType,
    VisualObservation,
)

VIEWPORT_WIDTH, VIEWPORT_HEIGHT = DEFAULT_VIEWPORT
_MIN_SEATS, _MAX_SEATS, _MAX_TOURNAMENT_PLAYERS = 2, 9, 72
_NAVIGATE_SETTLE_MS, _MUTATING_SETTLE_MS, _PASSIVE_SETTLE_MS = 420, 140, 60
_MUTATING_ACTIONS = frozenset({
    VisualActionType.CLICK, VisualActionType.DOUBLE_CLICK,
    VisualActionType.DRAG, VisualActionType.MOUSE_UP, VisualActionType.KEY,
})
_XY_REQUIRED_ACTIONS = frozenset({
    VisualActionType.CLICK, VisualActionType.DOUBLE_CLICK,
    VisualActionType.MOVE, VisualActionType.DRAG,
})


def _validate_int(value: object, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if (lo is not None and out < lo) or (hi is not None and out > hi):
        bound = f">= {lo}" if hi is None else (f"<= {hi}" if lo is None else f"in {lo}..{hi}")
        raise ValueError(f"{name} must be {bound}, got {out}")
    return out


def _normalize_bot_types(bot_types: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(bot_types, str) and bot_types.strip():
        return (bot_types.strip(),)
    if isinstance(bot_types, Sequence) and not isinstance(bot_types, (str, bytes, bytearray)):
        items = tuple(str(b).strip() for b in bot_types if str(b).strip())
        if items:
            return items
    raise ValueError(f"bot_types must be a non-empty str or Sequence[str], got {bot_types!r}")


def _validate_xy_pair(
    x: int | None, y: int | None, *, x_name: str = "x", y_name: str = "y", required: bool = False,
) -> tuple[int | None, int | None]:
    if x is None and y is None:
        if required:
            raise ValueError(f"Action requires integer pixel coordinates ({x_name}, {y_name})")
        return None, None
    if x is None or y is None:
        raise ValueError(f"Both {x_name} and {y_name} must be provided together")
    xi, yi = _validate_int(x, x_name), _validate_int(y, y_name)
    if not (0 <= xi < VIEWPORT_WIDTH) or not (0 <= yi < VIEWPORT_HEIGHT):
        raise ValueError(
            f"Pixel coordinates ({x_name}={xi}, {y_name}={yi}) out of bounds for "
            f"{VIEWPORT_WIDTH}x{VIEWPORT_HEIGHT} viewport"
        )
    return xi, yi


def _decode_rgb_png_b64(png_b64: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(png_b64))) as img:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        arr = np.array(rgb, dtype=np.uint8, copy=True)
    if arr.shape != (VIEWPORT_HEIGHT, VIEWPORT_WIDTH, 3):
        raise RuntimeError(f"Expected (800, 1280, 3) RGB frame, got {arr.shape}")
    return arr


def _extract_shot_clock_ms(client_state: Mapping[str, Any]) -> int | None:
    sc = client_state.get("shot_clock")
    raw = sc.get("remaining_ms") if isinstance(sc, Mapping) else client_state.get("shot_clock_remaining_ms")
    return int(raw) if isinstance(raw, (Integral, np.integer)) and not isinstance(raw, bool) else None


def resolve_server_url(server_url: str | None = None) -> str:
    """Resolve the host-side poker-server base URL at call time (never frozen at import).

    Precedence: explicit ``server_url`` arg -> ``POKERGUAC_SERVER_URL`` env var ->
    ``http://127.0.0.1:<POKERGUAC_SERVER_PORT or 18080>``.
    """
    if server_url:
        return server_url
    env_url = os.environ.get("POKERGUAC_SERVER_URL", "").strip()
    if env_url:
        return env_url
    port = os.environ.get("POKERGUAC_SERVER_PORT", "18080")
    return f"http://127.0.0.1:{port}"


def resolve_sandbox_browser_url(url: str | None = None) -> str:
    """Resolve the sandbox-container-visible poker-server base URL at call time.

    Precedence: explicit ``url`` arg -> ``POKERGUAC_SANDBOX_BROWSER_URL`` env var ->
    ``http://poker-server:8000`` (the docker-compose service DNS name).
    """
    if url:
        return url
    env_url = os.environ.get("POKERGUAC_SANDBOX_BROWSER_URL", "").strip()
    return env_url if env_url else "http://poker-server:8000"


def resolve_sandbox_uds_path(uds_path: str | Path | None = None) -> Path:
    """Resolve the host-side sandbox UDS socket path at call time, anchored to ``REPO_ROOT``.

    Precedence: explicit ``uds_path`` arg -> ``POKERGUAC_SANDBOX_UDS`` env var ->
    ``POKERGUAC_HOST_SANDBOX_RUN_DIR / 'sandbox.sock'`` (the docker-compose bind-mount source)
    -> ``REPO_ROOT / '.docker-run' / 'sandbox.sock'``.
    """
    if uds_path:
        return Path(uds_path)
    env_path = os.environ.get("POKERGUAC_SANDBOX_UDS", "").strip()
    if env_path:
        return Path(env_path)
    host_run_dir = os.environ.get("POKERGUAC_HOST_SANDBOX_RUN_DIR", "").strip()
    if host_run_dir:
        return Path(host_run_dir) / "sandbox.sock"
    return REPO_ROOT / ".docker-run" / "sandbox.sock"


def resolve_admin_token(admin_token: str | None = None) -> str:
    """Resolve the admin token at call time with zero static fallback secret.

    Precedence: explicit non-empty ``admin_token`` arg -> non-empty ``POKERGUAC_ADMIN_TOKEN``
    env var -> the token file written by ``poker-server`` on startup (``POKERGUAC_ADMIN_TOKEN_FILE``
    or ``<POKERGUAC_HOST_LOG_DIR|POKERGUAC_LOG_DIR|REPO_ROOT/logs>/.admin_token``) -> raise.
    """
    if admin_token and str(admin_token).strip():
        return str(admin_token).strip()
    env_token = os.environ.get("POKERGUAC_ADMIN_TOKEN", "").strip()
    if env_token:
        return env_token

    token_file = os.environ.get("POKERGUAC_ADMIN_TOKEN_FILE", "").strip()
    if token_file:
        token_path = Path(token_file)
    else:
        host_log_dir = (
            os.environ.get("POKERGUAC_HOST_LOG_DIR", "").strip()
            or os.environ.get("POKERGUAC_LOG_DIR", "").strip()
        )
        log_dir = Path(host_log_dir) if host_log_dir else (REPO_ROOT / "logs")
        token_path = log_dir / ".admin_token"

    if token_path.is_file():
        file_token = token_path.read_text(encoding="utf-8").strip()
        if file_token:
            return file_token

    raise RuntimeError(
        "No admin token provided; set POKERGUAC_ADMIN_TOKEN or start poker-server so logs/.admin_token is generated."
    )


class PokerGuacVisualEnv:
    """Air-gapped 1280x800 Playwright/Xvfb GUI poker environment (Single-Table & Tournament)."""

    def __init__(
        self,
        server_url: str | None = None,
        sandbox_browser_base_url: str | None = None,
        sandbox_uds_path: str | Path | None = None,
        admin_token: str | None = None,
        game_format: Literal["single_table", "tournament"] = "single_table",
        num_players: int | None = None,
        max_seats: int = 9,
        human_seat: int = 0,
        bot_types: Sequence[str] | str = ("tag", "lag", "calling_station", "nit", "equity"),
        starting_stack: int = 10_000,
        sb: int = 50,
        bb: int = 100,
        ante: int = 0,
        hands_per_level: int = 10,
        rebuy_max_level: int | None = None,
        max_rebuys_per_player: int = 2,
        allow_bot_rebuys: bool = True,
        human_unlimited_rebuys: bool = False,
        card_style: Literal["two_color", "four_color"] = "two_color",
        hotkeys_enabled: bool = True,
        confirm_allin_modal: bool = False,
        shot_clock_sec: float | None = None,
        max_visual_steps: int = 80,
        tournament_episode_mode: Literal["single_round", "full_tournament"] = "full_tournament",
        *,
        sandbox_http_url: str | None = None,
        request_timeout_sec: float = 15.0,
    ) -> None:
        if game_format not in ("single_table", "tournament"):
            raise ValueError(f"game_format must be 'single_table' or 'tournament', got {game_format!r}")
        max_seats_i = _validate_int(max_seats, "max_seats", lo=_MIN_SEATS, hi=_MAX_SEATS)
        max_players = max_seats_i if game_format == "single_table" else _MAX_TOURNAMENT_PLAYERS
        default_players = 6 if game_format == "single_table" else 18
        resolved_players = (
            default_players
            if num_players is None
            else _validate_int(num_players, "num_players", lo=_MIN_SEATS, hi=max_players)
        )
        human_seat_i = _validate_int(human_seat, "human_seat", lo=0, hi=max_seats_i - 1)
        if card_style not in ("two_color", "four_color"):
            raise ValueError(f"card_style must be 'two_color' or 'four_color', got {card_style!r}")
        if tournament_episode_mode not in ("single_round", "full_tournament"):
            raise ValueError(
                f"tournament_episode_mode must be 'single_round' or 'full_tournament', got {tournament_episode_mode!r}"
            )
        resolved_clock: float | None = None
        if shot_clock_sec is not None:
            if (
                isinstance(shot_clock_sec, bool)
                or not isinstance(shot_clock_sec, Real)
                or not math.isfinite(float(shot_clock_sec))
                or float(shot_clock_sec) < 0.0
            ):
                raise ValueError(f"shot_clock_sec must be finite and >= 0, got {shot_clock_sec!r}")
            resolved_clock = float(shot_clock_sec) if float(shot_clock_sec) > 0.0 else None

        self.server_url: str = resolve_server_url(server_url).rstrip("/")
        self.sandbox_browser_base_url: str = resolve_sandbox_browser_url(sandbox_browser_base_url).rstrip("/")
        self.sandbox_uds_path: Path = resolve_sandbox_uds_path(sandbox_uds_path)
        self.sandbox_http_url: str | None = sandbox_http_url.rstrip("/") if sandbox_http_url else None
        self._admin_token: str = resolve_admin_token(admin_token)
        self.game_format: Literal["single_table", "tournament"] = game_format
        self.num_players: int = resolved_players
        self.max_seats: int = max_seats_i
        self._human_seat: int = human_seat_i
        self.bot_types: tuple[str, ...] = _normalize_bot_types(bot_types)
        self.starting_stack: int = _validate_int(starting_stack, "starting_stack", lo=1)
        self.sb: int = _validate_int(sb, "sb", lo=1)
        self.bb: int = _validate_int(bb, "bb", lo=self.sb)
        self.ante: int = _validate_int(ante, "ante", lo=0)
        self.hands_per_level: int = _validate_int(hands_per_level, "hands_per_level", lo=1)
        self.rebuy_max_level: int | None = (
            None if rebuy_max_level is None else _validate_int(rebuy_max_level, "rebuy_max_level", lo=0)
        )
        self.max_rebuys_per_player: int = _validate_int(max_rebuys_per_player, "max_rebuys_per_player", lo=0)
        self.allow_bot_rebuys: bool = bool(allow_bot_rebuys)
        self.human_unlimited_rebuys: bool = bool(human_unlimited_rebuys)
        self.card_style: Literal["two_color", "four_color"] = card_style
        self.hotkeys_enabled: bool = bool(hotkeys_enabled)
        self.confirm_allin_modal: bool = bool(confirm_allin_modal)
        self.shot_clock_sec: float | None = resolved_clock
        self.max_visual_steps: int = _validate_int(max_visual_steps, "max_visual_steps", lo=1)
        self.tournament_episode_mode: Literal["single_round", "full_tournament"] = tournament_episode_mode

        timeout = float(request_timeout_sec)
        self._server_client = httpx.Client(base_url=self.server_url, timeout=timeout)
        self._sandbox_client = (
            httpx.Client(base_url=self.sandbox_http_url, timeout=timeout)
            if self.sandbox_http_url is not None
            else httpx.Client(
                transport=httpx.HTTPTransport(uds=str(self.sandbox_uds_path)),
                base_url="http://sandbox",
                timeout=timeout,
            )
        )
        self._session_id: str | None = None
        self._tournament_id: str | None = None
        self._seat_token: str | None = None
        self._step_idx: int = 0
        self._last_state_version: int = 0
        self._closed: bool = False

    @property
    def viewport(self) -> tuple[int, int]:
        """Configured viewport dimensions ``(width, height)`` in pixels."""
        return DEFAULT_VIEWPORT

    @property
    def human_seat(self) -> int:
        return self._human_seat

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def tournament_id(self) -> str | None:
        return self._tournament_id

    def _admin_headers(self) -> dict[str, str]:
        return {"X-Admin-Token": self._admin_token}

    def _seat_headers(self) -> dict[str, str]:
        if not self._seat_token:
            raise RuntimeError("No active capability token; call reset() first")
        return {"X-Seat-Token": self._seat_token}

    def _server_req(
        self, method: str, path: str, *,
        json_body: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        resp = self._server_client.request(method, path, json=json_body, headers=headers)
        resp.raise_for_status()
        return dict(resp.json())

    def _sandbox_req(
        self, method: str, path: str, *,
        json_body: Mapping[str, Any] | None = None, params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        resp = self._sandbox_client.request(method, path, json=json_body, params=params)
        resp.raise_for_status()
        return dict(resp.json())

    def client_state(self) -> dict[str, Any]:
        """Fetch strictly POMDP-filtered client state using only the scoped ``X-Seat-Token``."""
        headers = self._seat_headers()
        if self.game_format == "single_table":
            if not self._session_id:
                raise RuntimeError("No active session; call reset() first")
            return self._server_req("GET", f"/api/sessions/{self._session_id}/state", headers=headers)
        if not self._tournament_id:
            raise RuntimeError("No active tournament; call reset() first")
        return self._server_req("GET", f"/api/tournaments/{self._tournament_id}/state", headers=headers)

    def _fetch_ground_truth(self) -> dict[str, Any]:
        path = (
            f"/api/admin/sessions/{self._session_id}/ground_truth"
            if self.game_format == "single_table"
            else f"/api/admin/tournaments/{self._tournament_id}/ground_truth"
        )
        return self._server_req("GET", path, headers=self._admin_headers())

    def reset(self, *, seed: int | None = None, human_seat: int | None = None) -> VisualObservation:
        """Start or reset an episode and capture the initial ``(800, 1280, 3)`` RGB frame."""
        seed_i = None if seed is None else _validate_int(seed, "seed")
        seat_changed = False
        if human_seat is not None:
            new_seat = _validate_int(human_seat, "human_seat", lo=0, hi=self.max_seats - 1)
            seat_changed = new_seat != self._human_seat
            self._human_seat = new_seat

        if self.game_format == "single_table":
            self._tournament_id = None
            if self._session_id is None or seat_changed or seed_i is not None:
                sc_int = max(1, int(round(self.shot_clock_sec))) if self.shot_clock_sec is not None else None
                created = self._server_req(
                    "POST", "/api/sessions",
                    json_body={
                        "mode": "benchmark", "num_players": self.num_players, "max_seats": self.max_seats,
                        "sb": self.sb, "bb": self.bb, "ante": self.ante, "starting_stack": self.starting_stack,
                        "carry_over_stacks": True, "human_seat": self._human_seat,
                        "bot_types": list(self.bot_types), "shot_clock_sec": sc_int,
                        "deck_style": "4color" if self.card_style == "four_color" else "2color",
                        "hotkeys_enabled": self.hotkeys_enabled, "confirm_allin_modal": self.confirm_allin_modal,
                        "reveal_all_cards": False, "seed": seed_i,
                    },
                )
                self._session_id, self._seat_token = str(created["session_id"]), str(created["seat_token"])
                gt = self._fetch_ground_truth()
            else:
                gt = self._server_req(
                    "POST", f"/api/admin/sessions/{self._session_id}/reset",
                    headers=self._admin_headers(),
                    json_body={
                        "seed": None, "reset_stacks": self.starting_stack,
                        "sb": self.sb, "bb": self.bb, "ante": self.ante, "reset_telemetry_counters": True,
                    },
                )
            url = f"{self.sandbox_browser_base_url}/?mode=benchmark&session_id={self._session_id}&token={self._seat_token}"
        else:
            self._session_id = None
            bench = {
                "card_style": self.card_style, "hotkeys_enabled": self.hotkeys_enabled,
                "confirm_allin_modal": self.confirm_allin_modal, "shot_clock_sec": self.shot_clock_sec,
            }
            created_t = self._server_req(
                "POST", "/api/admin/tournaments",
                headers=self._admin_headers(),
                json_body={
                    "mode": "tournament", "num_players": self.num_players, "max_seats": self.max_seats,
                    "starting_stack": self.starting_stack, "buy_in": 100,
                    "hands_per_level": self.hands_per_level, "rebuy_max_level": self.rebuy_max_level,
                    "max_rebuys_per_player": self.max_rebuys_per_player, "allow_bot_rebuys": self.allow_bot_rebuys,
                    "human_unlimited_rebuys": self.human_unlimited_rebuys, "bot_lineup": list(self.bot_types),
                    "shot_clock_sec": self.shot_clock_sec, "seed": seed_i, "card_style": self.card_style,
                    "hotkeys_enabled": self.hotkeys_enabled, "confirm_allin_modal": self.confirm_allin_modal,
                    "benchmark_settings": bench,
                },
            )
            self._tournament_id, self._seat_token = str(created_t["tournament_id"]), str(created_t["seat_token"])
            gt = dict(created_t["ground_truth"])
            url = f"{self.sandbox_browser_base_url}/?mode=benchmark&tournament_id={self._tournament_id}&token={self._seat_token}"

        self._step_idx = 0
        self._last_state_version = int(gt["state_version"])
        self._sandbox_req("POST", "/act", json_body={"action_type": "move", "x": 0, "y": 0, "settle_ms": 0})
        nav_resp = self._sandbox_req("POST", "/navigate", json_body={"url": url, "settle_ms": _NAVIGATE_SETTLE_MS})
        return VisualObservation(
            rgb_pixels=_decode_rgb_png_b64(nav_resp["png_b64"]),
            viewport=DEFAULT_VIEWPORT,
            step_idx=0,
            shot_clock_remaining_ms=_extract_shot_clock_ms(self.client_state()),
        )

    def _evaluate_ground_truth(self, gt: Mapping[str, Any]) -> tuple[float, bool, dict[str, Any]]:
        if self.game_format == "single_table":
            in_prog = bool(gt.get("hand_in_progress", False))
            game_over = bool(gt.get("game_over", False))
            terminated = (not in_prog) or game_over
            rewards_map, net_map = gt.get("rewards_bb", {}), gt.get("net_chips", {})
            raw_rbb = float(rewards_map.get(str(self._human_seat), rewards_map.get(self._human_seat, 0.0)))
            raw_net = int(net_map.get(str(self._human_seat), net_map.get(self._human_seat, 0)))
            tw = gt.get("table_winner")
            return (
                raw_rbb if terminated else 0.0,
                terminated,
                {
                    "viewed_table_id": None,
                    "status": "game_over" if game_over else ("in_hand" if in_prog else "hand_complete"),
                    "hand_in_progress": in_prog,
                    "reward_bb": raw_rbb if terminated else 0.0,
                    "net_profit": raw_net if terminated else 0,
                    "finish_place": (1 if tw.get("is_human") else 2) if (game_over and isinstance(tw, Mapping)) else None,
                },
            )

        status = str(gt["status"])
        viewed_tid = int(gt["viewed_table_id"])
        tbl = next(
            (t for t in gt.get("tables_overview", ()) if isinstance(t, Mapping) and t.get("table_id") == viewed_tid),
            None,
        )
        in_prog = bool(tbl["hand_in_progress"]) if tbl is not None else (status == "in_round")
        hs, pp = gt.get("human_status", {}), gt.get("prize_pool", {})
        rbb, net_p = float(hs.get("reward_bb", 0.0)), int(hs.get("net_profit", 0))
        if self.tournament_episode_mode == "single_round":
            terminated = status in ("round_complete", "completed") and status != "awaiting_human_rebuy"
            reward = rbb if terminated else 0.0
        else:
            terminated = status == "completed"
            reward = (float(net_p) / max(1.0, float(pp.get("buy_in", 100.0)))) if terminated else 0.0
        return (
            reward,
            terminated,
            {
                "viewed_table_id": viewed_tid,
                "status": status,
                "hand_in_progress": in_prog,
                "reward_bb": rbb,
                "net_profit": net_p,
                "finish_place": hs.get("finish_place"),
            },
        )

    def step(self, action: VisualAction) -> tuple[VisualObservation, float, bool, bool, dict[str, Any]]:
        """Execute a GUI primitive and compute out-of-band reward, termination, and telemetry."""
        kind = VisualActionType(action.action_type)
        xi, yi = _validate_xy_pair(action.x, action.y, required=(kind in _XY_REQUIRED_ACTIONS))
        end_xi, end_yi = _validate_xy_pair(
            action.end_x, action.end_y, x_name="end_x", y_name="end_y", required=(kind == VisualActionType.DRAG),
        )
        if kind == VisualActionType.KEY and (not isinstance(action.key, str) or not action.key):
            raise ValueError("KEY action requires a non-empty key string")
        if self._session_id is None and self._tournament_id is None:
            raise RuntimeError("Environment has not been initialized; call reset() before step()")

        self._step_idx += 1
        settle_ms = _MUTATING_SETTLE_MS if kind in _MUTATING_ACTIONS else _PASSIVE_SETTLE_MS
        t0 = time.perf_counter()
        act_resp = self._sandbox_req(
            "POST", "/act",
            json_body={
                "action_type": str(kind), "x": xi, "y": yi, "end_x": end_xi, "end_y": end_yi,
                "button": action.button, "text": action.text, "key": action.key,
                "duration_ms": action.duration_ms, "settle_ms": settle_ms,
            },
        )
        gui_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        frame = _decode_rgb_png_b64(act_resp["png_b64"])

        t_gt = time.perf_counter()
        gt = self._fetch_ground_truth()
        if (time.perf_counter() - t_gt) * 1000.0 > 25.0:
            settled = self._sandbox_req(
                "POST", "/act", json_body={"action_type": "wait", "duration_ms": 60, "settle_ms": 0}
            )
            frame = _decode_rgb_png_b64(settled["png_b64"])

        state_version = int(gt["state_version"])
        state_advanced = state_version > self._last_state_version
        self._last_state_version = state_version

        reward, terminated, summary = self._evaluate_ground_truth(gt)
        truncated = (not terminated) and (self._step_idx >= self.max_visual_steps)
        shot_clock_ms = _extract_shot_clock_ms(self.client_state()) if self.shot_clock_sec is not None else None

        info: dict[str, Any] = {
            "step_idx": self._step_idx,
            "gui_latency_ms": gui_latency_ms,
            "state_version": state_version,
            "state_advanced": bool(state_advanced),
            "game_format": self.game_format,
            "telemetry_counters": dict(gt.get("telemetry_counters", {})),
            **summary,
        }
        obs = VisualObservation(
            rgb_pixels=frame,
            viewport=DEFAULT_VIEWPORT,
            step_idx=self._step_idx,
            shot_clock_remaining_ms=shot_clock_ms,
        )
        return obs, float(reward), bool(terminated), bool(truncated), info

    def screenshot(self) -> np.ndarray:
        """Capture current viewport as an ``(800, 1280, 3)`` ``uint8`` RGB array."""
        return _decode_rgb_png_b64(self._sandbox_req("GET", "/screenshot")["png_b64"])

    def visible_controls(self) -> dict[str, Any]:
        """Return strictly DOM-visible interactive control hitboxes from the sandbox page."""
        return dict(self._sandbox_req("GET", "/visible_controls").get("controls", {}))

    def security_audit(self) -> dict[str, Any]:
        """Run in-container air-gap, filesystem, and admin-token isolation audit."""
        return self._sandbox_req("GET", "/security_audit", params={"server_url": self.sandbox_browser_base_url})

    def close(self) -> None:
        """Close host-to-server and host-to-sandbox HTTP clients cleanly."""
        if not self._closed:
            self._closed = True
            self._sandbox_client.close()
            self._server_client.close()

    def __enter__(self) -> PokerGuacVisualEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "PokerGuacVisualEnv",
    "resolve_server_url",
    "resolve_sandbox_browser_url",
    "resolve_sandbox_uds_path",
    "resolve_admin_token",
]
