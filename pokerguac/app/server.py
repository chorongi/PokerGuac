"""FastAPI REST & WebSocket server enforcing capability-token split and strict POMDP filtering."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
import os
from pathlib import Path
import secrets
from typing import Any, Literal

from fastapi import Body, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

from pokerguac import CARD_DECK_DIR, __version__
from pokerguac.app.config import AppConfig, write_admin_token_file
from pokerguac.app.session import (
    DeckStyle,
    PokerSession,
    SessionManager,
    SessionMode,
    list_available_bots,
)
from pokerguac.app.telemetry import TelemetryLogger
from pokerguac.app.tournament_session import (
    TournamentSession,
    TournamentSessionManager,
    TournamentSessionMode,
)
from pokerguac.core.pots import DEFAULT_ANTE, DEFAULT_BB, DEFAULT_SB, DEFAULT_STARTING_STACK
from pokerguac.core.state import MAX_SEATS

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
_WS_TICK_INTERVAL_SEC: float = 0.10


class CreateSessionRequest(BaseModel):
    """Payload for ``POST /api/sessions``."""

    model_config = ConfigDict(extra="forbid")

    mode: SessionMode = "play"
    num_players: int = 6
    max_seats: int = MAX_SEATS
    sb: int = DEFAULT_SB
    bb: int = DEFAULT_BB
    ante: int = DEFAULT_ANTE
    starting_stack: int = DEFAULT_STARTING_STACK
    carry_over_stacks: bool = True
    human_seat: int | None = None
    bot_types: list[str] | None = None
    shot_clock_sec: int | None = None
    deck_style: DeckStyle = "2color"
    hotkeys_enabled: bool = True
    confirm_allin_modal: bool = False
    reveal_all_cards: bool = False
    seed: int | None = None
    allow_remote_checkpoints: bool = False


class SubmitActionRequest(BaseModel):
    """Payload for ``POST /api/sessions/{session_id}/action`` (discrete OR raw chip action)."""

    model_config = ConfigDict(extra="forbid")

    discrete_action: int | None = None
    kind: Literal["fold", "check_call", "raise_to"] | None = None
    raise_to: int | None = None
    raw_action: dict[str, Any] | None = None


class NextHandRequest(BaseModel):
    """Optional payload for ``POST /api/sessions/{session_id}/next_hand`` and ``/restart``."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = None


class SpectatorConfigRequest(BaseModel):
    """Payload for ``POST /api/sessions/{session_id}/spectator_config``."""

    model_config = ConfigDict(extra="forbid")

    reveal_all_cards: bool


class UIEventRequest(BaseModel):
    """Payload for ``POST /api/sessions/{session_id}/ui_event``."""

    model_config = ConfigDict(extra="allow")

    event_type: str | None = None
    event: str | None = None
    type: str | None = None
    deck_style: DeckStyle | None = None
    hotkeys_enabled: bool | None = None
    confirm_allin_modal: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AdminResetRequest(BaseModel):
    """Privileged payload for ``POST /api/admin/sessions/{session_id}/reset``."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = None
    reset_stacks: int | dict[int, int] | None = None
    button_seat: int | None = None
    sb: int | None = None
    bb: int | None = None
    ante: int | None = None
    reset_telemetry_counters: bool = False


class CreateTournamentRequest(BaseModel):
    """Payload for ``POST /api/tournaments`` (strictly forbids any client seed)."""

    model_config = ConfigDict(extra="forbid")

    mode: TournamentSessionMode = "tournament"
    num_players: int = 18
    max_seats: int = MAX_SEATS
    starting_stack: int = DEFAULT_STARTING_STACK
    buy_in: int = 100
    hands_per_level: int = 10
    rebuy_max_level: int | None = None
    max_rebuys_per_player: int = 2
    allow_bot_rebuys: bool = True
    bot_rebuy_prob: float = 1.0
    human_unlimited_rebuys: bool = False
    bot_type: str | None = None
    bot_types: list[str] | None = None
    bot_lineup: list[str] | str | None = None
    shot_clock_sec: float | None = None
    reveal_all_cards: bool = False
    allow_remote_checkpoints: bool = False


class TournamentNextRoundRequest(BaseModel):
    """Empty payload for ``POST /api/tournaments/{tournament_id}/next_round`` (forbids seed)."""

    model_config = ConfigDict(extra="forbid")


class TournamentViewTableRequest(BaseModel):
    """Payload for ``POST /api/tournaments/{tournament_id}/view_table``."""

    model_config = ConfigDict(extra="forbid")

    table_id: int


class TournamentRebuyRequest(BaseModel):
    """Payload for ``POST /api/tournaments/{tournament_id}/rebuy``."""

    model_config = ConfigDict(extra="forbid")

    accept: bool


class TournamentSimulateRequest(BaseModel):
    """Optional payload for ``POST /api/tournaments/{tournament_id}/simulate_to_finish``."""

    model_config = ConfigDict(extra="forbid")

    max_rounds: int = 10_000


class TournamentStepRequest(BaseModel):
    """Optional payload for ``POST /api/tournaments/{tournament_id}/step``."""

    model_config = ConfigDict(extra="forbid")

    table_id: int | None = None


class TournamentUIEventRequest(BaseModel):
    """Payload for ``POST /api/tournaments/{tournament_id}/ui_event``."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    details: dict[str, Any] | None = None


class AdminCreateTournamentRequest(CreateTournamentRequest):
    """Privileged payload for ``POST /api/admin/tournaments``."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = None
    card_style: Literal["two_color", "four_color"] = "two_color"
    hotkeys_enabled: bool = True
    confirm_allin_modal: bool = False
    benchmark_settings: dict[str, Any] | None = None


class _WebSocketHub:
    """Per-session notification queues waking connected WebSocket streams on state mutations."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[int]]] = {}

    def subscribe(self, session_id: str) -> asyncio.Queue[int]:
        queue: asyncio.Queue[int] = asyncio.Queue()
        self._subscribers.setdefault(session_id, set()).add(queue)
        return queue

    def unsubscribe(self, session_id: str, queue: asyncio.Queue[int]) -> None:
        subs = self._subscribers.get(session_id)
        if subs is not None:
            subs.discard(queue)
            if not subs:
                self._subscribers.pop(session_id, None)

    def notify(self, session_id: str, version: int) -> None:
        subs = self._subscribers.get(session_id)
        if not subs:
            return
        for queue in list(subs):
            try:
                queue.put_nowait(version)
            except asyncio.QueueFull:
                pass


def _resolve_seat_token(
    header_token: str | None,
    query_token: str | None,
) -> str:
    candidate = (header_token or query_token or "").strip()
    if not candidate:
        raise HTTPException(
            status_code=403,
            detail="Missing X-Seat-Token header or token query parameter",
        )
    return candidate


def _verify_admin_header(x_admin_token: str | None, expected_admin_token: str) -> None:
    if not isinstance(x_admin_token, str) or not x_admin_token.strip():
        raise HTTPException(
            status_code=403,
            detail="Missing X-Admin-Token header",
        )
    if not secrets.compare_digest(x_admin_token.strip(), expected_admin_token):
        raise HTTPException(
            status_code=403,
            detail="Invalid X-Admin-Token",
        )


def _lookup_session_or_404(manager: SessionManager, session_id: str) -> PokerSession:
    try:
        return manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found") from exc


def _lookup_tournament_or_404(
    manager: TournamentSessionManager, tournament_id: str
) -> TournamentSession:
    try:
        return manager.get_tournament(tournament_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=f"Tournament {tournament_id!r} not found"
        ) from exc


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and configure the server-authoritative PokerGuac FastAPI application."""
    cfg = config if config is not None else AppConfig.from_env()
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    telemetry = TelemetryLogger(cfg.log_dir)
    session_manager = SessionManager(cfg, telemetry)
    tournament_manager = TournamentSessionManager(
        cfg,
        telemetry,
        policy_cache=session_manager._policy_cache,
    )
    ws_hub = _WebSocketHub()
    tournament_ws_hub = _WebSocketHub()

    app = FastAPI(
        title="PokerGuac Server",
        version=__version__,
        description="Server-Authoritative 2-9 Seat NLHE App & Computer-Use Benchmark Host",
    )
    app.state.config = cfg
    app.state.telemetry = telemetry
    app.state.session_manager = session_manager
    app.state.tournament_manager = tournament_manager
    app.state.tournament_session_manager = tournament_manager
    app.state.ws_hub = ws_hub
    app.state.tournament_ws_hub = tournament_ws_hub

    if CARD_DECK_DIR.is_dir():
        app.mount(
            "/assets/poker_deck",
            StaticFiles(directory=str(CARD_DECK_DIR)),
            name="poker_deck",
        )
    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )

    @app.get("/", response_model=None)
    async def serve_index() -> FileResponse | HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(
            "<!doctype html><html><head><meta charset='utf-8'><title>PokerGuac</title></head>"
            "<body><h1>PokerGuac Server Running</h1></body></html>"
        )

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "active_sessions": session_manager.session_count,
        }

    @app.get("/api/bots")
    async def get_bots() -> dict[str, Any]:
        return {"bots": list_available_bots(cfg)}

    @app.post("/api/sessions")
    async def create_session_endpoint(
        body: CreateSessionRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        req = body if body is not None else CreateSessionRequest()
        shot_clock = req.shot_clock_sec
        if (
            req.mode == "benchmark"
            and "shot_clock_sec" not in req.model_fields_set
        ):
            shot_clock = cfg.default_shot_clock_sec

        try:
            session = session_manager.create_session(
                mode=req.mode,
                num_players=req.num_players,
                max_seats=req.max_seats,
                sb=req.sb,
                bb=req.bb,
                ante=req.ante,
                starting_stack=req.starting_stack,
                carry_over_stacks=req.carry_over_stacks,
                human_seat=req.human_seat,
                bot_types=req.bot_types,
                shot_clock_sec=shot_clock,
                deck_style=req.deck_style,
                hotkeys_enabled=req.hotkeys_enabled,
                confirm_allin_modal=req.confirm_allin_modal,
                reveal_all_cards=req.reveal_all_cards,
                seed=req.seed,
                allow_remote_checkpoints=req.allow_remote_checkpoints,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token = session.client_token
        resp: dict[str, Any] = {
            "session_id": session.session_id,
            "seat_token": token,
            "mode": session.mode,
            "state": session.build_client_state(token),
        }
        if session.spectator_token is not None:
            resp["spectator_token"] = session.spectator_token
        return resp

    @app.get("/api/sessions/{session_id}/state")
    async def get_session_state(
        session_id: str,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            session.verify_token(resolved_token)
            if session.check_shot_clock():
                ws_hub.notify(session_id, session.state_version)
            return session.build_client_state(resolved_token)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/action")
    async def post_session_action(
        session_id: str,
        body: SubmitActionRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)

        if body.raw_action is not None and (
            body.kind is not None or body.raise_to is not None
        ):
            raise HTTPException(
                status_code=400,
                detail="Ambiguous action payload: cannot combine 'raw_action' with 'kind' or 'raise_to'",
            )
        if body.discrete_action is not None and (
            body.raw_action is not None
            or body.kind is not None
            or body.raise_to is not None
        ):
            raise HTTPException(
                status_code=400,
                detail="Ambiguous action payload: cannot combine 'discrete_action' with 'raw_action', 'kind', or 'raise_to'",
            )

        raw_payload: dict[str, Any] | None = None
        if body.raw_action is not None:
            raw_payload = body.raw_action
        elif body.kind is not None:
            raw_payload = {"kind": body.kind, "raise_to": body.raise_to}

        try:
            result = session.submit_human_action(
                resolved_token,
                discrete_action=body.discrete_action,
                raw_action=raw_payload,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ws_hub.notify(session_id, session.state_version)
        return result

    @app.post("/api/sessions/{session_id}/next_hand")
    async def post_next_hand(
        session_id: str,
        body: NextHandRequest | None = Body(default=None),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        req_seed = body.seed if body is not None else None
        try:
            result = session.start_next_hand(resolved_token, seed=req_seed)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ws_hub.notify(session_id, session.state_version)
        return result

    @app.post("/api/sessions/{session_id}/restart")
    async def post_restart_session(
        session_id: str,
        body: NextHandRequest | None = Body(default=None),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        req_seed = body.seed if body is not None else None
        try:
            result = session.restart_game(resolved_token, seed=req_seed)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ws_hub.notify(session_id, session.state_version)
        return result

    @app.get("/api/sessions/{session_id}/hand_history", response_model=None)
    async def get_session_hand_history(
        session_id: str,
        format: Literal["txt", "json"] = Query(default="txt"),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> PlainTextResponse | dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            if format == "json":
                return session.export_hand_history_data(resolved_token)
            txt = session.export_hand_history_text(resolved_token)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        filename = f"pokerguac_hand_history_{session.session_id[:8]}.txt"
        return PlainTextResponse(
            content=txt,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    @app.post("/api/sessions/{session_id}/step")
    async def post_spectator_step(
        session_id: str,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = session.step_spectator(resolved_token)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ws_hub.notify(session_id, session.state_version)
        return result

    @app.post("/api/sessions/{session_id}/spectator_config")
    async def post_spectator_config(
        session_id: str,
        body: SpectatorConfigRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = session.set_spectator_config(
                resolved_token,
                reveal_all_cards=body.reveal_all_cards,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ws_hub.notify(session_id, session.state_version)
        return result

    @app.post("/api/sessions/{session_id}/ui_event")
    async def post_ui_event(
        session_id: str,
        body: UIEventRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        session = _lookup_session_or_404(session_manager, session_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)

        evt_name = (body.event_type or body.event or body.type or "").strip()
        if not evt_name:
            if body.deck_style is not None:
                evt_name = "deck_style"
            elif body.hotkeys_enabled is not None:
                evt_name = "hotkeys_enabled"
            elif body.confirm_allin_modal is not None:
                evt_name = "confirm_allin_modal"
            else:
                raise HTTPException(
                    status_code=400,
                    detail="ui_event requires 'event_type' (or 'deck_style'/'hotkeys_enabled')",
                )

        merged_details = dict(body.details)
        if body.model_extra:
            for k, v in body.model_extra.items():
                merged_details.setdefault(k, v)

        try:
            result = session.record_ui_event(
                resolved_token,
                event_type=evt_name,
                details=merged_details,
                deck_style=body.deck_style,
                hotkeys_enabled=body.hotkeys_enabled,
                confirm_allin_modal=body.confirm_allin_modal,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if result.get("mutated"):
            ws_hub.notify(session_id, session.state_version)
        return result

    @app.post("/api/admin/sessions/{session_id}/reset")
    async def post_admin_reset(
        session_id: str,
        body: AdminResetRequest | None = Body(default=None),
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    ) -> dict[str, Any]:
        _verify_admin_header(x_admin_token, cfg.admin_token)
        session = _lookup_session_or_404(session_manager, session_id)
        req = body if body is not None else AdminResetRequest()
        try:
            gt = session.admin_reset(
                seed=req.seed,
                reset_stacks=req.reset_stacks,
                button_seat=req.button_seat,
                sb=req.sb,
                bb=req.bb,
                ante=req.ante,
                reset_telemetry_counters=req.reset_telemetry_counters,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ws_hub.notify(session_id, session.state_version)
        return gt

    @app.get("/api/admin/sessions/{session_id}/ground_truth")
    async def get_admin_ground_truth(
        session_id: str,
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    ) -> dict[str, Any]:
        _verify_admin_header(x_admin_token, cfg.admin_token)
        session = _lookup_session_or_404(session_manager, session_id)
        if session.check_shot_clock():
            ws_hub.notify(session_id, session.state_version)
        return session.build_ground_truth()

    @app.websocket("/ws/sessions/{session_id}")
    async def websocket_session(
        websocket: WebSocket,
        session_id: str,
        token: str | None = Query(default=None),
    ) -> None:
        header_token = websocket.headers.get("x-seat-token")
        resolved_token = (token or header_token or "").strip()

        try:
            session = session_manager.get_session(session_id)
        except KeyError:
            await websocket.close(code=1008)
            return

        try:
            session.verify_token(resolved_token)
        except PermissionError:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        queue = ws_hub.subscribe(session_id)
        recv_task: asyncio.Task[Any] | None = None
        queue_task: asyncio.Task[int] | None = None

        try:
            if session.check_shot_clock():
                ws_hub.notify(session_id, session.state_version)
            last_sent_version = session.state_version
            await websocket.send_json(session.build_client_state(resolved_token))

            while True:
                if recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive_json())
                if queue_task is None:
                    queue_task = asyncio.create_task(queue.get())

                done, _ = await asyncio.wait(
                    {recv_task, queue_task},
                    timeout=_WS_TICK_INTERVAL_SEC,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if recv_task in done:
                    try:
                        incoming = recv_task.result()
                    except WebSocketDisconnect:
                        break
                    except Exception:
                        break
                    finally:
                        recv_task = None

                    if isinstance(incoming, dict) and incoming.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif isinstance(incoming, dict) and incoming.get("type") == "sync":
                        await websocket.send_json(
                            session.build_client_state(resolved_token)
                        )
                        last_sent_version = session.state_version

                if queue_task in done:
                    _ = queue_task.result()
                    queue_task = None
                    while not queue.empty():
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                if session.check_shot_clock():
                    ws_hub.notify(session_id, session.state_version)

                if session.state_version != last_sent_version:
                    last_sent_version = session.state_version
                    await websocket.send_json(
                        session.build_client_state(resolved_token)
                    )
        except WebSocketDisconnect:
            pass
        finally:
            for task in (recv_task, queue_task):
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                        pass
            ws_hub.unsubscribe(session_id, queue)

    @app.post("/api/tournaments")
    async def create_tournament_endpoint(
        body: CreateTournamentRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        req = body if body is not None else CreateTournamentRequest()
        try:
            tournament = tournament_manager.create_tournament(
                mode=req.mode,
                num_players=req.num_players,
                max_seats=req.max_seats,
                starting_stack=req.starting_stack,
                buy_in=req.buy_in,
                hands_per_level=req.hands_per_level,
                rebuy_max_level=req.rebuy_max_level,
                max_rebuys_per_player=req.max_rebuys_per_player,
                allow_bot_rebuys=req.allow_bot_rebuys,
                bot_rebuy_prob=req.bot_rebuy_prob,
                human_unlimited_rebuys=req.human_unlimited_rebuys,
                bot_type=req.bot_type,
                bot_types=req.bot_types,
                bot_lineup=req.bot_lineup,
                shot_clock_sec=req.shot_clock_sec,
                reveal_all_cards=req.reveal_all_cards,
                allow_remote_checkpoints=req.allow_remote_checkpoints,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token = tournament.seat_token
        return {
            "tournament_id": tournament.tournament_id,
            "seat_token": token,
            "mode": tournament.mode,
            "state": tournament.build_client_state(token),
        }

    @app.get("/api/tournaments/{tournament_id}/state")
    async def get_tournament_state(
        tournament_id: str,
        table_id: int | None = Query(default=None),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            tournament.verify_token(resolved_token)
            if tournament.check_shot_clock():
                tournament_ws_hub.notify(tournament_id, tournament.state_version)
            return tournament.build_client_state(resolved_token, viewed_table_id=table_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tournaments/{tournament_id}/action")
    async def post_tournament_action(
        tournament_id: str,
        body: SubmitActionRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)

        if body.raw_action is not None and (
            body.kind is not None or body.raise_to is not None
        ):
            raise HTTPException(
                status_code=400,
                detail="Ambiguous action payload: cannot combine 'raw_action' with 'kind' or 'raise_to'",
            )
        if body.discrete_action is not None and (
            body.raw_action is not None
            or body.kind is not None
            or body.raise_to is not None
        ):
            raise HTTPException(
                status_code=400,
                detail="Ambiguous action payload: cannot combine 'discrete_action' with 'raw_action', 'kind', or 'raise_to'",
            )

        raw_payload: dict[str, Any] | None = None
        if body.raw_action is not None:
            raw_payload = body.raw_action
        elif body.kind is not None:
            raw_payload = {"kind": body.kind, "raise_to": body.raise_to}

        try:
            result = tournament.submit_human_action(
                resolved_token,
                discrete_action=body.discrete_action,
                raw_action=raw_payload,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/tournaments/{tournament_id}/next_round")
    async def post_tournament_next_round(
        tournament_id: str,
        body: TournamentNextRoundRequest | None = Body(default=None),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        _ = body
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = tournament.start_next_round(resolved_token)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/tournaments/{tournament_id}/view_table")
    async def post_tournament_view_table(
        tournament_id: str,
        body: TournamentViewTableRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = tournament.set_viewed_table(resolved_token, body.table_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/tournaments/{tournament_id}/rebuy")
    async def post_tournament_rebuy(
        tournament_id: str,
        body: TournamentRebuyRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = tournament.resolve_human_rebuy(resolved_token, accept=body.accept)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/tournaments/{tournament_id}/simulate_to_finish")
    async def post_tournament_simulate_to_finish(
        tournament_id: str,
        body: TournamentSimulateRequest | None = Body(default=None),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        max_rounds = body.max_rounds if body is not None else 10_000
        try:
            result = tournament.simulate_to_finish(resolved_token, max_rounds=max_rounds)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/tournaments/{tournament_id}/step")
    async def post_tournament_spectator_step(
        tournament_id: str,
        body: TournamentStepRequest | None = Body(default=None),
        table_id: int | None = Query(default=None),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        target_tid = body.table_id if (body is not None and body.table_id is not None) else table_id
        try:
            result = tournament.step_spectator_bot(resolved_token, table_id=target_tid)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/tournaments/{tournament_id}/spectator_config")
    async def post_tournament_spectator_config(
        tournament_id: str,
        body: SpectatorConfigRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = tournament.set_spectator_config(
                resolved_token,
                reveal_all_cards=body.reveal_all_cards,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.get("/api/tournaments/{tournament_id}/history", response_model=None)
    async def get_tournament_history(
        tournament_id: str,
        format: Literal["txt", "json"] = Query(default="txt"),
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> PlainTextResponse | dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            exported = tournament.export_history(resolved_token, fmt=format)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if format == "json":
            assert isinstance(exported, dict)
            return exported
        assert isinstance(exported, str)
        filename = f"pokerguac_tournament_{tournament.tournament_id[:8]}.txt"
        return PlainTextResponse(
            content=exported,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    @app.post("/api/tournaments/{tournament_id}/ui_event")
    async def post_tournament_ui_event(
        tournament_id: str,
        body: TournamentUIEventRequest,
        x_seat_token: str | None = Header(default=None, alias="X-Seat-Token"),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        resolved_token = _resolve_seat_token(x_seat_token, token)
        try:
            result = tournament.record_ui_event(
                resolved_token,
                event_type=body.event_type,
                details=body.details,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if result.get("mutated"):
            tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return result

    @app.post("/api/admin/tournaments")
    async def post_admin_create_tournament(
        body: AdminCreateTournamentRequest | None = Body(default=None),
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    ) -> dict[str, Any]:
        _verify_admin_header(x_admin_token, cfg.admin_token)
        req = body if body is not None else AdminCreateTournamentRequest()
        bs: dict[str, Any] = {}
        if req.benchmark_settings is not None:
            bs.update(req.benchmark_settings)
        if "card_style" in req.model_fields_set or "card_style" not in bs:
            bs["card_style"] = req.card_style
        if "hotkeys_enabled" in req.model_fields_set or "hotkeys_enabled" not in bs:
            bs["hotkeys_enabled"] = req.hotkeys_enabled
        if "confirm_allin_modal" in req.model_fields_set or "confirm_allin_modal" not in bs:
            bs["confirm_allin_modal"] = req.confirm_allin_modal

        try:
            tournament = tournament_manager.create_admin_tournament(
                seed=req.seed,
                benchmark_settings=bs,
                mode=req.mode,
                num_players=req.num_players,
                max_seats=req.max_seats,
                starting_stack=req.starting_stack,
                buy_in=req.buy_in,
                hands_per_level=req.hands_per_level,
                rebuy_max_level=req.rebuy_max_level,
                max_rebuys_per_player=req.max_rebuys_per_player,
                allow_bot_rebuys=req.allow_bot_rebuys,
                bot_rebuy_prob=req.bot_rebuy_prob,
                human_unlimited_rebuys=req.human_unlimited_rebuys,
                bot_type=req.bot_type,
                bot_types=req.bot_types,
                bot_lineup=req.bot_lineup,
                shot_clock_sec=req.shot_clock_sec,
                reveal_all_cards=req.reveal_all_cards,
                allow_remote_checkpoints=req.allow_remote_checkpoints,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token = tournament.seat_token
        return {
            "tournament_id": tournament.tournament_id,
            "seat_token": token,
            "state": tournament.build_client_state(token),
            "ground_truth": tournament.build_ground_truth(),
        }

    @app.get("/api/admin/tournaments/{tournament_id}/ground_truth")
    async def get_admin_tournament_ground_truth(
        tournament_id: str,
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    ) -> dict[str, Any]:
        _verify_admin_header(x_admin_token, cfg.admin_token)
        tournament = _lookup_tournament_or_404(tournament_manager, tournament_id)
        if tournament.check_shot_clock():
            tournament_ws_hub.notify(tournament_id, tournament.state_version)
        return tournament.build_ground_truth()

    @app.websocket("/ws/tournaments/{tournament_id}")
    async def websocket_tournament(
        websocket: WebSocket,
        tournament_id: str,
        token: str | None = Query(default=None),
    ) -> None:
        header_token = websocket.headers.get("x-seat-token")
        resolved_token = (token or header_token or "").strip()

        try:
            tournament = tournament_manager.get_tournament(tournament_id)
        except KeyError:
            await websocket.close(code=1008)
            return

        try:
            tournament.verify_token(resolved_token)
        except PermissionError:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        queue = tournament_ws_hub.subscribe(tournament_id)
        recv_task: asyncio.Task[Any] | None = None
        queue_task: asyncio.Task[int] | None = None

        try:
            if tournament.check_shot_clock():
                tournament_ws_hub.notify(tournament_id, tournament.state_version)
            last_sent_version = tournament.state_version
            await websocket.send_json(tournament.build_client_state(resolved_token))

            while True:
                if recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive_json())
                if queue_task is None:
                    queue_task = asyncio.create_task(queue.get())

                done, _ = await asyncio.wait(
                    {recv_task, queue_task},
                    timeout=_WS_TICK_INTERVAL_SEC,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if recv_task in done:
                    try:
                        incoming = recv_task.result()
                    except WebSocketDisconnect:
                        break
                    except Exception:
                        break
                    finally:
                        recv_task = None

                    if isinstance(incoming, dict) and incoming.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif isinstance(incoming, dict) and incoming.get("type") == "sync":
                        await websocket.send_json(
                            tournament.build_client_state(resolved_token)
                        )
                        last_sent_version = tournament.state_version

                if queue_task in done:
                    _ = queue_task.result()
                    queue_task = None
                    while not queue.empty():
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                if tournament.check_shot_clock():
                    tournament_ws_hub.notify(tournament_id, tournament.state_version)

                if tournament.state_version != last_sent_version:
                    last_sent_version = tournament.state_version
                    await websocket.send_json(
                        tournament.build_client_state(resolved_token)
                    )
        except WebSocketDisconnect:
            pass
        finally:
            for task in (recv_task, queue_task):
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                        pass
            tournament_ws_hub.unsubscribe(tournament_id, queue)

    return app


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``pokerguac-app`` binding FastAPI via Uvicorn."""
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(
        prog="pokerguac-app",
        description="Run the Server-Authoritative PokerGuac FastAPI Web App.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=cfg.host,
        help="Bind host interface (default: POKERGUAC_HOST or 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=cfg.port,
        help="Bind TCP port (default: POKERGUAC_PORT or 8000).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=cfg.checkpoint_dir,
        help="Checkpoint directory (default: POKERGUAC_CHECKPOINT_DIR).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=cfg.log_dir,
        help="Telemetry JSONL directory (default: POKERGUAC_LOG_DIR).",
    )
    parser.add_argument(
        "--shot-clock-sec",
        type=int,
        default=cfg.default_shot_clock_sec,
        help="Default benchmark shot-clock seconds (default: POKERGUAC_DEFAULT_SHOT_CLOCK_SEC).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    runtime_cfg = AppConfig(
        host=args.host,
        port=args.port,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        admin_token=cfg.admin_token,
        default_shot_clock_sec=args.shot_clock_sec,
    )
    app = create_app(runtime_cfg)
    token_file_path = Path(
        os.environ.get("POKERGUAC_ADMIN_TOKEN_FILE") or (runtime_cfg.log_dir / ".admin_token")
    )
    write_admin_token_file(runtime_cfg.admin_token, token_file_path)
    uvicorn.run(app, host=runtime_cfg.host, port=runtime_cfg.port)


__all__ = [
    "STATIC_DIR",
    "CreateSessionRequest",
    "SubmitActionRequest",
    "NextHandRequest",
    "SpectatorConfigRequest",
    "UIEventRequest",
    "AdminResetRequest",
    "CreateTournamentRequest",
    "TournamentNextRoundRequest",
    "TournamentViewTableRequest",
    "TournamentRebuyRequest",
    "TournamentSimulateRequest",
    "TournamentStepRequest",
    "TournamentUIEventRequest",
    "AdminCreateTournamentRequest",
    "create_app",
    "main",
]
