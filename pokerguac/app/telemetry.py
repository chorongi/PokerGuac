"""Thread-safe JSONL hand telemetry and per-session grounding-gap error counters."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal

TurnActionSource = Literal["discrete", "raw", "shot_clock_timeout"]

GROUNDING_ERROR_EVENTS: frozenset[str] = frozenset(
    {
        "disabled_control_click",
        "invalid_bet_input",
        "confirm_allin_cancelled",
        "shot_clock_timeout",
    }
)

KNOWN_UI_EVENTS: frozenset[str] = GROUNDING_ERROR_EVENTS | frozenset(
    {
        "deck_style",
        "hotkeys_enabled",
        "confirm_allin_modal",
    }
)

TOURNAMENT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "tournament_created",
        "round_started",
        "turn_action",
        "table_hand_finished",
        "rebuy_event",
        "table_move",
        "tournament_completed",
    }
)


def _fresh_session_counters() -> dict[str, Any]:
    return {
        "disabled_control_click": 0,
        "invalid_bet_input": 0,
        "confirm_allin_cancelled": 0,
        "shot_clock_timeout": 0,
        "total_grounding_errors": 0,
        "ui_events_total": 0,
        "ui_event_counts": {},
        "deck_style": "2color",
        "hotkeys_enabled": True,
        "hands_started": 0,
        "hands_finished": 0,
        "human_turns": 0,
        "bot_turns": 0,
    }


def _json_safe_dict_keys(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    return {str(k): v for k, v in mapping.items()}


def _is_forbidden_seed_key(key: str) -> bool:
    lowered = key.strip().lower()
    return lowered == "seed" or lowered.endswith("_seed") or lowered.startswith("seed_")


def _sanitize_no_seed(value: Any) -> Any:
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key_str = str(raw_k)
            if _is_forbidden_seed_key(key_str):
                continue
            cleaned[key_str] = _sanitize_no_seed(raw_v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_no_seed(item) for item in value]
    return value


class TelemetryLogger:
    """Append-only thread-safe per-session and per-tournament JSONL telemetry logger."""

    def __init__(self, log_dir: Path | str) -> None:
        self.log_dir: Path = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir: Path = self.log_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.tournaments_dir: Path = self.log_dir / "tournaments"
        self.tournaments_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._session_counters: dict[str, dict[str, Any]] = {}

    def session_log_path(self, session_id: str) -> Path:
        """Validate ``session_id`` and return its per-session JSONL file path."""
        if not isinstance(session_id, str):
            raise ValueError(f"Invalid session_id {session_id!r}; expected a non-empty string")
        cleaned = session_id.strip()
        if (
            not cleaned
            or cleaned != session_id
            or not re.fullmatch(r"[A-Za-z0-9_-]+", cleaned)
        ):
            raise ValueError(
                f"Invalid session_id {session_id!r}; only [A-Za-z0-9_-] characters are allowed"
            )
        return self.sessions_dir / f"{cleaned}.jsonl"

    def tournament_log_path(self, tournament_id: str) -> Path:
        """Validate ``tournament_id`` and return its per-tournament JSONL file path."""
        if not isinstance(tournament_id, str):
            raise ValueError(
                f"Invalid tournament_id {tournament_id!r}; expected a non-empty string"
            )
        cleaned = tournament_id.strip()
        if (
            not cleaned
            or cleaned != tournament_id
            or not re.fullmatch(r"[A-Za-z0-9_-]+", cleaned)
        ):
            raise ValueError(
                f"Invalid tournament_id {tournament_id!r}; only [A-Za-z0-9_-] characters are allowed"
            )
        return self.tournaments_dir / f"{cleaned}.jsonl"

    def log_tournament_event(
        self,
        tournament_id: str,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a seed-free per-tournament JSONL telemetry event thread-safely."""
        target_path = self.tournament_log_path(tournament_id)
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("tournament event_type must be a non-empty string")
        evt = event_type.strip()
        if payload is not None and not isinstance(payload, Mapping):
            raise ValueError(f"payload must be a Mapping or None, got {payload!r}")
        sanitized_payload: dict[str, Any] = (
            _sanitize_no_seed(payload) if payload is not None else {}
        )
        for reserved in ("timestamp", "ts_ms", "tournament_id", "event_type"):
            sanitized_payload.pop(reserved, None)

        with self._lock:
            now = datetime.now(timezone.utc)
            record: dict[str, Any] = {
                "timestamp": now.isoformat(),
                "ts_ms": int(time.time() * 1000),
                "tournament_id": tournament_id,
                "event_type": evt,
                **sanitized_payload,
            }
            line = json.dumps(record, separators=(",", ":"), sort_keys=False)
            self.tournaments_dir.mkdir(parents=True, exist_ok=True)
            with target_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return record

    def _ensure_session_locked(self, session_id: str) -> dict[str, Any]:
        counters = self._session_counters.get(session_id)
        if counters is None:
            counters = _fresh_session_counters()
            self._session_counters[session_id] = counters
        return counters

    def _write_record_locked(self, record: dict[str, Any]) -> dict[str, Any]:
        session_id = str(record["session_id"])
        target_path = self.session_log_path(session_id)
        now = datetime.now(timezone.utc)
        payload = {
            "timestamp": now.isoformat(),
            "ts_ms": int(time.time() * 1000),
            **record,
        }
        line = json.dumps(payload, separators=(",", ":"), sort_keys=False)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        with target_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return payload

    def init_session(
        self,
        session_id: str,
        *,
        deck_style: str = "2color",
        hotkeys_enabled: bool = True,
    ) -> None:
        """Initialize or update baseline UI configuration metadata for ``session_id``."""
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            counters["deck_style"] = str(deck_style)
            counters["hotkeys_enabled"] = bool(hotkeys_enabled)

    def log_hand_started(
        self,
        *,
        session_id: str,
        mode: str,
        hand_number: int,
        seed: int | None,
        button_seat: int | None,
        sb_seat: int | None,
        bb_seat: int | None,
        sb: int,
        bb: int,
        ante: int,
        stacks: Mapping[int | str, int],
        deck_style: str = "2color",
        hotkeys_enabled: bool = True,
    ) -> dict[str, Any]:
        """Log a ``hand_started`` JSONL telemetry event."""
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            counters["hands_started"] += 1
            counters["deck_style"] = str(deck_style)
            counters["hotkeys_enabled"] = bool(hotkeys_enabled)
            return self._write_record_locked(
                {
                    "event": "hand_started",
                    "session_id": session_id,
                    "mode": mode,
                    "hand_number": int(hand_number),
                    "seed": int(seed) if seed is not None else None,
                    "button_seat": button_seat,
                    "sb_seat": sb_seat,
                    "bb_seat": bb_seat,
                    "sb": int(sb),
                    "bb": int(bb),
                    "ante": int(ante),
                    "stacks": _json_safe_dict_keys(stacks),
                    "deck_style": str(deck_style),
                    "hotkeys_enabled": bool(hotkeys_enabled),
                }
            )

    def log_turn_action(
        self,
        *,
        session_id: str,
        hand_number: int,
        actor_seat: int,
        is_human: bool,
        source: TurnActionSource,
        action_kind: str,
        chip_delta: int,
        street: str,
        pot_after: int,
        latency_ms: float | None = None,
        street_total: int | None = None,
        discrete_action: str | int | None = None,
        player_id: str | None = None,
        count_timeout: bool = True,
    ) -> dict[str, Any]:
        """Log a ``turn_action`` JSONL telemetry event."""
        if source not in ("discrete", "raw", "shot_clock_timeout"):
            raise ValueError(
                f"Invalid turn_action source {source!r}; expected 'discrete', 'raw', or 'shot_clock_timeout'"
            )
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            if is_human:
                counters["human_turns"] += 1
            else:
                counters["bot_turns"] += 1

            if source == "shot_clock_timeout" and count_timeout:
                counters["shot_clock_timeout"] += 1
                counters["total_grounding_errors"] += 1

            record: dict[str, Any] = {
                "event": "turn_action",
                "session_id": session_id,
                "hand_number": int(hand_number),
                "actor_seat": int(actor_seat),
                "player_id": player_id,
                "is_human": bool(is_human),
                "source": source,
                "action_kind": str(action_kind),
                "chip_delta": int(chip_delta),
                "street_total": int(street_total) if street_total is not None else None,
                "street": str(street),
                "pot_after": int(pot_after),
                "latency_ms": round(float(latency_ms), 3) if latency_ms is not None else 0.0,
                "discrete_action": discrete_action,
            }
            return self._write_record_locked(record)

    def log_hand_finished(
        self,
        *,
        session_id: str,
        hand_number: int,
        street: str,
        board: list[str],
        total_pot: int,
        payouts: Mapping[int | str, int],
        net_chips: Mapping[int | str, int],
        rewards_bb: Mapping[int | str, float],
        hole_cards: Mapping[int | str, Mapping[str, Any]] | None = None,
        contested_pot: int | None = None,
        won_amounts: Mapping[int | str, int] | None = None,
        uncalled_returns: Mapping[int | str, int] | None = None,
    ) -> dict[str, Any]:
        """Log a ``hand_finished`` JSONL telemetry event."""
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            counters["hands_finished"] += 1
            record: dict[str, Any] = {
                "event": "hand_finished",
                "session_id": session_id,
                "hand_number": int(hand_number),
                "street": str(street),
                "board": list(board),
                "total_pot": int(total_pot),
                "contested_pot": (
                    int(contested_pot) if contested_pot is not None else int(total_pot)
                ),
                "payouts": _json_safe_dict_keys(payouts),
                "net_chips": _json_safe_dict_keys(net_chips),
                "rewards_bb": {str(k): float(v) for k, v in rewards_bb.items()},
            }
            if won_amounts is not None:
                record["won_amounts"] = _json_safe_dict_keys(won_amounts)
            if uncalled_returns is not None:
                record["uncalled_returns"] = _json_safe_dict_keys(uncalled_returns)
            if hole_cards is not None:
                record["hole_cards"] = {str(k): dict(v) for k, v in hole_cards.items()}
            return self._write_record_locked(record)

    def log_ui_event(
        self,
        *,
        session_id: str,
        event_type: str,
        hand_number: int | None = None,
        deck_style: str | None = None,
        hotkeys_enabled: bool | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Log a ``ui_event`` JSONL record and update per-session grounding-gap counters."""
        evt = str(event_type).strip()
        if not evt:
            raise ValueError("ui_event event_type must be a non-empty string")

        extra = dict(details) if details is not None else {}
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            counters["ui_events_total"] += 1
            ui_counts: dict[str, int] = counters["ui_event_counts"]
            ui_counts[evt] = ui_counts.get(evt, 0) + 1

            if evt in GROUNDING_ERROR_EVENTS:
                counters[evt] += 1
                counters["total_grounding_errors"] += 1

            resolved_deck = deck_style
            if resolved_deck is None and "deck_style" in extra:
                resolved_deck = str(extra["deck_style"])
            elif resolved_deck is None and evt == "deck_style" and "value" in extra:
                resolved_deck = str(extra["value"])
            if resolved_deck is not None:
                counters["deck_style"] = str(resolved_deck)

            resolved_hotkeys = hotkeys_enabled
            if resolved_hotkeys is None and "hotkeys_enabled" in extra:
                resolved_hotkeys = bool(extra["hotkeys_enabled"])
            elif resolved_hotkeys is None and evt == "hotkeys_enabled" and "value" in extra:
                resolved_hotkeys = bool(extra["value"])
            if resolved_hotkeys is not None:
                counters["hotkeys_enabled"] = bool(resolved_hotkeys)

            return self._write_record_locked(
                {
                    "event": "ui_event",
                    "session_id": session_id,
                    "hand_number": int(hand_number) if hand_number is not None else None,
                    "event_type": evt,
                    "deck_style": counters["deck_style"],
                    "hotkeys_enabled": counters["hotkeys_enabled"],
                    "details": extra,
                }
            )

    def get_session_counters(self, session_id: str) -> dict[str, Any]:
        """Return a thread-safe snapshot of grounding-gap counters for ``session_id``."""
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            return {
                **counters,
                "ui_event_counts": dict(counters["ui_event_counts"]),
            }

    def reset_session_counters(self, session_id: str) -> dict[str, Any]:
        """Reset grounding-gap counters for ``session_id`` while preserving UI preferences."""
        with self._lock:
            prev = self._session_counters.get(session_id)
            fresh = _fresh_session_counters()
            if prev is not None:
                fresh["deck_style"] = prev["deck_style"]
                fresh["hotkeys_enabled"] = prev["hotkeys_enabled"]
            self._session_counters[session_id] = fresh
            return {
                **fresh,
                "ui_event_counts": dict(fresh["ui_event_counts"]),
            }

    def read_records(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Read logged JSONL telemetry records (optionally scoped to ``session_id``)."""
        if session_id is not None:
            target = self.session_log_path(session_id)
            with self._lock:
                if not target.is_file():
                    return []
                lines = target.read_text(encoding="utf-8").splitlines()
            records: list[dict[str, Any]] = []
            for raw_line in lines:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
            return records

        with self._lock:
            if not self.sessions_dir.is_dir():
                return []
            files = sorted(self.sessions_dir.glob("*.jsonl"))
            file_lines: list[str] = []
            for path in files:
                if path.is_file():
                    file_lines.extend(path.read_text(encoding="utf-8").splitlines())

        indexed_records: list[tuple[int, int, dict[str, Any]]] = []
        idx = 0
        for raw_line in file_lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            ts_ms = int(parsed.get("ts_ms", 0) or 0)
            indexed_records.append((ts_ms, idx, parsed))
            idx += 1
        indexed_records.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in indexed_records]

    def read_tournament_records(
        self, tournament_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Read logged tournament JSONL telemetry records (optionally scoped to ``tournament_id``)."""
        if tournament_id is not None:
            target = self.tournament_log_path(tournament_id)
            with self._lock:
                if not target.is_file():
                    return []
                lines = target.read_text(encoding="utf-8").splitlines()
            return [json.loads(line.strip()) for line in lines if line.strip()]

        with self._lock:
            if not self.tournaments_dir.is_dir():
                return []
            files = sorted(self.tournaments_dir.glob("*.jsonl"))
            file_lines: list[str] = []
            for path in files:
                if path.is_file():
                    file_lines.extend(path.read_text(encoding="utf-8").splitlines())

        indexed: list[tuple[int, int, dict[str, Any]]] = []
        for idx, raw_line in enumerate(file_lines):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            indexed.append((int(parsed.get("ts_ms", 0) or 0), idx, parsed))
        indexed.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in indexed]


__all__ = [
    "TurnActionSource",
    "GROUNDING_ERROR_EVENTS",
    "KNOWN_UI_EVENTS",
    "TOURNAMENT_EVENT_TYPES",
    "TelemetryLogger",
]
