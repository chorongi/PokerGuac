"""Thread-safe JSONL hand telemetry and per-session grounding-gap error counters."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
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


class TelemetryLogger:
    """Append-only thread-safe JSONL telemetry logger with per-session grounding-gap counters."""

    def __init__(self, log_dir: Path | str, filename: str = "telemetry.jsonl") -> None:
        self.log_dir: Path = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path: Path = self.log_dir / filename
        self._lock = threading.Lock()
        self._session_counters: dict[str, dict[str, Any]] = {}

    def _ensure_session_locked(self, session_id: str) -> dict[str, Any]:
        counters = self._session_counters.get(session_id)
        if counters is None:
            counters = _fresh_session_counters()
            self._session_counters[session_id] = counters
        return counters

    def _write_record_locked(self, record: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        payload = {
            "timestamp": now.isoformat(),
            "ts_ms": int(time.time() * 1000),
            **record,
        }
        line = json.dumps(payload, separators=(",", ":"), sort_keys=False)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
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
    ) -> dict[str, Any]:
        """Log a ``hand_finished`` JSONL telemetry event."""
        with self._lock:
            counters = self._ensure_session_locked(session_id)
            counters["hands_finished"] += 1
            return self._write_record_locked(
                {
                    "event": "hand_finished",
                    "session_id": session_id,
                    "hand_number": int(hand_number),
                    "street": str(street),
                    "board": list(board),
                    "total_pot": int(total_pot),
                    "payouts": _json_safe_dict_keys(payouts),
                    "net_chips": _json_safe_dict_keys(net_chips),
                    "rewards_bb": {str(k): float(v) for k, v in rewards_bb.items()},
                }
            )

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
        """Read logged JSONL telemetry records (optionally filtered by ``session_id``)."""
        with self._lock:
            if not self.log_path.is_file():
                return []
            lines = self.log_path.read_text(encoding="utf-8").splitlines()

        records: list[dict[str, Any]] = []
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if session_id is None or parsed.get("session_id") == session_id:
                records.append(parsed)
        return records


__all__ = [
    "TurnActionSource",
    "GROUNDING_ERROR_EVENTS",
    "KNOWN_UI_EVENTS",
    "TelemetryLogger",
]
