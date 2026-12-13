"""Server-authoritative FastAPI backend and offline 2-9 seat browser poker client."""

from pokerguac.app.config import AppConfig
from pokerguac.app.server import STATIC_DIR, create_app, main
from pokerguac.app.session import (
    DeckStyle,
    PokerSession,
    SessionManager,
    SessionMode,
    list_available_bots,
    load_bot_policy,
)
from pokerguac.app.telemetry import TelemetryLogger

__all__ = [
    "AppConfig",
    "TelemetryLogger",
    "SessionMode",
    "DeckStyle",
    "PokerSession",
    "SessionManager",
    "list_available_bots",
    "load_bot_policy",
    "STATIC_DIR",
    "create_app",
    "main",
]
