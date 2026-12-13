"""PokerGuac v2 — Headless 2-9p NLHE MARL Framework & Server-Authoritative Poker App."""

from pathlib import Path

__version__ = "2.0.0"

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = REPO_ROOT / "assets"
CARD_DECK_DIR: Path = ASSETS_DIR / "poker_deck"

__all__ = ["__version__", "REPO_ROOT", "ASSETS_DIR", "CARD_DECK_DIR"]
