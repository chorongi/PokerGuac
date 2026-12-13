"""Phase 0 smoke tests: package decoupling, asset integrity, and ML/RL runtime stack."""

from __future__ import annotations

import subprocess
import sys


def test_core_package_imports_without_web_or_gui_side_effects() -> None:
    """Importing pokerguac, core, and envs in a fresh interpreter must stay zero-GUI/zero-web."""
    code = (
        "import sys, pokerguac, pokerguac.core, pokerguac.envs, "
        "pokerguac.envs.visual, pokerguac.agents, pokerguac.eval; "
        "assert pokerguac.__version__ == '2.0.0'; "
        "assert 'arcade' not in sys.modules; "
        "assert 'fastapi' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import isolation check failed:\n{proc.stderr}"


def test_card_deck_assets_complete() -> None:
    """All 52 playing cards plus back.png must exist in assets/poker_deck/."""
    from pokerguac import CARD_DECK_DIR

    assert CARD_DECK_DIR.is_dir(), f"Missing card asset directory: {CARD_DECK_DIR}"

    ranks = "23456789tjqka"
    suits = "cdhs"
    expected = {f"{r}{s}.png" for r in ranks for s in suits} | {"back.png"}
    actual = {p.name for p in CARD_DECK_DIR.glob("*.png")}

    assert len(expected) == 53
    assert actual == expected


def test_runtime_ml_and_web_dependencies_importable() -> None:
    """Core v2 runtime libraries (PyTorch, Lightning, Comet, Gym, PettingZoo, FastAPI) import cleanly."""
    import comet_ml  # noqa: F401
    import fastapi  # noqa: F401
    import gymnasium  # noqa: F401
    import lightning  # noqa: F401
    import numpy as np  # noqa: F401
    import pettingzoo  # noqa: F401
    import torch

    assert torch.__version__
