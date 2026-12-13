"""Phase 6 Computer-Use / OSWorld visual environment protocol contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

DEFAULT_VIEWPORT: tuple[int, int] = (1280, 800)


class VisualActionType(StrEnum):
    """Low-level OSWorld / Anthropic computer-use GUI action primitives."""

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    MOVE = "move"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    DRAG = "drag"
    TYPE_TEXT = "type_text"
    KEY = "key"
    WAIT = "wait"
    SCREENSHOT = "screenshot"


@dataclass(frozen=True)
class VisualAction:
    """Single pixel-space mouse, keyboard, or timing action."""

    action_type: VisualActionType
    x: int | None = None
    y: int | None = None
    end_x: int | None = None
    end_y: int | None = None
    button: Literal["left", "right", "middle"] = "left"
    text: str | None = None
    key: str | None = None
    duration_ms: int | None = None


@dataclass(frozen=True)
class VisualObservation:
    """Pixel-only observation frame emitted by a visual poker environment."""

    rgb_pixels: np.ndarray
    viewport: tuple[int, int] = DEFAULT_VIEWPORT
    step_idx: int = 0
    shot_clock_remaining_ms: int | None = None


@runtime_checkable
class VisualPokerEnvProtocol(Protocol):
    """Protocol implemented by Phase 6 Playwright/Xvfb visual poker environments."""

    @property
    def viewport(self) -> tuple[int, int]:
        """Configured viewport dimensions ``(width, height)`` in pixels."""
        ...

    def reset(self, *, seed: int | None = None) -> VisualObservation:
        """Start or reset an episode on a deterministic seed and capture initial frame."""
        ...

    def step(
        self, action: VisualAction
    ) -> tuple[VisualObservation, float, bool, bool, dict[str, Any]]:
        """Execute a visual GUI primitive and return ``(obs, reward, terminated, truncated, info)``."""
        ...

    def screenshot(self) -> np.ndarray:
        """Capture current viewport as an ``(800, 1280, 3)`` ``uint8`` RGB array."""
        ...

    def close(self) -> None:
        """Release browser/display resources."""
        ...


__all__ = [
    "DEFAULT_VIEWPORT",
    "VisualActionType",
    "VisualAction",
    "VisualObservation",
    "VisualPokerEnvProtocol",
]
