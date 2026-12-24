"""Deterministic blind and BBA ante escalation schedules for tournaments."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class BlindLevel:
    """Single 1-indexed blind and ante level."""

    level: int
    sb: int
    bb: int
    ante: int = 0

    def __post_init__(self) -> None:
        lvl = _validate_int(self.level, "level")
        sb_int = _validate_int(self.sb, "sb")
        bb_int = _validate_int(self.bb, "bb")
        ante_int = _validate_int(self.ante, "ante")
        if lvl < 1:
            raise ValueError(f"level must be >= 1, got {lvl}")
        if sb_int <= 0:
            raise ValueError(f"sb must be > 0, got {sb_int}")
        if bb_int <= 0 or bb_int < sb_int:
            raise ValueError(f"bb ({bb_int}) must be > 0 and >= sb ({sb_int})")
        if ante_int < 0:
            raise ValueError(f"ante must be >= 0, got {ante_int}")


_DEFAULT_BBA_LADDER: tuple[BlindLevel, ...] = (
    BlindLevel(1, 50, 100, 0),
    BlindLevel(2, 75, 150, 150),
    BlindLevel(3, 100, 200, 200),
    BlindLevel(4, 150, 300, 300),
    BlindLevel(5, 200, 400, 400),
    BlindLevel(6, 300, 600, 600),
    BlindLevel(7, 400, 800, 800),
    BlindLevel(8, 500, 1000, 1000),
    BlindLevel(9, 750, 1500, 1500),
    BlindLevel(10, 1000, 2000, 2000),
    BlindLevel(11, 1500, 3000, 3000),
    BlindLevel(12, 2000, 4000, 4000),
    BlindLevel(13, 3000, 6000, 6000),
    BlindLevel(14, 5000, 10000, 10000),
    BlindLevel(15, 10000, 20000, 20000),
)


@dataclass(frozen=True)
class BlindSchedule:
    """Deterministic round-based blind schedule with optional re-buy cutoff."""

    levels: tuple[BlindLevel, ...]
    hands_per_level: int = 10
    starting_stack: int = 10_000
    rebuy_max_level: int = 6

    def __post_init__(self) -> None:
        if not isinstance(self.levels, tuple) or not self.levels:
            raise ValueError("levels must be a non-empty tuple of BlindLevel")
        for idx, lvl in enumerate(self.levels):
            if not isinstance(lvl, BlindLevel):
                raise ValueError(f"levels[{idx}] must be BlindLevel, got {lvl!r}")
        hpl = _validate_int(self.hands_per_level, "hands_per_level")
        stack = _validate_int(self.starting_stack, "starting_stack")
        rml = _validate_int(self.rebuy_max_level, "rebuy_max_level")
        if hpl < 1:
            raise ValueError(f"hands_per_level must be >= 1, got {hpl}")
        if stack <= 0:
            raise ValueError(f"starting_stack must be > 0, got {stack}")
        if rml < 0:
            raise ValueError(f"rebuy_max_level must be >= 0, got {rml}")

    def level_for_round(self, round_number: int) -> BlindLevel:
        """Return the active BlindLevel for 1-indexed ``round_number``."""
        rn = _validate_int(round_number, "round_number")
        if rn < 1:
            raise ValueError(f"round_number must be >= 1, got {rn}")
        idx = min((rn - 1) // self.hands_per_level, len(self.levels) - 1)
        return self.levels[idx]

    def is_rebuy_open(self, round_number: int) -> bool:
        """Return True if re-buys are allowed during ``round_number``."""
        if self.rebuy_max_level <= 0:
            _validate_int(round_number, "round_number")
            if round_number < 1:
                raise ValueError(f"round_number must be >= 1, got {round_number}")
            return False
        return self.level_for_round(round_number).level <= self.rebuy_max_level

    def hands_remaining_in_level(self, round_number: int) -> int:
        """Return hands remaining in the current blind level including ``round_number``."""
        rn = _validate_int(round_number, "round_number")
        if rn < 1:
            raise ValueError(f"round_number must be >= 1, got {rn}")
        return self.hands_per_level - ((rn - 1) % self.hands_per_level)


def default_tournament_schedule(
    starting_stack: int = 10_000,
    hands_per_level: int = 10,
    rebuy_max_level: int | None = None,
) -> BlindSchedule:
    """Construct the standard 15-level BBA tournament blind schedule."""
    stack = _validate_int(starting_stack, "starting_stack")
    hpl = _validate_int(hands_per_level, "hands_per_level")
    if stack <= 0:
        raise ValueError(f"starting_stack must be > 0, got {stack}")
    if hpl < 1:
        raise ValueError(f"hands_per_level must be >= 1, got {hpl}")

    if rebuy_max_level is None:
        selected = 0
        for lvl in _DEFAULT_BBA_LADDER:
            if stack >= 15 * lvl.bb:
                selected = lvl.level
        if selected == 0:
            for lvl in _DEFAULT_BBA_LADDER:
                if stack >= 10 * lvl.bb:
                    selected = lvl.level
        resolved_rebuy_max = selected
    else:
        resolved_rebuy_max = _validate_int(rebuy_max_level, "rebuy_max_level")
        if resolved_rebuy_max < 0:
            raise ValueError(
                f"rebuy_max_level must be >= 0, got {resolved_rebuy_max}"
            )

    return BlindSchedule(
        levels=_DEFAULT_BBA_LADDER,
        hands_per_level=hpl,
        starting_stack=stack,
        rebuy_max_level=resolved_rebuy_max,
    )


__all__ = [
    "BlindLevel",
    "BlindSchedule",
    "default_tournament_schedule",
]
