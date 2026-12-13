"""Invariant verification gates and N-seat rotational Duplicate-Deal benchmark harness."""

from __future__ import annotations

from pokerguac.eval.duplicate import DuplicateEvalResult, evaluate_duplicate_deal
from pokerguac.eval.invariants import (
    run_random_hands_invariant_check,
    verify_action_mask,
    verify_card_disjointness,
    verify_deterministic_replay,
    verify_hand_conservation,
)

__all__ = [
    "DuplicateEvalResult",
    "evaluate_duplicate_deal",
    "verify_hand_conservation",
    "verify_card_disjointness",
    "verify_action_mask",
    "verify_deterministic_replay",
    "run_random_hands_invariant_check",
]
