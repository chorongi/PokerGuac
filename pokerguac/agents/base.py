"""Unified policy interface for heuristic, neural, and scriptable poker agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import numpy as np

from pokerguac.envs.encoder import ACTION_DIM


def sanitize_action_probs(
    probs: np.ndarray | list[float] | tuple[float, ...],
    action_mask: np.ndarray,
) -> np.ndarray:
    """Project raw action scores/probabilities onto legal actions as a float32 distribution."""
    mask = np.asarray(action_mask, dtype=bool)
    if mask.shape != (ACTION_DIM,):
        raise ValueError(
            f"action_mask must have shape ({ACTION_DIM},), got {mask.shape}"
        )
    if not np.any(mask):
        raise ValueError("action_mask must have at least one legal action")

    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape != (ACTION_DIM,):
        raise ValueError(
            f"action_probs must have shape ({ACTION_DIM},), got {arr.shape}"
        )

    arr = np.where(np.isfinite(arr) & mask, np.maximum(arr, 0.0), 0.0)
    total = float(arr.sum())
    if total <= 0.0:
        legal_count = float(np.count_nonzero(mask))
        out = np.where(mask, 1.0 / legal_count, 0.0).astype(np.float32)
    else:
        out = (arr / total).astype(np.float32)
        out = np.where(mask, out, np.float32(0.0))
        renorm = float(out.sum())
        if renorm > 0.0:
            out = (out / np.float32(renorm)).astype(np.float32)
    return out


class AgentPolicy(ABC):
    """Unified policy interface for all PokerGuac agents."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for evaluation tables and Spectator HUD."""

    def reset(self) -> None:
        """Reset any per-hand internal state between hands."""

    @abstractmethod
    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return shape (6,) float32 probability distribution respecting action_mask."""

    def value_estimate(self, obs_dict: Mapping[str, np.ndarray]) -> float | None:
        """Optional state value estimate V(s) in BB; overridden by neural critic agents."""
        return None

    def act(
        self,
        obs_dict: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> int:
        """Select a legal discrete action index in 0..5 from ``action_probs``."""
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        probs = sanitize_action_probs(self.action_probs(obs_dict), mask)
        if deterministic:
            masked_scores = np.where(mask, probs, -1.0)
            return int(np.argmax(masked_scores))

        generator = rng if rng is not None else np.random.default_rng()
        probs_64 = np.where(mask, probs.astype(np.float64), 0.0)
        probs_64 /= probs_64.sum()
        action = int(generator.choice(ACTION_DIM, p=probs_64))
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])
        return action


__all__ = ["AgentPolicy", "sanitize_action_probs"]
