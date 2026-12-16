"""Heuristic baselines, PyTorch Masked Actor-Critic, PyTorch Lightning + Comet PPO, and checkpoint registry."""

from __future__ import annotations

try:
    import comet_ml  # noqa: F401
except ImportError:
    comet_ml = None  # type: ignore[assignment]

from pokerguac.agents.base import AgentPolicy, sanitize_action_probs
from pokerguac.agents.heuristics import (
    ALL_HEURISTIC_KINDS,
    CallingStationAgent,
    HEURISTIC_REGISTRY,
    LooseAggressiveAgent,
    NitAgent,
    RandomLegalAgent,
    TightAggressiveAgent,
    make_heuristic_agent,
    postflop_hand_strength,
    preflop_hand_strength,
)
from pokerguac.agents.network import (
    MASK_FILL_VALUE,
    MaskedActorCritic,
    NeuralPolicyAgent,
    ResidualMLPBlock,
)
from pokerguac.agents.ppo_lightning import (
    LeaguePool,
    LeducPassiveAgent,
    LeducRandomLegalAgent,
    LeducRolloutCollector,
    PPOMinibatch,
    PPORolloutIterableDataset,
    PokerPPOLightningModule,
    RolloutBatch,
    VectorizedLeagueRolloutCollector,
    build_comet_logger,
    evaluate_leduc_duplicate,
)
from pokerguac.agents.registry import (
    CheckpointRegistry,
    DEFAULT_CHECKPOINT_NAME,
    DEFAULT_COMET_ARTIFACT,
    DEFAULT_COMET_PROJECT,
    REPO_ROOT,
    upload_checkpoint_to_comet,
)

__all__ = [
    "AgentPolicy",
    "sanitize_action_probs",
    "preflop_hand_strength",
    "postflop_hand_strength",
    "RandomLegalAgent",
    "CallingStationAgent",
    "NitAgent",
    "TightAggressiveAgent",
    "LooseAggressiveAgent",
    "ALL_HEURISTIC_KINDS",
    "HEURISTIC_REGISTRY",
    "make_heuristic_agent",
    "MASK_FILL_VALUE",
    "ResidualMLPBlock",
    "MaskedActorCritic",
    "NeuralPolicyAgent",
    "REPO_ROOT",
    "DEFAULT_CHECKPOINT_NAME",
    "DEFAULT_COMET_PROJECT",
    "DEFAULT_COMET_ARTIFACT",
    "CheckpointRegistry",
    "upload_checkpoint_to_comet",
    "PPOMinibatch",
    "RolloutBatch",
    "LeaguePool",
    "LeducRandomLegalAgent",
    "LeducPassiveAgent",
    "evaluate_leduc_duplicate",
    "VectorizedLeagueRolloutCollector",
    "LeducRolloutCollector",
    "PPORolloutIterableDataset",
    "PokerPPOLightningModule",
    "build_comet_logger",
]
