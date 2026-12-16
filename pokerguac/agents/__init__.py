"""Heuristic baselines, Monte Carlo equity, CFR, Deep CFR, Symbolic LLM, PPO, and checkpoint registry."""

from __future__ import annotations

try:
    import comet_ml  # noqa: F401
except ImportError:
    comet_ml = None  # type: ignore[assignment]

from pokerguac.agents.base import AgentPolicy, sanitize_action_probs
from pokerguac.agents.cfr_tabular import (
    LeducExploitabilityResult,
    LeducPolicyFn,
    TabularCFRPlusSolver,
    TabularDCFRSolver,
    TabularLeducCFRAgent,
    agent_to_leduc_policy_fn,
    compute_leduc_exploitability,
    decode_leduc_obs_to_info_state,
    sanitize_leduc_action_probs,
)
from pokerguac.agents.deep_cfr import (
    AdvantageNetwork,
    DeepCFRIterationMetrics,
    DeepCFRTrainer,
    ReservoirBuffer,
    distill_strategy_network,
    regret_matching,
    train_advantage_network,
)
from pokerguac.agents.equity import EquityPotOddsAgent, estimate_showdown_equity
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
from pokerguac.agents.llm_agent import (
    AnthropicMessagesBackend,
    DEFAULT_SYSTEM_PROMPT,
    LLMBackend,
    OfflineHeuristicLLMBackend,
    OpenAICompatibleBackend,
    SymbolicLLMAgent,
    SymbolicLLMStats,
    format_symbolic_poker_prompt,
    parse_symbolic_llm_action,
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
    "estimate_showdown_equity",
    "EquityPotOddsAgent",
    "LeducPolicyFn",
    "LeducExploitabilityResult",
    "sanitize_leduc_action_probs",
    "decode_leduc_obs_to_info_state",
    "agent_to_leduc_policy_fn",
    "compute_leduc_exploitability",
    "TabularDCFRSolver",
    "TabularCFRPlusSolver",
    "TabularLeducCFRAgent",
    "ReservoirBuffer",
    "regret_matching",
    "AdvantageNetwork",
    "train_advantage_network",
    "distill_strategy_network",
    "DeepCFRIterationMetrics",
    "DeepCFRTrainer",
    "DEFAULT_SYSTEM_PROMPT",
    "SymbolicLLMStats",
    "LLMBackend",
    "AnthropicMessagesBackend",
    "OpenAICompatibleBackend",
    "OfflineHeuristicLLMBackend",
    "SymbolicLLMAgent",
    "format_symbolic_poker_prompt",
    "parse_symbolic_llm_action",
]
