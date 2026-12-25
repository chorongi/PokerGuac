"""Visual / Computer-Use (OSWorld & Anthropic tool schema) environment contracts & Docker harness."""

from __future__ import annotations

from pokerguac.envs.visual.adapters import (
    AnthropicComputerUseAdapter,
    OpenAIResponsesComputerUseAdapter,
    OpenRouterVLMAdapter,
    ScriptedGUIBaseline,
    VisualComputerUseAgent,
    build_visual_agent,
    clamp_xy,
    encode_obs_png_base64,
)
from pokerguac.envs.visual.benchmark import (
    VisualSingleTableReport,
    VisualTournamentReport,
    evaluate_visual_single_table,
    evaluate_visual_tournament,
)
from pokerguac.envs.visual.env import PokerGuacVisualEnv
from pokerguac.envs.visual.protocol import (
    DEFAULT_VIEWPORT,
    VisualAction,
    VisualActionType,
    VisualObservation,
    VisualPokerEnvProtocol,
)

__all__ = [
    "DEFAULT_VIEWPORT",
    "VisualActionType",
    "VisualAction",
    "VisualObservation",
    "VisualPokerEnvProtocol",
    "PokerGuacVisualEnv",
    "VisualComputerUseAgent",
    "encode_obs_png_base64",
    "clamp_xy",
    "AnthropicComputerUseAdapter",
    "OpenAIResponsesComputerUseAdapter",
    "OpenRouterVLMAdapter",
    "ScriptedGUIBaseline",
    "build_visual_agent",
    "VisualSingleTableReport",
    "VisualTournamentReport",
    "evaluate_visual_single_table",
    "evaluate_visual_tournament",
]
