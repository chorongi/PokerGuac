"""Strict-POMDP Symbolic LLM poker agent, prompt formatter, JSON parser, and HTTP backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Protocol, runtime_checkable
import urllib.error
import urllib.request

import numpy as np

from pokerguac.agents.base import AgentPolicy, sanitize_action_probs
from pokerguac.agents.heuristics import postflop_hand_strength, preflop_hand_strength
from pokerguac.core.cards import RANKS, SUITS, card_from_str
from pokerguac.core.state import MAX_SEATS, PokerAction, Street
from pokerguac.envs.encoder import ACTION_DIM, HISTORY_LEN, OBS_DIM

_HOLE_START: int = 0
_BOARD_START: int = 52
_STREET_START: int = 104
_CONTEXT_START: int = 108
_SEATS_START: int = 115
_SEAT_FEATURE_DIM: int = 9
_HISTORY_START: int = 196
_HISTORY_FEATURE_DIM: int = 6

_STREET_NAMES: tuple[str, ...] = ("PREFLOP", "FLOP", "TURN", "RIVER")

DEFAULT_SYSTEM_PROMPT: str = (
    "You are a No-Limit Texas Hold'em poker decision engine. "
    "Analyze the game state strictly from the provided observation and respond ONLY "
    'with a single valid JSON object: {"action": "<ACTION_NAME>", "reasoning": "<short rationale>"}.'
)

_ACTION_ALIASES: dict[str, int] = {
    "FOLD": int(PokerAction.FOLD),
    "CHECK_CALL": int(PokerAction.CHECK_CALL),
    "CHECK/CALL": int(PokerAction.CHECK_CALL),
    "CHECK_OR_CALL": int(PokerAction.CHECK_CALL),
    "CHECK": int(PokerAction.CHECK_CALL),
    "CALL": int(PokerAction.CHECK_CALL),
    "BET_33_POT": int(PokerAction.BET_33_POT),
    "BET_33": int(PokerAction.BET_33_POT),
    "BET_33%": int(PokerAction.BET_33_POT),
    "33_POT": int(PokerAction.BET_33_POT),
    "33%_POT": int(PokerAction.BET_33_POT),
    "33%": int(PokerAction.BET_33_POT),
    "BET_75_POT": int(PokerAction.BET_75_POT),
    "BET_75": int(PokerAction.BET_75_POT),
    "BET_75%": int(PokerAction.BET_75_POT),
    "75_POT": int(PokerAction.BET_75_POT),
    "75%_POT": int(PokerAction.BET_75_POT),
    "75%": int(PokerAction.BET_75_POT),
    "BET_POT": int(PokerAction.BET_POT),
    "POT": int(PokerAction.BET_POT),
    "100_POT": int(PokerAction.BET_POT),
    "100%_POT": int(PokerAction.BET_POT),
    "BET_100_POT": int(PokerAction.BET_POT),
    "BET_100%": int(PokerAction.BET_POT),
    "ALL_IN": int(PokerAction.ALL_IN),
    "ALLIN": int(PokerAction.ALL_IN),
    "SHOVE": int(PokerAction.ALL_IN),
    "JAM": int(PokerAction.ALL_IN),
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_LEGAL_LINE_RE = re.compile(r"-\s*id=(\d+):\s*([A-Z0-9_]+)")


def _format_card_code(card_idx: int) -> str:
    return f"{RANKS[card_idx // 4].upper()}{SUITS[card_idx % 4]}"


def format_symbolic_poker_prompt(obs_dict: Mapping[str, np.ndarray]) -> str:
    """Decode strict-POMDP ``obs_dict`` into a deterministic symbolic text benchmark prompt.

    Reads ONLY ``obs_dict["observation"]`` (shape ``(268,)``) and ``obs_dict["action_mask"]``
    (shape ``(6,)``) with zero access to ``PokerEngine`` or hidden opponent cards.
    """
    obs = np.asarray(obs_dict["observation"], dtype=np.float32)
    if obs.shape != (OBS_DIM,):
        raise ValueError(f"Expected observation shape ({OBS_DIM},), got {obs.shape}")
    mask = np.asarray(obs_dict["action_mask"], dtype=bool)
    if mask.shape != (ACTION_DIM,):
        raise ValueError(f"Expected action_mask shape ({ACTION_DIM},), got {mask.shape}")

    hole_indices = sorted(
        np.flatnonzero(obs[_HOLE_START : _HOLE_START + 52] > 0.5).tolist(),
        reverse=True,
    )
    board_indices = np.flatnonzero(obs[_BOARD_START : _BOARD_START + 52] > 0.5).tolist()
    hole_str = " ".join(_format_card_code(c) for c in hole_indices) if hole_indices else "(none)"
    board_str = " ".join(_format_card_code(c) for c in board_indices) if board_indices else "(none)"

    street_vec = obs[_STREET_START : _STREET_START + 4]
    street_name = (
        _STREET_NAMES[int(np.argmax(street_vec))]
        if float(street_vec.sum()) > 0.5
        else Street.SHOWDOWN.name
    )

    num_active = max(0, int(round(float(obs[_CONTEXT_START + 0]) * 9.0)))
    pot_bb = float(obs[_CONTEXT_START + 1]) * 100.0
    main_pot_bb = float(obs[_CONTEXT_START + 2]) * 100.0
    side_pot_bb = float(obs[_CONTEXT_START + 3]) * 100.0
    cost_to_call_bb = float(obs[_CONTEXT_START + 4]) * 100.0
    min_raise_to_bb = float(obs[_CONTEXT_START + 5]) * 100.0
    pot_odds_pct = float(obs[_CONTEXT_START + 6]) * 100.0

    hero_stack_bb = float(obs[_SEATS_START + 6]) * 100.0
    hero_street_bet_bb = float(obs[_SEATS_START + 7]) * 100.0
    hero_total_avail_bb = hero_stack_bb + hero_street_bet_bb

    seat_lines: list[str] = []
    max_opp_avail_bb = 0.0
    for rel_slot in range(MAX_SEATS):
        base = _SEATS_START + rel_slot * _SEAT_FEATURE_DIM
        if obs[base + 0] <= 0.5:
            continue
        in_hand = obs[base + 1] > 0.5
        all_in = obs[base + 2] > 0.5
        roles: list[str] = []
        if obs[base + 3] > 0.5:
            roles.append("BTN")
        if obs[base + 4] > 0.5:
            roles.append("SB")
        if obs[base + 5] > 0.5:
            roles.append("BB")
        role_str = "/".join(roles) if roles else "-"

        stack_bb = float(obs[base + 6]) * 100.0
        street_bet_bb = float(obs[base + 7]) * 100.0
        committed_bb = float(obs[base + 8]) * 100.0
        if rel_slot > 0 and in_hand:
            max_opp_avail_bb = max(max_opp_avail_bb, stack_bb + street_bet_bb)

        status = "ALL_IN" if all_in else ("ACTIVE" if in_hand else "FOLDED")
        seat_label = "HERO (rel=0)" if rel_slot == 0 else f"OPP  (rel={rel_slot})"
        seat_lines.append(
            f"  {seat_label} | role={role_str:<9} | status={status:<6} | "
            f"stack={stack_bb:.2f} BB | street_bet={street_bet_bb:.2f} BB | "
            f"committed={committed_bb:.2f} BB"
        )

    effective_stack_bb = (
        min(hero_total_avail_bb, max_opp_avail_bb)
        if max_opp_avail_bb > 0.0
        else hero_stack_bb
    )

    history_lines: list[str] = []
    for row in range(HISTORY_LEN):
        base = _HISTORY_START + row * _HISTORY_FEATURE_DIM
        is_fold = obs[base + 2] > 0.5
        is_check_call = obs[base + 3] > 0.5
        is_bet_raise = obs[base + 4] > 0.5
        delta_bb = float(obs[base + 5]) * 100.0
        if not (is_fold or is_check_call or is_bet_raise or abs(delta_bb) > 1e-6):
            continue
        rel_slot = int(round(float(obs[base + 0]) * 8.0))
        hist_street_idx = int(np.clip(round(float(obs[base + 1]) * 3.0), 0, 3))
        hist_street = _STREET_NAMES[hist_street_idx]
        if is_fold:
            act_str = "FOLD"
        elif is_check_call:
            act_str = "CALL" if delta_bb > 1e-4 else "CHECK"
        elif is_bet_raise:
            act_str = "BET/RAISE"
        else:
            act_str = "ALL_IN"
        actor_label = "HERO(rel=0)" if rel_slot == 0 else f"OPP(rel={rel_slot})"
        history_lines.append(
            f"  [{hist_street}] {actor_label} -> {act_str} (delta={delta_bb:.2f} BB)"
        )

    legal_lines: list[str] = []
    for act_id in range(ACTION_DIM):
        if mask[act_id]:
            legal_lines.append(f"  - id={act_id}: {PokerAction(act_id).name}")
    if not legal_lines:
        legal_lines.append("  (none)")

    lines = [
        "=== POKERGUAC SYMBOLIC POMDP STATE ===",
        f"Street: {street_name}",
        f"Hero Hole Cards: {hole_str}",
        f"Revealed Board Cards: {board_str}",
        f"Active Players In Hand: {num_active}",
        f"Pot (BB): {pot_bb:.2f} (Main: {main_pot_bb:.2f}, Side: {side_pot_bb:.2f})",
        f"Cost to Call (BB): {cost_to_call_bb:.2f}",
        f"Min Raise To (BB): {min_raise_to_bb:.2f}",
        f"Pot Odds (%): {pot_odds_pct:.2f}%",
        f"Hero Stack (BB): {hero_stack_bb:.2f}",
        f"Effective Stack (BB): {effective_stack_bb:.2f}",
        "Relative Seat Table State:",
        *(seat_lines or ["  (no occupied seats)"]),
        "Sliding Action History:",
        *(history_lines or ["  (no prior actions)"]),
        "Legal Actions:",
        *legal_lines,
        "",
        'Respond ONLY with JSON: {"action": "<ACTION_NAME>", "reasoning": "<short rationale>"}',
    ]
    return "\n".join(lines)


def _fallback_action(mask: np.ndarray) -> int:
    if mask[int(PokerAction.CHECK_CALL)]:
        return int(PokerAction.CHECK_CALL)
    return int(np.flatnonzero(mask)[0])


def _redact_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _extract_json_dict(response_text: str) -> dict[str, Any] | None:
    text = response_text.strip()
    if not text:
        return None

    candidates: list[str] = [text]
    for match in _FENCE_RE.finditer(text):
        fenced = match.group(1).strip()
        if fenced:
            candidates.insert(0, fenced)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for cand in candidates:
        idx = cand.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(cand[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = cand.find("{", idx + 1)
    return None


def _resolve_action_token(raw_val: Any) -> tuple[int | None, bool]:
    """Return ``(action_id, out_of_range_int)`` from an action field value."""
    if isinstance(raw_val, bool):
        return None, False
    if isinstance(raw_val, (int, np.integer)):
        iv = int(raw_val)
        if 0 <= iv < ACTION_DIM:
            return iv, False
        return None, True
    if isinstance(raw_val, str):
        tok = raw_val.strip().upper().replace("-", "_").replace(" ", "_")
        if not tok:
            return None, False
        if tok.isdigit():
            iv = int(tok)
            if 0 <= iv < ACTION_DIM:
                return iv, False
            return None, True
        mapped = _ACTION_ALIASES.get(tok)
        return mapped, False
    return None, False


def parse_symbolic_llm_action(
    response_text: str,
    action_mask: np.ndarray,
) -> tuple[int, bool, bool]:
    """Parse JSON LLM action with strict legal-mask fallback.

    Returns ``(action_id, parsed_ok, attempted_illegal)`` where fallback selects
    ``CHECK_CALL`` if legal, else the first legal action in ``action_mask``.
    """
    mask = np.asarray(action_mask, dtype=bool)
    if mask.shape != (ACTION_DIM,):
        raise ValueError(f"action_mask must have shape ({ACTION_DIM},), got {mask.shape}")
    if not np.any(mask):
        raise ValueError("action_mask must have at least one legal action")

    fallback = _fallback_action(mask)
    payload = _extract_json_dict(response_text)
    if payload is None:
        return fallback, False, False

    raw_action = payload.get("action")
    if raw_action is None and "action_id" in payload:
        raw_action = payload["action_id"]
    if raw_action is None:
        return fallback, False, False

    cand, out_of_range = _resolve_action_token(raw_action)
    if cand is None:
        return fallback, False, out_of_range

    if not mask[cand]:
        return fallback, True, True

    return cand, True, False


@dataclass
class SymbolicLLMStats:
    """Telemetry counters accumulated by ``SymbolicLLMAgent``."""

    calls: int = 0
    valid_parses: int = 0
    illegal_attempts: int = 0
    fallbacks: int = 0
    backend_errors: int = 0
    total_latency_ms: float = 0.0


@runtime_checkable
class LLMBackend(Protocol):
    """Minimal text completion protocol for ``SymbolicLLMAgent`` backends."""

    def complete(self, prompt: str) -> str:
        """Return raw model completion text for ``prompt``."""


class AnthropicMessagesBackend:
    """Anthropic Messages API backend via stdlib ``urllib.request``."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
        base_url: str = "https://api.anthropic.com/v1/messages",
        *,
        timeout: float = 30.0,
        max_tokens: int = 256,
        temperature: float = 0.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.api_key: str | None = api_key
        self.model: str = model
        self.base_url: str = base_url
        self.timeout: float = float(timeout)
        self.max_tokens: int = int(max_tokens)
        self.temperature: float = float(temperature)
        self.system_prompt: str = system_prompt

    def _resolve_api_key(self) -> str:
        key = (self.api_key if self.api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured")
        return key

    def complete(self, prompt: str) -> str:
        api_key = self._resolve_api_key()
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "system": self.system_prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            status = getattr(exc, "code", None)
            reason = _redact_secret(str(getattr(exc, "reason", "")), api_key)
            if hasattr(exc, "close"):
                exc.close()
            raise RuntimeError(
                f"Anthropic Messages API HTTP error (status={status}): {reason}"
            ) from None
        except urllib.error.URLError as exc:
            reason = _redact_secret(str(getattr(exc, "reason", exc)), api_key)
            raise RuntimeError(
                f"Anthropic Messages API connection error: {reason}"
            ) from None
        except TimeoutError as exc:
            safe_msg = _redact_secret(str(exc), api_key)
            raise TimeoutError(safe_msg) from None

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON in Anthropic Messages API response") from None

        if not isinstance(data, Mapping):
            raise ValueError(
                f"Unexpected Anthropic Messages API response format: type={type(data).__name__}"
            )
        blocks = data.get("content", [])
        if isinstance(blocks, str):
            return blocks
        if isinstance(blocks, Sequence) and not isinstance(blocks, (bytes, bytearray)):
            parts: list[str] = []
            for blk in blocks:
                if isinstance(blk, Mapping) and "text" in blk:
                    parts.append(str(blk["text"]))
            if parts:
                return "\n".join(parts)
        keys = sorted(str(k) for k in data.keys())
        raise ValueError(
            "Unexpected Anthropic Messages API response format: "
            f"type={type(data).__name__}, keys={keys}"
        )


class OpenAICompatibleBackend:
    """OpenAI / OpenRouter compatible Chat Completions backend via ``urllib.request``."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        *,
        timeout: float = 30.0,
        max_tokens: int = 256,
        temperature: float = 0.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.api_key: str | None = api_key
        self.model: str = model
        self.base_url: str = base_url
        self.timeout: float = float(timeout)
        self.max_tokens: int = int(max_tokens)
        self.temperature: float = float(temperature)
        self.system_prompt: str = system_prompt

    def _resolve_api_key(self) -> str:
        if self.api_key is not None:
            key = self.api_key.strip()
        else:
            key = (
                os.environ.get("OPENAI_API_KEY", "").strip()
                or os.environ.get("OPENROUTER_API_KEY", "").strip()
            )
        if not key:
            raise RuntimeError("OPENAI_API_KEY or OPENROUTER_API_KEY is not configured")
        return key

    def _endpoint_url(self) -> str:
        trimmed = self.base_url.rstrip("/")
        if trimmed.endswith("/chat/completions"):
            return trimmed
        return f"{trimmed}/chat/completions"

    def complete(self, prompt: str) -> str:
        api_key = self._resolve_api_key()
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint_url(),
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            status = getattr(exc, "code", None)
            reason = _redact_secret(str(getattr(exc, "reason", "")), api_key)
            if hasattr(exc, "close"):
                exc.close()
            raise RuntimeError(
                f"OpenAI-compatible API HTTP error (status={status}): {reason}"
            ) from None
        except urllib.error.URLError as exc:
            reason = _redact_secret(str(getattr(exc, "reason", exc)), api_key)
            raise RuntimeError(
                f"OpenAI-compatible API connection error: {reason}"
            ) from None
        except TimeoutError as exc:
            safe_msg = _redact_secret(str(exc), api_key)
            raise TimeoutError(safe_msg) from None

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON in OpenAI-compatible API response") from None

        if not isinstance(data, Mapping):
            raise ValueError(
                f"Unexpected OpenAI-compatible response format: type={type(data).__name__}"
            )
        choices = data.get("choices", [])
        if (
            isinstance(choices, Sequence)
            and not isinstance(choices, (str, bytes, bytearray))
            and choices
            and isinstance(choices[0], Mapping)
        ):
            msg = choices[0].get("message", {})
            if isinstance(msg, Mapping):
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return "\n".join(
                        str(item.get("text", ""))
                        for item in content
                        if isinstance(item, Mapping)
                    )
        keys = sorted(str(k) for k in data.keys())
        raise ValueError(
            "Unexpected OpenAI-compatible response format: "
            f"type={type(data).__name__}, keys={keys}"
        )


class OfflineHeuristicLLMBackend:
    """Offline fallback backend generating valid JSON strictly from the symbolic prompt."""

    def complete(self, prompt: str) -> str:
        legal_actions: dict[str, int] = {}
        for match in _LEGAL_LINE_RE.finditer(prompt):
            legal_actions[match.group(2).upper()] = int(match.group(1))

        if not legal_actions:
            return json.dumps(
                {
                    "action": PokerAction.CHECK_CALL.name,
                    "reasoning": "No legal actions parsed; defaulting to CHECK_CALL.",
                }
            )

        hole_cards: list[int] = []
        board_cards: list[int] = []
        cost_to_call_bb = 0.0
        pot_odds = 0.0

        for line in prompt.splitlines():
            stripped = line.strip()
            if stripped.startswith("Hero Hole Cards:"):
                raw = stripped.split(":", 1)[1].strip()
                if raw and raw != "(none)":
                    hole_cards = [card_from_str(tok) for tok in raw.split()]
            elif stripped.startswith("Revealed Board Cards:"):
                raw = stripped.split(":", 1)[1].strip()
                if raw and raw != "(none)":
                    board_cards = [card_from_str(tok) for tok in raw.split()]
            elif stripped.startswith("Cost to Call (BB):"):
                try:
                    cost_to_call_bb = float(stripped.split(":", 1)[1].strip())
                except ValueError:
                    cost_to_call_bb = 0.0
            elif stripped.startswith("Pot Odds (%):"):
                try:
                    pot_odds = float(stripped.split(":", 1)[1].strip().rstrip("%")) / 100.0
                except ValueError:
                    pot_odds = 0.0

        strength = (
            preflop_hand_strength(hole_cards)
            if not board_cards
            else postflop_hand_strength(hole_cards, board_cards)
        )

        if cost_to_call_bb > 1e-6:
            if strength >= 0.72:
                preferred = ("BET_75_POT", "BET_POT", "ALL_IN", "BET_33_POT", "CHECK_CALL")
                reason = f"Strong hand ({strength:.2f}) raises for value."
            elif strength >= max(0.32, pot_odds + 0.04):
                preferred = ("CHECK_CALL", "FOLD")
                reason = f"Hand ({strength:.2f}) has sufficient equity vs {pot_odds:.0%} pot odds to call."
            else:
                preferred = ("FOLD", "CHECK_CALL")
                reason = f"Hand ({strength:.2f}) is weak vs {pot_odds:.0%} pot odds; folding."
        else:
            if strength >= 0.75:
                preferred = ("BET_75_POT", "BET_POT", "BET_33_POT", "ALL_IN", "CHECK_CALL")
                reason = f"Strong hand ({strength:.2f}) value-bets unopened pot."
            elif strength >= 0.56:
                preferred = ("BET_33_POT", "BET_75_POT", "CHECK_CALL")
                reason = f"Good hand ({strength:.2f}) probes with small bet."
            else:
                preferred = ("CHECK_CALL",)
                reason = f"Marginal hand ({strength:.2f}) checks behind."

        chosen = next((act for act in preferred if act in legal_actions), next(iter(legal_actions)))
        return json.dumps({"action": chosen, "reasoning": reason})


def _resolve_default_backend() -> LLMBackend:
    provider = os.environ.get("POKERGUAC_LLM_BACKEND", "").strip().lower()
    if provider == "anthropic" and os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return AnthropicMessagesBackend()
    if provider in ("openai", "openrouter") and (
        os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("OPENROUTER_API_KEY", "").strip()
    ):
        return OpenAICompatibleBackend()
    return OfflineHeuristicLLMBackend()


class SymbolicLLMAgent(AgentPolicy):
    """Strict-POMDP symbolic text LLM baseline agent with parse/illegal-attempt telemetry."""

    def __init__(
        self,
        backend: LLMBackend | None = None,
        *,
        name: str = "SymbolicLLM",
        fallback_on_error: bool = True,
    ) -> None:
        self.backend: LLMBackend = backend if backend is not None else _resolve_default_backend()
        self._name: str = str(name)
        self.fallback_on_error: bool = bool(fallback_on_error)
        self.stats: SymbolicLLMStats = SymbolicLLMStats()
        self.last_prompt: str | None = None
        self.last_response: str | None = None

    @property
    def name(self) -> str:
        return self._name

    def reset_stats(self) -> None:
        """Reset accumulated LLM telemetry counters."""
        self.stats = SymbolicLLMStats()

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        """Format POMDP prompt, query backend, parse JSON action, and record telemetry."""
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if mask.shape != (ACTION_DIM,):
            raise ValueError(f"Expected action_mask shape ({ACTION_DIM},), got {mask.shape}")
        if not np.any(mask):
            raise ValueError("action_mask must have at least one legal action")

        prompt = format_symbolic_poker_prompt(obs_dict)
        self.last_prompt = prompt

        t0 = time.perf_counter()
        try:
            response_text = self.backend.complete(prompt)
        except Exception:
            if not self.fallback_on_error:
                raise
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.last_response = ""
            self.stats.calls += 1
            self.stats.backend_errors += 1
            self.stats.fallbacks += 1
            self.stats.total_latency_ms += latency_ms
            fallback_idx = _fallback_action(mask)
            probs = np.zeros(ACTION_DIM, dtype=np.float64)
            probs[fallback_idx] = 1.0
            return sanitize_action_probs(probs, mask)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_response = response_text

        action_id, parsed_ok, attempted_illegal = parse_symbolic_llm_action(
            response_text, mask
        )

        self.stats.calls += 1
        if parsed_ok:
            self.stats.valid_parses += 1
        if attempted_illegal:
            self.stats.illegal_attempts += 1
        if (not parsed_ok) or attempted_illegal:
            self.stats.fallbacks += 1
        self.stats.total_latency_ms += latency_ms

        probs = np.zeros(ACTION_DIM, dtype=np.float64)
        probs[action_id] = 1.0
        return sanitize_action_probs(probs, mask)


__all__ = [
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
