"""Authoritative game session runner, bot turn scheduler, shot-clock timer, and POMDP view filter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from numbers import Integral
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Literal
import uuid

import numpy as np

from pokerguac.agents.base import AgentPolicy, sanitize_action_probs
from pokerguac.agents.equity import EquityPotOddsAgent
from pokerguac.agents.heuristics import make_heuristic_agent
from pokerguac.agents.llm_agent import SymbolicLLMAgent
from pokerguac.agents.registry import DEFAULT_CHECKPOINT_NAME, CheckpointRegistry
from pokerguac.app.config import AppConfig
from pokerguac.app.telemetry import TelemetryLogger
from pokerguac.core.cards import (
    HandCategory,
    card_asset_name,
    card_to_pretty,
    card_to_str,
    hand_category,
)
from pokerguac.core.engine import PokerEngine
from pokerguac.core.pots import (
    DEFAULT_ANTE,
    DEFAULT_BB,
    DEFAULT_SB,
    DEFAULT_STARTING_STACK,
    SidePot,
)
from pokerguac.core.state import (
    MAX_SEATS,
    MIN_SEATS,
    ActionRecord,
    PokerAction,
    RawAction,
    Street,
)
from pokerguac.envs.encoder import encode_obs_dict

SessionMode = Literal["play", "spectator", "benchmark"]
DeckStyle = Literal["2color", "4color"]

HEURISTIC_BOT_IDS: tuple[str, ...] = ("random", "calling_station", "nit", "tag", "lag")
DEFAULT_DEEP_CFR_CHECKPOINT_NAME: str = "deep_cfr.pt"
DEFAULT_BOT_LINEUP: tuple[str, ...] = ("tag", "lag", "nit", "calling_station", "random")
ACTION_NAMES: tuple[str, ...] = tuple(act.name for act in PokerAction)
MAX_BOT_RUNOUT_HANDS: int = 500

_HAND_CATEGORY_LABELS: dict[HandCategory, str] = {
    HandCategory.HIGH_CARD: "High Card",
    HandCategory.ONE_PAIR: "One Pair",
    HandCategory.TWO_PAIR: "Two Pair",
    HandCategory.THREE_OF_A_KIND: "Three of a Kind",
    HandCategory.STRAIGHT: "Straight",
    HandCategory.FLUSH: "Flush",
    HandCategory.FULL_HOUSE: "Full House",
    HandCategory.FOUR_OF_A_KIND: "Four of a Kind",
    HandCategory.STRAIGHT_FLUSH: "Straight Flush",
}


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _sample_action_from_probs(
    probs: np.ndarray,
    mask: np.ndarray,
    *,
    rng: np.random.Generator,
    deterministic: bool = False,
) -> int:
    if deterministic:
        masked_scores = np.where(mask, probs, -1.0)
        return int(np.argmax(masked_scores))
    probs_64 = np.where(mask, probs.astype(np.float64), 0.0)
    total = float(probs_64.sum())
    if total <= 0.0:
        legal = np.flatnonzero(mask)
        return int(legal[int(rng.integers(0, len(legal)))])
    probs_64 /= total
    action = int(rng.choice(len(probs_64), p=probs_64))
    if not mask[action]:
        action = int(np.flatnonzero(mask)[0])
    return action


def _serialize_card(card: int) -> dict[str, str]:
    code = card_to_str(card)
    return {
        "code": code,
        "pretty": card_to_pretty(card),
        "rank": code[0],
        "suit": code[1],
        "asset": f"/assets/poker_deck/{card_asset_name(card)}",
    }


def _compute_settlement_breakdown(
    eng: PokerEngine,
) -> tuple[dict[int, int], dict[int, int], int, list[SidePot]]:
    """Separate contested pot winnings from uncalled excess bet refunds at hand completion."""
    if eng.hand_in_progress or eng.hand_number == 0:
        live = eng.live_pots() if (eng.hand_in_progress and eng.total_pot > 0) else []
        return {}, {}, eng.total_pot, live

    uncalled_by_seat: dict[int, int] = {}
    won_by_seat: dict[int, int] = {}
    for s in eng.seats:
        if not s.in_hand:
            continue
        max_other = max(
            (o.total_committed for o in eng.seats if o.seat_idx != s.seat_idx),
            default=0,
        )
        uncalled = max(0, s.total_committed - max_other)
        raw_payout = eng.payouts.get(s.seat_idx, 0)
        won = max(0, raw_payout - uncalled)
        uncalled_by_seat[s.seat_idx] = uncalled
        won_by_seat[s.seat_idx] = won

    total_uncalled = sum(uncalled_by_seat.values())
    contested_pot = max(0, eng.total_pot - total_uncalled)

    contested_pots = list(eng.side_pots)
    if total_uncalled > 0 and contested_pots:
        uncalled_seats = [
            (seat_idx, amt)
            for seat_idx, amt in uncalled_by_seat.items()
            if amt > 0
        ]
        if len(uncalled_seats) == 1:
            u_seat, u_amt = uncalled_seats[0]
            last_pot = contested_pots[-1]
            if last_pot.eligible_seats == (u_seat,):
                remaining = last_pot.amount - u_amt
                if remaining > 0:
                    contested_pots[-1] = SidePot(
                        amount=remaining,
                        eligible_seats=last_pot.eligible_seats,
                    )
                else:
                    contested_pots.pop()

    return won_by_seat, uncalled_by_seat, contested_pot, contested_pots


def list_available_bots(config: AppConfig) -> list[dict[str, Any]]:
    """Return metadata for heuristic, equity, symbolic LLM, and neural checkpoint bots."""
    registry = CheckpointRegistry(checkpoint_dir=config.checkpoint_dir)
    ppo_path = registry.resolve_checkpoint(DEFAULT_CHECKPOINT_NAME, allow_remote=False)
    deep_cfr_path = registry.resolve_checkpoint(
        DEFAULT_DEEP_CFR_CHECKPOINT_NAME, allow_remote=False
    )

    bots: list[dict[str, Any]] = [
        {
            "id": "random",
            "name": "RandomLegal",
            "kind": "heuristic",
            "available": True,
            "description": "Uniform random baseline over legal actions.",
        },
        {
            "id": "calling_station",
            "name": "CallingStation",
            "kind": "heuristic",
            "available": True,
            "description": "Passive check/call baseline.",
        },
        {
            "id": "nit",
            "name": "Nit (Tight-Passive)",
            "kind": "heuristic",
            "available": True,
            "description": "Ultra-selective Tight-Passive heuristic.",
        },
        {
            "id": "tag",
            "name": "TAG",
            "kind": "heuristic",
            "available": True,
            "description": "Tight-Aggressive positional heuristic.",
        },
        {
            "id": "lag",
            "name": "LAG",
            "kind": "heuristic",
            "available": True,
            "description": "Loose-Aggressive positional heuristic.",
        },
        {
            "id": "equity",
            "name": "Equity Pot-Odds (Monte Carlo)",
            "kind": "equity",
            "available": True,
            "description": "Strict-POMDP Monte Carlo showdown equity + pot-odds EV baseline.",
        },
        {
            "id": "symbolic_llm",
            "name": "Symbolic LLM (Text POMDP)",
            "kind": "llm",
            "available": True,
            "description": "Strict-POMDP symbolic prompt + JSON action baseline (offline-safe).",
        },
        {
            "id": "universal_ppo",
            "name": "Universal PPO",
            "kind": "neural",
            "available": ppo_path is not None,
            "checkpoint": DEFAULT_CHECKPOINT_NAME,
            "description": "Universal 2-9 seat Masked Self-Play PPO checkpoint.",
        },
        {
            "id": "deep_cfr",
            "name": "Deep CFR (Neural GTO)",
            "kind": "neural",
            "available": deep_cfr_path is not None,
            "checkpoint": DEFAULT_DEEP_CFR_CHECKPOINT_NAME,
            "description": "External-Sampling Deep CFR neural GTO strategy checkpoint.",
        },
    ]

    if config.checkpoint_dir.is_dir():
        for pt_file in sorted(config.checkpoint_dir.glob("*.pt")):
            if pt_file.name in (DEFAULT_CHECKPOINT_NAME, DEFAULT_DEEP_CFR_CHECKPOINT_NAME):
                continue
            bots.append(
                {
                    "id": pt_file.name,
                    "name": pt_file.stem,
                    "kind": "neural",
                    "available": pt_file.stat().st_size > 0,
                    "checkpoint": pt_file.name,
                    "description": f"Local neural policy checkpoint ({pt_file.name}).",
                }
            )
    return bots


def load_bot_policy(
    bot_type: str,
    config: AppConfig,
    *,
    allow_remote: bool = False,
    policy_cache: dict[str, AgentPolicy] | None = None,
) -> AgentPolicy:
    """Instantiate a heuristic, equity, LLM, or checkpoint-backed ``AgentPolicy``."""
    raw = str(bot_type).strip()
    key = raw.lower()
    if key in HEURISTIC_BOT_IDS or key == "tight_passive":
        return make_heuristic_agent(key)

    if key == "equity":
        return EquityPotOddsAgent()

    if key == "symbolic_llm":
        return SymbolicLLMAgent()

    if key in ("universal_ppo", "deep_cfr") or key.endswith(".pt"):
        if key == "universal_ppo":
            ckpt_name = DEFAULT_CHECKPOINT_NAME
        elif key == "deep_cfr":
            ckpt_name = DEFAULT_DEEP_CFR_CHECKPOINT_NAME
        else:
            ckpt_name = raw
        if (
            "/" in ckpt_name
            or "\\" in ckpt_name
            or ".." in ckpt_name
            or Path(ckpt_name).name != ckpt_name
        ):
            raise ValueError(
                "Checkpoint bot_type must be a simple '.pt' filename within checkpoint_dir"
            )
        cache_key = f"{config.checkpoint_dir.resolve()}::{ckpt_name}"
        if policy_cache is not None and cache_key in policy_cache:
            return policy_cache[cache_key]

        registry = CheckpointRegistry(checkpoint_dir=config.checkpoint_dir)
        policy = registry.load_policy(
            name=ckpt_name,
            device="cpu",
            allow_remote=allow_remote,
        )
        if policy_cache is not None:
            policy_cache[cache_key] = policy
        return policy

    raise ValueError(
        f"Unknown bot_type {bot_type!r}; expected one of "
        "'random', 'calling_station', 'nit', 'tag', 'lag', 'equity', "
        "'symbolic_llm', 'universal_ppo', 'deep_cfr', or a '.pt' checkpoint"
    )


class PokerSession:
    """Thread-safe server-authoritative single-table session with strict POMDP client filtering."""

    def __init__(
        self,
        *,
        config: AppConfig,
        telemetry: TelemetryLogger,
        session_id: str | None = None,
        mode: SessionMode = "play",
        num_players: int = 6,
        max_seats: int = MAX_SEATS,
        sb: int = DEFAULT_SB,
        bb: int = DEFAULT_BB,
        ante: int = DEFAULT_ANTE,
        starting_stack: int = DEFAULT_STARTING_STACK,
        carry_over_stacks: bool = True,
        human_seat: int | None = None,
        bot_types: Sequence[str] | None = None,
        shot_clock_sec: int | None = None,
        deck_style: DeckStyle = "2color",
        hotkeys_enabled: bool = True,
        confirm_allin_modal: bool = False,
        reveal_all_cards: bool = False,
        seed: int | None = None,
        allow_remote_checkpoints: bool = False,
        policy_cache: dict[str, AgentPolicy] | None = None,
    ) -> None:
        if mode not in ("play", "spectator", "benchmark"):
            raise ValueError(
                f"mode must be 'play', 'spectator', or 'benchmark', got {mode!r}"
            )
        max_seats_int = _validate_int(max_seats, "max_seats")
        if not (MIN_SEATS <= max_seats_int <= MAX_SEATS):
            raise ValueError(
                f"max_seats must be in {MIN_SEATS}..{MAX_SEATS}, got {max_seats_int}"
            )
        num_players_int = _validate_int(num_players, "num_players")
        if not (MIN_SEATS <= num_players_int <= max_seats_int):
            raise ValueError(
                f"num_players must be in {MIN_SEATS}..{max_seats_int}, got {num_players_int}"
            )
        stack_int = _validate_int(starting_stack, "starting_stack")
        if stack_int <= 0:
            raise ValueError(f"starting_stack must be > 0, got {stack_int}")

        if deck_style not in ("2color", "4color"):
            raise ValueError(
                f"deck_style must be '2color' or '4color', got {deck_style!r}"
            )

        if reveal_all_cards and mode != "spectator":
            raise ValueError(
                "reveal_all_cards is strictly prohibited outside 'spectator' mode"
            )

        if mode == "spectator":
            if human_seat is not None:
                raise ValueError("human_seat must be None in 'spectator' mode")
            resolved_human_seat: int | None = None
        else:
            raw_h = 0 if human_seat is None else _validate_int(human_seat, "human_seat")
            if not (0 <= raw_h < max_seats_int):
                raise ValueError(
                    f"human_seat must be in 0..{max_seats_int - 1}, got {raw_h}"
                )
            resolved_human_seat = raw_h

        resolved_shot_clock: int | None
        if mode == "spectator" or shot_clock_sec is None:
            resolved_shot_clock = None
        else:
            sc_int = _validate_int(shot_clock_sec, "shot_clock_sec")
            resolved_shot_clock = sc_int if sc_int > 0 else None

        self.config: AppConfig = config
        self.telemetry: TelemetryLogger = telemetry
        self.session_id: str = session_id or uuid.uuid4().hex
        self.mode: SessionMode = mode
        self.num_players: int = num_players_int
        self.max_seats: int = max_seats_int
        self.starting_stack: int = stack_int
        self.carry_over_stacks: bool = bool(carry_over_stacks)
        self.human_seat: int | None = resolved_human_seat
        self.shot_clock_sec: int | None = resolved_shot_clock
        self.deck_style: DeckStyle = deck_style
        self.hotkeys_enabled: bool = bool(hotkeys_enabled)
        self.confirm_allin_modal: bool = bool(confirm_allin_modal)
        self._reveal_all_cards: bool = bool(reveal_all_cards) if mode == "spectator" else False

        if mode == "spectator":
            self.seat_token: str | None = None
            self.spectator_token: str | None = secrets.token_urlsafe(24)
        else:
            self.seat_token = secrets.token_urlsafe(24)
            self.spectator_token = None

        self._lock = threading.RLock()
        self.state_version: int = 0
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._last_hand_seed: int | None = None

        self.engine: PokerEngine = PokerEngine(
            max_seats=self.max_seats,
            sb=sb,
            bb=bb,
            ante=ante,
        )

        # Select occupied physical seats: 0..num_players-1 by default (matching duplicate-deal
        # and GymEnv conventions), or include human_seat if placed at a higher seat index.
        if resolved_human_seat is None or resolved_human_seat < num_players_int:
            occupied_seats = list(range(num_players_int))
        else:
            occupied_seats = list(range(num_players_int - 1)) + [resolved_human_seat]

        lineup = list(bot_types) if bot_types else list(DEFAULT_BOT_LINEUP)
        if not lineup:
            lineup = list(DEFAULT_BOT_LINEUP)

        self.seat_bot_types: dict[int, str] = {}
        self.seat_policies: dict[int, AgentPolicy] = {}

        bot_slot = 0
        for seat_idx in occupied_seats:
            if seat_idx == resolved_human_seat:
                self.engine.seat_player(seat_idx, "Hero", self.starting_stack)
            else:
                chosen_type = str(lineup[bot_slot % len(lineup)]).strip()
                policy = load_bot_policy(
                    chosen_type,
                    config,
                    allow_remote=allow_remote_checkpoints,
                    policy_cache=policy_cache,
                )
                bot_label = chosen_type.lower()
                player_id = f"Bot_{seat_idx}_{policy.name}"
                self.engine.seat_player(seat_idx, player_id, self.starting_stack)
                self.seat_bot_types[seat_idx] = bot_label
                self.seat_policies[seat_idx] = policy
                bot_slot += 1

        self._hand_action_entries: list[dict[str, Any]] = []
        self._turn_started_monotonic: float | None = None
        self._shot_clock_deadline_monotonic: float | None = None
        self._shot_clock_deadline_ms: int | None = None
        self._last_timeout_applied: bool = False
        self._current_spectator_hud: dict[str, Any] | None = None
        self._last_step_spectator_hud: dict[str, Any] | None = None
        self._pending_spectator_decision: (
            tuple[int, int, int, int, np.ndarray, np.ndarray, dict[str, Any]] | None
        ) = None
        self.game_over: bool = False
        self.table_winner: dict[str, Any] | None = None
        self._completed_hands_history: list[dict[str, Any]] = []
        self._simulating_runout: bool = False

        self.telemetry.init_session(
            self.session_id,
            deck_style=self.deck_style,
            hotkeys_enabled=self.hotkeys_enabled,
        )
        self._begin_hand_locked(seed=seed, reset_stacks=None)

    @property
    def client_token(self) -> str:
        """Primary capability token issued to the session client."""
        token = self.spectator_token if self.mode == "spectator" else self.seat_token
        assert token is not None
        return token

    @property
    def reveal_all_cards(self) -> bool:
        """True only when in spectator mode with face-up cards explicitly enabled."""
        return self.mode == "spectator" and self._reveal_all_cards

    def verify_token(self, token: str | None) -> None:
        """Validate ``token`` against this session's scoped client token in constant time."""
        if not isinstance(token, str) or not token:
            raise PermissionError("Missing session capability token")
        if not secrets.compare_digest(token, self.client_token):
            raise PermissionError("Invalid session capability token")

    def _next_deal_seed_locked(self, explicit_seed: int | None) -> int:
        if explicit_seed is not None:
            return _validate_int(explicit_seed, "seed")
        return int(self._rng.integers(0, 2**31 - 1))

    def _clear_turn_timer_locked(self) -> None:
        self._turn_started_monotonic = None
        self._shot_clock_deadline_monotonic = None
        self._shot_clock_deadline_ms = None

    def _arm_human_turn_timer_locked(self) -> None:
        if (
            self.human_seat is None
            or not self.engine.hand_in_progress
            or self.engine.actor_seat != self.human_seat
        ):
            self._clear_turn_timer_locked()
            return

        now_mono = time.monotonic()
        now_ms = int(time.time() * 1000)
        self._turn_started_monotonic = now_mono
        if self.shot_clock_sec is not None and self.shot_clock_sec > 0:
            self._shot_clock_deadline_monotonic = now_mono + float(self.shot_clock_sec)
            self._shot_clock_deadline_ms = now_ms + int(self.shot_clock_sec * 1000)
        else:
            self._shot_clock_deadline_monotonic = None
            self._shot_clock_deadline_ms = None

    def _is_shot_clock_expired_locked(self) -> bool:
        return (
            self.human_seat is not None
            and self.engine.hand_in_progress
            and self.engine.actor_seat == self.human_seat
            and self._shot_clock_deadline_monotonic is not None
            and time.monotonic() >= self._shot_clock_deadline_monotonic
        )

    def _record_action_entry_locked(
        self,
        rec: ActionRecord,
        *,
        is_human: bool,
        source: str,
    ) -> dict[str, Any]:
        seat = self.engine.seats[rec.seat]
        entry = {
            "index": len(self._hand_action_entries),
            "seat": rec.seat,
            "player_id": seat.player_id,
            "is_human": is_human,
            "street": rec.street.name,
            "street_index": int(rec.street),
            "kind": rec.kind,
            "chip_delta": rec.chip_delta,
            "street_total": rec.street_total,
            "pot_after": rec.pot_after,
            "discrete_action": (
                rec.discrete_action.name if rec.discrete_action is not None else None
            ),
            "source": source,
        }
        self._hand_action_entries.append(entry)
        return entry

    def _capture_completed_hand_locked(self) -> dict[str, Any]:
        eng = self.engine
        is_showdown = (not eng.hand_in_progress) and (eng.street == Street.SHOWDOWN)
        won_by_seat, uncalled_by_seat, contested_pot, _ = (
            _compute_settlement_breakdown(eng)
        )

        seats_record: list[dict[str, Any]] = []
        for s in eng.seats:
            if not s.occupied:
                continue
            reveal = self._should_reveal_seat_cards_locked(s.seat_idx)
            hole_cards: list[str] | None = (
                [card_to_str(s.hole_cards[0]), card_to_str(s.hole_cards[1])]
                if (reveal and s.hole_cards is not None)
                else None
            )
            cat_label: str | None = None
            if (
                is_showdown
                and s.in_hand
                and not s.folded
                and s.seat_idx in eng.hand_scores
            ):
                cat_label = _HAND_CATEGORY_LABELS[
                    hand_category(eng.hand_scores[s.seat_idx])
                ]

            seats_record.append(
                {
                    "seat_idx": s.seat_idx,
                    "player_id": s.player_id,
                    "is_human": s.seat_idx == self.human_seat,
                    "bot_type": self.seat_bot_types.get(s.seat_idx),
                    "in_hand": s.in_hand,
                    "folded": s.folded,
                    "initial_stack": s.initial_hand_stack,
                    "ending_stack": s.stack,
                    "total_committed": s.total_committed,
                    "payout": eng.payouts.get(s.seat_idx, 0),
                    "won_amount": won_by_seat.get(s.seat_idx, 0),
                    "uncalled_return": uncalled_by_seat.get(s.seat_idx, 0),
                    "net_chips": eng.net_chips.get(s.seat_idx, 0),
                    "hole_cards": hole_cards,
                    "hand_category_label": cat_label,
                }
            )

        record: dict[str, Any] = {
            "hand_number": eng.hand_number,
            "street": eng.street.name,
            "sb": eng.sb,
            "bb": eng.bb,
            "ante": eng.ante,
            "button_seat": eng.button_seat,
            "sb_seat": eng.sb_seat,
            "bb_seat": eng.bb_seat,
            "board": [card_to_str(c) for c in eng.board],
            "seats": seats_record,
            "total_pot": eng.total_pot,
            "contested_pot": contested_pot,
            "actions": [dict(a) for a in self._hand_action_entries],
        }
        self._completed_hands_history.append(record)
        return record

    def _check_or_run_to_table_winner_locked(self) -> None:
        eng = self.engine
        occupied = [s for s in eng.seats if s.occupied]
        solvent = [s for s in occupied if s.stack > 0]

        if len(solvent) == 1:
            champ = solvent[0]
            is_human = champ.seat_idx == self.human_seat
            self.game_over = True
            self.table_winner = {
                "seat_idx": champ.seat_idx,
                "player_id": champ.player_id,
                "is_human": is_human,
                "bot_type": self.seat_bot_types.get(champ.seat_idx),
                "final_stack": champ.stack,
                "total_hands": eng.hand_number,
                "hero_eliminated_hand": (
                    eng.hand_number
                    if (self.human_seat is not None and not is_human)
                    else None
                ),
                "simulated_bot_hands": 0,
            }
            return

        if (
            self.human_seat is not None
            and eng.seats[self.human_seat].in_hand
            and eng.seats[self.human_seat].stack <= 0
            and len(solvent) >= 2
        ):
            hero_bust_hand = eng.hand_number
            simulated_hands = 0
            try:
                self._simulating_runout = True
                while len(solvent) >= 2 and simulated_hands < MAX_BOT_RUNOUT_HANDS:
                    self._begin_hand_locked(seed=None, reset_stacks=None)
                    simulated_hands += 1
                    solvent = [s for s in occupied if s.stack > 0]
            finally:
                self._simulating_runout = False

            champ = (
                solvent[0]
                if len(solvent) == 1
                else max(solvent, key=lambda s: (s.stack, -s.seat_idx))
            )
            self.game_over = True
            self.table_winner = {
                "seat_idx": champ.seat_idx,
                "player_id": champ.player_id,
                "is_human": False,
                "bot_type": self.seat_bot_types.get(champ.seat_idx),
                "final_stack": champ.stack,
                "total_hands": eng.hand_number,
                "hero_eliminated_hand": hero_bust_hand,
                "simulated_bot_hands": simulated_hands,
            }

    def _log_hand_finished_locked(self) -> None:
        self._clear_turn_timer_locked()
        won_by_seat, uncalled_by_seat, contested_pot, _ = (
            _compute_settlement_breakdown(self.engine)
        )
        hole_cards_telemetry: dict[int, dict[str, Any]] = {}
        for s in self.engine.seats:
            if not s.occupied or not s.in_hand or s.hole_cards is None:
                continue
            cards = [card_to_str(s.hole_cards[0]), card_to_str(s.hole_cards[1])]
            observable = self._should_reveal_seat_cards_locked(s.seat_idx)
            mucked = not observable
            display = (
                f"[{cards[0]} {cards[1]}]"
                if observable
                else f"[{cards[0]} {cards[1]}] [Hidden]"
            )
            hole_cards_telemetry[s.seat_idx] = {
                "player_id": s.player_id,
                "cards": cards,
                "observable": observable,
                "mucked": mucked,
                "visibility": "Visible" if observable else "[Hidden]",
                "display": display,
            }

        self.telemetry.log_hand_finished(
            session_id=self.session_id,
            hand_number=self.engine.hand_number,
            street=self.engine.street.name,
            board=[card_to_str(c) for c in self.engine.board],
            total_pot=self.engine.total_pot,
            payouts=self.engine.payouts,
            net_chips=self.engine.net_chips,
            rewards_bb=self.engine.rewards_bb,
            hole_cards=hole_cards_telemetry,
            contested_pot=contested_pot,
            won_amounts=won_by_seat,
            uncalled_returns=uncalled_by_seat,
        )
        self._capture_completed_hand_locked()
        if self.carry_over_stacks and not self._simulating_runout:
            self._check_or_run_to_table_winner_locked()

    def _evaluate_bot_turn_locked(
        self, actor_seat: int
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        policy = self.seat_policies[actor_seat]
        obs_dict = encode_obs_dict(self.engine, actor_seat)
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        probs = sanitize_action_probs(policy.action_probs(obs_dict), mask)
        val = policy.value_estimate(obs_dict)
        hud = {
            "actor_seat": actor_seat,
            "player_id": self.engine.seats[actor_seat].player_id,
            "bot_type": self.seat_bot_types.get(actor_seat),
            "policy_name": policy.name,
            "street": self.engine.street.name,
            "action_labels": list(ACTION_NAMES),
            "action_mask": [bool(x) for x in mask.tolist()],
            "action_probs": [round(float(p), 6) for p in probs.tolist()],
            "value_estimate": round(float(val), 6) if val is not None else None,
        }
        return hud, probs, mask

    def _compute_bot_hud_locked(self, actor_seat: int) -> dict[str, Any]:
        hud, _probs, _mask = self._evaluate_bot_turn_locked(actor_seat)
        return hud

    def _step_single_bot_locked(self) -> tuple[ActionRecord, dict[str, Any]]:
        actor = self.engine.actor_seat
        if not self.engine.hand_in_progress or actor is None:
            raise RuntimeError("No active bot turn to step")
        if actor == self.human_seat:
            raise RuntimeError("Cannot step bot policy on human_seat")

        t0 = time.perf_counter()
        policy = self.seat_policies[actor]
        pending = self._pending_spectator_decision
        self._pending_spectator_decision = None
        if (
            pending is not None
            and pending[0] == self.engine.hand_number
            and pending[1] == len(self._hand_action_entries)
            and pending[2] == actor
            and pending[3] == id(policy)
        ):
            probs, mask, hud = pending[4], pending[5], pending[6]
        else:
            hud, probs, mask = self._evaluate_bot_turn_locked(actor)

        action_idx = _sample_action_from_probs(
            probs, mask, rng=self._rng, deterministic=False
        )
        rec = self.engine.step(action_idx)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hud_with_choice = {
            **hud,
            "chosen_action": int(action_idx),
            "chosen_action_name": PokerAction(action_idx).name,
            "applied_kind": rec.kind,
            "chip_delta": rec.chip_delta,
        }
        self._record_action_entry_locked(rec, is_human=False, source="discrete")
        self.telemetry.log_turn_action(
            session_id=self.session_id,
            hand_number=self.engine.hand_number,
            actor_seat=actor,
            player_id=self.engine.seats[actor].player_id,
            is_human=False,
            source="discrete",
            action_kind=rec.kind,
            chip_delta=rec.chip_delta,
            street_total=rec.street_total,
            street=rec.street.name,
            pot_after=rec.pot_after,
            latency_ms=latency_ms,
            discrete_action=PokerAction(action_idx).name,
        )
        return rec, hud_with_choice

    def _advance_bots_until_human_or_end_locked(self) -> None:
        while self.engine.hand_in_progress and self.engine.actor_seat != self.human_seat:
            self._step_single_bot_locked()

        if not self.engine.hand_in_progress:
            self._log_hand_finished_locked()
        else:
            self._arm_human_turn_timer_locked()

    def _prepare_rebuy_map_locked(self) -> int | dict[int, int] | None:
        if not self.carry_over_stacks:
            return self.starting_stack
        return None

    def _begin_hand_locked(
        self,
        *,
        seed: int | None,
        reset_stacks: int | Mapping[int, int] | None,
    ) -> None:
        seen_policies: set[int] = set()
        for policy in self.seat_policies.values():
            if id(policy) not in seen_policies:
                seen_policies.add(id(policy))
                policy.reset()

        deal_seed = self._next_deal_seed_locked(seed)
        self._last_hand_seed = deal_seed
        self._hand_action_entries = []
        self._last_timeout_applied = False
        self._current_spectator_hud = None
        self._last_step_spectator_hud = None
        self._pending_spectator_decision = None
        self._clear_turn_timer_locked()

        self.engine.start_hand(seed=deal_seed, reset_stacks=reset_stacks)
        initial_stacks = {
            s.seat_idx: s.initial_hand_stack for s in self.engine.seats if s.occupied
        }
        self.telemetry.log_hand_started(
            session_id=self.session_id,
            mode=self.mode,
            hand_number=self.engine.hand_number,
            seed=deal_seed,
            button_seat=self.engine.button_seat,
            sb_seat=self.engine.sb_seat,
            bb_seat=self.engine.bb_seat,
            sb=self.engine.sb,
            bb=self.engine.bb,
            ante=self.engine.ante,
            stacks=initial_stacks,
            deck_style=self.deck_style,
            hotkeys_enabled=self.hotkeys_enabled,
        )

        if not self.engine.hand_in_progress:
            # All active players went all-in posting blinds/antes and ran out immediately.
            self._log_hand_finished_locked()
        elif self.mode == "spectator":
            assert self.engine.actor_seat is not None
            next_actor = self.engine.actor_seat
            hud, probs, mask = self._evaluate_bot_turn_locked(next_actor)
            self._current_spectator_hud = hud
            self._pending_spectator_decision = (
                self.engine.hand_number,
                len(self._hand_action_entries),
                next_actor,
                id(self.seat_policies[next_actor]),
                probs,
                mask,
                hud,
            )
        else:
            self._advance_bots_until_human_or_end_locked()

        self.state_version += 1

    def _apply_shot_clock_timeout_locked(self) -> ActionRecord:
        spec = self.engine.legal_actions()
        auto_action = (
            PokerAction.CHECK_CALL if spec.cost_to_call == 0 else PokerAction.FOLD
        )
        now_mono = time.monotonic()
        latency_ms = (
            (now_mono - self._turn_started_monotonic) * 1000.0
            if self._turn_started_monotonic is not None
            else 0.0
        )
        actor = spec.actor_seat
        hand_no = self.engine.hand_number

        rec = self.engine.step(auto_action)
        self._last_timeout_applied = True
        self._record_action_entry_locked(
            rec, is_human=True, source="shot_clock_timeout"
        )
        self.telemetry.log_ui_event(
            session_id=self.session_id,
            event_type="shot_clock_timeout",
            hand_number=hand_no,
            deck_style=self.deck_style,
            hotkeys_enabled=self.hotkeys_enabled,
            details={
                "actor_seat": actor,
                "auto_action": auto_action.name,
                "applied_kind": rec.kind,
                "cost_to_call": spec.cost_to_call,
            },
        )
        self.telemetry.log_turn_action(
            session_id=self.session_id,
            hand_number=hand_no,
            actor_seat=actor,
            player_id=self.engine.seats[actor].player_id,
            is_human=True,
            source="shot_clock_timeout",
            action_kind=rec.kind,
            chip_delta=rec.chip_delta,
            street_total=rec.street_total,
            street=rec.street.name,
            pot_after=rec.pot_after,
            latency_ms=latency_ms,
            discrete_action=auto_action.name,
            count_timeout=False,
        )

        if not self.engine.hand_in_progress:
            self._log_hand_finished_locked()
        else:
            self._advance_bots_until_human_or_end_locked()

        self.state_version += 1
        return rec

    def check_shot_clock(self) -> bool:
        """Auto-act on an expired human shot clock; return True if table state mutated."""
        with self._lock:
            if self._is_shot_clock_expired_locked():
                self._apply_shot_clock_timeout_locked()
                return True
            return False

    def submit_human_action(
        self,
        token: str | None,
        *,
        discrete_action: int | PokerAction | None = None,
        raw_action: RawAction | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate ``token`` and turn ownership, handle shot-clock expiry, or apply human action."""
        with self._lock:
            self.verify_token(token)
            if self.mode == "spectator" or self.human_seat is None:
                raise ValueError("Human actions are not permitted in spectator mode")
            if not self.engine.hand_in_progress or self.engine.actor_seat is None:
                raise ValueError("No hand is currently in progress")
            if self.engine.actor_seat != self.human_seat:
                raise ValueError(
                    f"It is seat {self.engine.actor_seat}'s turn, not human seat {self.human_seat}"
                )

            if self._is_shot_clock_expired_locked():
                timeout_rec = self._apply_shot_clock_timeout_locked()
                return {
                    "session_id": self.session_id,
                    "timeout_applied": True,
                    "applied_action": timeout_rec.kind,
                    "state": self.build_client_state(token),
                }

            if (discrete_action is None) == (raw_action is None):
                raise ValueError(
                    "Provide exactly one of 'discrete_action' or 'raw_action'"
                )

            now_mono = time.monotonic()
            latency_ms = (
                (now_mono - self._turn_started_monotonic) * 1000.0
                if self._turn_started_monotonic is not None
                else 0.0
            )
            hand_no = self.engine.hand_number
            actor = self.human_seat

            if discrete_action is not None:
                rec = self.engine.step(discrete_action)
                source: Literal["discrete", "raw"] = "discrete"
                disc_name: str | None = (
                    rec.discrete_action.name
                    if rec.discrete_action is not None
                    else PokerAction(int(discrete_action)).name
                )
            else:
                if isinstance(raw_action, RawAction):
                    parsed_raw = raw_action
                elif isinstance(raw_action, Mapping):
                    raw_kind = str(raw_action.get("kind", "")).strip()
                    if raw_kind not in ("fold", "check_call", "raise_to"):
                        raise ValueError(f"Invalid raw action kind {raw_kind!r}")
                    raise_val = raw_action.get("raise_to")
                    parsed_raw = RawAction(
                        kind=raw_kind,  # type: ignore[arg-type]
                        raise_to=(
                            _validate_int(raise_val, "raise_to")
                            if raise_val is not None
                            else None
                        ),
                    )
                else:
                    raise ValueError(f"Invalid raw_action payload: {raw_action!r}")

                rec = self.engine.step_raw(parsed_raw)
                source = "raw"
                disc_name = None

            self._last_timeout_applied = False
            self._record_action_entry_locked(rec, is_human=True, source=source)
            self.telemetry.log_turn_action(
                session_id=self.session_id,
                hand_number=hand_no,
                actor_seat=actor,
                player_id=self.engine.seats[actor].player_id,
                is_human=True,
                source=source,
                action_kind=rec.kind,
                chip_delta=rec.chip_delta,
                street_total=rec.street_total,
                street=rec.street.name,
                pot_after=rec.pot_after,
                latency_ms=latency_ms,
                discrete_action=disc_name,
            )

            if not self.engine.hand_in_progress:
                self._log_hand_finished_locked()
            else:
                self._advance_bots_until_human_or_end_locked()

            self.state_version += 1
            return {
                "session_id": self.session_id,
                "timeout_applied": False,
                "applied_action": rec.kind,
                "state": self.build_client_state(token),
            }

    def step_spectator(self, token: str | None) -> dict[str, Any]:
        """Execute exactly one bot turn in ``'spectator'`` mode, caching Policy HUD."""
        with self._lock:
            self.verify_token(token)
            if self.mode != "spectator":
                raise ValueError("step_spectator is only available in 'spectator' mode")
            if (
                self.game_over
                or not self.engine.hand_in_progress
                or self.engine.actor_seat is None
            ):
                return {
                    "session_id": self.session_id,
                    "stepped": False,
                    "applied_action": None,
                    "hud": self._last_step_spectator_hud,
                    "state": self.build_client_state(token),
                }

            rec, step_hud = self._step_single_bot_locked()
            self._last_step_spectator_hud = step_hud

            if not self.engine.hand_in_progress:
                self._current_spectator_hud = None
                self._pending_spectator_decision = None
                self._log_hand_finished_locked()
            else:
                assert self.engine.actor_seat is not None
                next_actor = self.engine.actor_seat
                hud, probs, mask = self._evaluate_bot_turn_locked(next_actor)
                self._current_spectator_hud = hud
                self._pending_spectator_decision = (
                    self.engine.hand_number,
                    len(self._hand_action_entries),
                    next_actor,
                    id(self.seat_policies[next_actor]),
                    probs,
                    mask,
                    hud,
                )

            self.state_version += 1
            return {
                "session_id": self.session_id,
                "stepped": True,
                "applied_action": rec.kind,
                "hud": step_hud,
                "state": self.build_client_state(token),
            }

    def set_spectator_config(
        self,
        token: str | None,
        *,
        reveal_all_cards: bool,
    ) -> dict[str, Any]:
        """Toggle ``reveal_all_cards`` strictly within ``'spectator'`` mode."""
        with self._lock:
            self.verify_token(token)
            if self.mode != "spectator":
                raise ValueError(
                    "reveal_all_cards cannot be modified outside 'spectator' mode"
                )
            self._reveal_all_cards = bool(reveal_all_cards)
            self.state_version += 1
            return {
                "session_id": self.session_id,
                "reveal_all_cards": self.reveal_all_cards,
                "state": self.build_client_state(token),
            }

    def start_next_hand(
        self,
        token: str | None,
        *,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Start the next hand once the current hand is over (raises if freezeout game is over)."""
        with self._lock:
            self.verify_token(token)
            if self.game_over:
                raise ValueError(
                    "Table has finished with a winner; restart the game to play again"
                )
            if self.engine.hand_in_progress:
                raise ValueError(
                    "Cannot start next hand while the current hand is still in progress"
                )
            reset_stacks = self._prepare_rebuy_map_locked()
            self._begin_hand_locked(seed=seed, reset_stacks=reset_stacks)
            return {
                "session_id": self.session_id,
                "state": self.build_client_state(token),
            }

    def restart_game(
        self,
        token: str | None,
        *,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Reset freezeout state, hand counter, history, and all occupied stacks to ``starting_stack``."""
        with self._lock:
            self.verify_token(token)
            validated_seed = (
                _validate_int(seed, "seed") if seed is not None else None
            )
            self.game_over = False
            self.table_winner = None
            self._completed_hands_history = []
            self.engine.hand_number = 0
            self.engine.button_seat = None
            self._begin_hand_locked(
                seed=validated_seed,
                reset_stacks=self.starting_stack,
            )
            return {
                "session_id": self.session_id,
                "state": self.build_client_state(token),
            }

    def export_hand_history_data(self, token: str | None) -> dict[str, Any]:
        """Return strictly POMDP-filtered completed-hands history payload for ``token``."""
        with self._lock:
            self.verify_token(token)
            return {
                "session_id": self.session_id,
                "mode": self.mode,
                "num_players": self.num_players,
                "sb": self.engine.sb,
                "bb": self.engine.bb,
                "ante": self.engine.ante,
                "starting_stack": self.starting_stack,
                "carry_over_stacks": self.carry_over_stacks,
                "game_over": self.game_over,
                "table_winner": (
                    dict(self.table_winner) if self.table_winner is not None else None
                ),
                "completed_hands_count": len(self._completed_hands_history),
                "hands": copy.deepcopy(self._completed_hands_history),
            }

    def export_hand_history_text(self, token: str | None) -> str:
        """Format a readable, strictly POMDP-filtered ``.txt`` session hand-history report."""
        with self._lock:
            self.verify_token(token)
            blinds_hdr = f"{self.engine.sb}/{self.engine.bb}"
            if self.engine.ante:
                blinds_hdr += f" (Ante {self.engine.ante})"

            lines: list[str] = [
                "PokerGuac Session Hand History",
                "==============================",
                f"Session ID: {self.session_id}",
                f"Mode: {self.mode}",
                f"Blinds: {blinds_hdr}",
                f"Starting Stack: {self.starting_stack}",
                f"Completed Hands: {len(self._completed_hands_history)}",
            ]
            if self.table_winner is not None:
                tw = self.table_winner
                lines.append(
                    f"Table Winner: {tw['player_id']} (Seat {tw['seat_idx']}) "
                    f"in {tw['total_hands']} hands (Final Stack: {tw['final_stack']})"
                )
                if tw.get("hero_eliminated_hand") is not None and not tw.get("is_human"):
                    lines.append(
                        f"Hero Eliminated: Hand #{tw['hero_eliminated_hand']} "
                        f"({tw.get('simulated_bot_hands', 0)} remaining bot hands simulated)"
                    )

            lines.append("")

            if not self._completed_hands_history:
                lines.append("No completed hands recorded yet.")
                return "\n".join(lines) + "\n"

            for hand in self._completed_hands_history:
                h_blinds = f"{hand['sb']}/{hand['bb']}"
                if hand.get("ante"):
                    h_blinds += f" (Ante {hand['ante']})"
                lines.append(
                    f"=== Hand #{hand['hand_number']} | Blinds {h_blinds} "
                    f"| Button Seat {hand['button_seat']} ==="
                )
                lines.append("Seats:")
                for s in hand["seats"]:
                    roles: list[str] = []
                    if s["seat_idx"] == hand["button_seat"]:
                        roles.append("BTN")
                    if s["seat_idx"] == hand["sb_seat"]:
                        roles.append("SB")
                    if s["seat_idx"] == hand["bb_seat"]:
                        roles.append("BB")
                    role_str = f" [{'/'.join(roles)}]" if roles else ""
                    if not s["in_hand"]:
                        lines.append(
                            f"  Seat {s['seat_idx']}: {s['player_id']} "
                            f"(Sitting Out / Stack: {s['initial_stack']})"
                        )
                    else:
                        cards_txt = (
                            f"[{' '.join(s['hole_cards'])}]"
                            if s["hole_cards"] is not None
                            else "[Hidden]"
                        )
                        lines.append(
                            f"  Seat {s['seat_idx']}: {s['player_id']}{role_str} "
                            f"(Stack: {s['initial_stack']}) | Hole Cards: {cards_txt}"
                        )

                board_cards: list[str] = list(hand["board"])
                actions: list[dict[str, Any]] = hand["actions"]
                if actions:
                    last_street: str | None = None
                    for act in actions:
                        street_name = str(act["street"])
                        if street_name != last_street:
                            last_street = street_name
                            if street_name == "FLOP" and len(board_cards) >= 3:
                                lines.append(f"[FLOP {' '.join(board_cards[:3])}]")
                            elif street_name == "TURN" and len(board_cards) >= 4:
                                lines.append(
                                    f"[TURN {' '.join(board_cards[:3])} | {board_cards[3]}]"
                                )
                            elif street_name == "RIVER" and len(board_cards) >= 5:
                                lines.append(
                                    f"[RIVER {' '.join(board_cards[:4])} | {board_cards[4]}]"
                                )
                            else:
                                lines.append(f"[{street_name}]")

                        kind = act["kind"]
                        if kind == "fold":
                            verb = "folds"
                        elif kind == "check":
                            verb = "checks"
                        elif kind == "call":
                            verb = f"calls {act['chip_delta']}"
                        elif kind == "bet":
                            verb = f"bets {act['street_total']}"
                        elif kind == "raise":
                            verb = f"raises to {act['street_total']}"
                        elif kind == "all_in":
                            verb = f"all-in to {act['street_total']} (+{act['chip_delta']})"
                        else:
                            verb = f"{kind} {act['chip_delta']}"
                        timeout_note = (
                            " [TIMEOUT]"
                            if act.get("source") == "shot_clock_timeout"
                            else ""
                        )
                        lines.append(
                            f"  {act['player_id']} (Seat {act['seat']}){timeout_note}: "
                            f"{verb} (Pot: {act['pot_after']})"
                        )
                else:
                    lines.append("[ALL-IN ON BLINDS/ANTES]")

                lines.append("[SUMMARY]")
                board_txt = " ".join(board_cards) if board_cards else "None"
                lines.append(
                    f"  Final Street: {hand['street']} | Board: [{board_txt}]"
                )
                if hand["contested_pot"] != hand["total_pot"]:
                    lines.append(
                        f"  Contested Pot: {hand['contested_pot']} "
                        f"(Total Committed: {hand['total_pot']})"
                    )
                else:
                    lines.append(f"  Contested Pot: {hand['contested_pot']}")

                for s in hand["seats"]:
                    if s["uncalled_return"] > 0:
                        lines.append(
                            f"  Uncalled Bet Returned: {s['player_id']} "
                            f"(Seat {s['seat_idx']}) returned {s['uncalled_return']}"
                        )
                for s in hand["seats"]:
                    if s["won_amount"] > 0:
                        cat_suffix = (
                            f" with {s['hand_category_label']}"
                            if s["hand_category_label"]
                            else ""
                        )
                        lines.append(
                            f"  Winner: {s['player_id']} (Seat {s['seat_idx']}) "
                            f"won {s['won_amount']}{cat_suffix}"
                        )
                for s in hand["seats"]:
                    if s["in_hand"]:
                        net = int(s["net_chips"])
                        net_str = f"+{net}" if net > 0 else str(net)
                        lines.append(
                            f"  Net: {s['player_id']} (Seat {s['seat_idx']}) "
                            f"{net_str} -> Stack {s['ending_stack']}"
                        )
                lines.append("")

            return "\n".join(lines)

    def record_ui_event(
        self,
        token: str | None,
        *,
        event_type: str,
        details: Mapping[str, Any] | None = None,
        deck_style: DeckStyle | None = None,
        hotkeys_enabled: bool | None = None,
        confirm_allin_modal: bool | None = None,
    ) -> dict[str, Any]:
        """Validate ``token``, update optional UI preferences, and log a UI telemetry event."""
        with self._lock:
            self.verify_token(token)
            mutated = False
            if deck_style is not None:
                if deck_style not in ("2color", "4color"):
                    raise ValueError(
                        f"deck_style must be '2color' or '4color', got {deck_style!r}"
                    )
                if self.deck_style != deck_style:
                    self.deck_style = deck_style
                    mutated = True
            if hotkeys_enabled is not None:
                new_hk = bool(hotkeys_enabled)
                if self.hotkeys_enabled != new_hk:
                    self.hotkeys_enabled = new_hk
                    mutated = True
            if confirm_allin_modal is not None:
                new_modal = bool(confirm_allin_modal)
                if self.confirm_allin_modal != new_modal:
                    self.confirm_allin_modal = new_modal
                    mutated = True

            self.telemetry.log_ui_event(
                session_id=self.session_id,
                event_type=event_type,
                hand_number=self.engine.hand_number,
                deck_style=self.deck_style,
                hotkeys_enabled=self.hotkeys_enabled,
                details=details,
            )
            if mutated:
                self.state_version += 1

            return {
                "ok": True,
                "session_id": self.session_id,
                "mutated": mutated,
                "counters": self.telemetry.get_session_counters(self.session_id),
            }

    def admin_reset(
        self,
        *,
        seed: int | None = None,
        reset_stacks: int | Mapping[int, int] | None = None,
        button_seat: int | None = None,
        sb: int | None = None,
        bb: int | None = None,
        ante: int | None = None,
        reset_telemetry_counters: bool = False,
    ) -> dict[str, Any]:
        """Privileged admin reset supporting deterministic seed, stack, blind, and button control."""
        with self._lock:
            if reset_telemetry_counters:
                self.telemetry.reset_session_counters(self.session_id)

            if sb is not None or bb is not None or ante is not None:
                new_sb = self.engine.sb if sb is None else _validate_int(sb, "sb")
                new_bb = self.engine.bb if bb is None else _validate_int(bb, "bb")
                new_ante = (
                    self.engine.ante if ante is None else _validate_int(ante, "ante")
                )
                self.engine._apply_blinds(new_sb, new_bb, new_ante)

            effective_reset: int | Mapping[int, int] | None
            if reset_stacks is not None:
                effective_reset = reset_stacks
            elif (
                self.engine.hand_in_progress
                or self.game_over
                or not self.carry_over_stacks
            ):
                effective_reset = self.starting_stack
            else:
                effective_reset = self._prepare_rebuy_map_locked()

            # Compute post-reset stacks (start_hand restores initial_hand_stack if mid-hand).
            effective_stacks: dict[int, int] = {
                s.seat_idx: (
                    s.initial_hand_stack if self.engine.hand_in_progress else s.stack
                )
                for s in self.engine.seats
                if s.occupied
            }
            if effective_reset is not None:
                if not isinstance(effective_reset, bool) and isinstance(
                    effective_reset, Integral
                ):
                    uniform_stack = _validate_int(effective_reset, "reset_stacks")
                    if uniform_stack < 0:
                        raise ValueError(
                            f"reset_stacks must be non-negative, got {uniform_stack}"
                        )
                    for seat_idx in effective_stacks:
                        effective_stacks[seat_idx] = uniform_stack
                elif isinstance(effective_reset, Mapping):
                    for raw_idx, raw_stack in effective_reset.items():
                        idx = _validate_int(raw_idx, "seat_idx")
                        if not (0 <= idx < self.max_seats):
                            raise ValueError(
                                f"seat_idx must be in 0..{self.max_seats - 1}, got {idx}"
                            )
                        if idx not in effective_stacks:
                            raise ValueError(
                                f"Cannot reset stack for unoccupied seat {idx}"
                            )
                        val = _validate_int(raw_stack, f"reset_stacks[{idx}]")
                        if val < 0:
                            raise ValueError(
                                f"reset_stacks[{idx}] must be non-negative, got {val}"
                            )
                        effective_stacks[idx] = val
                else:
                    raise ValueError(
                        "reset_stacks must be int, Mapping[int, int], or None, "
                        f"got {effective_reset!r}"
                    )

            solvent_indices = [
                s.seat_idx
                for s in self.engine.seats
                if s.occupied and effective_stacks[s.seat_idx] > 0
            ]

            if button_seat is not None:
                btn_idx = _validate_int(button_seat, "button_seat")
                if not (0 <= btn_idx < self.max_seats):
                    raise ValueError(
                        f"button_seat must be in 0..{self.max_seats - 1}, got {btn_idx}"
                    )
                if not self.engine.seats[btn_idx].occupied:
                    raise ValueError(f"Seat {btn_idx} is not occupied")
                if btn_idx not in solvent_indices:
                    raise ValueError(
                        f"Seat {btn_idx} has stack 0 after reset and cannot hold the button"
                    )
                # Set button_seat to the previous solvent seat so start_hand rotates onto btn_idx,
                # or set None when btn_idx is the first solvent active seat.
                pos = solvent_indices.index(btn_idx)
                self.engine.button_seat = (
                    None if pos == 0 else solvent_indices[pos - 1]
                )

            self.game_over = False
            self.table_winner = None
            self._begin_hand_locked(seed=seed, reset_stacks=effective_reset)
            return self.build_ground_truth()

    def _should_reveal_seat_cards_locked(self, seat_idx: int) -> bool:
        seat = self.engine.seats[seat_idx]
        if not seat.occupied or not seat.in_hand or seat.hole_cards is None:
            return False

        is_showdown_reveal = (
            not self.engine.hand_in_progress
            and self.engine.street == Street.SHOWDOWN
            and seat.in_hand
            and not seat.folded
        )
        if is_showdown_reveal:
            return True

        if self.mode in ("play", "benchmark"):
            return seat_idx == self.human_seat

        # Spectator mode: only reveal non-showdown cards when reveal_all_cards is True.
        return self.reveal_all_cards

    def build_client_state(self, token: str | None) -> dict[str, Any]:
        """Build a strictly POMDP-filtered JSON-serializable state snapshot for ``token``."""
        with self._lock:
            self.verify_token(token)
            eng = self.engine
            in_prog = eng.hand_in_progress
            is_showdown = (not in_prog) and (eng.street == Street.SHOWDOWN)

            won_by_seat, uncalled_by_seat, contested_pot, raw_pots = (
                _compute_settlement_breakdown(eng)
            )
            pots_out = [
                {"amount": p.amount, "eligible_seats": list(p.eligible_seats)}
                for p in raw_pots
            ]

            seats_out: list[dict[str, Any]] = []
            for s in eng.seats:
                reveal = self._should_reveal_seat_cards_locked(s.seat_idx)
                if reveal and s.hole_cards is not None:
                    hole_cards_out: list[dict[str, str]] | None = [
                        _serialize_card(s.hole_cards[0]),
                        _serialize_card(s.hole_cards[1]),
                    ]
                    cards_hidden = False
                    card_count = 2
                else:
                    hole_cards_out = None
                    cards_hidden = bool(s.occupied and s.in_hand)
                    card_count = 2 if (s.in_hand and not s.folded) else 0

                cat_name: str | None = None
                cat_label: str | None = None
                if (
                    is_showdown
                    and s.in_hand
                    and not s.folded
                    and s.seat_idx in eng.hand_scores
                ):
                    cat = hand_category(eng.hand_scores[s.seat_idx])
                    cat_name = cat.name
                    cat_label = _HAND_CATEGORY_LABELS[cat]

                seats_out.append(
                    {
                        "seat_idx": s.seat_idx,
                        "occupied": s.occupied,
                        "player_id": s.player_id,
                        "is_human": s.seat_idx == self.human_seat,
                        "bot_type": self.seat_bot_types.get(s.seat_idx),
                        "stack": s.stack,
                        "initial_hand_stack": s.initial_hand_stack,
                        "street_bet": s.street_bet,
                        "total_committed": s.total_committed,
                        "in_hand": s.in_hand,
                        "folded": s.folded,
                        "all_in": s.all_in,
                        "is_button": s.seat_idx == eng.button_seat,
                        "is_sb": s.seat_idx == eng.sb_seat,
                        "is_bb": s.seat_idx == eng.bb_seat,
                        "is_actor": in_prog and (s.seat_idx == eng.actor_seat),
                        "hole_cards": hole_cards_out,
                        "cards_hidden": cards_hidden,
                        "card_count": card_count,
                        "hand_category": cat_name,
                        "hand_category_label": cat_label,
                        "payout": (
                            eng.payouts.get(s.seat_idx)
                            if (not in_prog and s.in_hand)
                            else None
                        ),
                        "won_amount": (
                            won_by_seat.get(s.seat_idx)
                            if (not in_prog and s.in_hand)
                            else None
                        ),
                        "uncalled_return": (
                            uncalled_by_seat.get(s.seat_idx)
                            if (not in_prog and s.in_hand)
                            else None
                        ),
                        "net_chips": (
                            eng.net_chips.get(s.seat_idx)
                            if (not in_prog and s.in_hand)
                            else None
                        ),
                        "reward_bb": (
                            eng.rewards_bb.get(s.seat_idx)
                            if (not in_prog and s.in_hand)
                            else None
                        ),
                    }
                )

            legal_out: dict[str, Any] | None = None
            if (
                self.human_seat is not None
                and in_prog
                and eng.actor_seat == self.human_seat
            ):
                spec = eng.legal_actions()
                legal_out = {
                    "actor_seat": spec.actor_seat,
                    "cost_to_call": spec.cost_to_call,
                    "call_delta": spec.call_delta,
                    "can_fold": spec.can_fold,
                    "can_check": spec.cost_to_call == 0,
                    "can_call": spec.cost_to_call > 0,
                    "can_raise_open": spec.can_raise_open,
                    "min_raise_to": spec.min_raise_to,
                    "max_raise_to": spec.max_raise_to,
                    "action_mask": [bool(x) for x in spec.action_mask],
                    "bucket_targets": {
                        str(k): int(v) for k, v in spec.bucket_targets.items()
                    },
                }

            deadline_ms: int | None = None
            remaining_ms: int | None = None
            if (
                self.human_seat is not None
                and in_prog
                and eng.actor_seat == self.human_seat
                and self._shot_clock_deadline_ms is not None
                and self._shot_clock_deadline_monotonic is not None
            ):
                deadline_ms = self._shot_clock_deadline_ms
                rem_sec = max(0.0, self._shot_clock_deadline_monotonic - time.monotonic())
                remaining_ms = int(round(rem_sec * 1000.0))

            hud_out: dict[str, Any] | None = None
            if self.mode == "spectator":
                active_hud = (
                    self._current_spectator_hud
                    if self._current_spectator_hud is not None
                    else self._last_step_spectator_hud
                )
                if active_hud is not None:
                    hud_out = {
                        **active_hud,
                        "last_step": self._last_step_spectator_hud,
                    }

            return {
                "session_id": self.session_id,
                "state_version": self.state_version,
                "mode": self.mode,
                "num_players": self.num_players,
                "max_seats": self.max_seats,
                "human_seat": self.human_seat,
                "hand_number": eng.hand_number,
                "hand_in_progress": in_prog,
                "hand_over": eng.hand_over,
                "game_over": self.game_over,
                "table_winner": (
                    dict(self.table_winner) if self.table_winner is not None else None
                ),
                "completed_hands_count": len(self._completed_hands_history),
                "street": {
                    "name": eng.street.name,
                    "index": int(eng.street),
                },
                "board": [_serialize_card(c) for c in eng.board],
                "total_pot": eng.total_pot,
                "contested_pot": contested_pot,
                "current_street_bet": eng.current_street_bet,
                "pots": pots_out,
                "sb": eng.sb,
                "bb": eng.bb,
                "ante": eng.ante,
                "starting_stack": self.starting_stack,
                "carry_over_stacks": self.carry_over_stacks,
                "button_seat": eng.button_seat,
                "sb_seat": eng.sb_seat,
                "bb_seat": eng.bb_seat,
                "actor_seat": eng.actor_seat,
                "seats": seats_out,
                "legal_actions": legal_out,
                "action_history": list(self._hand_action_entries),
                "payouts": (
                    {str(k): v for k, v in eng.payouts.items()} if not in_prog else {}
                ),
                "won_amounts": (
                    {str(k): v for k, v in won_by_seat.items()} if not in_prog else {}
                ),
                "uncalled_returns": (
                    {str(k): v for k, v in uncalled_by_seat.items() if v > 0}
                    if not in_prog
                    else {}
                ),
                "net_chips": (
                    {str(k): v for k, v in eng.net_chips.items()}
                    if not in_prog
                    else {}
                ),
                "rewards_bb": (
                    {str(k): float(v) for k, v in eng.rewards_bb.items()}
                    if not in_prog
                    else {}
                ),
                "shot_clock_sec": self.shot_clock_sec,
                "shot_clock_deadline_ms": deadline_ms,
                "shot_clock_remaining_ms": remaining_ms,
                "last_timeout_applied": self._last_timeout_applied,
                "reveal_all_cards": self.reveal_all_cards,
                "benchmark_settings": {
                    "deck_style": self.deck_style,
                    "hotkeys_enabled": self.hotkeys_enabled,
                    "confirm_allin_modal": self.confirm_allin_modal,
                    "viewport": "1280x800" if self.mode == "benchmark" else "responsive",
                },
                "hud": hud_out,
            }

    def build_ground_truth(self) -> dict[str, Any]:
        """Build full unmasked authoritative state + telemetry counters (admin-only!)."""
        with self._lock:
            eng = self.engine
            in_prog = eng.hand_in_progress
            won_by_seat, uncalled_by_seat, contested_pot, raw_pots = (
                _compute_settlement_breakdown(eng)
            )

            seats_gt: list[dict[str, Any]] = []
            for s in eng.seats:
                hole = (
                    [
                        _serialize_card(s.hole_cards[0]),
                        _serialize_card(s.hole_cards[1]),
                    ]
                    if s.hole_cards is not None
                    else None
                )
                score = eng.hand_scores.get(s.seat_idx)
                cat_name = hand_category(score).name if score is not None else None
                seats_gt.append(
                    {
                        "seat_idx": s.seat_idx,
                        "occupied": s.occupied,
                        "player_id": s.player_id,
                        "is_human": s.seat_idx == self.human_seat,
                        "bot_type": self.seat_bot_types.get(s.seat_idx),
                        "stack": s.stack,
                        "initial_hand_stack": s.initial_hand_stack,
                        "street_bet": s.street_bet,
                        "total_committed": s.total_committed,
                        "in_hand": s.in_hand,
                        "folded": s.folded,
                        "all_in": s.all_in,
                        "hole_cards": hole,
                        "hand_score": score,
                        "hand_category": cat_name,
                        "payout": eng.payouts.get(s.seat_idx),
                        "won_amount": won_by_seat.get(s.seat_idx),
                        "uncalled_return": uncalled_by_seat.get(s.seat_idx),
                        "net_chips": eng.net_chips.get(s.seat_idx),
                        "reward_bb": eng.rewards_bb.get(s.seat_idx),
                    }
                )

            return {
                "session_id": self.session_id,
                "state_version": self.state_version,
                "mode": self.mode,
                "seed": self._last_hand_seed,
                "hand_number": eng.hand_number,
                "hand_in_progress": in_prog,
                "game_over": self.game_over,
                "table_winner": (
                    dict(self.table_winner) if self.table_winner is not None else None
                ),
                "completed_hands_count": len(self._completed_hands_history),
                "street": {
                    "name": eng.street.name,
                    "index": int(eng.street),
                },
                "board": [_serialize_card(c) for c in eng.board],
                "undealt_deck_remaining": eng._deck.remaining,
                "undealt_deck": [card_to_str(c) for c in eng._deck.remaining_cards],
                "total_pot": eng.total_pot,
                "contested_pot": contested_pot,
                "pots": [
                    {"amount": p.amount, "eligible_seats": list(p.eligible_seats)}
                    for p in raw_pots
                ],
                "button_seat": eng.button_seat,
                "sb_seat": eng.sb_seat,
                "bb_seat": eng.bb_seat,
                "actor_seat": eng.actor_seat,
                "seats": seats_gt,
                "action_history": list(self._hand_action_entries),
                "payouts": {str(k): v for k, v in eng.payouts.items()},
                "won_amounts": (
                    {str(k): v for k, v in won_by_seat.items()} if not in_prog else {}
                ),
                "uncalled_returns": (
                    {str(k): v for k, v in uncalled_by_seat.items() if v > 0}
                    if not in_prog
                    else {}
                ),
                "net_chips": {str(k): v for k, v in eng.net_chips.items()},
                "rewards_bb": {str(k): float(v) for k, v in eng.rewards_bb.items()},
                "telemetry_counters": self.telemetry.get_session_counters(
                    self.session_id
                ),
            }


class SessionManager:
    """Thread-safe registry of active ``PokerSession`` instances and shared policy cache."""

    def __init__(self, config: AppConfig, telemetry: TelemetryLogger) -> None:
        self.config: AppConfig = config
        self.telemetry: TelemetryLogger = telemetry
        self._lock = threading.RLock()
        self._sessions: dict[str, PokerSession] = {}
        self._policy_cache: dict[str, AgentPolicy] = {}

    @property
    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def create_session(self, **kwargs: Any) -> PokerSession:
        """Create, register, and return a new ``PokerSession``."""
        with self._lock:
            session = PokerSession(
                config=self.config,
                telemetry=self.telemetry,
                policy_cache=self._policy_cache,
                **kwargs,
            )
            self._sessions[session.session_id] = session
            return session

    def get_session(self, session_id: str) -> PokerSession:
        """Look up ``session_id`` or raise ``KeyError``."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"Unknown session_id: {session_id!r}")
            return session

    def iter_sessions(self) -> list[PokerSession]:
        """Return a snapshot list of all active sessions."""
        with self._lock:
            return list(self._sessions.values())


__all__ = [
    "SessionMode",
    "DeckStyle",
    "HEURISTIC_BOT_IDS",
    "DEFAULT_BOT_LINEUP",
    "ACTION_NAMES",
    "list_available_bots",
    "load_bot_policy",
    "PokerSession",
    "SessionManager",
]
