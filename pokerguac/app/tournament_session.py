"""Thread-safe multi-table NLHE tournament session runner, shot-clock timer, and POMDP filter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import math
from numbers import Integral, Real
import secrets
import threading
import time
from typing import Any, Literal
import uuid

from pokerguac.agents.base import AgentPolicy
from pokerguac.app.config import AppConfig
from pokerguac.app.session import _serialize_card, load_bot_policy
from pokerguac.app.telemetry import TelemetryLogger
from pokerguac.core.cards import card_from_str, card_to_str
from pokerguac.core.state import MAX_SEATS, MIN_SEATS, PokerAction, RawAction, Street
from pokerguac.tournament.balancer import TableMove
from pokerguac.tournament.manager import (
    MAX_TOURNAMENT_PLAYERS, PublicTableHandSummary, TournamentConfig, TournamentManager,
    _validate_bool as _val_bool, _validate_int as _val_int,
)

TournamentSessionMode = Literal["tournament", "tournament_spectator"]
HUMAN_PLAYER_ID: str = "human"
DEFAULT_TOURNAMENT_BOT_LINEUP: tuple[str, ...] = ("tag", "lag", "nit", "equity", "calling_station")
MAX_HANDS_PER_LEVEL, MAX_REBUYS_CAP, RECENT_MOVES_LIMIT = 500, 20, 25


def _card_obj(code: str) -> dict[str, str]:
    return _serialize_card(card_from_str(code))


def _resolve_bot_lineup(bot_lineup: Sequence[str] | str | None, bot_types: Sequence[str] | str | None, bot_type: str | None) -> list[str]:
    src = bot_lineup if bot_lineup is not None else (bot_types if bot_types is not None else bot_type)
    if src is None:
        return list(DEFAULT_TOURNAMENT_BOT_LINEUP)
    if isinstance(src, str) and src.strip():
        return [src.strip()]
    if isinstance(src, Sequence) and not isinstance(src, (str, bytes, bytearray)):
        items = [str(x).strip() for x in src if str(x).strip()]
        if items:
            return items
    raise ValueError("Invalid bot_lineup / bot_type configuration")


def _parse_human_action(discrete_action: int | PokerAction | None, raw_action: RawAction | Mapping[str, Any] | None) -> tuple[RawAction | PokerAction, str]:
    if (discrete_action is None) == (raw_action is None):
        raise ValueError("Provide exactly one of 'discrete_action' or 'raw_action'")
    if discrete_action is not None:
        try:
            return PokerAction(_val_int(discrete_action, "discrete_action")), "discrete"
        except ValueError as exc:
            raise ValueError(f"Invalid discrete_action {discrete_action!r}") from exc
    if isinstance(raw_action, RawAction):
        return raw_action, "raw"
    if isinstance(raw_action, Mapping):
        kind = str(raw_action.get("kind", "")).strip()
        if kind not in ("fold", "check_call", "raise_to"):
            raise ValueError(f"Invalid raw action kind {kind!r}")
        rv = raw_action.get("raise_to")
        return RawAction(kind=kind, raise_to=_val_int(rv, "raise_to") if rv is not None else None), "raw"  # type: ignore[arg-type]
    raise ValueError("Invalid raw_action payload")


def _move_dict(mv: TableMove) -> dict[str, Any]:
    return {"round_number": mv.round_number, "from_table_id": mv.from_table_id, "from_seat": mv.from_seat, "to_table_id": mv.to_table_id, "to_seat": mv.to_seat, "stack": mv.stack, "reason": mv.reason}


def _normalize_benchmark_settings(benchmark_settings: Mapping[str, Any] | None, resolved_clock: float | None) -> dict[str, Any]:
    if benchmark_settings is not None and not isinstance(benchmark_settings, Mapping):
        raise ValueError("benchmark_settings must be a Mapping or None")
    raw = dict(benchmark_settings) if benchmark_settings is not None else {}
    unknown = set(raw.keys()) - {"card_style", "hotkeys_enabled", "confirm_allin_modal", "shot_clock_sec"}
    if unknown:
        raise ValueError(f"Unsupported benchmark_settings keys: {sorted(unknown)}")
    card_style = raw.get("card_style", "two_color")
    if card_style not in ("two_color", "four_color"):
        raise ValueError(f"card_style must be 'two_color' or 'four_color', got {card_style!r}")
    return {
        "card_style": card_style,
        "hotkeys_enabled": _val_bool(raw.get("hotkeys_enabled", True), "hotkeys_enabled"),
        "confirm_allin_modal": _val_bool(raw.get("confirm_allin_modal", False), "confirm_allin_modal"),
        "shot_clock_sec": resolved_clock,
    }


class TournamentSession:
    """Server-authoritative multi-table tournament wrapper with strict POMDP & zero-seed isolation."""

    def __init__(
        self, *, config: AppConfig, telemetry: TelemetryLogger, tournament_id: str | None = None,
        mode: TournamentSessionMode = "tournament", num_players: int = 18, max_seats: int = MAX_SEATS,
        starting_stack: int = 10_000, buy_in: int = 100, hands_per_level: int = 10,
        rebuy_max_level: int | None = None, max_rebuys_per_player: int = 2,
        allow_bot_rebuys: bool = True, bot_rebuy_prob: float = 1.0, human_unlimited_rebuys: bool = False,
        bot_type: str | None = None, bot_types: Sequence[str] | str | None = None,
        bot_lineup: Sequence[str] | str | None = None, shot_clock_sec: float | None = None,
        reveal_all_cards: bool = False, allow_remote_checkpoints: bool = False,
        policy_cache: dict[str, AgentPolicy] | None = None,
        benchmark_settings: Mapping[str, Any] | None = None,
        _admin_seed: int | None = None,
    ) -> None:
        if mode not in ("tournament", "tournament_spectator"):
            raise ValueError(f"mode must be 'tournament' or 'tournament_spectator', got {mode!r}")
        np_i, ms_i = _val_int(num_players, "num_players"), _val_int(max_seats, "max_seats")
        hpl_i, mr_i = _val_int(hands_per_level, "hands_per_level"), _val_int(max_rebuys_per_player, "max_rebuys_per_player")
        for name, val, lo, hi in (("num_players", np_i, MIN_SEATS, MAX_TOURNAMENT_PLAYERS), ("max_seats", ms_i, MIN_SEATS, MAX_SEATS), ("hands_per_level", hpl_i, 1, MAX_HANDS_PER_LEVEL), ("max_rebuys_per_player", mr_i, 0, MAX_REBUYS_CAP)):
            if not (lo <= val <= hi):
                raise ValueError(f"{name} must be in {lo}..{hi}, got {val}")
        if _val_bool(reveal_all_cards, "reveal_all_cards") and mode != "tournament_spectator":
            raise ValueError("reveal_all_cards is strictly prohibited outside 'tournament_spectator' mode")

        eff_clock = shot_clock_sec
        if eff_clock is None and isinstance(benchmark_settings, Mapping) and "shot_clock_sec" in benchmark_settings:
            eff_clock = benchmark_settings["shot_clock_sec"]

        resolved_clock: float | None = None
        if eff_clock is not None:
            if isinstance(eff_clock, bool) or not isinstance(eff_clock, Real) or not math.isfinite(float(eff_clock)) or float(eff_clock) < 0.0:
                raise ValueError(f"shot_clock_sec must be finite and >= 0, got {eff_clock!r}")
            if mode == "tournament" and float(eff_clock) > 0.0:
                resolved_clock = float(eff_clock)

        norm_bench = _normalize_benchmark_settings(benchmark_settings, resolved_clock)
        eff_seed = None if _admin_seed is None else _val_int(_admin_seed, "seed")
        eff_unlim = _val_bool(human_unlimited_rebuys, "human_unlimited_rebuys") and (mode == "tournament")
        t_cfg = TournamentConfig(num_players=np_i, max_seats=ms_i, starting_stack=starting_stack, buy_in=buy_in, hands_per_level=hpl_i, rebuy_max_level=rebuy_max_level, max_rebuys_per_player=mr_i, allow_bot_rebuys=allow_bot_rebuys, bot_rebuy_prob=bot_rebuy_prob, human_unlimited_rebuys=eff_unlim)
        tid_str = tournament_id if tournament_id is not None else uuid.uuid4().hex
        telemetry.tournament_log_path(tid_str)

        lineup = _resolve_bot_lineup(bot_lineup, bot_types, bot_type)
        human_id: str | None = HUMAN_PLAYER_ID if mode == "tournament" else None
        bot_policies: dict[str, AgentPolicy] = {}
        self._player_display_names: dict[str, str] = {human_id: "Hero"} if human_id else {}
        self._player_bot_types: dict[str, str | None] = {human_id: None} if human_id else {}
        for slot in range(np_i - (1 if human_id else 0)):
            chosen = lineup[slot % len(lineup)]
            pol = load_bot_policy(chosen, config, allow_remote=allow_remote_checkpoints, policy_cache=policy_cache)
            b_pid = f"Bot_{slot + 1}_{pol.name}"
            bot_policies[b_pid], self._player_display_names[b_pid], self._player_bot_types[b_pid] = pol, b_pid, chosen.lower()

        self.config, self.telemetry, self.tournament_id = config, telemetry, tid_str
        self.mode, self.human_player_id, self.shot_clock_sec = mode, human_id, resolved_clock
        self.benchmark_settings: dict[str, Any] = norm_bench
        self.telemetry_counters: dict[str, int] = {
            "actions_submitted": 0,
            "table_peeks": 0,
            "ui_events": 0,
            "shot_clock_timeouts": 0,
            "rebuys_accepted": 0,
            "rebuys_declined": 0,
        }
        self._reveal_all_cards = bool(reveal_all_cards) if mode == "tournament_spectator" else False
        self.seat_token, self._lock, self.state_version = secrets.token_urlsafe(24), threading.RLock(), 0

        # STRICT SECRET-SEED ISOLATION: never stored on self or emitted in any state/log.
        self.manager = TournamentManager(config=t_cfg, bot_policies=bot_policies, human_player_id=human_id, seed=eff_seed, auto_advance_bot_tables=(mode == "tournament"))
        self._turn_started_monotonic: float | None = None
        self._shot_clock_deadline_monotonic: float | None = None
        self._shot_clock_deadline_ms: int | None = None
        self._last_timeout_applied, self.latest_human_move = False, None
        self._human_dealt_cards: dict[tuple[int, int], tuple[str, str]] = {}
        self._logged_round_number = self._logged_hand_summaries_idx = self._logged_table_moves_idx = 0
        self._logged_completed, self._logged_action_counts = False, {}
        self._logged_player_rebuys: dict[str, int] = dict(self.manager.player_rebuys)

        self.telemetry.log_tournament_event(self.tournament_id, "tournament_created", {"mode": self.mode, "num_players": t_cfg.num_players, "max_seats": t_cfg.max_seats, "starting_stack": t_cfg.starting_stack, "buy_in": t_cfg.buy_in, "hands_per_level": t_cfg.hands_per_level, "rebuy_max_level": self.manager.schedule.rebuy_max_level, "max_rebuys_per_player": t_cfg.max_rebuys_per_player, "allow_bot_rebuys": t_cfg.allow_bot_rebuys, "bot_rebuy_prob": float(t_cfg.bot_rebuy_prob), "human_unlimited_rebuys": t_cfg.human_unlimited_rebuys, "bot_lineup": list(lineup), "shot_clock_sec": self.shot_clock_sec})
        self._viewed_table_id = self._default_viewed_table_id_locked()
        self._begin_next_round_locked()

    @property
    def reveal_all_cards(self) -> bool:
        return self.mode == "tournament_spectator" and self._reveal_all_cards

    def verify_token(self, token: str | None) -> None:
        if not isinstance(token, str) or not token or not secrets.compare_digest(token, self.seat_token):
            raise PermissionError("Invalid or missing tournament capability token")

    def _display_name(self, pid: str | None) -> str:
        return self._player_display_names.get(pid, pid) if pid is not None else ""

    def _active_table_ids_locked(self) -> list[int]:
        return [tid for tid, eng in sorted(self.manager.tables.items()) if any(s.occupied for s in eng.seats)]

    def _default_viewed_table_id_locked(self) -> int:
        if self.mode == "tournament" and self.manager.human_table_id is not None:
            return self.manager.human_table_id
        active = self._active_table_ids_locked()
        return active[0] if active else 0

    def _is_human_turn_locked(self) -> bool:
        htid, hseat = self.manager.human_table_id, self.manager.human_seat
        return bool(self.mode == "tournament" and self.manager.status == "in_round" and htid is not None and hseat is not None and self.manager.tables[htid].hand_in_progress and self.manager.tables[htid].actor_seat == hseat)

    def _clear_turn_timer_locked(self) -> None:
        self._turn_started_monotonic = self._shot_clock_deadline_monotonic = self._shot_clock_deadline_ms = None

    def _arm_human_turn_timer_locked(self) -> None:
        if not self._is_human_turn_locked():
            self._clear_turn_timer_locked()
            return
        now_mono, now_ms = time.monotonic(), int(time.time() * 1000)
        self._turn_started_monotonic = now_mono
        if self.shot_clock_sec is not None and self.shot_clock_sec > 0.0:
            self._shot_clock_deadline_monotonic = now_mono + self.shot_clock_sec
            self._shot_clock_deadline_ms = now_ms + int(round(self.shot_clock_sec * 1000.0))
        else:
            self._shot_clock_deadline_monotonic = self._shot_clock_deadline_ms = None

    def _is_shot_clock_expired_locked(self) -> bool:
        return bool(self._is_human_turn_locked() and self._shot_clock_deadline_monotonic is not None and time.monotonic() >= self._shot_clock_deadline_monotonic)

    def _capture_human_dealt_cards_locked(self) -> None:
        htid, hseat = self.manager.human_table_id, self.manager.human_seat
        if self.mode == "tournament" and htid is not None and hseat is not None:
            s = self.manager.tables[htid].seats[hseat]
            if s.in_hand and s.hole_cards is not None:
                self._human_dealt_cards[(self.manager.round_number, htid)] = (card_to_str(s.hole_cards[0]), card_to_str(s.hole_cards[1]))

    def _log_human_rebuy_declined_locked(self) -> None:
        if self.human_player_id is not None:
            self.telemetry.log_tournament_event(self.tournament_id, "rebuy_event", {"round_number": self.manager.round_number, "player_id": self.human_player_id, "is_human": True, "accepted": False, "rebuys_used": self.manager.player_rebuys.get(self.human_player_id, 0), "total_rebuys": self.manager.total_rebuys})

    def _sync_post_mutation_locked(self, action_overrides: Mapping[tuple[int, int], tuple[str, float]] | None = None) -> None:
        mgr = self.manager
        if mgr.round_number > self._logged_round_number:
            self._logged_round_number, self._logged_action_counts = mgr.round_number, {tid: 0 for tid in mgr.tables}
            lvl = mgr.current_blind_level
            self.telemetry.log_tournament_event(self.tournament_id, "round_started", {"round_number": mgr.round_number, "level": lvl.level, "sb": lvl.sb, "bb": lvl.bb, "ante": lvl.ante, "active_tables": sorted(mgr._round_tables_in_play), "rebuy_open": mgr.schedule.is_rebuy_open(mgr.round_number)})

        for tid in sorted(mgr._round_action_records):
            recs = mgr._round_action_records[tid]
            for idx in range(self._logged_action_counts.get(tid, 0), len(recs)):
                act = recs[idx]
                src, lat = str(act.get("source", "discrete")), float(act.get("latency_ms", 0.0))
                if action_overrides and (tid, idx) in action_overrides:
                    src, lat = action_overrides[(tid, idx)]
                    act["source"] = src
                self.telemetry.log_tournament_event(self.tournament_id, "turn_action", {"round_number": mgr.round_number, "table_id": tid, "hand_number": mgr.tables[tid].hand_number, "seat": act["seat"], "player_id": act["player_id"], "is_human": act["is_human"], "source": src, "street": act["street"], "action_kind": act["kind"], "chip_delta": act["chip_delta"], "street_total": act["street_total"], "pot_after": act["pot_after"], "discrete_action": act["discrete_action"], "latency_ms": round(lat, 3)})
            self._logged_action_counts[tid] = len(recs)

        while self._logged_hand_summaries_idx < len(mgr.hand_summaries_history):
            p = mgr.hand_summaries_history[self._logged_hand_summaries_idx]
            self._logged_hand_summaries_idx += 1
            self.telemetry.log_tournament_event(self.tournament_id, "table_hand_finished", {"round_number": p.round_number, "table_id": p.table_id, "hand_number": p.hand_number, "street": p.street, "board": list(p.board), "total_pot": p.total_pot, "contested_pot": p.contested_pot, "winners": list(p.winners), "uncalled_returns": dict(p.uncalled_returns)})

        for pid, count in mgr.player_rebuys.items():
            prev = self._logged_player_rebuys.get(pid, 0)
            while prev < count:
                prev += 1
                self.telemetry.log_tournament_event(self.tournament_id, "rebuy_event", {"round_number": mgr.round_number, "player_id": pid, "is_human": pid == self.human_player_id, "accepted": True, "rebuys_used": prev, "total_rebuys": mgr.total_rebuys, "stack": mgr.config.starting_stack})
            self._logged_player_rebuys[pid] = count

        while self._logged_table_moves_idx < len(mgr.table_moves):
            mv = mgr.table_moves[self._logged_table_moves_idx]
            self._logged_table_moves_idx += 1
            is_h, mv_dict = mv.player_id == self.human_player_id, _move_dict(mv)
            self.telemetry.log_tournament_event(self.tournament_id, "table_move", {"player_id": mv.player_id, "is_human": is_h, **mv_dict})
            if is_h:
                self.latest_human_move, self._viewed_table_id = mv_dict, mv.to_table_id

        if (self.mode != "tournament" or mgr.human_table_id is None) and self._viewed_table_id in mgr.tables:
            if not any(s.occupied for s in mgr.tables[self._viewed_table_id].seats):
                self._viewed_table_id = self._default_viewed_table_id_locked()

        if mgr.status == "completed" and not self._logged_completed:
            self._logged_completed = True
            self.telemetry.log_tournament_event(self.tournament_id, "tournament_completed", {"champion_id": mgr.champion_id, "rounds_played": mgr.round_number, "total_rebuys": mgr.total_rebuys, "total_prize_pool": mgr.prize_pool.total_prize_pool, "standings": self._build_standings_locked()})

    def _begin_next_round_locked(self) -> None:
        self._last_timeout_applied = False
        self._clear_turn_timer_locked()
        self.manager.begin_round()
        self._capture_human_dealt_cards_locked()
        self._sync_post_mutation_locked()
        self._viewed_table_id = self._default_viewed_table_id_locked()
        self._arm_human_turn_timer_locked()
        self.state_version += 1

    def _execute_human_step_locked(self, action: RawAction | PokerAction, source: str, *, is_timeout: bool) -> str:
        htid = self.manager.human_table_id
        assert htid is not None
        lat = (time.monotonic() - self._turn_started_monotonic) * 1000.0 if self._turn_started_monotonic else 0.0
        act_idx = len(self.manager._round_action_records.get(htid, ()))
        if not is_timeout:
            self._viewed_table_id = htid
        rec = self.manager.submit_human_action(action)
        if is_timeout:
            self.telemetry_counters["shot_clock_timeouts"] += 1
        else:
            self.telemetry_counters["actions_submitted"] += 1
        self._last_timeout_applied = is_timeout
        self._sync_post_mutation_locked({(htid, act_idx): (source, lat)})
        self._arm_human_turn_timer_locked()
        self.state_version += 1
        return rec.kind

    def _apply_shot_clock_timeout_locked(self) -> str:
        htid = self.manager.human_table_id
        assert htid is not None
        spec = self.manager.tables[htid].legal_actions()
        return self._execute_human_step_locked(PokerAction.CHECK_CALL if spec.cost_to_call == 0 else PokerAction.FOLD, "shot_clock_timeout", is_timeout=True)

    def check_shot_clock(self) -> bool:
        with self._lock:
            if self._is_shot_clock_expired_locked():
                self._apply_shot_clock_timeout_locked()
                return True
            return False

    def submit_human_action(
        self, token: str | None, *, discrete_action: int | PokerAction | None = None,
        raw_action: RawAction | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            if self.mode != "tournament" or self.human_player_id is None:
                raise ValueError("Human actions are not permitted in tournament_spectator mode")
            if not self._is_human_turn_locked():
                raise ValueError("It is not currently the human player's turn to act")
            if self._is_shot_clock_expired_locked():
                applied = self._apply_shot_clock_timeout_locked()
                return {"tournament_id": self.tournament_id, "timeout_applied": True, "applied_action": applied, "state": self.build_client_state(token)}
            parsed, source = _parse_human_action(discrete_action, raw_action)
            applied = self._execute_human_step_locked(parsed, source, is_timeout=False)
            return {"tournament_id": self.tournament_id, "timeout_applied": False, "applied_action": applied, "state": self.build_client_state(token)}

    def start_next_round(self, token: str | None) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            if self.manager.status == "awaiting_human_rebuy":
                raise ValueError("Resolve pending human re-buy decision before starting next round")
            if self.manager.status == "completed":
                raise ValueError("Tournament is already completed")
            if self.manager.status != "round_complete":
                raise ValueError("Current tournament round is still in progress")
            self._begin_next_round_locked()
            return {"tournament_id": self.tournament_id, "state": self.build_client_state(token)}

    def set_viewed_table(self, token: str | None, table_id: int) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            tid = _val_int(table_id, "table_id")
            if tid not in self.manager.tables:
                raise ValueError(f"Unknown table_id: {tid}")
            self.telemetry_counters["table_peeks"] += 1
            self._viewed_table_id, self.state_version = tid, self.state_version + 1
            return {"tournament_id": self.tournament_id, "viewed_table_id": tid, "state": self.build_client_state(token)}

    def record_ui_event(self, token: str | None, event_type: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            if not isinstance(event_type, str) or not event_type.strip():
                raise ValueError("event_type must be a non-empty string")
            evt = event_type.strip()
            if details is not None and not isinstance(details, Mapping):
                raise ValueError("details must be a Mapping or None")
            details_dict = dict(details) if details is not None else {}

            mutated = False
            if evt == "card_style" and "card_style" in details_dict:
                cs = details_dict["card_style"]
                if cs not in ("two_color", "four_color"):
                    raise ValueError(f"card_style must be 'two_color' or 'four_color', got {cs!r}")
                if self.benchmark_settings["card_style"] != cs:
                    self.benchmark_settings["card_style"] = cs
                    mutated = True
            elif evt == "hotkeys_enabled" and "hotkeys_enabled" in details_dict:
                hk = _val_bool(details_dict["hotkeys_enabled"], "hotkeys_enabled")
                if self.benchmark_settings["hotkeys_enabled"] != hk:
                    self.benchmark_settings["hotkeys_enabled"] = hk
                    mutated = True
            elif evt == "confirm_allin_modal" and "confirm_allin_modal" in details_dict:
                cam = _val_bool(details_dict["confirm_allin_modal"], "confirm_allin_modal")
                if self.benchmark_settings["confirm_allin_modal"] != cam:
                    self.benchmark_settings["confirm_allin_modal"] = cam
                    mutated = True

            self.telemetry_counters["ui_events"] += 1
            self.telemetry.log_tournament_event(self.tournament_id, "ui_event", {"round_number": self.manager.round_number, "ui_event_type": evt, "details": details_dict})
            if mutated:
                self.state_version += 1
            return {"ok": True, "tournament_id": self.tournament_id, "event_type": evt, "mutated": mutated, "telemetry_counters": dict(self.telemetry_counters)}

    def resolve_human_rebuy(self, token: str | None, accept: bool) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            acc = _val_bool(accept, "accept")
            if self.mode != "tournament" or self.manager.status != "awaiting_human_rebuy":
                raise ValueError("No pending human re-buy decision")
            self._clear_turn_timer_locked()
            if acc:
                self.manager.accept_human_rebuy()
                self.telemetry_counters["rebuys_accepted"] += 1
            else:
                self._log_human_rebuy_declined_locked()
                self.manager.decline_human_rebuy()
                self.telemetry_counters["rebuys_declined"] += 1
            self._sync_post_mutation_locked()
            self._viewed_table_id, self.state_version = self._default_viewed_table_id_locked(), self.state_version + 1
            return {"tournament_id": self.tournament_id, "accepted": acc, "state": self.build_client_state(token)}

    def simulate_to_finish(self, token: str | None, max_rounds: int = 10_000) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            limit = _val_int(max_rounds, "max_rounds")
            if limit < 1:
                raise ValueError(f"max_rounds must be >= 1, got {limit}")
            if self.manager.status == "completed":
                return {"tournament_id": self.tournament_id, "state": self.build_client_state(token)}
            if self.mode == "tournament" and self.manager.human_table_id is not None:
                raise ValueError("Cannot simulate_to_finish while the human player is still active")
            self._clear_turn_timer_locked()
            if self.manager.status == "in_round":
                self.manager._drain_autorun_state(decline_pending_human_rebuy=False)
                self._sync_post_mutation_locked()
            if self.manager.status == "awaiting_human_rebuy":
                self._log_human_rebuy_declined_locked()
                self.manager.decline_human_rebuy()
                self.telemetry_counters["rebuys_declined"] += 1
                self._sync_post_mutation_locked()
            while self.manager.status != "completed":
                if self.manager.round_number >= limit:
                    raise ValueError(f"Tournament did not complete within max_rounds={limit}")
                self.manager.begin_round()
                self.manager._drain_autorun_state(decline_pending_human_rebuy=True)
                self._sync_post_mutation_locked()
            self._viewed_table_id, self.state_version = self._default_viewed_table_id_locked(), self.state_version + 1
            return {"tournament_id": self.tournament_id, "state": self.build_client_state(token)}

    def step_spectator_bot(self, token: str | None, table_id: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            if self.mode == "tournament" and self.manager.human_table_id is not None:
                raise ValueError("step_spectator_bot is not permitted while the human player is active")
            if table_id is not None:
                target = _val_int(table_id, "table_id")
                if target not in self.manager.tables:
                    raise ValueError(f"Unknown table_id: {target}")
                if not self.manager.tables[target].hand_in_progress:
                    live = [tid for tid, eng in sorted(self.manager.tables.items()) if eng.hand_in_progress]
                    if live:
                        target = live[0]
                        self._viewed_table_id = target
            elif self.manager.tables[self._viewed_table_id].hand_in_progress:
                target = self._viewed_table_id
            else:
                live = [tid for tid, eng in sorted(self.manager.tables.items()) if eng.hand_in_progress]
                target = live[0] if live else self._viewed_table_id
                if live:
                    self._viewed_table_id = target
            if self.manager.status != "in_round" or not self.manager.tables[target].hand_in_progress:
                return {"tournament_id": self.tournament_id, "stepped": False, "table_id": target, "state": self.build_client_state(token)}
            stepped = self.manager.step_table_bot(target)
            self._sync_post_mutation_locked()
            self.state_version += 1
            return {"tournament_id": self.tournament_id, "stepped": stepped, "table_id": target, "state": self.build_client_state(token)}

    def set_spectator_config(self, token: str | None, reveal_all_cards: bool) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            if self.mode != "tournament_spectator":
                raise PermissionError("reveal_all_cards cannot be enabled in 'tournament' mode")
            self._reveal_all_cards = _val_bool(reveal_all_cards, "reveal_all_cards")
            self.state_version += 1
            return {"tournament_id": self.tournament_id, "reveal_all_cards": self.reveal_all_cards, "state": self.build_client_state(token)}

    def _standing_row_locked(self, pid: str, *, active: bool, loc: tuple[int, int, int] | None, place: int, place_end: int, tied: bool, payout: int, rebuys_used: int, net_profit: int, elim_rnd: int | None, elim_tid: int | None) -> dict[str, Any]:
        return {"player_id": pid, "display_name": self._display_name(pid), "is_human": pid == self.human_player_id, "bot_type": self._player_bot_types.get(pid), "active": active, "table_id": loc[0] if loc else None, "seat_idx": loc[1] if loc else None, "stack": loc[2] if loc else 0, "place": place, "place_end": place_end, "tied": tied, "payout": payout, "buy_ins": 1 + rebuys_used, "rebuys_used": rebuys_used, "net_profit": net_profit, "eliminated_round": elim_rnd, "eliminated_table_id": elim_tid}

    def _build_standings_locked(self) -> list[dict[str, Any]]:
        mgr, rebuys, buy_in = self.manager, self.manager.player_rebuys, self.manager.config.buy_in
        locs = {s.player_id: (tid, s.seat_idx, s.stack) for tid, eng in sorted(mgr.tables.items()) for s in eng.seats if s.occupied and s.player_id}
        out: list[dict[str, Any]] = []
        if mgr.status != "completed":
            for rank, (pid, loc) in enumerate(sorted(locs.items(), key=lambda kv: (-kv[1][2], kv[0] != self.human_player_id, kv[0])), start=1):
                rb = rebuys.get(pid, 0)
                out.append(self._standing_row_locked(pid, active=True, loc=loc, place=rank, place_end=rank, tied=False, payout=0, rebuys_used=rb, net_profit=-(1 + rb) * buy_in, elim_rnd=None, elim_tid=None))
            if mgr.status == "awaiting_human_rebuy" and self.human_player_id is not None:
                pid, rb, pr = self.human_player_id, rebuys.get(self.human_player_id, 0), len(out) + 1
                out.append(self._standing_row_locked(pid, active=False, loc=None, place=pr, place_end=pr, tied=False, payout=0, rebuys_used=rb, net_profit=-(1 + rb) * buy_in, elim_rnd=None, elim_tid=None))
        for e in mgr.get_standings():
            out.append(self._standing_row_locked(e.player_id, active=e.eliminated_round is None, loc=locs.get(e.player_id), place=e.place, place_end=e.place_end, tied=e.tied, payout=e.payout, rebuys_used=rebuys.get(e.player_id, 0), net_profit=e.net_profit, elim_rnd=e.eliminated_round, elim_tid=e.eliminated_table_id))
        return out

    def _build_viewed_table_locked(self, tid: int) -> dict[str, Any]:
        mgr = self.manager
        human_here = self.mode == "tournament" and mgr.human_table_id is not None and tid == mgr.human_table_id
        raw = mgr.get_public_table_view(tid, viewer_player_id=self.human_player_id if human_here else None, reveal_all_cards=self.reveal_all_cards if self.mode == "tournament_spectator" else False)
        seats_norm = [{"display_name": self._display_name(s["player_id"]) if s["player_id"] else None, "bot_type": self._player_bot_types.get(s["player_id"]) if s["player_id"] else None, **s, "hole_cards": [_card_obj(s["hole_cards"][0]), _card_obj(s["hole_cards"][1])] if s["hole_cards"] else None, "card_count": 2 if (s["in_hand"] and (s["hole_cards"] is not None or not s["folded"])) else 0} for s in raw["seats"]]
        la = raw["legal_actions"] if (human_here and mgr.status == "in_round") else None
        legal_norm = {**la, "can_check": la["cost_to_call"] == 0, "can_call": la["cost_to_call"] > 0} if la else None
        st_name, h_seat = str(raw["street"]), (mgr.human_seat if human_here else None)
        return {"table_id": tid, "max_seats": mgr.config.max_seats, "round_number": raw["round_number"], "hand_number": raw["hand_number"], "hand_in_progress": raw["hand_in_progress"], "hand_over": raw["hand_over"], "button_seat": raw["button_seat"], "sb_seat": raw["sb_seat"], "bb_seat": raw["bb_seat"], "sb": raw["sb"], "bb": raw["bb"], "ante": raw["ante"], "ante_mode": raw["ante_mode"], "street": {"name": st_name, "index": int(Street[st_name])}, "board": [_card_obj(c) for c in raw["board"]], "total_pot": raw["total_pot"], "contested_pot": raw["contested_pot"], "current_street_bet": raw["current_street_bet"], "pots": raw["pots"], "uncalled_returns": raw["uncalled_returns"], "actor_seat": raw["actor_seat"], "human_seat_on_viewed_table": h_seat, "human_seat": h_seat, "seats": seats_norm, "legal_actions": legal_norm, "action_history": raw["action_history"], "public_hand_summary": mgr.round_hand_summaries[tid].to_dict() if tid in mgr.round_hand_summaries else None}

    def build_client_state(self, token: str | None, viewed_table_id: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            mgr = self.manager
            eff_tid = self._viewed_table_id if viewed_table_id is None else _val_int(viewed_table_id, "viewed_table_id")
            if eff_tid not in mgr.tables:
                raise ValueError(f"Unknown table_id: {eff_tid}")
            rn = max(1, mgr.round_number)
            lvl, pp, standings = mgr.schedule.level_for_round(rn), mgr.prize_pool, self._build_standings_locked()
            by_pid, active_tids = {r["player_id"]: r for r in standings}, self._active_table_ids_locked()
            final_tid = active_tids[0] if len(active_tids) == 1 else None
            tables_overview = [{"table_id": tid, "is_final_table": tid == final_tid, "num_seated": sum(1 for s in eng.seats if s.occupied), "hand_in_progress": eng.hand_in_progress, "has_human": mgr.human_table_id == tid, "street": eng.street.name, "total_pot": eng.total_pot} for tid, eng in sorted(mgr.tables.items())]
            if self.human_player_id is None:
                h_rebuys, human_status = 0, {"is_present": False, "player_id": None, "active": False, "eliminated": False, "table_id": None, "seat_idx": None, "stack": 0, "rebuys_used": 0, "finish_place": None, "payout": 0}
            else:
                h_id, htid, hseat = self.human_player_id, mgr.human_table_id, mgr.human_seat
                h_elim, h_row, h_rebuys = any(e.player_id == h_id for e in mgr.eliminations), by_pid.get(h_id, {}), mgr.player_rebuys.get(h_id, 0)
                h_stk = mgr.tables[htid].seats[hseat].stack if (htid is not None and hseat is not None) else 0
                h_done = h_elim or mgr.champion_id == h_id
                human_status = {"is_present": True, "player_id": h_id, "active": (htid is not None) and not h_elim, "eliminated": h_elim, "table_id": htid, "seat_idx": hseat, "stack": h_stk, "rebuys_used": h_rebuys, "finish_place": h_row.get("place") if h_done else None, "payout": h_row.get("payout", 0) if h_done else 0}
            champ = None
            if mgr.champion_id is not None:
                cr = by_pid[mgr.champion_id]
                champ = {"player_id": mgr.champion_id, "display_name": self._display_name(mgr.champion_id), "is_human": mgr.champion_id == self.human_player_id, "bot_type": self._player_bot_types.get(mgr.champion_id), "final_stack": cr["stack"], "payout": cr["payout"], "rebuys_used": cr["rebuys_used"], "net_profit": cr["net_profit"], "rounds_played": mgr.round_number}
            rem_ms = dead_ms = None
            if self._is_human_turn_locked() and self._shot_clock_deadline_monotonic is not None:
                dead_ms = self._shot_clock_deadline_ms
                rem_ms = int(round(max(0.0, self._shot_clock_deadline_monotonic - time.monotonic()) * 1000.0))
            recent_moves = [{"player_id": mv.player_id, "display_name": self._display_name(mv.player_id), "is_human": mv.player_id == self.human_player_id, **_move_dict(mv)} for mv in mgr.table_moves[-RECENT_MOVES_LIMIT:]]
            return {"session_kind": "tournament", "tournament_id": self.tournament_id, "state_version": self.state_version, "mode": self.mode, "status": mgr.status, "round_number": mgr.round_number, "viewed_table_id": eff_tid, "reveal_all_cards": self.reveal_all_cards, "blind_level": {"level": lvl.level, "sb": lvl.sb, "bb": lvl.bb, "ante": lvl.ante, "hands_per_level": mgr.schedule.hands_per_level, "hands_remaining_in_level": mgr.schedule.hands_remaining_in_level(rn)}, "rebuy_info": {"is_open": bool(mgr.schedule.is_rebuy_open(rn)) and mgr.status != "completed", "rebuy_max_level": mgr.schedule.rebuy_max_level, "max_rebuys_per_player": mgr.config.max_rebuys_per_player, "allow_bot_rebuys": mgr.config.allow_bot_rebuys, "human_unlimited_rebuys": mgr.config.human_unlimited_rebuys, "human_rebuys_used": h_rebuys, "human_can_rebuy_now": mgr.status == "awaiting_human_rebuy", "total_rebuys": mgr.total_rebuys}, "prize_pool": {"buy_in": pp.buy_in, "total_entries": pp.total_entries, "total_prize_pool": pp.total_prize_pool, "place_payouts": pp.place_payouts()}, "tables_overview": tables_overview, "human_status": human_status, "latest_human_move": dict(self.latest_human_move) if self.latest_human_move else None, "recent_moves": recent_moves, "standings": standings, "champion": champ, "shot_clock": {"enabled": bool(self.shot_clock_sec and self.shot_clock_sec > 0.0), "duration_sec": self.shot_clock_sec, "remaining_ms": rem_ms, "deadline_ms": dead_ms}, "last_timeout_applied": self._last_timeout_applied, "benchmark_settings": dict(self.benchmark_settings), "viewed_table": self._build_viewed_table_locked(eff_tid)}

    def build_ground_truth(self) -> dict[str, Any]:
        """Build authoritative tournament state + telemetry counters (admin-only, zero seeds)."""
        with self._lock:
            mgr = self.manager
            rn = max(1, mgr.round_number)
            lvl, pp, standings = mgr.schedule.level_for_round(rn), mgr.prize_pool, self._build_standings_locked()
            by_pid, active_tids = {r["player_id"]: r for r in standings}, self._active_table_ids_locked()
            final_tid = active_tids[0] if len(active_tids) == 1 else None
            tables_overview = [{"table_id": tid, "is_final_table": tid == final_tid, "num_seated": sum(1 for s in eng.seats if s.occupied), "hand_in_progress": eng.hand_in_progress, "has_human": mgr.human_table_id == tid, "street": eng.street.name, "total_pot": eng.total_pot} for tid, eng in sorted(mgr.tables.items())]
            starting_stack = mgr.config.starting_stack
            if self.human_player_id is None:
                human_status = {"is_present": False, "player_id": None, "active": False, "eliminated": False, "table_id": None, "seat_idx": None, "starting_stack": starting_stack, "stack": 0, "buy_ins": 0, "rebuys_used": 0, "finish_place": None, "payout": 0, "net_profit": 0, "chip_delta_from_buyins": 0, "reward_bb": 0.0}
            else:
                h_id, htid, hseat = self.human_player_id, mgr.human_table_id, mgr.human_seat
                h_elim, h_row, h_rebuys = any(e.player_id == h_id for e in mgr.eliminations), by_pid.get(h_id, {}), mgr.player_rebuys.get(h_id, 0)
                h_stk = mgr.tables[htid].seats[hseat].stack if (htid is not None and hseat is not None) else 0
                h_done = h_elim or mgr.champion_id == h_id
                buy_ins = 1 + h_rebuys
                chip_delta = h_stk - (buy_ins * starting_stack)
                reward_bb = float(chip_delta) / float(lvl.bb) if lvl.bb > 0 else 0.0
                human_status = {"is_present": True, "player_id": h_id, "active": (htid is not None) and not h_elim, "eliminated": h_elim, "table_id": htid, "seat_idx": hseat, "starting_stack": starting_stack, "stack": h_stk, "buy_ins": buy_ins, "rebuys_used": h_rebuys, "finish_place": h_row.get("place") if h_done else None, "payout": h_row.get("payout", 0) if h_done else 0, "net_profit": h_row.get("net_profit", -buy_ins * mgr.config.buy_in), "chip_delta_from_buyins": chip_delta, "reward_bb": reward_bb}
            champ = None
            if mgr.champion_id is not None:
                cr = by_pid[mgr.champion_id]
                champ = {"player_id": mgr.champion_id, "display_name": self._display_name(mgr.champion_id), "is_human": mgr.champion_id == self.human_player_id, "bot_type": self._player_bot_types.get(mgr.champion_id), "final_stack": cr["stack"], "payout": cr["payout"], "rebuys_used": cr["rebuys_used"], "net_profit": cr["net_profit"], "rounds_played": mgr.round_number}
            return {
                "tournament_id": self.tournament_id,
                "state_version": self.state_version,
                "mode": self.mode,
                "status": mgr.status,
                "round_number": mgr.round_number,
                "blind_level": {"level": lvl.level, "sb": lvl.sb, "bb": lvl.bb, "ante": lvl.ante, "hands_per_level": mgr.schedule.hands_per_level, "hands_remaining_in_level": mgr.schedule.hands_remaining_in_level(rn)},
                "viewed_table_id": self._viewed_table_id,
                "prize_pool": {"buy_in": pp.buy_in, "total_entries": pp.total_entries, "total_prize_pool": pp.total_prize_pool, "place_payouts": pp.place_payouts()},
                "human_status": human_status,
                "standings": standings,
                "champion": champ,
                "tables_overview": tables_overview,
                "benchmark_settings": dict(self.benchmark_settings),
                "telemetry_counters": dict(self.telemetry_counters),
            }

    def _filtered_hand_summary_dict_locked(self, pub: PublicTableHandSummary) -> dict[str, Any]:
        data = copy.deepcopy(pub.to_dict())
        hero_cards = self._human_dealt_cards.get((pub.round_number, pub.table_id))
        if self.mode == "tournament" and hero_cards is not None and self.human_player_id is not None:
            for s in data["seats"]:
                if s["player_id"] == self.human_player_id and s["in_hand"] and s["hole_cards"] is None:
                    s["hole_cards"], s["hole_cards_display"] = [hero_cards[0], hero_cards[1]], f"[{hero_cards[0]} {hero_cards[1]}]"
        return data

    def export_history(self, token: str | None, fmt: Literal["txt", "json"] = "txt") -> str | dict[str, Any]:
        with self._lock:
            self.verify_token(token)
            if fmt not in ("txt", "json"):
                raise ValueError(f"Unsupported history format {fmt!r}; expected 'txt' or 'json'")
            snap = self.build_client_state(token)
            hands_out = [self._filtered_hand_summary_dict_locked(p) for p in self.manager.hand_summaries_history]
            if fmt == "json":
                return {"tournament_id": self.tournament_id, "mode": self.mode, "status": snap["status"], "round_number": snap["round_number"], "num_players": self.manager.config.num_players, "max_seats": self.manager.config.max_seats, "starting_stack": self.manager.config.starting_stack, "prize_pool": snap["prize_pool"], "rebuy_info": snap["rebuy_info"], "champion": snap["champion"], "standings": snap["standings"], "completed_hands_count": len(hands_out), "hands": hands_out}
            lines = ["PokerGuac Multi-Table Tournament History", "========================================", f"Tournament ID: {self.tournament_id}", f"Mode: {self.mode} | Status: {snap['status']} | Rounds: {snap['round_number']}", f"Entrants: {self.manager.config.num_players} | Re-buys: {self.manager.total_rebuys} | Prize Pool: {snap['prize_pool']['total_prize_pool']}"]
            if snap["champion"]:
                c = snap["champion"]
                lines.append(f"Champion: {c['display_name']} (Payout: {c['payout']}, Final Stack: {c['final_stack']})")
            lines.append("\nStandings:")
            for r in snap["standings"]:
                p_lbl = f"{r['place']}-{r['place_end']}" if r["tied"] else str(r["place"])
                lines.append(f"  #{p_lbl}: {r['display_name']} | Stack: {r['stack']} | Payout: {r['payout']}")
            lines.append("")
            for h in hands_out:
                b_txt = " ".join(h["board"]) if h["board"] else "None"
                lines.append(f"=== Round {h['round_number']} | Table {h['table_id']} (Hand #{h['hand_number']}) | Blinds {h['sb']}/{h['bb']} (Ante {h['ante']}) ===")
                for s in h["seats"]:
                    lines.append(f"  Seat {s['seat_idx']}: {s['player_id']} ({s['initial_stack']} -> {s['ending_stack']}) | {s['hole_cards_display'] or '[Sitting Out]'}")
                for a in h["actions"]:
                    lines.append(f"  [{a['street']}] {a['player_id']}: {a['kind']} ({a['chip_delta']}) -> Pot {a['pot_after']}")
                lines.append(f"  [SUMMARY] Street: {h['street']} | Board: [{b_txt}] | Contested Pot: {h['contested_pot']}\n")
            return "\n".join(lines)


class TournamentSessionManager:
    """Thread-safe registry of active ``TournamentSession`` instances sharing a policy cache."""

    def __init__(self, config: AppConfig, telemetry: TelemetryLogger, *, policy_cache: dict[str, AgentPolicy] | None = None) -> None:
        self.config, self.telemetry, self._lock = config, telemetry, threading.RLock()
        self._tournaments: dict[str, TournamentSession] = {}
        self._policy_cache: dict[str, AgentPolicy] = policy_cache if policy_cache is not None else {}

    @property
    def tournament_count(self) -> int:
        with self._lock:
            return len(self._tournaments)

    def create_tournament(self, **kwargs: Any) -> TournamentSession:
        if "seed" in kwargs or "_admin_seed" in kwargs:
            raise ValueError("Client seed is strictly prohibited on tournament creation")
        with self._lock:
            session = TournamentSession(config=self.config, telemetry=self.telemetry, policy_cache=self._policy_cache, **kwargs)
            self._tournaments[session.tournament_id] = session
            return session

    def create_admin_tournament(self, seed: int | None = None, benchmark_settings: Mapping[str, Any] | None = None, **kwargs: Any) -> TournamentSession:
        resolved_seed = None if seed is None else _val_int(seed, "seed")
        with self._lock:
            session = TournamentSession(config=self.config, telemetry=self.telemetry, policy_cache=self._policy_cache, benchmark_settings=benchmark_settings, _admin_seed=resolved_seed, **kwargs)
            self._tournaments[session.tournament_id] = session
            return session

    def get_tournament(self, tournament_id: str) -> TournamentSession:
        with self._lock:
            session = self._tournaments.get(tournament_id)
            if session is None:
                raise KeyError(f"Unknown tournament_id: {tournament_id!r}")
            return session

    def iter_tournaments(self) -> list[TournamentSession]:
        with self._lock:
            return list(self._tournaments.values())


__all__ = ["TournamentSessionMode", "HUMAN_PLAYER_ID", "DEFAULT_TOURNAMENT_BOT_LINEUP", "TournamentSession", "TournamentSessionManager"]
