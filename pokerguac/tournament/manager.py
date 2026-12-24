"""Multi-table NLHE tournament orchestrator with hand-synchronized rounds and re-buys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
import random
import secrets
from typing import Any, Literal

import numpy as np

from pokerguac.agents.base import AgentPolicy
from pokerguac.core.cards import card_to_str, hand_category
from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import MAX_SEATS, MIN_SEATS, ActionRecord, PokerAction, RawAction, Street
from pokerguac.envs.encoder import encode_obs_dict
from pokerguac.tournament.balancer import TableMove, rebalance_tables, seat_rebuy_player
from pokerguac.tournament.payouts import (
    EliminationRecord, PrizePool, StandingEntry, compute_tournament_standings,
)
from pokerguac.tournament.schedule import BlindLevel, BlindSchedule, default_tournament_schedule

TournamentStatus = Literal["idle", "in_round", "awaiting_human_rebuy", "round_complete", "completed"]
MAX_TOURNAMENT_PLAYERS: int = 72


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _cat_label(score: int) -> str:
    return hand_category(score).name.replace("_", " ").title().replace("Of A", "of a")


def _compute_settlement(eng: PokerEngine) -> tuple[dict[int, int], dict[int, int], int]:
    if eng.hand_in_progress or eng.hand_number == 0:
        return {}, {}, eng.total_pot
    uncalled, won = {}, {}
    for s in eng.seats:
        if s.in_hand:
            other = max((o.total_committed for o in eng.seats if o.seat_idx != s.seat_idx), default=0)
            unc = max(0, s.total_committed - other)
            uncalled[s.seat_idx], won[s.seat_idx] = unc, max(0, eng.payouts.get(s.seat_idx, 0) - unc)
    return won, uncalled, max(0, eng.total_pot - sum(uncalled.values()))


@dataclass(frozen=True)
class TournamentConfig:
    """Validated configuration for a multi-table NLHE BBA tournament."""

    num_players: int = 18
    max_seats: int = 9
    starting_stack: int = 10_000
    buy_in: int = 100
    hands_per_level: int = 10
    rebuy_max_level: int | None = None
    schedule: BlindSchedule | None = None
    max_rebuys_per_player: int = 2
    allow_bot_rebuys: bool = True
    bot_rebuy_prob: float = 1.0
    human_unlimited_rebuys: bool = False

    def __post_init__(self) -> None:
        np_i, ms_i = _validate_int(self.num_players, "num_players"), _validate_int(self.max_seats, "max_seats")
        stk_i, bi_i = _validate_int(self.starting_stack, "starting_stack"), _validate_int(self.buy_in, "buy_in")
        hpl_i = _validate_int(self.hands_per_level, "hands_per_level")
        mr_i = _validate_int(self.max_rebuys_per_player, "max_rebuys_per_player")
        _validate_bool(self.allow_bot_rebuys, "allow_bot_rebuys")
        _validate_bool(self.human_unlimited_rebuys, "human_unlimited_rebuys")
        if not (MIN_SEATS <= np_i <= MAX_TOURNAMENT_PLAYERS):
            raise ValueError(f"num_players must be in {MIN_SEATS}..{MAX_TOURNAMENT_PLAYERS}, got {np_i}")
        if not (MIN_SEATS <= ms_i <= MAX_SEATS):
            raise ValueError(f"max_seats must be in {MIN_SEATS}..{MAX_SEATS}, got {ms_i}")
        for name, val, lo in (
            ("starting_stack", stk_i, 1), ("buy_in", bi_i, 0),
            ("hands_per_level", hpl_i, 1), ("max_rebuys_per_player", mr_i, 0),
        ):
            if val < lo:
                raise ValueError(f"{name} must be >= {lo}, got {val}")
        if self.rebuy_max_level is not None and _validate_int(self.rebuy_max_level, "rebuy_max_level") < 0:
            raise ValueError(f"rebuy_max_level must be >= 0, got {self.rebuy_max_level}")
        if self.schedule is not None and not isinstance(self.schedule, BlindSchedule):
            raise ValueError(f"schedule must be BlindSchedule or None, got {self.schedule!r}")
        if isinstance(self.bot_rebuy_prob, bool) or not isinstance(self.bot_rebuy_prob, Real) or not (0.0 <= float(self.bot_rebuy_prob) <= 1.0):
            raise ValueError(f"bot_rebuy_prob must be float in [0.0, 1.0], got {self.bot_rebuy_prob!r}")

    def resolved_schedule(self) -> BlindSchedule:
        if self.schedule is not None:
            return self.schedule
        rml = int(self.rebuy_max_level) if self.rebuy_max_level is not None else None
        return default_tournament_schedule(int(self.starting_stack), int(self.hands_per_level), rml)


@dataclass(frozen=True)
class PublicTableHandSummary:
    """Strictly POMDP-safe summary of a completed hand on one tournament table."""

    round_number: int
    table_id: int
    hand_number: int
    street: str
    sb: int
    bb: int
    ante: int
    button_seat: int | None
    sb_seat: int | None
    bb_seat: int | None
    board: tuple[str, ...]
    total_pot: int
    contested_pot: int
    actions: tuple[dict[str, Any], ...]
    winners: tuple[dict[str, Any], ...]
    uncalled_returns: dict[str, int]
    showdown_hole_cards: dict[str, tuple[str, str] | None]
    seats: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TournamentResult:
    """Final multi-table tournament outcome, TDA standings, and prize distribution."""

    champion_id: str
    rounds_played: int
    num_initial_players: int
    total_rebuys: int
    player_rebuys: dict[str, int]
    prize_pool: PrizePool
    standings: tuple[StandingEntry, ...]
    eliminations: tuple[EliminationRecord, ...]
    table_moves: tuple[TableMove, ...]


class TournamentManager:
    """Hand-synchronized multi-table NLHE tournament control plane."""

    def __init__(
        self,
        config: TournamentConfig,
        bot_policies: Mapping[str, AgentPolicy] | Sequence[AgentPolicy],
        human_player_id: str | None = None,
        seed: int | None = None,
        auto_advance_bot_tables: bool = True,
    ) -> None:
        if not isinstance(config, TournamentConfig):
            raise ValueError(f"config must be TournamentConfig, got {config!r}")
        if human_player_id is not None and (not isinstance(human_player_id, str) or not human_player_id.strip()):
            raise ValueError(f"human_player_id must be non-empty str or None, got {human_player_id!r}")
        _validate_bool(auto_advance_bot_tables, "auto_advance_bot_tables")
        resolved_seed = secrets.randbits(64) if seed is None else _validate_int(seed, "seed")

        self.config, self.schedule = config, config.resolved_schedule()
        self.human_player_id, self.auto_advance_bot_tables = human_player_id, auto_advance_bot_tables
        self._rng = random.Random(resolved_seed)
        self._np_rng = np.random.default_rng(self._rng.getrandbits(64))

        self.bot_policies = self._resolve_bot_policies(bot_policies, human_player_id)
        entrants = list(self.bot_policies.keys()) + ([human_player_id] if human_player_id is not None else [])
        num_tables = max(1, math.ceil(config.num_players / config.max_seats))
        lvl1 = self.schedule.level_for_round(1)
        self.tables: dict[int, PokerEngine] = {
            tid: PokerEngine(config.max_seats, lvl1.sb, lvl1.bb, lvl1.ante, ante_mode="bba")
            for tid in range(num_tables)
        }

        shuffled = list(entrants)
        self._rng.shuffle(shuffled)
        base_cnt, rem = divmod(config.num_players, num_tables)
        cursor = 0
        for tid in range(num_tables):
            for seat_idx in sorted(self._rng.sample(range(config.max_seats), base_cnt + (1 if tid < rem else 0))):
                self.tables[tid].seat_player(seat_idx, shuffled[cursor], config.starting_stack)
                cursor += 1

        self._status: TournamentStatus = "idle"
        self.round_number, self.total_rebuys = 0, 0
        self._player_rebuys: dict[str, int] = {pid: 0 for pid in entrants}
        self.eliminations: list[EliminationRecord] = []
        self.round_table_moves, self.table_moves = [], []
        self.round_hand_summaries: dict[int, PublicTableHandSummary] = {}
        self.hand_summaries_history: list[PublicTableHandSummary] = []
        self._omniscient_hand_summaries: list[dict[str, Any]] = []
        self.champion_id: str | None = None
        self.result: TournamentResult | None = None
        self.human_table_id: int | None = None
        self.human_seat: int | None = None
        self._round_tables_in_play: set[int] = set()
        self._round_captured_tables: set[int] = set()
        self._round_action_records: dict[int, list[dict[str, Any]]] = {}
        self._round_pre_hand_stacks: dict[str, tuple[int, int]] = {}
        self._settled_hand_snapshots: dict[
            int, tuple[int, int, dict[str, int], dict[tuple[int, str], int], dict[tuple[int, str], int]]
        ] = {}
        self._pending_human_bust: tuple[str, int, int] | None = None
        self._refresh_human_location()

    def _resolve_bot_policies(
        self, bot_policies: Mapping[str, AgentPolicy] | Sequence[AgentPolicy], human_id: str | None
    ) -> dict[str, AgentPolicy]:
        expected = self.config.num_players - (1 if human_id is not None else 0)
        if isinstance(bot_policies, Mapping):
            if len(bot_policies) != expected:
                raise ValueError(f"Expected {expected} bot policies, got {len(bot_policies)}")
            for pid, pol in bot_policies.items():
                if not isinstance(pid, str) or not pid.strip() or pid == human_id or not isinstance(pol, AgentPolicy):
                    raise ValueError(f"Invalid bot mapping entry ({pid!r}, {pol!r})")
            return dict(bot_policies)
        if isinstance(bot_policies, Sequence) and not isinstance(bot_policies, (str, bytes)):
            pool = list(bot_policies)
            if (expected > 0 and not (1 <= len(pool) <= expected)) or any(not isinstance(p, AgentPolicy) for p in pool):
                raise ValueError(f"Expected 1..{expected} AgentPolicy instances, got {len(pool)}")
            resolved, idx = {}, 0
            for slot in range(expected):
                while f"bot_{idx}" == human_id:
                    idx += 1
                resolved[f"bot_{idx}"] = pool[slot % len(pool)]
                idx += 1
            return resolved
        raise ValueError("bot_policies must be Mapping[str, AgentPolicy] or Sequence[AgentPolicy]")

    @property
    def status(self) -> TournamentStatus:
        return self._status

    @property
    def current_blind_level(self) -> BlindLevel:
        return self.schedule.level_for_round(max(1, self.round_number))

    @property
    def player_rebuys(self) -> dict[str, int]:
        return dict(self._player_rebuys)

    @property
    def prize_pool(self) -> PrizePool:
        return PrizePool(self.config.buy_in, self.config.num_players, self.total_rebuys)

    def get_standings(self) -> list[StandingEntry]:
        return compute_tournament_standings(
            self.champion_id, self.eliminations, self._player_rebuys,
            buy_in=self.config.buy_in, num_initial_players=self.config.num_players,
        )

    def _refresh_human_location(self) -> None:
        self.human_table_id, self.human_seat = None, None
        if self.human_player_id is not None:
            for tid in sorted(self.tables):
                for s in self.tables[tid].seats:
                    if s.occupied and s.player_id == self.human_player_id:
                        self.human_table_id, self.human_seat = tid, s.seat_idx
                        return

    def _record_action(self, tid: int, rec: ActionRecord, *, is_human: bool) -> None:
        disc = rec.discrete_action.name if rec.discrete_action is not None else None
        self._round_action_records[tid].append({
            "index": len(self._round_action_records[tid]), "seat": rec.seat,
            "player_id": self.tables[tid].seats[rec.seat].player_id, "is_human": is_human,
            "street": rec.street.name, "kind": rec.kind, "chip_delta": rec.chip_delta,
            "street_total": rec.street_total, "pot_after": rec.pot_after, "discrete_action": disc,
        })

    def _step_single_bot_on_table(self, tid: int) -> ActionRecord:
        eng = self.tables[tid]
        actor = eng.actor_seat
        if not eng.hand_in_progress or actor is None:
            raise RuntimeError(f"No active hand in progress on table {tid}")
        pid = eng.seats[actor].player_id
        if pid is None or pid == self.human_player_id:
            raise RuntimeError(f"Cannot step bot on human seat {actor} (table {tid})")
        rec = eng.step(self.bot_policies[pid].act(encode_obs_dict(eng, actor), rng=self._np_rng))
        self._record_action(tid, rec, is_human=False)
        return rec

    def _advance_table_bots(self, tid: int, *, stop_at_human: bool) -> None:
        eng = self.tables[tid]
        while eng.hand_in_progress and eng.actor_seat is not None:
            if stop_at_human and eng.seats[eng.actor_seat].player_id == self.human_player_id:
                break
            self._step_single_bot_on_table(tid)
        if not eng.hand_in_progress:
            self._capture_table_hand_summary(tid)

    def _capture_table_hand_summary(self, tid: int) -> None:
        if tid in self._round_captured_tables:
            return
        self._round_captured_tables.add(tid)
        eng = self.tables[tid]
        won_by_seat, uncalled_by_seat, contested_pot = _compute_settlement(eng)
        won_by_seat_pid: dict[tuple[int, str], int] = {}
        uncalled_by_seat_pid: dict[tuple[int, str], int] = {}
        uncalled_by_pid: dict[str, int] = {}
        for s in eng.seats:
            if s.in_hand and s.player_id is not None:
                key = (s.seat_idx, s.player_id)
                won_by_seat_pid[key] = won_by_seat.get(s.seat_idx, 0)
                unc = uncalled_by_seat.get(s.seat_idx, 0)
                uncalled_by_seat_pid[key] = unc
                if unc > 0:
                    uncalled_by_pid[s.player_id] = unc
        self._settled_hand_snapshots[tid] = (
            eng.hand_number,
            contested_pot,
            uncalled_by_pid,
            won_by_seat_pid,
            uncalled_by_seat_pid,
        )
        view = self.get_public_table_view(tid, viewer_player_id=None, reveal_all_cards=False)
        winners, seats_summary, showdown_cards, omni_cards = [], [], {}, {}

        for s_view in view["seats"]:
            if not s_view["occupied"] or s_view["player_id"] is None:
                continue
            pid, idx, hc = s_view["player_id"], s_view["seat_idx"], s_view["hole_cards"]
            pair = (hc[0], hc[1]) if hc is not None else None
            if s_view["in_hand"]:
                showdown_cards[pid] = pair
                if (s_view["won_amount"] or 0) > 0:
                    winners.append({
                        "seat_idx": idx, "player_id": pid,
                        "amount": s_view["won_amount"], "hand_category_label": s_view["hand_category_label"],
                    })
                raw_hc = eng.seats[idx].hole_cards
                if raw_hc is not None:
                    rc, rev = [card_to_str(raw_hc[0]), card_to_str(raw_hc[1])], pair is not None
                    omni_cards[idx] = {
                        "player_id": pid, "cards": rc, "observable": rev, "mucked": not rev,
                        "visibility": "Visible" if rev else "[Hidden]",
                        "display": f"[{rc[0]} {rc[1]}]" if rev else f"[{rc[0]} {rc[1]}] [Hidden]",
                    }
            seats_summary.append({
                "seat_idx": idx, "player_id": pid, "in_hand": s_view["in_hand"], "folded": s_view["folded"],
                "initial_stack": s_view["initial_hand_stack"], "ending_stack": s_view["stack"],
                "payout": s_view["payout"] or 0, "won_amount": s_view["won_amount"] or 0,
                "uncalled_return": s_view["uncalled_return"] or 0, "net_chips": s_view["net_chips"] or 0,
                "hole_cards": hc, "hand_category_label": s_view["hand_category_label"],
                "hole_cards_display": f"[{hc[0]} {hc[1]}]" if hc else ("[Hidden]" if s_view["in_hand"] else None),
            })

        pub = PublicTableHandSummary(
            self.round_number, tid, eng.hand_number, eng.street.name, eng.sb, eng.bb, eng.ante,
            eng.button_seat, eng.sb_seat, eng.bb_seat, tuple(view["board"]), eng.total_pot, contested_pot,
            tuple(view["action_history"]), tuple(winners), view["uncalled_returns"], showdown_cards, tuple(seats_summary),
        )
        self.round_hand_summaries[tid] = pub
        self.hand_summaries_history.append(pub)
        self._omniscient_hand_summaries.append({
            "round_number": self.round_number, "table_id": tid, "hand_number": eng.hand_number,
            "street": eng.street.name, "board": view["board"], "total_pot": eng.total_pot,
            "contested_pot": contested_pot, "payouts": dict(eng.payouts), "net_chips": dict(eng.net_chips),
            "rewards_bb": dict(eng.rewards_bb), "won_amounts": dict(won_by_seat),
            "uncalled_returns": dict(uncalled_by_seat), "hole_cards": omni_cards,
        })

    def _all_round_hands_finished(self) -> bool:
        return all(not self.tables[tid].hand_in_progress for tid in self._round_tables_in_play)

    def begin_round(self) -> None:
        """Start the next synchronized tournament round across all active tables."""
        if self._status not in ("idle", "round_complete"):
            raise RuntimeError(f"Cannot begin_round when tournament status is {self._status!r}")
        self.round_number += 1
        self.round_table_moves, self.round_hand_summaries = [], {}
        self._round_tables_in_play, self._round_captured_tables = set(), set()
        self._round_action_records, self._round_pre_hand_stacks = {}, {}

        lvl = self.schedule.level_for_round(self.round_number)
        for eng in self.tables.values():
            eng.set_blinds(lvl.sb, lvl.bb, lvl.ante, ante_mode="bba")
        for pol in {id(p): p for p in self.bot_policies.values()}.values():
            pol.reset()

        for tid in sorted(self.tables):
            eng = self.tables[tid]
            if sum(1 for s in eng.seats if s.occupied and s.stack > 0) < MIN_SEATS:
                continue
            self._round_tables_in_play.add(tid)
            self._round_action_records[tid] = []
            eng.start_hand(seed=self._rng.randrange(0, 2**31 - 1))
            for s in eng.seats:
                if s.in_hand and s.player_id is not None:
                    self._round_pre_hand_stacks[s.player_id] = (tid, s.initial_hand_stack)
            if not eng.hand_in_progress:
                self._capture_table_hand_summary(tid)

        self._refresh_human_location()
        self._status = "in_round"
        if self.auto_advance_bot_tables:
            for tid in sorted(self._round_tables_in_play):
                if tid != self.human_table_id:
                    self._advance_table_bots(tid, stop_at_human=False)
        if self.human_table_id in self._round_tables_in_play:
            self._advance_table_bots(self.human_table_id, stop_at_human=True)
        if self._all_round_hands_finished():
            self._process_end_of_round()

    def submit_human_action(self, action: RawAction | PokerAction | int) -> ActionRecord:
        """Apply a human action on the human's active table and advance subsequent turns."""
        if self._status != "in_round":
            raise RuntimeError(f"Cannot submit_human_action when status is {self._status!r}")
        if self.human_player_id is None or self.human_table_id is None or self.human_seat is None:
            raise RuntimeError("No active human player seated in this tournament")
        tid, eng = self.human_table_id, self.tables[self.human_table_id]
        if not eng.hand_in_progress or eng.actor_seat != self.human_seat:
            raise RuntimeError("It is not the human player's turn to act")
        rec = eng.step_raw(action) if isinstance(action, RawAction) else eng.step(action)
        self._record_action(tid, rec, is_human=True)
        self._advance_table_bots(tid, stop_at_human=True)
        if self._all_round_hands_finished():
            self._process_end_of_round()
        return rec

    def step_table_bot(self, table_id: int) -> bool:
        """Advance a single bot decision on ``table_id`` (Spectator mode)."""
        tid = _validate_int(table_id, "table_id")
        if tid not in self.tables:
            raise ValueError(f"Unknown table_id: {tid}")
        if self._status != "in_round":
            return False
        eng = self.tables[tid]
        if not eng.hand_in_progress or eng.actor_seat is None:
            return False
        if eng.seats[eng.actor_seat].player_id == self.human_player_id:
            raise RuntimeError("Cannot step bot on the human player's turn")
        self._step_single_bot_on_table(tid)
        if not eng.hand_in_progress:
            self._capture_table_hand_summary(tid)
            if self._all_round_hands_finished():
                self._process_end_of_round()
        return True

    def _execute_rebuy(self, player_id: str) -> None:
        self._player_rebuys[player_id] += 1
        self.total_rebuys += 1
        moves = seat_rebuy_player(
            self.tables, player_id, self.config.starting_stack, self.config.max_seats, self.round_number, self._rng
        )
        self.round_table_moves.extend(moves)
        self.table_moves.extend(moves)

    def _process_end_of_round(self) -> None:
        busted: list[tuple[str, int, int]] = []
        for tid in sorted(self.tables):
            eng = self.tables[tid]
            for s in eng.seats:
                if s.occupied and s.stack == 0 and s.player_id is not None:
                    pid = s.player_id
                    pre = self._round_pre_hand_stacks.get(pid, (tid, s.initial_hand_stack))[1]
                    eng.unseat_player(s.seat_idx)
                    busted.append((pid, tid, pre))

        self._refresh_human_location()
        solvent = sum(1 for e in self.tables.values() for s in e.seats if s.occupied and s.stack > 0)
        rebuy_open = self.schedule.is_rebuy_open(self.round_number) and (solvent >= 1)
        busted_human: tuple[str, int, int] | None = None

        for pid, tid, pre in busted:
            if pid == self.human_player_id:
                busted_human = (pid, tid, pre)
            elif (
                rebuy_open and self.config.allow_bot_rebuys
                and self._player_rebuys[pid] < self.config.max_rebuys_per_player
                and self._rng.random() < self.config.bot_rebuy_prob
            ):
                self._execute_rebuy(pid)
            else:
                self.eliminations.append(EliminationRecord(pid, self.round_number, tid, pre))

        if busted_human is not None:
            h_id, h_tid, h_pre = busted_human
            if rebuy_open and (self.config.human_unlimited_rebuys or self._player_rebuys[h_id] < self.config.max_rebuys_per_player):
                self._pending_human_bust, self._status = busted_human, "awaiting_human_rebuy"
                return
            self.eliminations.append(EliminationRecord(h_id, self.round_number, h_tid, h_pre))
        self._finalize_round()

    def accept_human_rebuy(self) -> list[TableMove]:
        if self._status != "awaiting_human_rebuy" or self._pending_human_bust is None:
            raise RuntimeError("No pending human re-buy to accept")
        h_id, self._pending_human_bust = self._pending_human_bust[0], None
        self._execute_rebuy(h_id)
        self._finalize_round()
        return list(self.round_table_moves)

    def decline_human_rebuy(self) -> None:
        if self._status != "awaiting_human_rebuy" or self._pending_human_bust is None:
            raise RuntimeError("No pending human re-buy to decline")
        h_id, h_tid, h_pre = self._pending_human_bust
        self._pending_human_bust = None
        self.eliminations.append(EliminationRecord(h_id, self.round_number, h_tid, h_pre))
        self._finalize_round()

    def _finalize_round(self) -> None:
        active = [s.player_id for tid in sorted(self.tables) for s in self.tables[tid].seats if s.occupied and s.stack > 0 and s.player_id]
        if len(active) == 1:
            self.champion_id, self._status = active[0], "completed"
            self._refresh_human_location()
            self.result = TournamentResult(
                self.champion_id, self.round_number, self.config.num_players, self.total_rebuys,
                dict(self._player_rebuys), self.prize_pool, tuple(self.get_standings()),
                tuple(self.eliminations), tuple(self.table_moves),
            )
            return
        moves = rebalance_tables(self.tables, self.config.max_seats, self.round_number, self._rng)
        self.round_table_moves.extend(moves)
        self.table_moves.extend(moves)
        self._refresh_human_location()
        self._status = "round_complete"

    def _drain_autorun_state(self, *, decline_pending_human_rebuy: bool) -> None:
        if self._status == "in_round":
            for tid in sorted(self._round_tables_in_play):
                self._advance_table_bots(tid, stop_at_human=True)
                if self.tables[tid].hand_in_progress:
                    raise RuntimeError("Cannot auto-run while human player has a pending action")
            if self._status == "in_round" and self._all_round_hands_finished():
                self._process_end_of_round()
        if self._status == "awaiting_human_rebuy":
            if not decline_pending_human_rebuy:
                raise RuntimeError("Tournament is awaiting human re-buy decision")
            self.decline_human_rebuy()

    def run_to_completion(self, max_rounds: int = 10_000, decline_pending_human_rebuy: bool = True) -> TournamentResult:
        limit = _validate_int(max_rounds, "max_rounds")
        if limit < 1:
            raise ValueError(f"max_rounds must be >= 1, got {limit}")
        self._drain_autorun_state(decline_pending_human_rebuy=decline_pending_human_rebuy)
        while self._status != "completed":
            if self.round_number >= limit:
                raise RuntimeError(f"Tournament did not complete within max_rounds={limit}")
            self.begin_round()
            self._drain_autorun_state(decline_pending_human_rebuy=decline_pending_human_rebuy)
        assert self.result is not None
        return self.result

    def get_public_table_view(
        self, table_id: int, viewer_player_id: str | None = None, reveal_all_cards: bool = False
    ) -> dict[str, Any]:
        """Return a strictly POMDP-filtered snapshot of ``table_id`` with zero seed fields."""
        tid = _validate_int(table_id, "table_id")
        if tid not in self.tables:
            raise ValueError(f"Unknown table_id: {tid}")
        _validate_bool(reveal_all_cards, "reveal_all_cards")
        eng, in_prog = self.tables[tid], self.tables[tid].hand_in_progress
        is_sd = (not in_prog) and (eng.street == Street.SHOWDOWN)
        cached = self._settled_hand_snapshots.get(tid) if not in_prog else None
        if cached is not None and cached[0] == eng.hand_number:
            _, contested_pot, cached_uncalled_by_pid, won_by_seat_pid, uncalled_by_seat_pid = cached
        else:
            won_by_seat, uncalled_by_seat, contested_pot = _compute_settlement(eng)
            won_by_seat_pid = {
                (s.seat_idx, s.player_id): won_by_seat[s.seat_idx]
                for s in eng.seats
                if s.in_hand and s.player_id is not None and s.seat_idx in won_by_seat
            }
            uncalled_by_seat_pid = {
                (s.seat_idx, s.player_id): uncalled_by_seat[s.seat_idx]
                for s in eng.seats
                if s.in_hand and s.player_id is not None and s.seat_idx in uncalled_by_seat
            }
            cached_uncalled_by_pid = (
                {
                    s.player_id: uncalled_by_seat[s.seat_idx]
                    for s in eng.seats
                    if s.in_hand and s.player_id is not None and uncalled_by_seat.get(s.seat_idx, 0) > 0
                }
                if not in_prog
                else {}
            )
        raw_pots = eng.live_pots() if (in_prog and eng.total_pot > 0) else eng.side_pots

        seats_out: list[dict[str, Any]] = []
        for s in eng.seats:
            is_viewer = viewer_player_id is not None and s.occupied and s.player_id == viewer_player_id
            sd_rev = is_sd and s.in_hand and not s.folded
            rev = bool(s.occupied and s.in_hand and s.hole_cards and (reveal_all_cards or is_viewer or sd_rev))
            hole = [card_to_str(s.hole_cards[0]), card_to_str(s.hole_cards[1])] if (rev and s.hole_cards) else None
            cat = _cat_label(eng.hand_scores[s.seat_idx]) if ((sd_rev or (reveal_all_cards and not in_prog)) and s.seat_idx in eng.hand_scores) else None
            done = not in_prog and s.in_hand
            seat_key = (s.seat_idx, s.player_id) if s.player_id is not None else None
            seats_out.append({
                "seat_idx": s.seat_idx, "occupied": s.occupied, "player_id": s.player_id,
                "is_human": s.occupied and s.player_id == self.human_player_id,
                "stack": s.stack, "initial_hand_stack": s.initial_hand_stack,
                "street_bet": s.street_bet, "total_committed": s.total_committed,
                "in_hand": s.in_hand, "folded": s.folded, "all_in": s.all_in,
                "is_button": s.seat_idx == eng.button_seat, "is_sb": s.seat_idx == eng.sb_seat,
                "is_bb": s.seat_idx == eng.bb_seat, "is_actor": in_prog and (s.seat_idx == eng.actor_seat),
                "hole_cards": hole, "cards_hidden": bool(s.occupied and s.in_hand and hole is None),
                "hand_category_label": cat, "payout": eng.payouts.get(s.seat_idx) if done else None,
                "won_amount": won_by_seat_pid.get(seat_key) if (done and seat_key is not None) else None,
                "uncalled_return": uncalled_by_seat_pid.get(seat_key) if (done and seat_key is not None) else None,
                "net_chips": eng.net_chips.get(s.seat_idx) if done else None,
            })

        legal_out: dict[str, Any] | None = None
        if in_prog and eng.actor_seat is not None and viewer_player_id is not None and eng.seats[eng.actor_seat].player_id == viewer_player_id:
            sp = eng.legal_actions()
            legal_out = {
                "actor_seat": sp.actor_seat, "cost_to_call": sp.cost_to_call, "call_delta": sp.call_delta,
                "can_fold": sp.can_fold, "can_raise_open": sp.can_raise_open, "min_raise_to": sp.min_raise_to,
                "max_raise_to": sp.max_raise_to, "action_mask": [bool(x) for x in sp.action_mask],
                "bucket_targets": {str(k): int(v) for k, v in sp.bucket_targets.items()},
            }

        uncalled_out = dict(cached_uncalled_by_pid) if not in_prog else {}
        return {
            "table_id": tid, "round_number": self.round_number, "hand_number": eng.hand_number,
            "hand_in_progress": in_prog, "hand_over": eng.hand_over, "street": eng.street.name,
            "sb": eng.sb, "bb": eng.bb, "ante": eng.ante, "ante_mode": eng.ante_mode,
            "button_seat": eng.button_seat, "sb_seat": eng.sb_seat, "bb_seat": eng.bb_seat,
            "actor_seat": eng.actor_seat, "board": [card_to_str(c) for c in eng.board],
            "total_pot": eng.total_pot, "contested_pot": contested_pot, "current_street_bet": eng.current_street_bet,
            "pots": [{"amount": p.amount, "eligible_seats": list(p.eligible_seats)} for p in raw_pots],
            "seats": seats_out, "legal_actions": legal_out,
            "action_history": [dict(a) for a in self._round_action_records.get(tid, ())],
            "uncalled_returns": uncalled_out,
        }


__all__ = [
    "TournamentStatus", "MAX_TOURNAMENT_PLAYERS", "TournamentConfig",
    "PublicTableHandSummary", "TournamentResult", "TournamentManager",
]
