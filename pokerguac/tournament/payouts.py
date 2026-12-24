"""Tournament prize pool ladders and TDA Rule 57B tie-breaking standings."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


# Standard basis-point ladders summing to 10_000 bps, keyed by max entrant count.
_BPS_LADDERS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (2, (10_000,)),
    (5, (6_500, 3_500)),
    (9, (5_000, 3_000, 2_000)),
    (18, (4_500, 2_700, 1_800, 1_000)),
    (27, (4_000, 2_500, 1_600, 1_100, 800)),
    (36, (3_600, 2_200, 1_500, 1_100, 900, 700)),
    (45, (3_400, 2_100, 1_400, 1_050, 850, 650, 550)),
    (54, (3_200, 2_000, 1_350, 1_000, 800, 650, 550, 450)),
    (72, (3_000, 1_900, 1_300, 950, 750, 600, 550, 500, 450)),
)
_LARGE_FIELD_LADDER: tuple[int, ...] = (
    2_800,
    1_800,
    1_250,
    900,
    725,
    600,
    500,
    425,
    375,
    325,
    150,
    150,
)


def _select_bps_ladder(num_players: int) -> tuple[int, ...]:
    if num_players <= 1:
        return (10_000,)
    for max_entrants, ladder in _BPS_LADDERS:
        if num_players <= max_entrants:
            return ladder
    return _LARGE_FIELD_LADDER


@dataclass(frozen=True)
class EliminationRecord:
    """Record of a player's permanent elimination from the tournament."""

    player_id: str
    round_number: int
    table_id: int
    initial_hand_stack: int

    def __post_init__(self) -> None:
        if not isinstance(self.player_id, str) or not self.player_id.strip():
            raise ValueError(f"player_id must be a non-empty string, got {self.player_id!r}")
        rn = _validate_int(self.round_number, "round_number")
        tid = _validate_int(self.table_id, "table_id")
        stk = _validate_int(self.initial_hand_stack, "initial_hand_stack")
        if rn < 1:
            raise ValueError(f"round_number must be >= 1, got {rn}")
        if tid < 0:
            raise ValueError(f"table_id must be >= 0, got {tid}")
        if stk < 0:
            raise ValueError(f"initial_hand_stack must be >= 0, got {stk}")


@dataclass(frozen=True)
class StandingEntry:
    """Final or partial standing entry for a single tournament player."""

    player_id: str
    place: int
    place_end: int
    tied: bool
    payout: int
    buy_ins: int
    net_profit: int
    eliminated_round: int | None
    eliminated_table_id: int | None


@dataclass(frozen=True)
class PrizePool:
    """Exact integer tournament prize pool and basis-point payout calculator."""

    buy_in: int
    num_initial_players: int
    total_rebuys: int = 0

    def __post_init__(self) -> None:
        bi = _validate_int(self.buy_in, "buy_in")
        np_int = _validate_int(self.num_initial_players, "num_initial_players")
        rb = _validate_int(self.total_rebuys, "total_rebuys")
        if bi < 0:
            raise ValueError(f"buy_in must be >= 0, got {bi}")
        if np_int < 1:
            raise ValueError(f"num_initial_players must be >= 1, got {np_int}")
        if rb < 0:
            raise ValueError(f"total_rebuys must be >= 0, got {rb}")

    @property
    def total_entries(self) -> int:
        return self.num_initial_players + self.total_rebuys

    @property
    def total_prize_pool(self) -> int:
        return self.buy_in * self.total_entries

    def place_payouts(self) -> list[int]:
        """Compute exact integer payouts per paid finishing place."""
        pool = self.total_prize_pool
        ladder = _select_bps_ladder(self.num_initial_players)
        payouts = [(pool * bp) // 10_000 for bp in ladder]
        remainder = pool - sum(payouts)
        if payouts:
            payouts[0] += remainder
        return payouts


def compute_tournament_standings(
    champion_id: str | None,
    eliminations: Sequence[EliminationRecord],
    player_rebuys: Mapping[str, int],
    buy_in: int = 100,
    num_initial_players: int | None = None,
) -> list[StandingEntry]:
    """Compute tournament standings with TDA Rule 57B multi-table tie-breaking."""
    buy_in_int = _validate_int(buy_in, "buy_in")
    if buy_in_int < 0:
        raise ValueError(f"buy_in must be >= 0, got {buy_in_int}")

    if champion_id is not None and (
        not isinstance(champion_id, str) or not champion_id.strip()
    ):
        raise ValueError(f"champion_id must be non-empty str or None, got {champion_id!r}")

    seen_players: set[str] = set()
    if champion_id is not None:
        seen_players.add(champion_id)

    for rec in eliminations:
        if rec.player_id in seen_players:
            raise ValueError(f"Duplicate player_id {rec.player_id!r} in standings inputs")
        seen_players.add(rec.player_id)

    total_rebuys = 0
    validated_rebuys: dict[str, int] = {}
    for pid, count in player_rebuys.items():
        cnt = _validate_int(count, f"player_rebuys[{pid!r}]")
        if cnt < 0:
            raise ValueError(f"Rebuy count for {pid!r} must be >= 0, got {cnt}")
        validated_rebuys[pid] = cnt
        total_rebuys += cnt

    min_players = len(eliminations) + (1 if champion_id is not None else 0)
    if num_initial_players is None:
        resolved_players = min_players
    else:
        resolved_players = _validate_int(num_initial_players, "num_initial_players")
        if resolved_players < min_players:
            raise ValueError(
                f"num_initial_players ({resolved_players}) < observed players ({min_players})"
            )

    if resolved_players == 0:
        return []

    prize_pool = PrizePool(
        buy_in=buy_in_int,
        num_initial_players=resolved_players,
        total_rebuys=total_rebuys,
    )
    place_payouts = prize_pool.place_payouts()

    standings: list[StandingEntry] = []

    if champion_id is not None:
        champ_payout = place_payouts[0] if place_payouts else 0
        champ_buy_ins = 1 + validated_rebuys.get(champion_id, 0)
        standings.append(
            StandingEntry(
                player_id=champion_id,
                place=1,
                place_end=1,
                tied=False,
                payout=champ_payout,
                buy_ins=champ_buy_ins,
                net_profit=champ_payout - champ_buy_ins * buy_in_int,
                eliminated_round=None,
                eliminated_table_id=None,
            )
        )

    next_place = (resolved_players - len(eliminations)) + 1

    # Group eliminations by round_number descending (later bust = better place).
    by_round: dict[int, list[EliminationRecord]] = defaultdict(list)
    for rec in eliminations:
        by_round[rec.round_number].append(rec)

    for round_num in sorted(by_round.keys(), reverse=True):
        by_table: dict[int, list[EliminationRecord]] = defaultdict(list)
        for rec in by_round[round_num]:
            by_table[rec.table_id].append(rec)

        # TDA Rule 57B: assign local_rank within each table from distinct stacks desc.
        by_local_rank: dict[int, list[EliminationRecord]] = defaultdict(list)
        for table_recs in by_table.values():
            distinct_stacks = sorted(
                {rec.initial_hand_stack for rec in table_recs},
                reverse=True,
            )
            stack_to_rank = {stk: rank for rank, stk in enumerate(distinct_stacks)}
            for rec in table_recs:
                by_local_rank[stack_to_rank[rec.initial_hand_stack]].append(rec)

        for local_rank in sorted(by_local_rank.keys()):
            group = sorted(by_local_rank[local_rank], key=lambda r: r.player_id)
            m = len(group)
            place_start = next_place
            place_end = next_place + m - 1
            tied = m > 1

            combined_prize = sum(
                place_payouts[idx]
                for idx in range(place_start - 1, place_end)
                if idx < len(place_payouts)
            )
            base_share = combined_prize // m
            odd = combined_prize % m

            for offset, rec in enumerate(group):
                award = base_share + (1 if offset < odd else 0)
                buy_ins = 1 + validated_rebuys.get(rec.player_id, 0)
                standings.append(
                    StandingEntry(
                        player_id=rec.player_id,
                        place=place_start,
                        place_end=place_end,
                        tied=tied,
                        payout=award,
                        buy_ins=buy_ins,
                        net_profit=award - buy_ins * buy_in_int,
                        eliminated_round=rec.round_number,
                        eliminated_table_id=rec.table_id,
                    )
                )

            next_place = place_end + 1

    return standings


__all__ = [
    "EliminationRecord",
    "StandingEntry",
    "PrizePool",
    "compute_tournament_standings",
]
