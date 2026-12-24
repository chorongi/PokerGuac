"""Multi-table tournament balancing, table breaking, and re-buy seating."""

from __future__ import annotations

import random
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from numbers import Integral

from pokerguac.core import MIN_SEATS, PokerEngine


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class TableMove:
    """Audit record of a player seat assignment or inter-table transfer."""

    round_number: int
    player_id: str
    from_table_id: int
    from_seat: int
    to_table_id: int
    to_seat: int
    stack: int
    reason: str


def _occupied_seats(engine: PokerEngine) -> list[int]:
    return [s.seat_idx for s in engine.seats if s.occupied]


def _open_seats(engine: PokerEngine, max_seats: int) -> list[int]:
    cap = min(max_seats, engine.max_seats)
    return [s.seat_idx for s in engine.seats[:cap] if not s.occupied]


def _active_table_ids(tables: Mapping[int, PokerEngine]) -> list[int]:
    return sorted(tid for tid, eng in tables.items() if any(s.occupied for s in eng.seats))


def rebalance_tables(
    tables: Mapping[int, PokerEngine],
    max_seats: int,
    round_number: int,
    rng: random.Random,
) -> list[TableMove]:
    """Break excess tables (highest table_id first) and enforce +-1 seat balance."""
    cap = _validate_int(max_seats, "max_seats")
    rn = _validate_int(round_number, "round_number")
    if cap < MIN_SEATS:
        raise ValueError(f"max_seats must be >= {MIN_SEATS}, got {cap}")
    if rn < 1:
        raise ValueError(f"round_number must be >= 1, got {rn}")

    moves: list[TableMove] = []

    # 1. Break highest active table_id while remaining tables can hold all players.
    while True:
        active_tids = _active_table_ids(tables)
        if len(active_tids) <= 1:
            break
        counts = {tid: len(_occupied_seats(tables[tid])) for tid in active_tids}
        total_players = sum(counts.values())
        max_capacity = (len(active_tids) - 1) * cap
        if total_players > max_capacity:
            break

        break_tid = max(active_tids)
        break_eng = tables[break_tid]
        surviving = [tid for tid in active_tids if tid != break_tid]

        for from_seat in _occupied_seats(break_eng):
            player_id = break_eng.seats[from_seat].player_id
            assert player_id is not None
            candidates = [tid for tid in surviving if _open_seats(tables[tid], cap)]
            if not candidates:
                raise RuntimeError(
                    f"No open seats on surviving tables while breaking table {break_tid}"
                )
            dest_tid = min(candidates, key=lambda tid: (counts[tid], tid))
            dest_eng = tables[dest_tid]
            to_seat = rng.choice(_open_seats(dest_eng, cap))
            stack = break_eng.unseat_player(from_seat)
            dest_eng.seat_player(to_seat, player_id, stack)
            counts[dest_tid] += 1
            moves.append(
                TableMove(
                    round_number=rn,
                    player_id=player_id,
                    from_table_id=break_tid,
                    from_seat=from_seat,
                    to_table_id=dest_tid,
                    to_seat=to_seat,
                    stack=stack,
                    reason="table_break",
                )
            )

    # 2. Enforce +-1 player balance across all active tables.
    while True:
        active_tids = _active_table_ids(tables)
        if len(active_tids) <= 1:
            break
        counts = {tid: len(_occupied_seats(tables[tid])) for tid in active_tids}
        if max(counts.values()) - min(counts.values()) <= 1:
            break

        donor_tid = max(active_tids, key=lambda tid: (counts[tid], tid))
        dest_tid = min(active_tids, key=lambda tid: (counts[tid], tid))
        donor_eng = tables[donor_tid]
        dest_eng = tables[dest_tid]

        from_seat = rng.choice(_occupied_seats(donor_eng))
        player_id = donor_eng.seats[from_seat].player_id
        assert player_id is not None
        to_seat = rng.choice(_open_seats(dest_eng, cap))
        stack = donor_eng.unseat_player(from_seat)
        dest_eng.seat_player(to_seat, player_id, stack)
        moves.append(
            TableMove(
                round_number=rn,
                player_id=player_id,
                from_table_id=donor_tid,
                from_seat=from_seat,
                to_table_id=dest_tid,
                to_seat=to_seat,
                stack=stack,
                reason="rebalance",
            )
        )

    return moves


def seat_rebuy_player(
    tables: Mapping[int, PokerEngine],
    player_id: str,
    stack: int,
    max_seats: int,
    round_number: int,
    rng: random.Random,
) -> list[TableMove]:
    """Seat a re-buying player onto the shortest active table or a spare table, then rebalance."""
    cap = _validate_int(max_seats, "max_seats")
    rn = _validate_int(round_number, "round_number")
    stk = _validate_int(stack, "stack")
    if cap < MIN_SEATS:
        raise ValueError(f"max_seats must be >= {MIN_SEATS}, got {cap}")
    if rn < 1:
        raise ValueError(f"round_number must be >= 1, got {rn}")
    if stk <= 0:
        raise ValueError(f"stack must be > 0, got {stk}")
    if not isinstance(player_id, str) or not player_id.strip():
        raise ValueError(f"player_id must be a non-empty string, got {player_id!r}")

    for tid, eng in tables.items():
        for seat in eng.seats:
            if seat.occupied and seat.player_id == player_id:
                raise ValueError(
                    f"player_id {player_id!r} is already seated at table {tid} seat {seat.seat_idx}"
                )

    active_tids = _active_table_ids(tables)
    open_active = [tid for tid in active_tids if _open_seats(tables[tid], cap)]

    if open_active:
        dest_tid = min(
            open_active,
            key=lambda tid: (len(_occupied_seats(tables[tid])), tid),
        )
    else:
        spare_tids = sorted(
            tid for tid in tables if tid not in active_tids and _open_seats(tables[tid], cap)
        )
        if spare_tids:
            dest_tid = spare_tids[0]
        elif isinstance(tables, MutableMapping):
            dest_tid = max(tables.keys(), default=-1) + 1
            template = next(iter(tables.values()), None)
            if template is not None:
                tables[dest_tid] = PokerEngine(
                    max_seats=cap,
                    sb=template.sb,
                    bb=template.bb,
                    ante=template.ante,
                    ante_mode=template.ante_mode,
                )
            else:
                tables[dest_tid] = PokerEngine(max_seats=cap)
        else:
            raise RuntimeError("All tables are full and no spare table is available")

    dest_eng = tables[dest_tid]
    to_seat = rng.choice(_open_seats(dest_eng, cap))
    dest_eng.seat_player(to_seat, player_id, stk)

    moves: list[TableMove] = [
        TableMove(
            round_number=rn,
            player_id=player_id,
            from_table_id=-1,
            from_seat=-1,
            to_table_id=dest_tid,
            to_seat=to_seat,
            stack=stk,
            reason="rebuy",
        )
    ]
    moves.extend(rebalance_tables(tables, cap, rn, rng))
    return moves


__all__ = [
    "TableMove",
    "rebalance_tables",
    "seat_rebuy_player",
]
