"""Comprehensive tests for Phase 5 multi-table NLHE BBA tournaments."""

from __future__ import annotations

from dataclasses import asdict
import random
from typing import Any

import pytest

from pokerguac.agents.cli import main as cli_main
from pokerguac.agents.heuristics import make_heuristic_agent
from pokerguac.core.engine import PokerEngine
from pokerguac.core.state import PokerAction
from pokerguac.eval.invariants import (
    verify_action_mask,
    verify_card_disjointness,
    verify_hand_conservation,
)
from pokerguac.tournament import (
    BlindLevel,
    BlindSchedule,
    EliminationRecord,
    PrizePool,
    TournamentConfig,
    TournamentManager,
    compute_tournament_standings,
    default_tournament_schedule,
    seat_rebuy_player,
)


def _assert_no_seed_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert "seed" not in str(k).lower(), f"Forbidden seed key {k!r} at {path}"
            _assert_no_seed_keys(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_seed_keys(item, f"{path}[{idx}]")


def _active_counts(mgr: TournamentManager) -> dict[int, int]:
    return {
        tid: sum(1 for s in eng.seats if s.occupied)
        for tid, eng in sorted(mgr.tables.items())
        if any(s.occupied for s in eng.seats)
    }


def _total_chips(mgr: TournamentManager) -> int:
    return sum(s.stack for eng in mgr.tables.values() for s in eng.seats if s.occupied)


def _play_human_action(mgr: TournamentManager, action: PokerAction) -> None:
    tid, seat = mgr.human_table_id, mgr.human_seat
    assert tid is not None and seat is not None
    spec = mgr.tables[tid].legal_actions()
    chosen = action if spec.action_mask[int(action)] else PokerAction.CHECK_CALL
    mgr.submit_human_action(chosen)


def test_blind_schedule_escalation_and_rebuy_window() -> None:
    sched = default_tournament_schedule(starting_stack=10_000, hands_per_level=4)
    assert sched.level_for_round(1) == BlindLevel(1, 50, 100, 0)
    assert sched.level_for_round(4) == BlindLevel(1, 50, 100, 0)
    assert sched.level_for_round(5) == BlindLevel(2, 75, 150, 150)
    assert sched.level_for_round(9) == BlindLevel(3, 100, 200, 200)
    assert sched.hands_remaining_in_level(1) == 4
    assert sched.hands_remaining_in_level(4) == 1
    assert sched.hands_remaining_in_level(5) == 4
    assert sched.level_for_round(500) == sched.levels[-1]

    # Automatic 10-20 BB rebuy_max_level selection across starting stacks.
    for stack in (1_000, 10_000, 20_000, 50_000):
        auto = default_tournament_schedule(starting_stack=stack, hands_per_level=10)
        cutoff_bb = auto.levels[auto.rebuy_max_level - 1].bb
        assert 10.0 <= (stack / cutoff_bb) <= 20.0

    # Disabled re-buy window when rebuy_max_level=0.
    freezeout = default_tournament_schedule(starting_stack=10_000, rebuy_max_level=0)
    assert freezeout.rebuy_max_level == 0
    assert not freezeout.is_rebuy_open(1)
    assert not freezeout.is_rebuy_open(10)


@pytest.mark.parametrize("num_players", [12, 18, 27, 45, 72])
@pytest.mark.parametrize("total_rebuys", [0, 5, 19])
def test_prize_pool_exact_integer_conservation(num_players: int, total_rebuys: int) -> None:
    pool = PrizePool(buy_in=100, num_initial_players=num_players, total_rebuys=total_rebuys)
    payouts = pool.place_payouts()
    assert all(type(p) is int and p > 0 for p in payouts)
    assert sum(payouts) == pool.total_prize_pool == 100 * (num_players + total_rebuys)


def test_tda_rule_57b_tie_breaking_and_mixed_round() -> None:
    # 1. Same table, same round, different initial_hand_stack -> larger finishes strictly higher.
    st_diff = compute_tournament_standings(
        champion_id="p0",
        eliminations=[
            EliminationRecord("p1", round_number=3, table_id=0, initial_hand_stack=6_000),
            EliminationRecord("p2", round_number=3, table_id=0, initial_hand_stack=2_000),
        ],
        player_rebuys={},
        buy_in=100,
    )
    by_id = {e.player_id: e for e in st_diff}
    assert (by_id["p1"].place, by_id["p1"].tied) == (2, False)
    assert (by_id["p2"].place, by_id["p2"].tied) == (3, False)
    assert by_id["p1"].payout > by_id["p2"].payout
    assert sum(e.payout for e in st_diff) == 300

    # 2. Same table, same round, equal initial_hand_stack -> tie & split combined payout.
    st_same_tie = compute_tournament_standings(
        champion_id="p0",
        eliminations=[
            EliminationRecord("p1", round_number=3, table_id=0, initial_hand_stack=4_000),
            EliminationRecord("p2", round_number=3, table_id=0, initial_hand_stack=4_000),
        ],
        player_rebuys={},
        buy_in=200,
    )
    by_id = {e.player_id: e for e in st_same_tie}
    assert (by_id["p1"].place, by_id["p1"].place_end, by_id["p1"].tied) == (2, 3, True)
    assert (by_id["p2"].place, by_id["p2"].place_end, by_id["p2"].tied) == (2, 3, True)
    assert by_id["p1"].payout == by_id["p2"].payout == 105
    assert sum(e.payout for e in st_same_tie) == 600

    # 3. Different tables, same round, different stacks (1,200 vs 8,500) -> TIE (TDA Rule 57B).
    # Use 6-player field (buy_in=100 -> pool=600, top 3 paid: 300, 180, 120; 2nd+3rd = 300 -> 150 each).
    st_cross = compute_tournament_standings(
        champion_id="p0",
        eliminations=[
            EliminationRecord("p1", round_number=5, table_id=0, initial_hand_stack=1_200),
            EliminationRecord("p2", round_number=5, table_id=1, initial_hand_stack=8_500),
            EliminationRecord("p3", round_number=3, table_id=0, initial_hand_stack=3_000),
            EliminationRecord("p4", round_number=2, table_id=1, initial_hand_stack=5_000),
            EliminationRecord("p5", round_number=1, table_id=0, initial_hand_stack=9_000),
        ],
        player_rebuys={},
        buy_in=100,
    )
    by_id = {e.player_id: e for e in st_cross}
    assert (by_id["p1"].place, by_id["p1"].place_end, by_id["p1"].tied) == (2, 3, True)
    assert (by_id["p2"].place, by_id["p2"].place_end, by_id["p2"].tied) == (2, 3, True)
    assert by_id["p1"].payout == by_id["p2"].payout == 150
    assert sum(e.payout for e in st_cross) == 600

    # 4. Mixed 3-player round: Table 0 busts 4,000 & 1,500; Table 1 busts 9,000.
    # Table 0 (4,000) ties Table 1 (9,000) for 2nd-3rd ahead of Table 0 (1,500) in 4th.
    st_mixed = compute_tournament_standings(
        champion_id="champ",
        eliminations=[
            EliminationRecord("t0_hi", round_number=6, table_id=0, initial_hand_stack=4_000),
            EliminationRecord("t0_lo", round_number=6, table_id=0, initial_hand_stack=1_500),
            EliminationRecord("t1_hi", round_number=6, table_id=1, initial_hand_stack=9_000),
            EliminationRecord("early1", round_number=2, table_id=0, initial_hand_stack=5_000),
            EliminationRecord("early2", round_number=1, table_id=1, initial_hand_stack=7_000),
        ],
        player_rebuys={"t0_hi": 1},
        buy_in=100,
    )
    by_id = {e.player_id: e for e in st_mixed}
    assert (by_id["t0_hi"].place, by_id["t0_hi"].place_end, by_id["t0_hi"].tied) == (2, 3, True)
    assert (by_id["t1_hi"].place, by_id["t1_hi"].place_end, by_id["t1_hi"].tied) == (2, 3, True)
    assert (by_id["t0_lo"].place, by_id["t0_lo"].place_end, by_id["t0_lo"].tied) == (4, 4, False)
    assert sum(e.payout for e in st_mixed) == 700  # 6 entrants + 1 rebuy * 100


@pytest.mark.parametrize("num_players", [12, 27, 72])
def test_table_balancer_and_multi_table_invariants(num_players: int) -> None:
    cfg = TournamentConfig(
        num_players=num_players,
        max_seats=9,
        starting_stack=1_200,
        hands_per_level=3,
        max_rebuys_per_player=1,
        allow_bot_rebuys=True,
    )
    bots = [make_heuristic_agent("lag"), make_heuristic_agent("random")]
    mgr = TournamentManager(config=cfg, bot_policies=bots, seed=100 + num_players)
    saw_final_table = False

    while mgr.status != "completed":
        mgr.begin_round()
        counts = _active_counts(mgr)
        assert counts
        assert max(counts.values()) - min(counts.values()) <= 1
        if len(counts) > 1:
            assert sum(counts.values()) > (len(counts) - 1) * 9
        else:
            assert list(counts.keys()) == [0]
            saw_final_table = True
        assert _total_chips(mgr) == (num_players + mgr.total_rebuys) * cfg.starting_stack

    assert saw_final_table
    assert mgr.result is not None
    assert sum(e.payout for e in mgr.result.standings) == mgr.result.prize_pool.total_prize_pool


def test_rebuy_state_machine_bots_and_cutoff() -> None:
    bots = [make_heuristic_agent("lag"), make_heuristic_agent("random")]

    # Disabled bot rebuys -> 0 rebuys.
    mgr_no = TournamentManager(
        TournamentConfig(num_players=6, max_seats=6, starting_stack=500, hands_per_level=2, allow_bot_rebuys=False),
        bot_policies=bots,
        seed=11,
    )
    res_no = mgr_no.run_to_completion()
    assert res_no.total_rebuys == 0
    assert all(cnt == 0 for cnt in res_no.player_rebuys.values())

    # Enabled bot rebuys -> strict cap at max_rebuys_per_player=2.
    mgr_yes = TournamentManager(
        TournamentConfig(
            num_players=6, max_seats=6, starting_stack=400, hands_per_level=4,
            rebuy_max_level=6, max_rebuys_per_player=2, allow_bot_rebuys=True,
        ),
        bot_policies=bots,
        seed=22,
    )
    res_yes = mgr_yes.run_to_completion()
    assert res_yes.total_rebuys > 0
    assert all(cnt <= 2 for cnt in res_yes.player_rebuys.values())

    # Re-buy when surviving active table is full (9/9) cleanly re-activates Table 1 and balances 5+5.
    tables = {
        0: PokerEngine(max_seats=9, sb=50, bb=100, ante=0, ante_mode="bba"),
        1: PokerEngine(max_seats=9, sb=50, bb=100, ante=0, ante_mode="bba"),
    }
    for s in range(9):
        tables[0].seat_player(s, f"p{s}", 10_000)
    moves = seat_rebuy_player(tables, "p9", 10_000, max_seats=9, round_number=2, rng=random.Random(5))
    c0 = sum(1 for s in tables[0].seats if s.occupied)
    c1 = sum(1 for s in tables[1].seats if s.occupied)
    assert (c0, c1) == (5, 5)
    assert any(m.reason == "rebuy" and m.to_table_id == 1 for m in moves)
    assert any(m.reason == "rebalance" and m.from_table_id == 0 and m.to_table_id == 1 for m in moves)


def test_human_rebuy_accept_decline_unlimited_and_cutoff() -> None:
    bots = [make_heuristic_agent("lag") for _ in range(5)]
    # Case A: human_unlimited_rebuys=True allows >2 human re-buys while bots stay capped at 2.
    cfg = TournamentConfig(
        num_players=6, max_seats=6, starting_stack=200, hands_per_level=20,
        rebuy_max_level=6, max_rebuys_per_player=2, allow_bot_rebuys=True,
        human_unlimited_rebuys=True,
    )
    mgr = TournamentManager(cfg, bot_policies=bots, human_player_id="hero", seed=77)
    rebuy_accepts = 0
    for _ in range(60):
        if mgr.status == "completed":
            break
        if mgr.status in ("idle", "round_complete"):
            mgr.begin_round()
        while mgr.status == "in_round":
            _play_human_action(mgr, PokerAction.ALL_IN)
        if mgr.status == "awaiting_human_rebuy":
            if rebuy_accepts < 3:
                moves = mgr.accept_human_rebuy()
                rebuy_accepts += 1
                assert any(m.player_id == "hero" and m.reason == "rebuy" for m in moves)
                assert mgr.status == "round_complete"
                assert mgr.tables[mgr.human_table_id].seats[mgr.human_seat].stack == 200  # type: ignore[index]
            else:
                mgr.decline_human_rebuy()
                assert mgr.human_table_id is None and mgr.human_seat is None
                assert any(e.player_id == "hero" for e in mgr.eliminations)
                break
    assert rebuy_accepts == 3
    assert mgr.player_rebuys["hero"] == 3
    res = mgr.run_to_completion()
    assert all(cnt <= 2 for pid, cnt in res.player_rebuys.items() if pid != "hero")

    # Case B: Re-buys strictly closed once level > rebuy_max_level.
    cfg_closed = TournamentConfig(
        num_players=4, max_seats=4, starting_stack=250, hands_per_level=1,
        rebuy_max_level=1, max_rebuys_per_player=2, allow_bot_rebuys=True,
    )
    mgr_closed = TournamentManager(cfg_closed, bot_policies=bots[:3], human_player_id="hero", seed=88)
    mgr_closed.begin_round()
    while mgr_closed.status == "in_round":
        _play_human_action(mgr_closed, PokerAction.CHECK_CALL)
    if mgr_closed.status == "awaiting_human_rebuy":
        mgr_closed.accept_human_rebuy()
    if mgr_closed.status == "round_complete":
        mgr_closed.begin_round()  # Round 2 -> Level 2 (> rebuy_max_level=1)
        while mgr_closed.status == "in_round":
            _play_human_action(mgr_closed, PokerAction.ALL_IN)
        assert mgr_closed.status != "awaiting_human_rebuy"


def test_headsup_rebuy_and_post_unseat_public_view_settlement() -> None:
    # (a.1) Heads-up (num_players=2) bot runner-up bust during level <= rebuy_max_level continues play.
    sched_bot = BlindSchedule(
        levels=(BlindLevel(1, 50, 100, 0), BlindLevel(2, 100, 200, 0)),
        hands_per_level=20,
        starting_stack=200,
        rebuy_max_level=1,
    )
    cfg_bot = TournamentConfig(
        num_players=2,
        max_seats=2,
        starting_stack=200,
        schedule=sched_bot,
        max_rebuys_per_player=1,
        allow_bot_rebuys=True,
    )
    mgr_bot = TournamentManager(
        cfg_bot,
        bot_policies=[make_heuristic_agent("lag"), make_heuristic_agent("calling_station")],
        seed=5,
    )
    saw_bot_rebuy = False
    for _ in range(30):
        if mgr_bot.status == "completed":
            break
        mgr_bot.begin_round()
        if mgr_bot.total_rebuys > 0 and mgr_bot.status == "round_complete":
            saw_bot_rebuy = True
            assert mgr_bot.current_blind_level.level <= 1
            assert sum(1 for s in mgr_bot.tables[0].seats if s.occupied and s.stack > 0) == 2
            break
    assert saw_bot_rebuy
    res_bot = mgr_bot.run_to_completion()
    assert mgr_bot.status == "completed"
    assert res_bot.total_rebuys == 1
    assert len(res_bot.eliminations) == 1

    # (a.2) & (b) Heads-up human bust during level <= rebuy_max_level enters awaiting_human_rebuy
    # before completed, and post-unseat get_public_table_view(0) preserves settlement snapshot.
    sched_hu = BlindSchedule(
        levels=(BlindLevel(1, 50, 100, 0), BlindLevel(2, 100, 200, 0)),
        hands_per_level=20,
        starting_stack=200,
        rebuy_max_level=1,
    )
    cfg_hu = TournamentConfig(
        num_players=2,
        max_seats=2,
        starting_stack=200,
        schedule=sched_hu,
        max_rebuys_per_player=1,
        allow_bot_rebuys=False,
    )
    mgr = TournamentManager(
        cfg_hu,
        bot_policies=[make_heuristic_agent("lag")],
        human_player_id="hero",
        seed=3,
    )
    while mgr.status in ("idle", "round_complete"):
        mgr.begin_round()
        while mgr.status == "in_round":
            act = PokerAction.FOLD if mgr.round_number == 1 else PokerAction.CHECK_CALL
            _play_human_action(mgr, act)

    assert mgr.current_blind_level.level <= 1
    assert mgr.status == "awaiting_human_rebuy"
    assert mgr.champion_id is None
    assert sum(1 for s in mgr.tables[0].seats if s.occupied) == 1

    pub = mgr.round_hand_summaries[0]
    assert pub.contested_pot == 300
    assert pub.uncalled_returns == {"bot_0": 100}
    view = mgr.get_public_table_view(0)
    assert view["contested_pot"] == pub.contested_pot == 300
    assert view["uncalled_returns"] == pub.uncalled_returns == {"bot_0": 100}
    pub_by_pid = {s["player_id"]: s for s in pub.seats}
    view_survivor = next(s for s in view["seats"] if s["occupied"])
    assert view_survivor["player_id"] == "bot_0"
    assert view_survivor["won_amount"] == pub_by_pid["bot_0"]["won_amount"] == 300
    assert view_survivor["uncalled_return"] == pub_by_pid["bot_0"]["uncalled_return"] == 100

    # Accept human re-buy -> tournament resumes in round_complete, then completes after re-buy cap.
    moves = mgr.accept_human_rebuy()
    assert mgr.status == "round_complete"
    assert any(m.player_id == "hero" and m.reason == "rebuy" for m in moves)
    assert sum(1 for s in mgr.tables[0].seats if s.occupied and s.stack > 0) == 2

    while mgr.status != "completed":
        if mgr.status in ("idle", "round_complete"):
            mgr.begin_round()
        while mgr.status == "in_round":
            _play_human_action(mgr, PokerAction.ALL_IN)
    res_hu = mgr.result
    assert res_hu is not None
    assert mgr.status == "completed"
    assert res_hu.total_rebuys == 1
    assert sum(1 for s in mgr.tables[0].seats if s.occupied) == 1
    final_pub = mgr.round_hand_summaries[0]
    final_view = mgr.get_public_table_view(0)
    assert final_view["contested_pot"] == final_pub.contested_pot
    assert final_view["uncalled_returns"] == final_pub.uncalled_returns
    final_pub_by_pid = {s["player_id"]: s for s in final_pub.seats}
    final_survivor = next(s for s in final_view["seats"] if s["occupied"])
    assert final_survivor["won_amount"] == final_pub_by_pid[final_survivor["player_id"]]["won_amount"]
    assert final_survivor["uncalled_return"] == final_pub_by_pid[final_survivor["player_id"]]["uncalled_return"]


def test_interactive_human_tracking_post_bust_and_pomdp_anti_leak() -> None:
    cfg = TournamentConfig(
        num_players=12, max_seats=6, starting_stack=500, hands_per_level=3,
        rebuy_max_level=0, allow_bot_rebuys=False,
    )
    bots = [make_heuristic_agent("tag"), make_heuristic_agent("lag")]
    mgr = TournamentManager(
        cfg, bot_policies=bots, human_player_id="hero", seed=303, auto_advance_bot_tables=False
    )

    saw_human_move = False
    while mgr.status != "completed":
        mgr.begin_round()
        if mgr.human_table_id is None:
            break
        # Verify POMDP cross-table public view while hands are in progress.
        for tid in sorted(mgr.tables):
            eng = mgr.tables[tid]
            if not eng.hand_in_progress:
                continue
            view = mgr.get_public_table_view(tid, viewer_player_id="hero", reveal_all_cards=False)
            _assert_no_seed_keys(view, f"view_t{tid}")
            for sv in view["seats"]:
                if not sv["occupied"] or not sv["in_hand"]:
                    continue
                if tid == mgr.human_table_id and sv["player_id"] == "hero":
                    assert sv["hole_cards"] is not None
                    assert sv["cards_hidden"] is False
                else:
                    assert sv["hole_cards"] is None
                    assert sv["cards_hidden"] is True

        # Step bot-only tables manually, and play human table interactively.
        while mgr.status == "in_round":
            htid = mgr.human_table_id
            if htid is not None and mgr.tables[htid].hand_in_progress and mgr.tables[htid].actor_seat == mgr.human_seat:
                _play_human_action(mgr, PokerAction.ALL_IN)
                continue
            progressed = False
            for tid in sorted(mgr.tables):
                eng = mgr.tables[tid]
                if eng.hand_in_progress and eng.actor_seat is not None:
                    if eng.seats[eng.actor_seat].player_id != "hero":
                        progressed |= mgr.step_table_bot(tid)
            if not progressed:
                break

        if mgr.human_table_id is not None and mgr.human_seat is not None:
            assert mgr.tables[mgr.human_table_id].seats[mgr.human_seat].player_id == "hero"
        if any(m.player_id == "hero" for m in mgr.round_table_moves):
            saw_human_move = True

        # Check all hand summaries never expose mucked/folded cards or seed keys.
        for pub in mgr.round_hand_summaries.values():
            pub_dict = pub.to_dict()
            _assert_no_seed_keys(pub_dict, "hand_summary")
            for seat_sum in pub.seats:
                if seat_sum["folded"]:
                    assert seat_sum["hole_cards"] is None

    res = mgr.run_to_completion()
    _assert_no_seed_keys(asdict(res), "tournament_result")
    assert res.champion_id
    assert saw_human_move or any(e.player_id == "hero" for e in res.eliminations)


def test_bba_invariants_gate_during_tournament() -> None:
    sched = BlindSchedule(
        levels=(BlindLevel(1, 50, 100, 100), BlindLevel(2, 100, 200, 200)),
        hands_per_level=2,
        starting_stack=2_000,
        rebuy_max_level=0,
    )
    cfg = TournamentConfig(num_players=12, max_seats=6, starting_stack=2_000, schedule=sched)
    bots = [make_heuristic_agent("tag"), make_heuristic_agent("calling_station")]
    mgr = TournamentManager(cfg, bot_policies=bots, seed=404, auto_advance_bot_tables=False)

    mask_checks = 0
    for _ in range(4):
        if mgr.status == "completed":
            break
        mgr.begin_round()
        while mgr.status == "in_round":
            for tid, eng in sorted(mgr.tables.items()):
                if not eng.hand_in_progress:
                    continue
                verify_hand_conservation(eng)
                verify_card_disjointness(eng)
                if eng.actor_seat is not None and mask_checks < 25:
                    verify_action_mask(eng, check_true_actions=True)
                    mask_checks += 1
                mgr.step_table_bot(tid)
                # Note: if step_table_bot finished the round, _process_end_of_round may unseat/rebalance.
                if mgr.status == "in_round" and not eng.hand_in_progress:
                    verify_hand_conservation(eng)
                    verify_card_disjointness(eng)
        for pub in mgr.round_hand_summaries.values():
            assert sum(s["net_chips"] for s in pub.seats) == 0
    assert mask_checks > 0

    # Dedicated BBA PokerEngine post-hand + short-stack BBA all-in invariant check.
    bba_eng = PokerEngine(max_seats=6, sb=50, bb=100, ante=100, ante_mode="bba")
    for idx in range(6):
        bba_eng.seat_player(idx, f"p{idx}", 1_000 if idx > 0 else 120)
    rng = random.Random(909)
    for hand_idx in range(15):
        if sum(1 for s in bba_eng.seats if s.stack > 0) < 2:
            break
        bba_eng.start_hand(seed=1000 + hand_idx)
        initial_total = sum(s.initial_hand_stack for s in bba_eng.seats)
        while bba_eng.hand_in_progress:
            verify_hand_conservation(bba_eng, initial_total)
            verify_card_disjointness(bba_eng)
            spec, _, _ = verify_action_mask(bba_eng, check_true_actions=(hand_idx < 3))
            legal = [i for i, ok in enumerate(spec.action_mask) if ok]
            bba_eng.step(rng.choice(legal))
        verify_hand_conservation(bba_eng, initial_total)
        verify_card_disjointness(bba_eng)


def test_cli_pokerguac_eval_tournament(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "eval",
            "--tournament",
            "--agent",
            "tag",
            "--opponents",
            "random,nit",
            "--num-tournaments",
            "3",
            "--tournament-players",
            "12",
            "--max-seats",
            "6",
            "--hands-per-level",
            "4",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    for expected in ("Candidate", "Tourneys", "Entrants", "Avg Re-buys", "Win% (1st)", "Final Table%", "ITM%", "ROI% +- 95% CI"):
        assert expected in out
    assert "TAG" in out
    assert "Bot re-buys: max 2" in out

    rc_no_rb = cli_main(
        [
            "eval",
            "--tournament",
            "--agent",
            "nit",
            "--opponents",
            "random",
            "--num-tournaments",
            "2",
            "--tournament-players",
            "9",
            "--no-bot-rebuys",
            "--seed",
            "9",
        ]
    )
    assert rc_no_rb == 0
    out_no_rb = capsys.readouterr().out
    assert "0.00" in out_no_rb
    assert "Bot re-buys: off" in out_no_rb
