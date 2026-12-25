"""Standalone Phase 6 Visual Computer-Use Benchmark Runner (Single-Table & Tournament)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from pokerguac.envs.visual.adapters import VisualComputerUseAgent
from pokerguac.envs.visual.env import PokerGuacVisualEnv
from pokerguac.envs.visual.protocol import VisualAction, VisualActionType, VisualObservation

DEFAULT_SERVER_URL = "http://127.0.0.1:18080"
DEFAULT_SANDBOX_UDS = ".docker-run/sandbox.sock"
DEFAULT_ADMIN_TOKEN = os.environ.get("POKERGUAC_ADMIN_TOKEN", "pokerguac-docker-admin-token")
DEFAULT_OPPONENTS: tuple[str, ...] = ("tag", "lag", "calling_station", "nit", "equity")


def _ci95_half_width(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(1.96 * np.std(np.asarray(values, dtype=np.float64), ddof=1) / np.sqrt(len(values)))


def _extract_timeouts(tc: Any) -> int:
    return int(tc.get("shot_clock_timeouts", tc.get("shot_clock_timeout", 0))) if isinstance(tc, dict) else 0


def _run_visual_episode(
    agent: VisualComputerUseAgent, env: PokerGuacVisualEnv, obs: VisualObservation,
) -> tuple[float, bool, bool, dict[str, Any], int, int, float, float, int]:
    """Step ``agent`` against ``env`` from initial ``obs`` until terminated or truncated."""
    reward, terminated, truncated, info = 0.0, False, False, {}
    visual_steps = non_advancing = agent_calls = 0
    agent_ms_total = gui_ms_total = 0.0
    while not terminated and not truncated:
        t0 = time.perf_counter()
        actions = agent.act(obs, env=env)
        agent_ms_total += (time.perf_counter() - t0) * 1000.0
        agent_calls += 1
        for act in actions or [VisualAction(VisualActionType.WAIT, duration_ms=150)]:
            obs, reward, terminated, truncated, info = env.step(act)
            visual_steps += 1
            if not info.get("state_advanced", False):
                non_advancing += 1
            gui_ms_total += float(info.get("gui_latency_ms", 0.0))
            if terminated or truncated:
                break
    return float(reward), bool(terminated), bool(truncated), info, visual_steps, non_advancing, agent_ms_total, gui_ms_total, agent_calls


@dataclass(frozen=True)
class VisualSingleTableReport:
    """Aggregated scorecard for the Visual Single-Table benchmark track."""

    agent_name: str
    num_deals: int
    num_players: int
    rotate_seats: bool
    total_hands: int
    completed_hands: int
    truncated_hands: int
    completion_rate: float
    bb_per_100: float
    ci_95_bb_per_100: float
    mean_visual_steps_per_hand: float
    non_advancing_action_rate: float
    shot_clock_timeouts: int
    mean_agent_latency_ms: float
    mean_gui_latency_ms: float
    base_seed: int
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        mode = f"{self.num_players}-max rotational" if self.rotate_seats else f"{self.num_players}-max seat-0"
        header = (
            f"{'Agent':<24} | {'Mode':<18} | {'Hands':>6} | {'Comp%':>6} | "
            f"{'bb/100 +- 95% CI':>21} | {'Steps/H':>7} | {'NoOp%':>6} | "
            f"{'TO':>3} | {'Agent ms':>8} | {'GUI ms':>7}"
        )
        sep = "-" * len(header)
        bb_col = f"{self.bb_per_100:+.2f} +- {self.ci_95_bb_per_100:.2f}"
        row = (
            f"{self.agent_name:<24} | {mode:<18} | {self.total_hands:>6d} | "
            f"{self.completion_rate * 100.0:>5.1f}% | {bb_col:>21} | "
            f"{self.mean_visual_steps_per_hand:>7.2f} | {self.non_advancing_action_rate * 100.0:>5.1f}% | "
            f"{self.shot_clock_timeouts:>3d} | {self.mean_agent_latency_ms:>8.1f} | {self.mean_gui_latency_ms:>7.1f}"
        )
        footer = (
            f"Visual Single-Table | Deals: {self.num_deals} (completed={self.completed_hands}, "
            f"truncated={self.truncated_hands}) | Base seed: {self.base_seed} | Elapsed: {self.elapsed_sec:.2f}s"
        )
        return "\n".join((sep, header, sep, row, sep, footer))


@dataclass(frozen=True)
class VisualTournamentReport:
    """Aggregated scorecard for the Visual Multi-Table Tournament benchmark track."""

    agent_name: str
    num_tournaments: int
    completed_tournaments: int
    truncated_tournaments: int
    num_players: int
    max_seats: int
    win_pct_1st: float
    final_table_pct: float
    itm_pct: float
    mean_finish_place: float
    mean_net_profit: float
    roi_pct: float
    ci_95_roi_pct: float
    total_table_peeks: int
    total_rebuys_accepted: int
    shot_clock_timeouts: int
    mean_visual_steps: float
    mean_step_latency_ms: float
    base_seed: int
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        header = (
            f"{'Agent':<24} | {'Tourneys':>8} | {'Players':>7} | {'Win%':>6} | "
            f"{'FT%':>6} | {'ITM%':>6} | {'Finish':>6} | {'Net':>8} | "
            f"{'ROI% +- 95% CI':>21} | {'Steps':>7} | {'Step ms':>7}"
        )
        sep = "-" * len(header)
        roi_col = f"{self.roi_pct:+.2f}% +- {self.ci_95_roi_pct:.2f}%"
        row = (
            f"{self.agent_name:<24} | {self.num_tournaments:>8d} | {self.num_players:>7d} | "
            f"{self.win_pct_1st:>5.1f}% | {self.final_table_pct:>5.1f}% | {self.itm_pct:>5.1f}% | "
            f"{self.mean_finish_place:>6.2f} | {self.mean_net_profit:>+8.1f} | "
            f"{roi_col:>21} | {self.mean_visual_steps:>7.1f} | {self.mean_step_latency_ms:>7.1f}"
        )
        footer = (
            f"Visual Tournament ({self.max_seats}-max BBA) | Completed: {self.completed_tournaments}/"
            f"{self.num_tournaments} (truncated={self.truncated_tournaments}) | Peeks: {self.total_table_peeks} | "
            f"Re-buys: {self.total_rebuys_accepted} | Timeouts: {self.shot_clock_timeouts} | "
            f"Base seed: {self.base_seed} | Elapsed: {self.elapsed_sec:.2f}s"
        )
        return "\n".join((sep, header, sep, row, sep, footer))


def evaluate_visual_single_table(
    agent: VisualComputerUseAgent,
    *,
    num_deals: int = 5,
    num_players: int = 6,
    rotate_seats: bool = True,
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
    base_seed: int = 10_000,
    max_visual_steps: int = 60,
    shot_clock_sec: float | None = None,
    card_style: str = "two_color",
    hotkeys_enabled: bool = True,
    confirm_allin_modal: bool = False,
    server_url: str = DEFAULT_SERVER_URL,
    sandbox_uds_path: str | Path = DEFAULT_SANDBOX_UDS,
    admin_token: str = DEFAULT_ADMIN_TOKEN,
) -> VisualSingleTableReport:
    """Evaluate a visual computer-use agent on seeded single-table deals (optional N-seat rotation)."""
    if num_deals < 1:
        raise ValueError(f"num_deals must be >= 1, got {num_deals}")
    t0 = time.perf_counter()
    seat_indices = tuple(range(num_players)) if rotate_seats else (0,)
    deal_means_bb: list[float] = []
    completed_hands = truncated_hands = total_visual_steps = total_non_advancing = total_timeouts = total_agent_calls = 0
    total_agent_ms = total_gui_ms = 0.0

    with PokerGuacVisualEnv(
        server_url=server_url, sandbox_uds_path=sandbox_uds_path, admin_token=admin_token,
        game_format="single_table", num_players=num_players, max_seats=max(num_players, 2),
        bot_types=tuple(opponents), card_style=card_style,  # type: ignore[arg-type]
        hotkeys_enabled=hotkeys_enabled, confirm_allin_modal=confirm_allin_modal,
        shot_clock_sec=shot_clock_sec, max_visual_steps=max_visual_steps,
    ) as env:
        for deal_idx in range(num_deals):
            deal_seed = int(base_seed) + deal_idx
            seat_rewards: list[float] = []
            for seat_idx in seat_indices:
                agent.reset_episode("single_table", env.viewport)
                obs = env.reset(seed=deal_seed, human_seat=seat_idx)
                reward, terminated, _, info, steps, non_adv, ag_ms, gui_ms, ag_calls = _run_visual_episode(
                    agent, env, obs
                )
                completed_hands += int(terminated)
                truncated_hands += int(not terminated)
                seat_rewards.append(reward)
                total_visual_steps += steps
                total_non_advancing += non_adv
                total_agent_ms += ag_ms
                total_gui_ms += gui_ms
                total_agent_calls += ag_calls
                total_timeouts += _extract_timeouts(info.get("telemetry_counters"))
            deal_means_bb.append(float(np.mean(seat_rewards)))

    total_hands = completed_hands + truncated_hands
    deal_bb_100 = [100.0 * val for val in deal_means_bb]
    return VisualSingleTableReport(
        agent_name=agent.name, num_deals=num_deals, num_players=num_players, rotate_seats=rotate_seats,
        total_hands=total_hands, completed_hands=completed_hands, truncated_hands=truncated_hands,
        completion_rate=float(completed_hands / total_hands) if total_hands else 0.0,
        bb_per_100=float(np.mean(deal_bb_100)) if deal_bb_100 else 0.0,
        ci_95_bb_per_100=_ci95_half_width(deal_bb_100),
        mean_visual_steps_per_hand=float(total_visual_steps / total_hands) if total_hands else 0.0,
        non_advancing_action_rate=float(total_non_advancing / total_visual_steps) if total_visual_steps else 0.0,
        shot_clock_timeouts=total_timeouts,
        mean_agent_latency_ms=float(total_agent_ms / total_agent_calls) if total_agent_calls else 0.0,
        mean_gui_latency_ms=float(total_gui_ms / total_visual_steps) if total_visual_steps else 0.0,
        base_seed=int(base_seed), elapsed_sec=time.perf_counter() - t0,
    )


def evaluate_visual_tournament(
    agent: VisualComputerUseAgent,
    *,
    num_tournaments: int = 3,
    num_players: int = 18,
    max_seats: int = 9,
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
    base_seed: int = 20_000,
    hands_per_level: int = 10,
    rebuy_max_level: int | None = None,
    max_rebuys_per_player: int = 2,
    allow_bot_rebuys: bool = True,
    human_unlimited_rebuys: bool = False,
    max_visual_steps: int = 400,
    shot_clock_sec: float | None = None,
    card_style: str = "two_color",
    hotkeys_enabled: bool = True,
    confirm_allin_modal: bool = False,
    server_url: str = DEFAULT_SERVER_URL,
    sandbox_uds_path: str | Path = DEFAULT_SANDBOX_UDS,
    admin_token: str = DEFAULT_ADMIN_TOKEN,
) -> VisualTournamentReport:
    """Evaluate a visual computer-use agent across seeded 9-Max BBA multi-table tournaments."""
    if num_tournaments < 1:
        raise ValueError(f"num_tournaments must be >= 1, got {num_tournaments}")
    t0 = time.perf_counter()
    completed_tournaments = truncated_tournaments = total_table_peeks = total_rebuys_accepted = 0
    total_timeouts = total_visual_steps = 0
    total_profit = total_cost = total_step_ms = 0.0
    wins, final_tables, itms, finishes, net_profits, rois = [], [], [], [], [], []

    with PokerGuacVisualEnv(
        server_url=server_url, sandbox_uds_path=sandbox_uds_path, admin_token=admin_token,
        game_format="tournament", num_players=num_players, max_seats=max_seats,
        bot_types=tuple(opponents), hands_per_level=hands_per_level, rebuy_max_level=rebuy_max_level,
        max_rebuys_per_player=max_rebuys_per_player, allow_bot_rebuys=allow_bot_rebuys,
        human_unlimited_rebuys=human_unlimited_rebuys, card_style=card_style,  # type: ignore[arg-type]
        hotkeys_enabled=hotkeys_enabled, confirm_allin_modal=confirm_allin_modal,
        shot_clock_sec=shot_clock_sec, max_visual_steps=max_visual_steps,
        tournament_episode_mode="full_tournament",
    ) as env:
        for t_idx in range(num_tournaments):
            agent.reset_episode("tournament", env.viewport)
            obs = env.reset(seed=int(base_seed) + t_idx)
            _, terminated, _, info, steps, _, ag_ms, gui_ms, _ = _run_visual_episode(agent, env, obs)
            completed_tournaments += int(terminated)
            truncated_tournaments += int(not terminated)

            gt = env._fetch_ground_truth()
            hs, pp = gt.get("human_status", {}), gt.get("prize_pool", {})
            tc = gt.get("telemetry_counters", info.get("telemetry_counters", {}))
            finish_place = hs.get("finish_place", info.get("finish_place"))
            payout = int(hs.get("payout", 0))
            net_profit = int(hs.get("net_profit", info.get("net_profit", 0)))
            cost = float(max(1, int(pp.get("buy_in", 100))) * max(1, int(hs.get("buy_ins", 1))))

            wins.append(1.0 if finish_place == 1 else 0.0)
            final_tables.append(1.0 if (finish_place is not None and int(finish_place) <= max_seats) else 0.0)
            itms.append(1.0 if payout > 0 else 0.0)
            finishes.append(float(finish_place) if finish_place is not None else float(num_players))
            net_profits.append(float(net_profit))
            rois.append(100.0 * (float(net_profit) / cost))
            total_profit += float(net_profit)
            total_cost += cost
            if isinstance(tc, dict):
                total_table_peeks += int(tc.get("table_peeks", 0))
                total_rebuys_accepted += int(tc.get("rebuys_accepted", 0))
                total_timeouts += _extract_timeouts(tc)
            total_visual_steps += steps
            total_step_ms += ag_ms + gui_ms

    return VisualTournamentReport(
        agent_name=agent.name, num_tournaments=num_tournaments,
        completed_tournaments=completed_tournaments, truncated_tournaments=truncated_tournaments,
        num_players=num_players, max_seats=max_seats,
        win_pct_1st=100.0 * float(np.mean(wins)), final_table_pct=100.0 * float(np.mean(final_tables)),
        itm_pct=100.0 * float(np.mean(itms)), mean_finish_place=float(np.mean(finishes)),
        mean_net_profit=float(np.mean(net_profits)),
        roi_pct=100.0 * (total_profit / total_cost) if total_cost > 0.0 else 0.0,
        ci_95_roi_pct=_ci95_half_width(rois), total_table_peeks=total_table_peeks,
        total_rebuys_accepted=total_rebuys_accepted, shot_clock_timeouts=total_timeouts,
        mean_visual_steps=float(total_visual_steps / num_tournaments),
        mean_step_latency_ms=float(total_step_ms / total_visual_steps) if total_visual_steps else 0.0,
        base_seed=int(base_seed), elapsed_sec=time.perf_counter() - t0,
    )


__all__ = [
    "VisualSingleTableReport", "VisualTournamentReport",
    "evaluate_visual_single_table", "evaluate_visual_tournament",
]
