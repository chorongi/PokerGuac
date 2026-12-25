"""Standalone CLI entrypoint ``pokerguac-visual-eval`` for Phase 6 visual benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

from pokerguac.envs.visual.adapters import VisualComputerUseAgent, build_visual_agent
from pokerguac.envs.visual.benchmark import (
    DEFAULT_OPPONENTS,
    evaluate_visual_single_table,
    evaluate_visual_tournament,
)

_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-6.1-terra",
    "anthropic": "claude-sonnet-4-5",
    "openrouter": "qwen/qwen2.5-vl-72b-instruct",
}


def _parse_opponents(raw: str) -> tuple[str, ...]:
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError(f"--opponents must be a non-empty comma-separated list, got {raw!r}")
    return items


def _build_parser(prog: str = "pokerguac-visual-eval") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Run standalone Phase 6 visual computer-use benchmarks against the Docker sandbox.",
    )
    p.add_argument("--adapter", choices=("scripted", "anthropic", "openai", "openrouter"), default="scripted")
    p.add_argument("--model", type=str, default=None, help="Model ID (defaults per adapter).")
    p.add_argument("--format", choices=("single_table", "tournament"), default="single_table")
    p.add_argument("--num-deals", type=int, default=3, help="Seeded deals for single_table format.")
    p.add_argument("--no-rotate-seats", action="store_true", help="Evaluate seat 0 only instead of N-seat rotation.")
    p.add_argument("--players", type=int, default=None, help="Players (default: 6 single_table, 18 tournament).")
    p.add_argument("--opponents", type=str, default=",".join(DEFAULT_OPPONENTS))
    p.add_argument("--num-tournaments", type=int, default=2, help="Seeded tournaments for tournament format.")
    p.add_argument("--max-seats", type=int, default=9, help="Max seats per tournament table.")
    p.add_argument("--hands-per-level", type=int, default=10)
    p.add_argument("--rebuy-max-level", type=int, default=None)
    p.add_argument("--max-rebuys", type=int, default=2)
    p.add_argument("--no-bot-rebuys", action="store_true")
    p.add_argument("--human-unlimited-rebuys", action="store_true")
    p.add_argument("--coord-space", choices=("pixel", "norm1000"), default="pixel")
    p.add_argument("--reasoning-effort", type=str, default=None)
    p.add_argument("--card-style", choices=("two_color", "four_color"), default="two_color")
    p.add_argument("--no-hotkeys", action="store_true")
    p.add_argument("--confirm-allin-modal", action="store_true")
    p.add_argument("--shot-clock-sec", type=float, default=None)
    p.add_argument("--max-visual-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument(
        "--server-url", type=str, default=None,
        help="Poker-server base URL (default: POKERGUAC_SERVER_URL or http://127.0.0.1:<POKERGUAC_SERVER_PORT>).",
    )
    p.add_argument(
        "--sandbox-uds", type=str, default=None,
        help="Sandbox UDS socket path (default: POKERGUAC_SANDBOX_UDS or REPO_ROOT/.docker-run/sandbox.sock).",
    )
    p.add_argument(
        "--admin-token", type=str, default=None,
        help="Admin token (default: POKERGUAC_ADMIN_TOKEN env var or logs/.admin_token file).",
    )
    p.add_argument("--output-json", type=str, default=None, help="Optional path to write JSON report.")
    return p


def _create_agent(args: argparse.Namespace) -> VisualComputerUseAgent:
    adapter = str(args.adapter).strip().lower()
    model = args.model if args.model is not None else _DEFAULT_MODELS.get(adapter)
    kwargs: dict[str, Any] = {}
    if adapter == "scripted":
        kwargs["seed"] = int(args.seed)
        return build_visual_agent(adapter, **kwargs)
    if adapter == "openrouter":
        kwargs["coord_space"] = args.coord_space
    elif adapter == "openai" and args.reasoning_effort is not None:
        kwargs["reasoning_effort"] = args.reasoning_effort
    return build_visual_agent(adapter, model=model, **kwargs)


def visual_eval_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``pokerguac-visual-eval``."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(raw_argv)
    opponents = _parse_opponents(args.opponents)
    agent = _create_agent(args)
    try:
        if args.format == "single_table":
            num_players = 6 if args.players is None else int(args.players)
            max_steps = 60 if args.max_visual_steps is None else int(args.max_visual_steps)
            report = evaluate_visual_single_table(
                agent,
                num_deals=int(args.num_deals),
                num_players=num_players,
                rotate_seats=not bool(args.no_rotate_seats),
                opponents=opponents,
                base_seed=int(args.seed),
                max_visual_steps=max_steps,
                shot_clock_sec=args.shot_clock_sec,
                card_style=args.card_style,
                hotkeys_enabled=not bool(args.no_hotkeys),
                confirm_allin_modal=bool(args.confirm_allin_modal),
                server_url=args.server_url,
                sandbox_uds_path=args.sandbox_uds,
                admin_token=args.admin_token,
            )
        else:
            num_players = 18 if args.players is None else int(args.players)
            max_steps = 400 if args.max_visual_steps is None else int(args.max_visual_steps)
            report = evaluate_visual_tournament(
                agent,
                num_tournaments=int(args.num_tournaments),
                num_players=num_players,
                max_seats=int(args.max_seats),
                opponents=opponents,
                base_seed=int(args.seed),
                hands_per_level=int(args.hands_per_level),
                rebuy_max_level=args.rebuy_max_level,
                max_rebuys_per_player=int(args.max_rebuys),
                allow_bot_rebuys=not bool(args.no_bot_rebuys),
                human_unlimited_rebuys=bool(args.human_unlimited_rebuys),
                max_visual_steps=max_steps,
                shot_clock_sec=args.shot_clock_sec,
                card_style=args.card_style,
                hotkeys_enabled=not bool(args.no_hotkeys),
                confirm_allin_modal=bool(args.confirm_allin_modal),
                server_url=args.server_url,
                sandbox_uds_path=args.sandbox_uds,
                admin_token=args.admin_token,
            )
    finally:
        close_fn = getattr(agent, "close", None)
        if callable(close_fn):
            close_fn()

    print(report.format_summary())
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(visual_eval_main())


__all__ = ["visual_eval_main"]
