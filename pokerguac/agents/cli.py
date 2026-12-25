"""Command-line entrypoints for Masked PPO / Deep CFR / Tabular CFR training and eval."""

from __future__ import annotations

try:
    import comet_ml  # noqa: F401
except ImportError:
    comet_ml = None  # type: ignore[assignment]

import argparse
from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import sys
import time
from typing import Any

import lightning as L
import numpy as np
import torch

from pokerguac import REPO_ROOT
from pokerguac.agents.base import AgentPolicy
from pokerguac.agents.cfr_tabular import (
    TabularDCFRSolver,
    TabularLeducCFRAgent,
    compute_leduc_exploitability,
)
from pokerguac.agents.deep_cfr import DeepCFRTrainer
from pokerguac.agents.equity import EquityPotOddsAgent
from pokerguac.agents.heuristics import make_heuristic_agent
from pokerguac.agents.llm_agent import SymbolicLLMAgent
from pokerguac.agents.network import NeuralPolicyAgent
from pokerguac.agents.ppo_lightning import (
    LeducPassiveAgent,
    LeducRandomLegalAgent,
    PokerPPOLightningModule,
    build_comet_logger,
    evaluate_leduc_duplicate,
)
from pokerguac.agents.registry import (
    CheckpointRegistry,
    DEFAULT_CHECKPOINT_NAME,
    DEFAULT_COMET_ARTIFACT,
    DEFAULT_COMET_PROJECT,
    upload_checkpoint_to_comet,
)
from pokerguac.eval.duplicate import DuplicateEvalResult, evaluate_duplicate_deal
from pokerguac.tournament import TournamentConfig, TournamentManager

DEFAULT_DEEP_CFR_CHECKPOINT_NAME: str = "deep_cfr.pt"


def _resolve_torch_device(device_str: str) -> str:
    key = device_str.strip().lower()
    if key == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if key == "cpu":
        return "cpu"
    if key in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested --device {device_str!r}, but CUDA is not available")
        return "cuda"
    if key.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested --device {device_str!r}, but CUDA is not available")
        return key
    raise ValueError(
        f"Unsupported --device {device_str!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:N'"
    )


def _resolve_trainer_device(device_str: str) -> tuple[str, int | list[int]]:
    key = device_str.strip().lower()
    if key == "auto":
        return ("gpu", 1) if torch.cuda.is_available() else ("cpu", 1)
    if key == "cpu":
        return ("cpu", 1)
    if key in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested --device {device_str!r}, but CUDA is not available")
        return ("gpu", 1)
    if key.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested --device {device_str!r}, but CUDA is not available")
        gpu_idx = int(key.split(":", 1)[1])
        return ("gpu", [gpu_idx])
    raise ValueError(
        f"Unsupported --device {device_str!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:N'"
    )


def _parse_int_list(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Expected comma-separated integers, got {raw!r}")
    return tuple(int(p) for p in parts)


def _build_train_parser(prog: str = "pokerguac-train") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Train PokerGuac Universal Multi-Table NLHE or Leduc policies (PPO, Deep CFR, Tabular CFR).",
    )
    parser.add_argument(
        "--algo",
        choices=("ppo", "deep_cfr", "tabular_cfr"),
        default="ppo",
        help="Training algorithm ('ppo', 'deep_cfr', or 'tabular_cfr' for Leduc).",
    )
    parser.add_argument(
        "--game",
        choices=("nlhe", "leduc"),
        default="nlhe",
        help="Target game environment ('nlhe' universal multi-table or 'leduc' sanity check).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Number of training iterations (PPO epochs, Deep CFR outer iters, or Tabular CFR iters).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=32,
        help="Number of parallel game instances for batched rollout collection.",
    )
    parser.add_argument(
        "--steps-per-iter",
        type=int,
        default=2048,
        help="On-policy transitions collected per PPO iteration.",
    )
    parser.add_argument(
        "--traversals-per-iter",
        type=int,
        default=300,
        help="External-sampling MCCFR traversals per Deep CFR iteration.",
    )
    parser.add_argument(
        "--advantage-steps",
        type=int,
        default=None,
        help="Gradient steps per AdvantageNetwork fit in Deep CFR.",
    )
    parser.add_argument(
        "--strategy-steps",
        type=int,
        default=None,
        help="Gradient steps for final Strategy Network distillation in Deep CFR.",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=200_000,
        help="Reservoir buffer capacity for Deep CFR Advantage and Strategy buffers.",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=256,
        help="SGD minibatch size.",
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=4,
        help="Number of PPO passes per rollout batch.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Adam learning rate (defaults to algorithm/game defaults).",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Residual MLP hidden width (defaults to algorithm/game defaults).",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Number of ResidualMLPBlock layers (defaults to algorithm/game defaults).",
    )
    parser.add_argument(
        "--table-formats",
        type=str,
        default="2,3,6,9",
        help="Comma-separated NLHE seat counts for multi-table training.",
    )
    parser.add_argument(
        "--ctde",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable 684-dim centralized CTDE critic during NLHE PPO training.",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=int,
        default=None,
        help="Add a LeaguePool snapshot every N iterations (defaults to max(1, iterations // 16)).",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=5,
        help="Run Duplicate-Deal evaluation every N iterations (0 to disable).",
    )
    parser.add_argument(
        "--eval-deals",
        type=int,
        default=40,
        help="Number of rotational Duplicate-Deal decks per periodic evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto', 'cpu', 'cuda', or 'cuda:N'.",
    )
    parser.add_argument(
        "--comet",
        action=argparse.BooleanOptionalAction,
        default=bool(os.environ.get("COMET_API_KEY")),
        help="Enable or disable Comet ML experiment logging (--comet / --no-comet).",
    )
    parser.add_argument(
        "--comet-offline",
        action="store_true",
        default=False,
        help="Force CometLogger into local offline mode when --comet is enabled.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=os.environ.get("POKERGUAC_COMET_PROJECT", DEFAULT_COMET_PROJECT),
        help="Comet ML project name (default: 'poker').",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional Comet ML experiment name.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Destination path for saved checkpoint "
            f"(defaults to checkpoints/{DEFAULT_CHECKPOINT_NAME} for PPO or "
            f"checkpoints/{DEFAULT_DEEP_CFR_CHECKPOINT_NAME} for Deep CFR)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master random seed.",
    )
    return parser


def _build_eval_parser(prog: str = "pokerguac-eval") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run N-seat rotational Duplicate-Deal benchmark or Leduc exploitability eval.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Checkpoint path or registry filename (defaults to universal_ppo.pt for 'ppo', "
            "deep_cfr.pt for 'deep_cfr')."
        ),
    )
    parser.add_argument(
        "--agent",
        type=str,
        default="ppo",
        choices=(
            "ppo",
            "deep_cfr",
            "equity",
            "symbolic_llm",
            "tabular_cfr",
            "nit",
            "tight_passive",
            "tag",
            "lag",
            "calling_station",
            "random",
        ),
        help="Candidate policy type to benchmark.",
    )
    parser.add_argument(
        "--opponents",
        type=str,
        default=None,
        help=(
            "Comma-separated NLHE baseline opponent kinds to test against "
            "(defaults to 'random,calling_station,nit,tag,lag' for NLHE evals)."
        ),
    )
    parser.add_argument(
        "--num-players",
        type=str,
        default="2,6",
        help="Comma-separated table sizes (e.g. '2,6' or '6').",
    )
    parser.add_argument(
        "--num-deals",
        type=int,
        default=100,
        help="Number of rotational Duplicate-Deal decks per matchup.",
    )
    parser.add_argument(
        "--leduc-exploitability",
        action="store_true",
        default=False,
        help="Compute exact Leduc Hold'em NashConv and Best-Response exploitability.",
    )
    parser.add_argument(
        "--tournament",
        action="store_true",
        default=False,
        help="Run seeded multi-table BBA tournament evaluation.",
    )
    parser.add_argument(
        "--num-tournaments",
        type=int,
        default=20,
        help="Number of seeded multi-table tournaments to run in --tournament mode.",
    )
    parser.add_argument(
        "--tournament-players",
        type=int,
        default=18,
        help="Total entrants per tournament in --tournament mode (2..72).",
    )
    parser.add_argument(
        "--max-seats",
        type=int,
        default=9,
        help="Maximum seats per table in --tournament mode (2..9).",
    )
    parser.add_argument(
        "--hands-per-level",
        type=int,
        default=10,
        help="Rounds per blind level in --tournament mode.",
    )
    parser.add_argument(
        "--max-rebuys",
        type=int,
        default=2,
        help="Maximum re-buys per player during the re-buy window in --tournament mode.",
    )
    parser.add_argument(
        "--no-bot-rebuys",
        action="store_true",
        default=False,
        help="Disable bot re-buys (freezeout bots) in --tournament mode.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch inference device for neural candidate ('cpu' recommended).",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use greedy argmax actions for the candidate agent.",
    )
    parser.add_argument(
        "--allow-remote",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow Comet/URL fallback if local checkpoint is missing.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=DEFAULT_COMET_PROJECT,
        help="Comet ML project name for remote checkpoint lookup (default: 'poker').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Evaluation seed.",
    )
    return parser


def format_duplicate_report_table(
    rows: Sequence[tuple[str, DuplicateEvalResult]],
) -> str:
    """Format Duplicate-Deal evaluation results as an aligned benchmark report table."""
    header = (
        f"{'Candidate':<16} | {'Opponent':<16} | {'Seats':>5} | {'Deals':>6} | "
        f"{'Hands':>7} | {'bb/100':>10} | {'95% CI':>10} | {'Time(s)':>7}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for opp_name, res in rows:
        lines.append(
            f"{res.candidate_name:<16} | {opp_name:<16} | {res.num_players:>5d} | "
            f"{res.num_deals:>6d} | {res.total_hands:>7d} | "
            f"{res.bb_per_100:>+10.2f} | {'+/-' + f'{res.ci_95_bb_per_100:.2f}':>10} | "
            f"{res.elapsed_sec:>7.2f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def _train_deep_cfr(args: argparse.Namespace, out_path: Path) -> int:
    torch_device = _resolve_torch_device(args.device)
    table_formats = _parse_int_list(args.table_formats)
    trainer = DeepCFRTrainer(
        game=args.game,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        reservoir_capacity=args.buffer_size,
        traversals_per_iter=args.traversals_per_iter,
        advantage_train_steps=args.advantage_steps,
        strategy_train_steps=args.strategy_steps,
        batch_size=args.minibatch_size,
        lr=args.lr,
        table_sizes=table_formats,
        device=torch_device,
        seed=args.seed,
    )
    t_start = time.perf_counter()
    policy_name = "DeepCFR" if args.game == "nlhe" else "LeducDeepCFR"
    policy = trainer.train(num_iterations=args.iterations, name=policy_name)
    elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
    saved_path = trainer.save_checkpoint(
        out_path,
        metadata={"elapsed_sec": round(elapsed_sec, 2)},
    )
    print(
        f"Deep CFR summary: {trainer.total_traversals:,} traversals across {args.iterations} "
        f"iterations in {elapsed_sec:.2f}s (strategy_loss={trainer.last_strategy_loss:.4f})"
    )
    if args.game == "leduc":
        exp_res = compute_leduc_exploitability(policy)
        print(
            f"Leduc Exploitability ({policy.name}): NashConv={exp_res.nash_conv:.6f} | "
            f"exploitability={exp_res.exploitability:.6f}"
        )
    print(f"Saved trained {args.game.upper()} Deep CFR checkpoint to {saved_path}")
    return 0


def _train_tabular_cfr(args: argparse.Namespace, out_path: Path) -> int:
    if args.game != "leduc":
        raise ValueError("--algo tabular_cfr is only supported with --game leduc")
    t_start = time.perf_counter()
    solver = TabularDCFRSolver()
    table = solver.solve(num_iterations=args.iterations)
    elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
    exp_res = solver.exploitability()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **table)
    print(
        f"Tabular DCFR summary: {args.iterations} iterations in {elapsed_sec:.2f}s | "
        f"NashConv={exp_res.nash_conv:.6f} | exploitability={exp_res.exploitability:.6f}"
    )
    print(f"Saved Leduc Tabular CFR strategy table to {out_path}")
    return 0


def train_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``pokerguac-train``."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "train":
        args_list = args_list[1:]

    args = _build_train_parser().parse_args(args_list)

    default_ckpt_dir = Path(
        os.environ.get("POKERGUAC_CHECKPOINT_DIR") or (REPO_ROOT / "checkpoints")
    )
    if args.output is not None:
        out_path = Path(args.output)
    elif args.algo == "deep_cfr":
        out_path = default_ckpt_dir / DEFAULT_DEEP_CFR_CHECKPOINT_NAME
    elif args.algo == "tabular_cfr":
        out_path = default_ckpt_dir / "tabular_cfr_leduc.npz"
    else:
        out_path = default_ckpt_dir / DEFAULT_CHECKPOINT_NAME

    if args.algo == "deep_cfr":
        return _train_deep_cfr(args, out_path)
    if args.algo == "tabular_cfr":
        return _train_tabular_cfr(args, out_path)

    accelerator, devices = _resolve_trainer_device(args.device)
    if accelerator == "gpu":
        torch.set_float32_matmul_precision("high")
    table_formats = _parse_int_list(args.table_formats)
    snapshot_interval = (
        int(args.snapshot_interval)
        if args.snapshot_interval is not None
        else max(1, int(args.iterations) // 16)
    )

    module = PokerPPOLightningModule(
        game=args.game,
        num_envs=args.num_envs,
        rollout_steps=args.steps_per_iter,
        minibatch_size=args.minibatch_size,
        update_epochs=args.update_epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        use_ctde=args.ctde,
        table_formats=table_formats,
        snapshot_interval=snapshot_interval,
        eval_interval=args.eval_interval,
        eval_deals=args.eval_deals,
        seed=args.seed,
    )

    comet_logger: Any = False
    if args.comet:
        exp_name = args.experiment_name or f"pokerguac-{args.game}-ppo"
        comet_logger = build_comet_logger(
            project_name=args.project,
            experiment_name=exp_name,
            offline=args.comet_offline,
        )

    trainer = L.Trainer(
        max_epochs=args.iterations,
        accelerator=accelerator,
        devices=devices,
        logger=comet_logger,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=sys.stdout.isatty(),
        log_every_n_steps=1,
    )
    t_start = time.perf_counter()
    trainer.fit(module)
    elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
    total_transitions = int(args.iterations) * int(args.steps_per_iter)
    steps_per_sec = total_transitions / elapsed_sec

    policy_name = "UniversalPPO" if args.game == "nlhe" else "LeducPPO"
    policy = module.export_policy(device="cpu", name=policy_name)
    saved_path = policy.save_checkpoint(
        out_path,
        metadata={
            "game": args.game,
            "iterations": args.iterations,
            "num_envs": args.num_envs,
            "steps_per_iter": args.steps_per_iter,
            "total_transitions": total_transitions,
            "elapsed_sec": round(elapsed_sec, 2),
            "steps_per_sec": round(steps_per_sec, 1),
            "table_formats": list(table_formats),
            "use_ctde": bool(args.ctde and args.game == "nlhe"),
            "final_metrics": dict(module.last_metrics),
        },
    )

    if args.comet and comet_logger is not False and hasattr(comet_logger, "experiment"):
        exp = comet_logger.experiment
        if hasattr(exp, "log_metrics"):
            exp.log_metrics(
                {
                    "train/total_transitions": total_transitions,
                    "train/elapsed_sec": elapsed_sec,
                    "train/steps_per_sec": steps_per_sec,
                }
            )
        artifact_name = (
            DEFAULT_COMET_ARTIFACT
            if args.game == "nlhe"
            else "pokerguac-leduc-ppo"
        )
        upload_checkpoint_to_comet(
            checkpoint_path=saved_path,
            experiment=exp,
            artifact_name=artifact_name,
        )
        exp_key = exp.get_key() if hasattr(exp, "get_key") else getattr(exp, "id", "")
        raw_url = str(getattr(exp, "url", "") or "").split("?", 1)[0]
        secret = os.environ.get("COMET_API_KEY", "").strip()
        if secret:
            exp_key = str(exp_key).replace(secret, "[REDACTED]")
            raw_url = raw_url.replace(secret, "[REDACTED]")
        print(f"Comet experiment key: {exp_key}")
        if raw_url:
            print(f"Comet experiment URL: {raw_url}")
        if hasattr(exp, "end"):
            exp.end()

    print(
        f"Training summary: {total_transitions:,} transitions across {args.iterations} iterations "
        f"in {elapsed_sec:.1f}s ({steps_per_sec:,.1f} steps/sec)"
    )
    print(f"Saved trained {args.game.upper()} policy checkpoint to {saved_path}")
    return 0


def _load_checkpoint_policy(
    ckpt_name: str,
    *,
    device: str,
    project: str,
    allow_remote: bool,
) -> NeuralPolicyAgent:
    ckpt_arg = Path(ckpt_name)
    if ckpt_arg.is_file():
        return NeuralPolicyAgent.load_checkpoint(ckpt_arg, map_location=device)
    registry = CheckpointRegistry(comet_project=project)
    return registry.load_policy(
        name=ckpt_name,
        device=device,
        allow_remote=allow_remote,
    )


def _resolve_eval_agent(kind: str, args: argparse.Namespace) -> AgentPolicy:
    key = kind.strip().lower()
    if key == "ppo":
        ckpt_name = args.checkpoint if args.checkpoint is not None else DEFAULT_CHECKPOINT_NAME
        return _load_checkpoint_policy(
            ckpt_name,
            device=args.device,
            project=args.project,
            allow_remote=args.allow_remote,
        )
    if key == "deep_cfr":
        ckpt_name = (
            args.checkpoint
            if args.checkpoint is not None
            else DEFAULT_DEEP_CFR_CHECKPOINT_NAME
        )
        return _load_checkpoint_policy(
            ckpt_name,
            device=args.device,
            project=args.project,
            allow_remote=args.allow_remote,
        )
    if key == "equity":
        return EquityPotOddsAgent()
    if key == "symbolic_llm":
        return SymbolicLLMAgent()
    if key == "tabular_cfr":
        solver = TabularDCFRSolver()
        solver.solve(num_iterations=max(200, int(args.num_deals)))
        return solver.to_agent()
    return make_heuristic_agent(key)


class _DeterministicPolicyAdapter(AgentPolicy):
    """Force greedy argmax actions for ``--deterministic`` tournament candidates."""

    def __init__(self, inner: AgentPolicy) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    def reset(self) -> None:
        self._inner.reset()

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        return self._inner.action_probs(obs_dict)

    def value_estimate(self, obs_dict: Mapping[str, np.ndarray]) -> float | None:
        return self._inner.value_estimate(obs_dict)

    def act(
        self,
        obs_dict: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> int:
        return self._inner.act(obs_dict, rng=rng, deterministic=True)


def _run_tournament_eval(candidate: AgentPolicy, args: argparse.Namespace) -> int:
    num_t = int(args.num_tournaments)
    if num_t < 1:
        raise ValueError(f"--num-tournaments must be >= 1, got {num_t}")

    opponents_raw = (
        args.opponents
        if args.opponents is not None
        else "random,calling_station,nit,tag,lag"
    )
    opp_kinds = [k.strip() for k in opponents_raw.split(",") if k.strip()]
    if not opp_kinds:
        raise ValueError("Expected at least one opponent kind in --opponents")

    opp_pool = [_resolve_eval_agent(kind, args) for kind in opp_kinds]
    for kind, opp in zip(opp_kinds, opp_pool):
        if isinstance(opp, TabularLeducCFRAgent) or (
            isinstance(opp, NeuralPolicyAgent) and opp.action_dim == 3
        ):
            raise ValueError(
                f"Opponent {kind!r} is a 3-action Leduc policy and cannot run in NLHE --tournament mode"
            )

    cfg = TournamentConfig(
        num_players=int(args.tournament_players),
        max_seats=int(args.max_seats),
        hands_per_level=int(args.hands_per_level),
        max_rebuys_per_player=int(args.max_rebuys),
        allow_bot_rebuys=not bool(args.no_bot_rebuys),
    )
    eval_cand: AgentPolicy = (
        _DeterministicPolicyAdapter(candidate) if args.deterministic else candidate
    )
    policies: dict[str, AgentPolicy] = {"candidate": eval_cand}
    for idx in range(cfg.num_players - 1):
        policies[f"opp_{idx}"] = opp_pool[idx % len(opp_pool)]

    rebuys_arr = np.empty(num_t, dtype=np.float64)
    wins_arr = np.empty(num_t, dtype=np.float64)
    ft_arr = np.empty(num_t, dtype=np.float64)
    itm_arr = np.empty(num_t, dtype=np.float64)
    finish_arr = np.empty(num_t, dtype=np.float64)
    roi_arr = np.empty(num_t, dtype=np.float64)
    total_profit = 0
    total_cost = 0

    t0 = time.perf_counter()
    base_seed = int(args.seed)
    for t_idx in range(num_t):
        mgr = TournamentManager(
            config=cfg,
            bot_policies=policies,
            seed=base_seed + t_idx,
        )
        res = mgr.run_to_completion()
        entry = next(e for e in res.standings if e.player_id == "candidate")
        cost = entry.buy_ins * cfg.buy_in
        rebuys_arr[t_idx] = float(entry.buy_ins - 1)
        wins_arr[t_idx] = 1.0 if entry.place == 1 else 0.0
        ft_arr[t_idx] = 1.0 if entry.place <= cfg.max_seats else 0.0
        itm_arr[t_idx] = 1.0 if entry.payout > 0 else 0.0
        finish_arr[t_idx] = 0.5 * (entry.place + entry.place_end)
        roi_arr[t_idx] = 100.0 * (entry.net_profit / cost) if cost > 0 else 0.0
        total_profit += entry.net_profit
        total_cost += cost
    elapsed_sec = time.perf_counter() - t0

    avg_rebuys = float(np.mean(rebuys_arr))
    win_pct = 100.0 * float(np.mean(wins_arr))
    ft_pct = 100.0 * float(np.mean(ft_arr))
    itm_pct = 100.0 * float(np.mean(itm_arr))
    mean_finish = float(np.mean(finish_arr))
    roi_pct = 100.0 * (total_profit / total_cost) if total_cost > 0 else 0.0
    ci_95_roi = (
        float(1.96 * np.std(roi_arr, ddof=1) / np.sqrt(num_t)) if num_t > 1 else 0.0
    )
    roi_col = f"{roi_pct:+.2f}% +- {ci_95_roi:.2f}%"

    header = (
        f"{'Candidate':<16} | {'Tourneys':>8} | {'Entrants':>8} | {'Avg Re-buys':>11} | "
        f"{'Win% (1st)':>10} | {'Final Table%':>12} | {'ITM%':>7} | "
        f"{'Mean Finish':>11} | {'Net Profit':>10} | {'ROI% +- 95% CI':>21}"
    )
    sep = "-" * len(header)
    row = (
        f"{candidate.name:<16} | {num_t:>8d} | {cfg.num_players:>8d} | {avg_rebuys:>11.2f} | "
        f"{win_pct:>9.1f}% | {ft_pct:>11.1f}% | {itm_pct:>6.1f}% | "
        f"{mean_finish:>11.2f} | {total_profit:>+10d} | {roi_col:>21}"
    )
    opp_summary = ", ".join(opp.name for opp in opp_pool)
    rebuy_label = "off" if args.no_bot_rebuys else f"max {cfg.max_rebuys_per_player}"
    footer = (
        f"Opponents: [{opp_summary}] | Max seats: {cfg.max_seats} | "
        f"Hands/level: {cfg.hands_per_level} | Bot re-buys: {rebuy_label} | "
        f"Elapsed: {elapsed_sec:.2f}s"
    )
    print("\n".join((sep, header, sep, row, sep, footer)))
    return 0


def eval_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``pokerguac-eval``."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "eval":
        args_list = args_list[1:]

    args = _build_eval_parser().parse_args(args_list)
    candidate = _resolve_eval_agent(args.agent, args)

    if args.leduc_exploitability:
        exp_res = compute_leduc_exploitability(candidate)
        print(
            f"Leduc Exploitability ({candidate.name}): "
            f"NashConv={exp_res.nash_conv:.6f} | "
            f"exploitability={exp_res.exploitability:.6f} | "
            f"BR_P0={exp_res.br_p0:.6f} | BR_P1={exp_res.br_p1:.6f} | "
            f"P0_EV={exp_res.p0_ev:+.6f}"
        )
        return 0

    # Route 3-action Leduc policies (TabularLeducCFRAgent or Leduc NeuralPolicyAgent)
    # to the Leduc duplicate evaluation path.
    is_leduc_candidate = isinstance(candidate, TabularLeducCFRAgent) or (
        isinstance(candidate, NeuralPolicyAgent) and candidate.action_dim == 3
    )
    if is_leduc_candidate:
        if args.tournament:
            raise ValueError(
                f"Agent {candidate.name!r} is a 3-action Leduc Hold'em policy and cannot run "
                "in NLHE --tournament mode."
            )
        if args.opponents is not None:
            raise ValueError(
                f"Agent {candidate.name!r} is a 3-action Leduc Hold'em policy and cannot be "
                f"evaluated against NLHE-only --opponents={args.opponents!r}; omit --opponents "
                "or pass --leduc-exploitability."
            )
        vs_rand = 100.0 * evaluate_leduc_duplicate(
            candidate,
            LeducRandomLegalAgent(),
            repeats=max(1, args.num_deals // 30),
            seed=args.seed,
            deterministic_candidate=args.deterministic,
        )
        vs_pass = 100.0 * evaluate_leduc_duplicate(
            candidate,
            LeducPassiveAgent(),
            repeats=max(1, args.num_deals // 30),
            seed=args.seed + 1,
            deterministic_candidate=args.deterministic,
        )
        print(
            f"Leduc Duplicate Report ({candidate.name}): "
            f"vs LeducRandomLegal = {vs_rand:+.2f} chips/100 | "
            f"vs LeducPassive = {vs_pass:+.2f} chips/100"
        )
        return 0

    if args.tournament:
        return _run_tournament_eval(candidate, args)

    player_counts = _parse_int_list(args.num_players)
    opponents_raw = (
        args.opponents
        if args.opponents is not None
        else "random,calling_station,nit,tag,lag"
    )
    opp_kinds = [k.strip() for k in opponents_raw.split(",") if k.strip()]

    report_rows: list[tuple[str, DuplicateEvalResult]] = []
    for n_players in player_counts:
        for opp_kind in opp_kinds:
            opponents = [
                _resolve_eval_agent(opp_kind, args) for _ in range(n_players - 1)
            ]
            if isinstance(opponents[0], TabularLeducCFRAgent) or (
                isinstance(opponents[0], NeuralPolicyAgent)
                and opponents[0].action_dim == 3
            ):
                raise ValueError(
                    f"Opponent {opp_kind!r} is a 3-action Leduc policy and cannot be paired "
                    "with an NLHE candidate"
                )
            opp_label = opponents[0].name
            res = evaluate_duplicate_deal(
                candidate=candidate,
                opponents=opponents,
                num_players=n_players,
                num_deals=args.num_deals,
                seed=args.seed,
                deterministic_candidate=args.deterministic,
            )
            report_rows.append((opp_label, res))

    print(format_duplicate_report_table(report_rows))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Unified dispatcher for ``python -m pokerguac.agents.cli {train,eval} ...``."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in ("-h", "--help"):
        print("Usage: python -m pokerguac.agents.cli {train,eval} [options]")
        return 0
    subcmd = args_list[0].strip().lower()
    if subcmd == "train":
        return train_main(args_list[1:])
    if subcmd == "eval":
        return eval_main(args_list[1:])
    raise SystemExit(
        f"Unknown subcommand {args_list[0]!r}; expected 'train' or 'eval'."
    )


if __name__ == "__main__":
    raise SystemExit(main())
