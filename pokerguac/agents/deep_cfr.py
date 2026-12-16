"""Deep Counterfactual Regret Minimization (Brown, Lerer, Gross & Sandholm, ICML 2019).

Implements External-Sampling MCCFR (Algorithm 1) with Vitter Algorithm R reservoir sampling,
Linear-CFR t-weighted Residual Advantage Networks re-initialized from scratch each iteration,
and final Strategy Network distillation into MaskedActorCritic + NeuralPolicyAgent.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pokerguac.agents.network import (
    MaskedActorCritic,
    NeuralPolicyAgent,
    ResidualMLPBlock,
    _extract_nlhe_card_and_stack_features,
)
from pokerguac.core.engine import PokerEngine
from pokerguac.core.pots import DEFAULT_ANTE, DEFAULT_BB, DEFAULT_SB
from pokerguac.core.state import MAX_SEATS, MIN_SEATS
from pokerguac.envs.encoder import ACTION_DIM, OBS_DIM, encode_observation
from pokerguac.envs.leduc import (
    LEDUC_ACTION_DIM,
    LEDUC_NUM_CARDS,
    LEDUC_OBS_DIM,
    LeducHoldemGame,
)

_REGRET_POS_EPS: float = 1e-8
_MAX_INFERENCE_CACHE_ENTRIES: int = 32_768
_DEFAULT_NLHE_MAX_TRAVERSER_DEPTH: int = 4
_UNSET_DEPTH: object = object()

_ALL_LEDUC_DEALS: tuple[tuple[int, int, int], ...] = tuple(
    (c0, c1, cb)
    for c0 in range(LEDUC_NUM_CARDS)
    for c1 in range(LEDUC_NUM_CARDS)
    if c1 != c0
    for cb in range(LEDUC_NUM_CARDS)
    if cb != c0 and cb != c1
)


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    iv = int(value)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


@contextmanager
def _single_thread_cpu_small_net(
    device: torch.device,
    batch_size: int,
    hidden_dim: int,
) -> Iterator[None]:
    """Avoid OpenMP barrier overhead on small CPU MLPs while restoring thread count on exit."""
    prev_threads = torch.get_num_threads()
    adjust = (
        device.type == "cpu"
        and prev_threads > 1
        and batch_size <= 512
        and hidden_dim <= 256
    )
    if adjust:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if adjust:
            torch.set_num_threads(prev_threads)


class ReservoirBuffer:
    """Vitter Algorithm R uniform reservoir buffer backed by contiguous NumPy arrays.

    Stores ``(obs: float32[N, D], mask: bool[N, A], iteration: float32[N], target: float32[N, A])``
    across all CFR iterations ``t = 1..T`` so every seen sample is retained with equal
    marginal probability ``min(1, capacity / total_seen)``.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        cap = _validate_positive_int(capacity, "capacity")
        d_obs = _validate_positive_int(obs_dim, "obs_dim")
        d_act = _validate_positive_int(action_dim, "action_dim")

        self._capacity: int = cap
        self._obs_dim: int = d_obs
        self._action_dim: int = d_act
        self._rng: np.random.Generator = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )

        self.obs: np.ndarray = np.zeros((cap, d_obs), dtype=np.float32)
        self.mask: np.ndarray = np.zeros((cap, d_act), dtype=bool)
        self.iteration: np.ndarray = np.zeros((cap,), dtype=np.float32)
        self.target: np.ndarray = np.zeros((cap, d_act), dtype=np.float32)

        self._size: int = 0
        self._total_seen: int = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def size(self) -> int:
        return self._size

    @property
    def total_seen(self) -> int:
        return self._total_seen

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        """Reset valid count and total seen counter without reallocating backing arrays."""
        self._size = 0
        self._total_seen = 0

    def push(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        iteration: float | int,
        target: np.ndarray,
    ) -> bool:
        """Insert one sample via Vitter Algorithm R; return True if stored in the reservoir."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        mask_arr = np.asarray(mask, dtype=bool)
        target_arr = np.asarray(target, dtype=np.float32)
        iter_val = float(iteration)

        if obs_arr.shape != (self._obs_dim,):
            raise ValueError(
                f"Expected obs shape ({self._obs_dim},), got {obs_arr.shape}"
            )
        if mask_arr.shape != (self._action_dim,):
            raise ValueError(
                f"Expected mask shape ({self._action_dim},), got {mask_arr.shape}"
            )
        if target_arr.shape != (self._action_dim,):
            raise ValueError(
                f"Expected target shape ({self._action_dim},), got {target_arr.shape}"
            )
        if not np.any(mask_arr):
            raise ValueError("mask must have at least one legal action")
        if not np.isfinite(iter_val) or iter_val <= 0.0:
            raise ValueError(f"iteration must be finite and > 0, got {iteration!r}")

        k = self._total_seen
        self._total_seen = k + 1
        if k < self._capacity:
            slot = k
            self._size = k + 1
        else:
            slot = int(self._rng.integers(0, k + 1))
            if slot >= self._capacity:
                return False

        self.obs[slot] = obs_arr
        self.mask[slot] = mask_arr
        self.iteration[slot] = np.float32(iter_val)
        self.target[slot] = target_arr
        return True

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a uniform random minibatch ``(obs, mask, iteration, target)`` from stored rows."""
        if self._size == 0:
            raise RuntimeError("Cannot sample from an empty ReservoirBuffer")
        b_size = _validate_positive_int(batch_size, "batch_size")
        generator = self._rng if rng is None else rng
        idx = generator.integers(0, self._size, size=b_size)
        return (
            self.obs[idx],
            self.mask[idx],
            self.iteration[idx],
            self.target[idx],
        )


def _regret_matching_1d(adv_row: np.ndarray, mask_row: np.ndarray) -> np.ndarray:
    if not np.any(mask_row):
        raise ValueError("mask must contain at least one legal action")
    legal_adv = adv_row[mask_row]
    if not np.all(np.isfinite(legal_adv)):
        raise ValueError("advantages on legal actions must be finite")

    pos = np.where(mask_row, np.maximum(adv_row, 0.0), 0.0)
    pos_sum = float(pos.sum())
    if pos_sum > _REGRET_POS_EPS:
        probs = (pos / pos_sum).astype(np.float32)
        probs = np.where(mask_row, probs, np.float32(0.0))
        renorm = float(probs.sum())
        if renorm > 0.0:
            probs = (probs / np.float32(renorm)).astype(np.float32)
        return probs

    max_legal = float(np.max(legal_adv))
    min_legal = float(np.min(legal_adv))
    if max_legal == min_legal:
        legal_count = float(np.count_nonzero(mask_row))
        return np.where(
            mask_row,
            np.float32(1.0 / legal_count),
            np.float32(0.0),
        ).astype(np.float32, copy=False)

    masked_scores = np.where(mask_row, adv_row, -np.inf)
    best_action = int(np.argmax(masked_scores))
    out = np.zeros(adv_row.shape, dtype=np.float32)
    out[best_action] = np.float32(1.0)
    return out


def regret_matching(advantages: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Convert predicted advantages into a legal action distribution (Brown et al. 2019).

    - Illegal actions receive strictly ``0.0`` probability.
    - If ``sum(max(0, adv[legal])) > 1e-8``, normalize ``max(0, adv)`` over ``mask``.
    - Else if ``max(adv[legal]) == min(adv[legal])`` (e.g. all zeros on ``t=1``), return uniform over ``mask``.
    - Else put ``1.0`` on ``argmax_{a in legal} adv[a]``.
    """
    adv_arr = np.asarray(advantages, dtype=np.float64)
    mask_arr = np.asarray(mask, dtype=bool)
    if adv_arr.shape != mask_arr.shape:
        raise ValueError(
            f"advantages shape {adv_arr.shape} must match mask shape {mask_arr.shape}"
        )
    if adv_arr.ndim == 1:
        if adv_arr.shape[0] == 0:
            raise ValueError("advantages must be non-empty")
        return _regret_matching_1d(adv_arr, mask_arr)
    if adv_arr.ndim == 2:
        if adv_arr.shape[1] == 0:
            raise ValueError("advantages trailing action dim must be > 0")
        out = np.empty(adv_arr.shape, dtype=np.float32)
        for row_i in range(adv_arr.shape[0]):
            out[row_i] = _regret_matching_1d(adv_arr[row_i], mask_arr[row_i])
        return out
    raise ValueError(f"Expected 1D or 2D advantages array, got ndim={adv_arr.ndim}")


class AdvantageNetwork(nn.Module):
    """Residual LayerNorm+SiLU MLP predicting counterfactual action advantages ``R(I, a)``."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        augment_nlhe_features: bool = True,
    ) -> None:
        super().__init__()
        if obs_dim <= 0:
            raise ValueError(f"obs_dim must be > 0, got {obs_dim}")
        if action_dim <= 0:
            raise ValueError(f"action_dim must be > 0, got {action_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")

        self.obs_dim: int = int(obs_dim)
        self.action_dim: int = int(action_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.num_blocks: int = int(num_blocks)
        self.augment_nlhe_features: bool = bool(
            augment_nlhe_features and self.obs_dim == OBS_DIM
        )
        extra_dim = 164 if self.augment_nlhe_features else 0
        self._input_dim: int = self.obs_dim + extra_dim

        self.in_proj = nn.Linear(self._input_dim, self.hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(self.hidden_dim) for _ in range(self.num_blocks)]
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.act = nn.SiLU()
        self.head = nn.Linear(self.hidden_dim, self.action_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Re-initialize all network weights from scratch."""
        nn.init.orthogonal_(self.in_proj.weight, gain=float(np.sqrt(2.0)))
        nn.init.zeros_(self.in_proj.bias)
        for block in self.blocks:
            assert isinstance(block, ResidualMLPBlock)
            block._reset_parameters()
        self.norm.reset_parameters()
        nn.init.orthogonal_(self.head.weight, gain=1.0)
        nn.init.zeros_(self.head.bias)

    def config_dict(self) -> dict[str, int | bool]:
        """Return serializable constructor kwargs."""
        return {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "augment_nlhe_features": self.augment_nlhe_features,
        }

    def _augment_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.augment_nlhe_features:
            return obs
        return torch.cat(
            [obs, _extract_nlhe_card_and_stack_features(obs[..., :OBS_DIM])],
            dim=-1,
        )

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict per-action counterfactual advantages; zero illegal actions if mask is supplied."""
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected obs trailing dim {self.obs_dim}, got {obs.shape[-1]}"
            )
        h = self.in_proj(self._augment_obs(obs))
        for block in self.blocks:
            h = block(h)
        raw_adv = self.head(self.act(self.norm(h)))
        if action_mask is None:
            return raw_adv
        mask_bool = action_mask.to(device=raw_adv.device, dtype=torch.bool)
        if mask_bool.shape != raw_adv.shape:
            raise ValueError(
                f"action_mask shape {tuple(mask_bool.shape)} must match output shape "
                f"{tuple(raw_adv.shape)}"
            )
        return torch.where(mask_bool, raw_adv, torch.zeros_like(raw_adv))


def train_advantage_network(
    net: AdvantageNetwork,
    buffer: ReservoirBuffer,
    *,
    batch_steps: int = 250,
    batch_size: int = 256,
    lr: float = 1e-3,
    grad_clip: float = 10.0,
    loss_type: Literal["mse", "huber"] = "mse",
    huber_delta: float = 25.0,
    device: str | torch.device = "cpu",
    rng: np.random.Generator | None = None,
) -> float:
    """Train ``AdvantageNetwork`` on ``M_V`` with Linear-CFR ``t``-weighted masked Huber/MSE loss."""
    n = len(buffer)
    if n == 0 or batch_steps <= 0:
        net.eval()
        return 0.0

    loss_key = loss_type.strip().lower()
    if loss_key not in ("mse", "huber"):
        raise ValueError(f"loss_type must be 'mse' or 'huber', got {loss_type!r}")
    if huber_delta <= 0.0:
        raise ValueError(f"huber_delta must be > 0, got {huber_delta}")

    target_device = torch.device(device)
    net.to(target_device)
    net.train()

    generator = np.random.default_rng() if rng is None else rng
    eff_batch = min(int(batch_size), n)
    steps = int(batch_steps)

    obs_all = torch.from_numpy(buffer.obs[:n]).to(
        device=target_device, dtype=torch.float32
    )
    mask_all = torch.from_numpy(buffer.mask[:n]).to(
        device=target_device, dtype=torch.bool
    )
    iter_all = torch.from_numpy(buffer.iteration[:n]).to(
        device=target_device, dtype=torch.float32
    )
    target_all = torch.from_numpy(buffer.target[:n]).to(
        device=target_device, dtype=torch.float32
    )

    mask_f = mask_all.to(dtype=torch.float32)
    legal_counts = torch.clamp(mask_f.sum(dim=-1, keepdim=True), min=1.0)
    mask_weights_all = mask_f / legal_counts
    w_all = iter_all / torch.clamp(iter_all.mean(), min=1e-8)

    total_samples = steps * eff_batch
    num_epochs = (total_samples + n - 1) // n
    flat_indices = np.concatenate([generator.permutation(n) for _ in range(num_epochs)])[
        :total_samples
    ]
    all_indices = torch.as_tensor(
        flat_indices.reshape(steps, eff_batch),
        dtype=torch.long,
        device=target_device,
    )

    optimizer = torch.optim.Adam(net.parameters(), lr=float(lr))
    total_loss = 0.0

    with _single_thread_cpu_small_net(target_device, eff_batch, net.hidden_dim):
        for step_idx in range(steps):
            idx = all_indices[step_idx]
            obs_b = obs_all[idx]
            target_b = target_all[idx]
            mask_w_b = mask_weights_all[idx]
            w = w_all[idx]

            optimizer.zero_grad(set_to_none=True)
            pred = net(obs_b)
            if loss_key == "mse":
                elem_loss = (pred - target_b).pow(2)
            else:
                elem_loss = F.huber_loss(
                    pred,
                    target_b,
                    reduction="none",
                    delta=float(huber_delta),
                )
            per_sample = (elem_loss * mask_w_b).sum(dim=-1)
            loss = (w * per_sample).mean()
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=float(grad_clip))
            optimizer.step()
            total_loss += float(loss.detach().item())

    net.eval()
    return total_loss / float(steps)


def distill_strategy_network(
    model: MaskedActorCritic,
    buffer: ReservoirBuffer,
    *,
    batch_steps: int = 1_500,
    batch_size: int = 256,
    lr: float = 1e-3,
    grad_clip: float = 1.0,
    device: str | torch.device = "cpu",
    rng: np.random.Generator | None = None,
) -> float:
    """Distill average strategy ``M_Pi`` into ``MaskedActorCritic`` via ``t``-weighted soft CE."""
    n = len(buffer)
    if n == 0 or batch_steps <= 0:
        model.eval()
        return 0.0

    target_device = torch.device(device)
    model.to(target_device)
    model.train()

    generator = np.random.default_rng() if rng is None else rng
    eff_batch = min(int(batch_size), n)
    steps = int(batch_steps)

    obs_all = torch.from_numpy(buffer.obs[:n]).to(
        device=target_device, dtype=torch.float32
    )
    mask_all = torch.from_numpy(buffer.mask[:n]).to(
        device=target_device, dtype=torch.bool
    )
    iter_all = torch.from_numpy(buffer.iteration[:n]).to(
        device=target_device, dtype=torch.float32
    )
    raw_target_all = torch.from_numpy(buffer.target[:n]).to(
        device=target_device, dtype=torch.float32
    )
    safe_target_all = torch.where(
        mask_all,
        torch.clamp(raw_target_all, min=0.0),
        torch.zeros_like(raw_target_all),
    )
    target_sums = torch.clamp(safe_target_all.sum(dim=-1, keepdim=True), min=1e-8)
    safe_target_all = safe_target_all / target_sums
    w_all = iter_all / torch.clamp(iter_all.mean(), min=1e-8)

    total_samples = steps * eff_batch
    num_epochs = (total_samples + n - 1) // n
    flat_indices = np.concatenate([generator.permutation(n) for _ in range(num_epochs)])[
        :total_samples
    ]
    all_indices = torch.as_tensor(
        flat_indices.reshape(steps, eff_batch),
        dtype=torch.long,
        device=target_device,
    )

    actor_params = [
        param
        for param_name, param in model.named_parameters()
        if param_name.startswith("actor_") and param.requires_grad
    ]
    if not actor_params:
        actor_params = [param for param in model.parameters() if param.requires_grad]

    optimizer = torch.optim.Adam(actor_params, lr=float(lr))
    total_loss = 0.0

    with _single_thread_cpu_small_net(target_device, eff_batch, model.hidden_dim):
        for step_idx in range(steps):
            idx = all_indices[step_idx]
            obs_b = obs_all[idx]
            mask_b = mask_all[idx]
            target_b = safe_target_all[idx]
            w = w_all[idx]

            optimizer.zero_grad(set_to_none=True)
            masked_logits = model.actor_logits(obs_b, mask_b)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            per_sample_ce = -torch.where(
                mask_b,
                target_b * log_probs,
                torch.zeros_like(log_probs),
            ).sum(dim=-1)
            loss = (w * per_sample_ce).mean()
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(actor_params, max_norm=float(grad_clip))
            optimizer.step()
            total_loss += float(loss.detach().item())

    model.eval()
    return total_loss / float(steps)


@dataclass(frozen=True)
class DeepCFRIterationMetrics:
    """Telemetry snapshot recorded at the end of a single Deep CFR iteration."""

    iteration: int
    traversals: int
    advantage_loss: float
    advantage_buffer_size: int
    strategy_buffer_size: int
    elapsed_sec: float


class DeepCFRTrainer:
    """Brown, Lerer, Gross & Sandholm (ICML 2019) External-Sampling Deep CFR trainer.

    Supports both 2-player Leduc Hold'em (``game="leduc"``, per-player Advantage Networks
    ``(p=0, p=1)`` + shared Strategy Buffer ``M_Pi``) and 2..9-player No-Limit Hold'em
    (``game="nlhe"``, universal ego-centric 268-dim Advantage Buffer ``M_V`` and Strategy
    Buffer ``M_Pi`` across variable table sizes and 100 BB / 10-250 BB stack regimes).
    """

    def __init__(
        self,
        game: Literal["leduc", "nlhe"] = "nlhe",
        *,
        hidden_dim: int | None = None,
        num_blocks: int | None = None,
        reservoir_capacity: int = 200_000,
        traversals_per_iter: int = 300,
        advantage_train_steps: int | None = None,
        strategy_train_steps: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        grad_clip: float = 10.0,
        advantage_loss: Literal["mse", "huber"] = "mse",
        huber_delta: float = 25.0,
        table_sizes: Sequence[int] = (2, 3, 6, 9),
        standard_stack_prob: float = 0.5,
        standard_stack_bb: int = 100,
        stack_range_bb: tuple[int, int] = (10, 250),
        sb: int = DEFAULT_SB,
        bb: int = DEFAULT_BB,
        ante: int = DEFAULT_ANTE,
        max_traverser_depth: int | None | object = _UNSET_DEPTH,
        device: str | torch.device = "cpu",
        seed: int | None = 42,
    ) -> None:
        game_key = game.strip().lower()
        if game_key not in ("leduc", "nlhe"):
            raise ValueError(f"game must be 'leduc' or 'nlhe', got {game!r}")
        loss_key = advantage_loss.strip().lower()
        if loss_key not in ("mse", "huber"):
            raise ValueError(
                f"advantage_loss must be 'mse' or 'huber', got {advantage_loss!r}"
            )

        self.game: Literal["leduc", "nlhe"] = game_key  # type: ignore[assignment]
        self.obs_dim: int = LEDUC_OBS_DIM if game_key == "leduc" else OBS_DIM
        self.action_dim: int = LEDUC_ACTION_DIM if game_key == "leduc" else ACTION_DIM

        resolved_hidden = (
            (64 if game_key == "leduc" else 128)
            if hidden_dim is None
            else _validate_positive_int(hidden_dim, "hidden_dim")
        )
        if num_blocks is None:
            resolved_blocks = 1 if game_key == "leduc" else 2
        else:
            if isinstance(num_blocks, bool) or not isinstance(
                num_blocks, (Integral, np.integer)
            ):
                raise ValueError(f"num_blocks must be an integer >= 0, got {num_blocks!r}")
            resolved_blocks = int(num_blocks)
            if resolved_blocks < 0:
                raise ValueError(f"num_blocks must be >= 0, got {resolved_blocks}")

        resolved_adv_steps = (
            (150 if game_key == "leduc" else 250)
            if advantage_train_steps is None
            else _validate_positive_int(advantage_train_steps, "advantage_train_steps")
        )
        resolved_strat_steps = (
            (600 if game_key == "leduc" else 1_500)
            if strategy_train_steps is None
            else _validate_positive_int(strategy_train_steps, "strategy_train_steps")
        )
        resolved_batch_size = (
            256
            if batch_size is None
            else _validate_positive_int(batch_size, "batch_size")
        )
        resolved_lr = (3e-3 if game_key == "leduc" else 1e-3) if lr is None else float(lr)

        self.hidden_dim: int = resolved_hidden
        self.num_blocks: int = resolved_blocks
        self.reservoir_capacity: int = _validate_positive_int(
            reservoir_capacity, "reservoir_capacity"
        )
        self.traversals_per_iter: int = _validate_positive_int(
            traversals_per_iter, "traversals_per_iter"
        )
        self.advantage_train_steps: int = resolved_adv_steps
        self.strategy_train_steps: int = resolved_strat_steps
        self.batch_size: int = resolved_batch_size

        if resolved_lr <= 0.0 or not np.isfinite(resolved_lr):
            raise ValueError(f"lr must be finite and > 0, got {resolved_lr}")
        if grad_clip < 0.0 or not np.isfinite(grad_clip):
            raise ValueError(f"grad_clip must be finite and >= 0, got {grad_clip}")
        if huber_delta <= 0.0 or not np.isfinite(huber_delta):
            raise ValueError(f"huber_delta must be finite and > 0, got {huber_delta}")

        self.lr: float = resolved_lr
        self.grad_clip: float = float(grad_clip)
        self.advantage_loss: Literal["mse", "huber"] = loss_key  # type: ignore[assignment]
        self.huber_delta: float = float(huber_delta)

        validated_sizes = tuple(int(s) for s in table_sizes)
        if not validated_sizes:
            raise ValueError("table_sizes must be non-empty")
        for n_p in validated_sizes:
            if not (MIN_SEATS <= n_p <= MAX_SEATS):
                raise ValueError(
                    f"table_sizes entries must be in {MIN_SEATS}..{MAX_SEATS}, got {n_p}"
                )
        self.table_sizes: tuple[int, ...] = validated_sizes

        if not (0.0 <= float(standard_stack_prob) <= 1.0):
            raise ValueError(
                f"standard_stack_prob must be in [0, 1], got {standard_stack_prob}"
            )
        min_bb, max_bb = int(stack_range_bb[0]), int(stack_range_bb[1])
        if min_bb < 1 or max_bb < min_bb:
            raise ValueError(
                f"Invalid stack_range_bb={stack_range_bb!r}; expected 1 <= min_bb <= max_bb"
            )
        self.standard_stack_prob: float = float(standard_stack_prob)
        self.standard_stack_bb: int = _validate_positive_int(
            standard_stack_bb, "standard_stack_bb"
        )
        self.stack_range_bb: tuple[int, int] = (min_bb, max_bb)
        self.sb: int = _validate_positive_int(sb, "sb")
        self.bb: int = _validate_positive_int(bb, "bb")
        self.ante: int = int(ante)
        if self.ante < 0 or self.bb < self.sb:
            raise ValueError(
                f"Invalid blinds (sb={self.sb}, bb={self.bb}, ante={self.ante})"
            )

        if max_traverser_depth is _UNSET_DEPTH:
            self.max_traverser_depth: int | None = (
                None if game_key == "leduc" else _DEFAULT_NLHE_MAX_TRAVERSER_DEPTH
            )
        elif max_traverser_depth is None:
            self.max_traverser_depth = None
        else:
            self.max_traverser_depth = _validate_positive_int(
                max_traverser_depth, "max_traverser_depth"
            )

        self.device: torch.device = torch.device(device)
        self.seed: int | None = None if seed is None else int(seed)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)

        num_adv_nets = 2 if game_key == "leduc" else 1
        self.advantage_buffers: tuple[ReservoirBuffer, ...] = tuple(
            ReservoirBuffer(
                capacity=self.reservoir_capacity,
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                seed=np.random.default_rng(int(self._rng.integers(0, 2**31 - 1))),
            )
            for _ in range(num_adv_nets)
        )
        self.strategy_buffer: ReservoirBuffer = ReservoirBuffer(
            capacity=self.reservoir_capacity,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            seed=np.random.default_rng(int(self._rng.integers(0, 2**31 - 1))),
        )

        self.advantage_nets: list[AdvantageNetwork] = [
            self._new_advantage_network() for _ in range(num_adv_nets)
        ]
        self._advantage_trained: list[bool] = [False] * num_adv_nets
        self._adv_caches: list[dict[bytes, np.ndarray]] = [
            {} for _ in range(num_adv_nets)
        ]

        self.strategy_model: MaskedActorCritic = self._new_strategy_network()
        self.last_strategy_loss: float = 0.0
        self.policy_agent: NeuralPolicyAgent | None = None

        self.iteration: int = 0
        self.total_traversals: int = 0
        self.history: list[DeepCFRIterationMetrics] = []

        # Leduc stratified deal shoe and NLHE format/seat cursors + telemetry.
        self._leduc_deal_order: np.ndarray = np.empty(0, dtype=np.int64)
        self._leduc_deal_pos: int = 0
        self._table_size_cursor: int = 0
        self._seat_cursors: dict[int, int] = {n_p: 0 for n_p in self.table_sizes}
        self.observed_table_sizes: set[int] = set()
        self.observed_traverser_seats: set[int] = set()
        self.standard_stack_hands: int = 0
        self.variable_stack_hands: int = 0

    @property
    def advantage_buffer(self) -> ReservoirBuffer:
        """Primary Advantage Buffer ``M_V`` (universal NLHE buffer or Player 0 buffer on Leduc)."""
        return self.advantage_buffers[0]

    def _next_torch_seed(self) -> int:
        return int(self._rng.integers(0, 2**31 - 1))

    def _new_advantage_network(self) -> AdvantageNetwork:
        net_seed = self._next_torch_seed()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(net_seed)
            net = AdvantageNetwork(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=self.hidden_dim,
                num_blocks=self.num_blocks,
                augment_nlhe_features=(self.game == "nlhe"),
            )
        net.to(self.device)
        net.eval()
        return net

    def _new_strategy_network(self) -> MaskedActorCritic:
        net_seed = self._next_torch_seed()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(net_seed)
            model = MaskedActorCritic(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=self.hidden_dim,
                num_blocks=self.num_blocks,
            )
        model.to(self.device)
        model.eval()
        return model

    def _predict_advantages(self, net_idx: int, obs: np.ndarray) -> np.ndarray:
        if not self._advantage_trained[net_idx]:
            return np.zeros(self.action_dim, dtype=np.float32)

        cache = self._adv_caches[net_idx]
        key = obs.tobytes()
        cached = cache.get(key)
        if cached is not None:
            return cached

        net = self.advantage_nets[net_idx]
        with torch.inference_mode():
            obs_t = (
                torch.from_numpy(obs)
                .to(device=self.device, dtype=torch.float32)
                .unsqueeze(0)
            )
            adv = net(obs_t).squeeze(0).cpu().numpy().astype(np.float32, copy=True)

        if len(cache) < _MAX_INFERENCE_CACHE_ENTRIES:
            cache[key] = adv
        return adv

    def _sample_action(self, sigma: np.ndarray, mask: np.ndarray) -> int:
        probs_64 = np.where(mask, np.maximum(sigma.astype(np.float64), 0.0), 0.0)
        total = float(probs_64.sum())
        if total <= 0.0:
            legal = np.flatnonzero(mask)
            return int(legal[int(self._rng.integers(0, len(legal)))])
        probs_64 /= total
        # Fast scalar inverse-CDF draw avoids per-node numpy.choice array allocations.
        u = float(self._rng.random())
        acc = 0.0
        last_legal = 0
        for act_idx in range(self.action_dim):
            if mask[act_idx]:
                last_legal = act_idx
                acc += float(probs_64[act_idx])
                if u < acc:
                    return act_idx
        return last_legal

    def _next_leduc_deal(self) -> tuple[int, int, int]:
        if self._leduc_deal_pos >= len(self._leduc_deal_order):
            self._leduc_deal_order = self._rng.permutation(len(_ALL_LEDUC_DEALS))
            self._leduc_deal_pos = 0
        deal_idx = int(self._leduc_deal_order[self._leduc_deal_pos])
        self._leduc_deal_pos += 1
        return _ALL_LEDUC_DEALS[deal_idx]

    def _traverse_leduc(
        self,
        game: LeducHoldemGame,
        traverser: int,
        iteration: int,
    ) -> float:
        if game.is_terminal:
            return float(game.payoffs[traverser])

        assert game.current_player is not None
        player = int(game.current_player)
        obs = game.encode_observation(player)
        mask = game.action_mask(player).astype(bool)
        adv = self._predict_advantages(player, obs)
        sigma = regret_matching(adv, mask)

        if player == traverser:
            action_utils = np.zeros(LEDUC_ACTION_DIM, dtype=np.float64)
            for act_idx in range(LEDUC_ACTION_DIM):
                if not mask[act_idx]:
                    continue
                child = game.clone()
                child.step(act_idx)
                action_utils[act_idx] = self._traverse_leduc(
                    child, traverser, iteration
                )

            node_util = float(np.dot(sigma.astype(np.float64), action_utils))
            regrets = np.where(
                mask,
                (action_utils - node_util).astype(np.float32),
                np.float32(0.0),
            )
            self.advantage_buffers[traverser].push(
                obs, mask, float(iteration), regrets
            )
            return node_util

        self.strategy_buffer.push(obs, mask, float(iteration), sigma)
        chosen = self._sample_action(sigma, mask)
        game.step(chosen)
        return self._traverse_leduc(game, traverser, iteration)

    def _sample_nlhe_hand(self) -> tuple[PokerEngine, int]:
        for _ in range(32):
            n_players = self.table_sizes[
                self._table_size_cursor % len(self.table_sizes)
            ]
            self._table_size_cursor += 1
            self.observed_table_sizes.add(n_players)

            if float(self._rng.random()) < self.standard_stack_prob:
                self.standard_stack_hands += 1
                stacks = [self.standard_stack_bb * self.bb] * n_players
            else:
                self.variable_stack_hands += 1
                min_bb, max_bb = self.stack_range_bb
                bbs = self._rng.integers(min_bb, max_bb + 1, size=n_players)
                stacks = [int(bb_amt) * self.bb for bb_amt in bbs]

            engine = PokerEngine(
                max_seats=n_players,
                sb=self.sb,
                bb=self.bb,
                ante=self.ante,
            )
            for seat_idx in range(n_players):
                engine.seat_player(seat_idx, f"p{seat_idx}", stacks[seat_idx])

            btn = int(self._rng.integers(0, n_players))
            engine.button_seat = (btn - 1) % n_players
            hand_seed = int(self._rng.integers(0, 2**31 - 1))
            engine.start_hand(seed=hand_seed)

            if engine.hand_in_progress and engine.actor_seat is not None:
                seat_cursor = self._seat_cursors[n_players]
                traverser_seat = seat_cursor % n_players
                self._seat_cursors[n_players] = seat_cursor + 1
                self.observed_traverser_seats.add(traverser_seat)
                return engine, traverser_seat

        raise RuntimeError("Failed to initialize an active NLHE hand for Deep CFR")

    def _traverse_nlhe(
        self,
        engine: PokerEngine,
        traverser_seat: int,
        iteration: int,
        traverser_depth: int = 0,
    ) -> float:
        if not engine.hand_in_progress:
            return float(engine.rewards_bb[traverser_seat])

        assert engine.actor_seat is not None
        actor = int(engine.actor_seat)
        spec = engine.legal_actions()
        mask = np.asarray(spec.action_mask, dtype=bool)
        obs = encode_observation(engine, actor)
        adv = self._predict_advantages(0, obs)
        sigma = regret_matching(adv, mask)

        if actor == traverser_seat:
            if (
                self.max_traverser_depth is not None
                and traverser_depth >= self.max_traverser_depth
            ):
                chosen = self._sample_action(sigma, mask)
                engine.step(chosen)
                return self._traverse_nlhe(
                    engine, traverser_seat, iteration, traverser_depth + 1
                )

            action_utils = np.zeros(ACTION_DIM, dtype=np.float64)
            for act_idx in range(ACTION_DIM):
                if not mask[act_idx]:
                    continue
                child = engine.clone()
                child.step(act_idx)
                action_utils[act_idx] = self._traverse_nlhe(
                    child, traverser_seat, iteration, traverser_depth + 1
                )

            node_util = float(np.dot(sigma.astype(np.float64), action_utils))
            regrets = np.where(
                mask,
                (action_utils - node_util).astype(np.float32),
                np.float32(0.0),
            )
            self.advantage_buffers[0].push(obs, mask, float(iteration), regrets)
            return node_util

        self.strategy_buffer.push(obs, mask, float(iteration), sigma)
        chosen = self._sample_action(sigma, mask)
        engine.step(chosen)
        return self._traverse_nlhe(engine, traverser_seat, iteration, traverser_depth)

    def step_iteration(self) -> DeepCFRIterationMetrics:
        """Run one External-Sampling Deep CFR iteration ``t`` and re-train AdvantageNetwork(s)."""
        t0 = time.perf_counter()
        self.iteration += 1
        t = self.iteration
        losses: list[float] = []
        iter_traversals = 0

        if self.game == "leduc":
            for player in (0, 1):
                with _single_thread_cpu_small_net(self.device, 1, self.hidden_dim):
                    for _ in range(self.traversals_per_iter):
                        cards = self._next_leduc_deal()
                        game = LeducHoldemGame().reset(cards=cards)
                        self._traverse_leduc(game, traverser=player, iteration=t)
                        iter_traversals += 1

                fresh_net = self._new_advantage_network()
                loss_p = train_advantage_network(
                    fresh_net,
                    self.advantage_buffers[player],
                    batch_steps=self.advantage_train_steps,
                    batch_size=self.batch_size,
                    lr=self.lr,
                    grad_clip=self.grad_clip,
                    loss_type=self.advantage_loss,
                    huber_delta=self.huber_delta,
                    device=self.device,
                    rng=self._rng,
                )
                self.advantage_nets[player] = fresh_net
                self._advantage_trained[player] = True
                self._adv_caches[player].clear()
                losses.append(loss_p)
        else:
            with _single_thread_cpu_small_net(self.device, 1, self.hidden_dim):
                for _ in range(self.traversals_per_iter):
                    engine, traverser_seat = self._sample_nlhe_hand()
                    self._traverse_nlhe(
                        engine, traverser_seat=traverser_seat, iteration=t
                    )
                    iter_traversals += 1

            fresh_net = self._new_advantage_network()
            loss_nlhe = train_advantage_network(
                fresh_net,
                self.advantage_buffers[0],
                batch_steps=self.advantage_train_steps,
                batch_size=self.batch_size,
                lr=self.lr,
                grad_clip=self.grad_clip,
                loss_type=self.advantage_loss,
                huber_delta=self.huber_delta,
                device=self.device,
                rng=self._rng,
            )
            self.advantage_nets[0] = fresh_net
            self._advantage_trained[0] = True
            self._adv_caches[0].clear()
            losses.append(loss_nlhe)

        self.total_traversals += iter_traversals
        self.policy_agent = None
        elapsed = time.perf_counter() - t0
        adv_buf_total = sum(len(buf) for buf in self.advantage_buffers)
        metrics = DeepCFRIterationMetrics(
            iteration=t,
            traversals=iter_traversals,
            advantage_loss=float(np.mean(losses)) if losses else 0.0,
            advantage_buffer_size=adv_buf_total,
            strategy_buffer_size=len(self.strategy_buffer),
            elapsed_sec=elapsed,
        )
        self.history.append(metrics)
        return metrics

    def _build_metadata(
        self,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "algorithm": "deep_cfr",
            "game": self.game,
            "iterations": self.iteration,
            "traversals_per_iter": self.traversals_per_iter,
            "total_traversals": self.total_traversals,
            "advantage_train_steps": self.advantage_train_steps,
            "strategy_train_steps": self.strategy_train_steps,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "advantage_loss": self.advantage_loss,
            "reservoir_capacity": self.reservoir_capacity,
            "strategy_buffer_size": len(self.strategy_buffer),
            "strategy_buffer_seen": self.strategy_buffer.total_seen,
            "last_strategy_loss": self.last_strategy_loss,
        }
        if self.game == "nlhe":
            meta["table_sizes"] = list(self.table_sizes)
            meta["standard_stack_prob"] = self.standard_stack_prob
            meta["standard_stack_bb"] = self.standard_stack_bb
            meta["stack_range_bb"] = list(self.stack_range_bb)
        if extra is not None:
            meta.update(extra)
        return meta

    def distill_strategy(
        self,
        strategy_train_steps: int | None = None,
        *,
        name: str = "DeepCFR",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> NeuralPolicyAgent:
        """Distill ``M_Pi`` into a fresh ``MaskedActorCritic`` and wrap in ``NeuralPolicyAgent``."""
        steps = (
            self.strategy_train_steps
            if strategy_train_steps is None
            else _validate_positive_int(strategy_train_steps, "strategy_train_steps")
        )
        self.strategy_model = self._new_strategy_network()
        self.last_strategy_loss = distill_strategy_network(
            self.strategy_model,
            self.strategy_buffer,
            batch_steps=steps,
            batch_size=self.batch_size,
            lr=self.lr,
            grad_clip=self.grad_clip,
            device=self.device,
            rng=self._rng,
        )
        agent = NeuralPolicyAgent(
            model=self.strategy_model,
            device=self.device,
            name=name,
            metadata=self._build_metadata(extra_metadata),
        )
        self.policy_agent = agent
        return agent

    def train(
        self,
        num_iterations: int = 20,
        *,
        strategy_train_steps: int | None = None,
        name: str = "DeepCFR",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> NeuralPolicyAgent:
        """Run ``num_iterations`` Deep CFR iterations and distill the final ``NeuralPolicyAgent``."""
        n_iters = _validate_positive_int(num_iterations, "num_iterations")
        for _ in range(n_iters):
            self.step_iteration()
        return self.distill_strategy(
            strategy_train_steps=strategy_train_steps,
            name=name,
            extra_metadata=extra_metadata,
        )

    def export_policy(
        self,
        device: str | torch.device | None = None,
        name: str = "DeepCFR",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> NeuralPolicyAgent:
        """Return an independent ``NeuralPolicyAgent`` copy of the distilled Deep CFR strategy."""
        if self.policy_agent is None:
            self.distill_strategy(name=name, extra_metadata=extra_metadata)
        assert self.policy_agent is not None
        cloned = self.policy_agent.clone_weights(device=device, name=name)
        cloned.checkpoint_metadata = self._build_metadata(extra_metadata)
        return cloned

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: Mapping[str, Any] | None = None,
        *,
        extra_metadata: Mapping[str, Any] | None = None,
        name: str | None = None,
    ) -> Path:
        """Save the distilled Deep CFR ``NeuralPolicyAgent`` checkpoint with Deep CFR metadata."""
        if self.policy_agent is None:
            self.distill_strategy(name="DeepCFR" if name is None else name)
        assert self.policy_agent is not None
        agent = (
            self.policy_agent
            if name is None or self.policy_agent.name == name
            else self.policy_agent.clone_weights(name=name)
        )
        merged_extra: dict[str, Any] = {}
        if metadata is not None:
            merged_extra.update(metadata)
        if extra_metadata is not None:
            merged_extra.update(extra_metadata)
        full_meta = self._build_metadata(merged_extra)
        return agent.save_checkpoint(path, metadata=full_meta)


__all__ = [
    "ReservoirBuffer",
    "regret_matching",
    "AdvantageNetwork",
    "train_advantage_network",
    "distill_strategy_network",
    "DeepCFRIterationMetrics",
    "DeepCFRTrainer",
]
