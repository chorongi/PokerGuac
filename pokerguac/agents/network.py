"""Residual Masked Actor-Critic network and NeuralPolicyAgent wrapper."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import torch.nn.functional as F

from pokerguac.agents.base import AgentPolicy
from pokerguac.envs.encoder import ACTION_DIM, OBS_DIM

MASK_FILL_VALUE: float = -1e9


def _sanitize_metadata(obj: Any) -> Any:
    """Convert metadata recursively into safe Python primitives for weights_only torch.load."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_metadata(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_metadata(v) for v in obj]
    return str(obj)


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block: LayerNorm -> SiLU -> Linear -> LayerNorm -> SiLU -> Linear + skip."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.act1 = nn.SiLU()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act2 = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.orthogonal_(self.fc1.weight, gain=float(np.sqrt(2.0)))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.act1(self.norm1(x)))
        h = self.fc2(self.act2(self.norm2(h)))
        return x + h


def _extract_nlhe_card_and_stack_features(x: torch.Tensor) -> torch.Tensor:
    """Extract differentiable strict-POMDP card-symmetry, stack-ratio, and aggression features.

    Operates exclusively on the 268-dim POMDP observation slice ``x[..., :268]`` so that
    equivalent suit permutations, pocket pairs, top/overpairs, straights, flushes, draws,
    and variable 10-250 BB stack-to-pot ratios are explicitly represented.
    """
    batch_shape = x.shape[:-1]
    hole = torch.clamp(x[..., 0:52], 0.0, 1.0).reshape(*batch_shape, 13, 4)
    board = torch.clamp(x[..., 52:104], 0.0, 1.0).reshape(*batch_shape, 13, 4)

    h_rank = hole.sum(dim=-1)
    b_rank = board.sum(dim=-1)
    t_rank = h_rank + b_rank

    h_pres = torch.clamp(h_rank, 0.0, 1.0)
    b_pres = torch.clamp(b_rank, 0.0, 1.0)
    t_pres = torch.clamp(t_rank, 0.0, 1.0)

    pocket_pair = F.relu(h_rank - 1.0)
    hole_hits_board = h_rank * b_rank
    pair_ranks = torch.clamp(t_rank - 1.0, 0.0, 1.0)
    trip_ranks = torch.clamp(t_rank - 2.0, 0.0, 1.0)
    quad_ranks = torch.clamp(t_rank - 3.0, 0.0, 1.0)
    b_pair_ranks = torch.clamp(b_rank - 1.0, 0.0, 1.0)
    b_trip_ranks = torch.clamp(b_rank - 2.0, 0.0, 1.0)

    hero_trips = trip_ranks * h_pres
    n_pairs = pair_ranks.sum(dim=-1, keepdim=True)
    n_b_pairs = b_pair_ranks.sum(dim=-1, keepdim=True)
    n_hero_pairs = F.relu(n_pairs - n_b_pairs)
    n_trips = trip_ranks.sum(dim=-1, keepdim=True)
    n_b_trips = b_trip_ranks.sum(dim=-1, keepdim=True)
    n_hero_trips = hero_trips.sum(dim=-1, keepdim=True)
    n_quads = quad_ranks.sum(dim=-1, keepdim=True)
    is_two_pair = torch.clamp(n_pairs - 1.0, 0.0, 1.0)
    is_hero_two_pair = torch.clamp(n_hero_pairs - 1.0, 0.0, 1.0)
    is_full_house = torch.clamp(n_trips, 0.0, 1.0) * torch.clamp(n_pairs - 1.0, 0.0, 1.0)

    ranks_norm = torch.linspace(1.0 / 13.0, 1.0, 13, device=x.device, dtype=x.dtype)
    sorted_hole_vals = torch.sort(h_pres * ranks_norm, dim=-1, descending=True).values
    high_hole = sorted_hole_vals[..., 0:1]
    second_hole = sorted_hole_vals[..., 1:2]
    is_pocket_pair = torch.clamp(pocket_pair.sum(dim=-1, keepdim=True), 0.0, 1.0)
    low_hole = torch.where(is_pocket_pair > 0.5, high_hole, second_hole)
    hole_gap = F.relu(high_hole - low_hole)

    sorted_board_vals = torch.sort(b_pres * ranks_norm, dim=-1, descending=True).values
    max_board = sorted_board_vals[..., 0:1]
    second_board = sorted_board_vals[..., 1:2]
    third_board = sorted_board_vals[..., 2:3]

    paired_val = (torch.clamp(hole_hits_board, 0.0, 1.0) * ranks_norm).max(dim=-1, keepdim=True).values
    has_board_pair_hit = torch.clamp(hole_hits_board.sum(dim=-1, keepdim=True), 0.0, 1.0)
    is_top_pair = has_board_pair_hit * F.relu(1.0 - 13.0 * F.relu(max_board - paired_val))
    is_second_pair = has_board_pair_hit * F.relu(1.0 - 13.0 * torch.abs(second_board - paired_val))
    is_overpair = is_pocket_pair * torch.clamp((high_hole - max_board) * 13.0, 0.0, 1.0)
    overcards_cnt = 0.5 * (
        torch.clamp((high_hole - max_board) * 13.0, 0.0, 1.0)
        + torch.clamp((low_hole - max_board) * 13.0, 0.0, 1.0)
    )

    h_suit = hole.sum(dim=-2)
    b_suit = board.sum(dim=-2)
    t_suit = h_suit + b_suit
    is_suited = torch.clamp(F.relu(h_suit - 1.0).sum(dim=-1, keepdim=True), 0.0, 1.0)
    hero_has_suit = torch.clamp(h_suit, 0.0, 1.0)
    max_hero_suit = (t_suit * hero_has_suit).max(dim=-1, keepdim=True).values
    hero_flush = torch.clamp(max_hero_suit - 4.0, 0.0, 1.0)
    hero_flush_draw = torch.clamp(max_hero_suit - 3.0, 0.0, 1.0) - hero_flush
    board_max_suit_raw = b_suit.max(dim=-1, keepdim=True).values
    board_flush_danger = 0.5 * torch.clamp(board_max_suit_raw - 2.0, 0.0, 2.0)
    board_4flush_no_hero = F.relu(board_max_suit_raw - 3.0) * (1.0 - hero_flush)
    hero_suit_max_rank = (hole * ranks_norm.unsqueeze(-1)).max(dim=-2).values
    flush_suit_mask = torch.clamp(t_suit - 3.0, 0.0, 1.0)
    hero_flush_kicker = (hero_suit_max_rank * flush_suit_mask).max(dim=-1, keepdim=True).values
    sorted_suits = 0.2 * torch.sort(t_suit, dim=-1, descending=True).values

    t_pres14 = torch.cat([t_pres[..., 12:13], t_pres], dim=-1)
    b_pres14 = torch.cat([b_pres[..., 12:13], b_pres], dim=-1)
    win5 = t_pres14.unfold(dimension=-1, size=5, step=1).sum(dim=-1)
    b_win5 = b_pres14.unfold(dimension=-1, size=5, step=1).sum(dim=-1)
    straight_made = F.relu(win5 - 4.0)
    b_straight_made = F.relu(b_win5 - 4.0)
    hero_straight = F.relu(straight_made - b_straight_made)
    straight_draw = torch.clamp(win5 - 3.0, 0.0, 1.0) - torch.clamp(straight_made, 0.0, 1.0)
    any_straight = torch.clamp(straight_made.sum(dim=-1, keepdim=True), 0.0, 1.0)
    any_hero_straight = torch.clamp(hero_straight.sum(dim=-1, keepdim=True), 0.0, 1.0)
    board_4straight_danger = torch.clamp(F.relu(b_win5 - 3.0).sum(dim=-1, keepdim=True), 0.0, 1.0)
    any_oesd = torch.clamp(straight_draw.sum(dim=-1, keepdim=True) - 1.0, 0.0, 1.0)
    any_gutshot = torch.clamp(straight_draw.sum(dim=-1, keepdim=True), 0.0, 1.0)

    pot = F.relu(x[..., 109:110])
    call = F.relu(x[..., 112:113])
    hero_stack = F.relu(x[..., 121:122])
    hero_st_bet = F.relu(x[..., 122:123])
    hero_commit = F.relu(x[..., 123:124])
    opp_seats = x[..., 124:196].reshape(*batch_shape, 8, 9)
    opp_active = torch.clamp(opp_seats[..., 1], 0.0, 1.0)
    opp_stacks = (F.relu(opp_seats[..., 6]) + F.relu(opp_seats[..., 7])) * opp_active
    max_opp_stack = opp_stacks.max(dim=-1, keepdim=True).values
    hero_tot_behind = hero_stack + hero_st_bet
    eff_stack = torch.minimum(
        hero_tot_behind,
        torch.where(max_opp_stack > 1e-6, max_opp_stack, hero_tot_behind),
    )

    call_frac_hero = torch.clamp(call / (hero_stack + 1e-4), 0.0, 1.5)
    call_frac_eff = torch.clamp(call / (eff_stack + 1e-4), 0.0, 1.5)
    commit_frac = torch.clamp(hero_commit / (hero_commit + hero_stack + 1e-4), 0.0, 1.0)
    log_spr = 0.2 * torch.log1p(torch.clamp(eff_stack / (pot + 1e-4), 0.0, 250.0))
    log_eff_bb = 0.18 * torch.log1p(eff_stack * 100.0)
    log_pot_bb = 0.18 * torch.log1p(pot * 100.0)
    log_call_bb = 0.18 * torch.log1p(call * 100.0)
    facing_bet = (call > 1e-5).to(x.dtype)
    facing_raise = (call * 100.0 > 1.05).to(x.dtype)
    facing_shove_or_big = (call_frac_eff > 0.35).to(x.dtype)

    hist = x[..., 196:268].reshape(*batch_shape, 12, 6)
    row_valid = torch.clamp(hist[..., 2] + hist[..., 3] + hist[..., 4], 0.0, 1.0)
    is_raise_row = torch.clamp(hist[..., 4], 0.0, 1.0)
    is_hero_row = (torch.abs(hist[..., 0]) < 1e-4).to(x.dtype) * row_valid
    opp_raises = 0.25 * ((1.0 - is_hero_row) * is_raise_row).sum(dim=-1, keepdim=True)
    hero_raises = 0.5 * (is_hero_row * is_raise_row).sum(dim=-1, keepdim=True)
    cur_street_norm = (
        torch.clamp(x[..., 105:106], 0.0, 1.0)
        + 2.0 * torch.clamp(x[..., 106:107], 0.0, 1.0)
        + 3.0 * torch.clamp(x[..., 107:108], 0.0, 1.0)
    ) / 3.0
    same_street = (torch.abs(hist[..., 1] - cur_street_norm) < 0.05).to(x.dtype) * row_valid
    cur_street_raises = 0.5 * (is_raise_row * same_street).sum(dim=-1, keepdim=True)
    cur_street_opp_raises = 0.5 * ((1.0 - is_hero_row) * is_raise_row * same_street).sum(
        dim=-1, keepdim=True
    )
    max_hist_delta = 0.18 * torch.log1p(F.relu(hist[..., 5]).max(dim=-1, keepdim=True).values * 100.0)

    return torch.cat(
        [
            h_rank * 0.5,
            b_rank * 0.25,
            pocket_pair,
            0.5 * torch.clamp(hole_hits_board, 0.0, 2.0),
            pair_ranks,
            trip_ranks,
            b_pair_ranks,
            0.5 * n_pairs,
            0.5 * n_b_pairs,
            0.5 * n_hero_pairs,
            n_trips,
            n_b_trips,
            n_hero_trips,
            n_quads,
            is_two_pair,
            is_hero_two_pair,
            is_full_house,
            high_hole,
            low_hole,
            hole_gap,
            is_pocket_pair,
            max_board,
            second_board,
            third_board,
            paired_val,
            is_top_pair,
            is_second_pair,
            is_overpair,
            overcards_cnt,
            is_suited,
            0.2 * max_hero_suit,
            hero_flush,
            hero_flush_draw,
            board_flush_danger,
            board_4flush_no_hero,
            hero_flush_kicker,
            sorted_suits,
            straight_made,
            straight_draw,
            any_straight,
            any_hero_straight,
            board_4straight_danger,
            any_oesd,
            any_gutshot,
            call_frac_hero,
            call_frac_eff,
            commit_frac,
            log_spr,
            log_eff_bb,
            log_pot_bb,
            log_call_bb,
            facing_bet,
            facing_raise,
            facing_shove_or_big,
            opp_raises,
            hero_raises,
            cur_street_raises,
            cur_street_opp_raises,
            max_hist_delta,
        ],
        dim=-1,
    )


_NLHE_EXTRA_FEATURE_DIM: int = 164


class MaskedActorCritic(nn.Module):
    """Residual MLP Actor-Critic with pre-softmax legal action masking and optional CTDE critic."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        critic_obs_dim: int | None = None,
        value_scale: float | None = None,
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

        resolved_critic_dim = obs_dim if critic_obs_dim is None else int(critic_obs_dim)
        if resolved_critic_dim < obs_dim:
            raise ValueError(
                f"critic_obs_dim ({resolved_critic_dim}) must be >= obs_dim ({obs_dim})"
            )

        resolved_value_scale = (
            (10.0 if int(obs_dim) == OBS_DIM else 1.0)
            if value_scale is None
            else float(value_scale)
        )
        if resolved_value_scale <= 0.0:
            raise ValueError(f"value_scale must be > 0, got {resolved_value_scale}")

        self.obs_dim: int = int(obs_dim)
        self.action_dim: int = int(action_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.num_blocks: int = int(num_blocks)
        self.critic_obs_dim: int = resolved_critic_dim
        self.value_scale: float = resolved_value_scale
        self._extra_dim: int = _NLHE_EXTRA_FEATURE_DIM if self.obs_dim == OBS_DIM else 0

        self.actor_in = nn.Linear(self.obs_dim + self._extra_dim, self.hidden_dim)
        self.actor_blocks = nn.ModuleList(
            [ResidualMLPBlock(self.hidden_dim) for _ in range(self.num_blocks)]
        )
        self.actor_norm = nn.LayerNorm(self.hidden_dim)
        self.actor_act = nn.SiLU()
        self.actor_head = nn.Linear(self.hidden_dim, self.action_dim)

        self.critic_in = nn.Linear(self.critic_obs_dim + self._extra_dim, self.hidden_dim)
        self.critic_blocks = nn.ModuleList(
            [ResidualMLPBlock(self.hidden_dim) for _ in range(self.num_blocks)]
        )
        self.critic_norm = nn.LayerNorm(self.hidden_dim)
        self.critic_act = nn.SiLU()
        self.critic_head = nn.Linear(self.hidden_dim, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.orthogonal_(self.actor_in.weight, gain=float(np.sqrt(2.0)))
        nn.init.zeros_(self.actor_in.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)

        nn.init.orthogonal_(self.critic_in.weight, gain=float(np.sqrt(2.0)))
        nn.init.zeros_(self.critic_in.bias)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def config_dict(self) -> dict[str, int | float]:
        """Return serializable constructor kwargs for checkpoint persistence."""
        return {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "critic_obs_dim": self.critic_obs_dim,
            "value_scale": self.value_scale,
        }

    def _augment_obs(self, x: torch.Tensor) -> torch.Tensor:
        if self._extra_dim == 0:
            return x
        return torch.cat([x, _extract_nlhe_card_and_stack_features(x[..., :OBS_DIM])], dim=-1)

    def _split_actor_critic_inputs(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat_dim = obs.shape[-1]
        if feat_dim == self.obs_dim:
            actor_x = obs
        elif feat_dim == self.critic_obs_dim and self.critic_obs_dim > self.obs_dim:
            actor_x = obs[..., : self.obs_dim]
        else:
            raise ValueError(
                f"Expected obs trailing dim {self.obs_dim} (or {self.critic_obs_dim}), "
                f"got {feat_dim}"
            )

        if critic_obs is not None:
            if critic_obs.shape[-1] != self.critic_obs_dim:
                raise ValueError(
                    f"Expected critic_obs trailing dim {self.critic_obs_dim}, "
                    f"got {critic_obs.shape[-1]}"
                )
            critic_x = critic_obs
        elif feat_dim == self.critic_obs_dim:
            critic_x = obs
        else:
            # Inference on POMDP obs with a CTDE-sized critic: zero-pad hidden opponent features.
            pad_width = self.critic_obs_dim - self.obs_dim
            critic_x = F.pad(obs, (0, pad_width), mode="constant", value=0.0)

        return actor_x, critic_x

    def apply_action_mask(
        self,
        raw_logits: torch.Tensor,
        action_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply pre-softmax -1e9 mask fill; fall back to uniform zeros if all mask bits are 0."""
        if action_mask is None:
            return raw_logits
        mask_bool = action_mask.to(device=raw_logits.device, dtype=torch.bool)
        if mask_bool.shape != raw_logits.shape:
            raise ValueError(
                f"action_mask shape {tuple(mask_bool.shape)} must match logits shape "
                f"{tuple(raw_logits.shape)}"
            )
        any_valid = mask_bool.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_valid, mask_bool, torch.ones_like(mask_bool))
        filled = raw_logits.masked_fill(~safe_mask, MASK_FILL_VALUE)
        return torch.where(any_valid, filled, raw_logits * 0.0)

    def actor_logits(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked policy logits without running the critic trunk."""
        actor_x = obs[..., : self.obs_dim] if obs.shape[-1] == self.critic_obs_dim else obs
        h = self.actor_in(self._augment_obs(actor_x))
        for block in self.actor_blocks:
            h = block(h)
        raw_logits = self.actor_head(self.actor_act(self.actor_norm(h)))
        return self.apply_action_mask(raw_logits, action_mask)

    def critic_value(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scalar/batched state value estimate V(s) without running the actor trunk."""
        _, critic_x = self._split_actor_critic_inputs(obs, critic_obs)
        v_h = self.critic_in(self._augment_obs(critic_x))
        for block in self.critic_blocks:
            v_h = block(v_h)
        raw_v = self.critic_head(self.critic_act(self.critic_norm(v_h))).squeeze(-1)
        return raw_v * self.value_scale

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        critic_obs: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        """Return (Categorical(logits=masked_logits), scalar_or_batched_value)."""
        actor_x, critic_x = self._split_actor_critic_inputs(obs, critic_obs)

        a_h = self.actor_in(self._augment_obs(actor_x))
        for block in self.actor_blocks:
            a_h = block(a_h)
        raw_logits = self.actor_head(self.actor_act(self.actor_norm(a_h)))
        masked_logits = self.apply_action_mask(raw_logits, action_mask)
        dist = Categorical(logits=masked_logits, validate_args=False)

        v_h = self.critic_in(self._augment_obs(critic_x))
        for block in self.critic_blocks:
            v_h = block(v_h)
        value = (
            self.critic_head(self.critic_act(self.critic_norm(v_h))).squeeze(-1)
            * self.value_scale
        )

        return dist, value


class NeuralPolicyAgent(AgentPolicy):
    """AgentPolicy wrapper around MaskedActorCritic for single-env and batched inference."""

    def __init__(
        self,
        model: MaskedActorCritic | None = None,
        device: str | torch.device = "cpu",
        name: str = "UniversalPPO",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._name: str = str(name)
        self.device: torch.device = torch.device(device)
        self.model: MaskedActorCritic = (
            MaskedActorCritic() if model is None else model
        ).to(self.device)
        self.model.eval()
        self.checkpoint_metadata: dict[str, Any] = (
            dict(metadata) if metadata is not None else {}
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def obs_dim(self) -> int:
        return self.model.obs_dim

    @property
    def action_dim(self) -> int:
        return self.model.action_dim

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return shape (action_dim,) float32 probability distribution respecting action_mask."""
        obs = np.asarray(obs_dict["observation"], dtype=np.float32)
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if obs.shape != (self.model.obs_dim,):
            raise ValueError(
                f"Expected observation shape ({self.model.obs_dim},), got {obs.shape}"
            )
        if mask.shape != (self.model.action_dim,):
            raise ValueError(
                f"Expected action_mask shape ({self.model.action_dim},), got {mask.shape}"
            )

        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
            masked_logits = self.model.actor_logits(obs_t, mask_t)
            probs = torch.softmax(masked_logits, dim=-1).squeeze(0).cpu().numpy()

        probs_f32 = probs.astype(np.float32, copy=False)
        if np.any(mask):
            probs_f32 = np.where(mask, probs_f32, np.float32(0.0))
            total = float(probs_f32.sum())
            if total > 0.0:
                probs_f32 = (probs_f32 / np.float32(total)).astype(np.float32)
            else:
                legal_cnt = float(np.count_nonzero(mask))
                probs_f32 = np.where(mask, 1.0 / legal_cnt, 0.0).astype(np.float32)
        return probs_f32

    def value_estimate(self, obs_dict: Mapping[str, np.ndarray]) -> float:
        """Return Python float critic value estimate V(s) in BB (or chips for Leduc)."""
        obs = np.asarray(obs_dict["observation"], dtype=np.float32)
        if obs.shape not in ((self.model.obs_dim,), (self.model.critic_obs_dim,)):
            raise ValueError(
                f"Expected observation shape ({self.model.obs_dim},), got {obs.shape}"
            )
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            v = self.model.critic_value(obs_t).squeeze(0)
        return float(v.item())

    def act(
        self,
        obs_dict: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> int:
        """Select a legal discrete action index in 0..action_dim-1."""
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if mask.shape != (self.model.action_dim,):
            raise ValueError(
                f"action_mask must have shape ({self.model.action_dim},), got {mask.shape}"
            )
        if not np.any(mask):
            raise ValueError("action_mask must have at least one legal action")

        probs = self.action_probs(obs_dict)
        if deterministic:
            masked_scores = np.where(mask, probs, -1.0)
            return int(np.argmax(masked_scores))

        generator = rng if rng is not None else np.random.default_rng()
        probs_64 = np.where(mask, np.maximum(probs.astype(np.float64), 0.0), 0.0)
        total = float(probs_64.sum())
        if total <= 0.0:
            legal = np.flatnonzero(mask)
            return int(legal[int(generator.integers(0, len(legal)))])
        probs_64 /= total
        action = int(generator.choice(self.model.action_dim, p=probs_64))
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])
        return action

    def act_batch(
        self,
        obs_batch: np.ndarray,
        mask_batch: np.ndarray,
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Select legal discrete actions for a batch of observations in one forward pass."""
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        mask_arr = np.asarray(mask_batch, dtype=bool)
        if obs_arr.ndim != 2 or obs_arr.shape[1] != self.model.obs_dim:
            raise ValueError(
                f"Expected obs_batch shape (B, {self.model.obs_dim}), got {obs_arr.shape}"
            )
        if mask_arr.shape != (obs_arr.shape[0], self.model.action_dim):
            raise ValueError(
                f"Expected mask_batch shape ({obs_arr.shape[0]}, {self.model.action_dim}), "
                f"got {mask_arr.shape}"
            )
        if not np.all(mask_arr.any(axis=1)):
            raise ValueError("Each row in mask_batch must have at least one legal action")

        with torch.no_grad():
            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
            mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=self.device)
            masked_logits = self.model.actor_logits(obs_t, mask_t)
            if deterministic:
                return masked_logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
            probs = torch.softmax(masked_logits, dim=-1).cpu().numpy()

        generator = rng if rng is not None else np.random.default_rng()
        batch_size = obs_arr.shape[0]
        actions = np.empty(batch_size, dtype=np.int64)
        # Vectorized inverse-CDF sampling with numpy RNG for strict reproducibility.
        probs_64 = np.where(mask_arr, np.maximum(probs.astype(np.float64), 0.0), 0.0)
        row_sums = probs_64.sum(axis=1, keepdims=True)
        valid_rows = (row_sums[:, 0] > 0.0) & mask_arr.any(axis=1)
        probs_64[valid_rows] /= row_sums[valid_rows]
        cdf = np.cumsum(probs_64, axis=1)
        u = generator.random(batch_size)[:, None]
        sampled = (u >= cdf).sum(axis=1)
        sampled = np.clip(sampled, 0, self.model.action_dim - 1)

        for idx in range(batch_size):
            act = int(sampled[idx])
            if not mask_arr[idx, act]:
                legal = np.flatnonzero(mask_arr[idx])
                act = int(legal[0]) if len(legal) > 0 else 0
            actions[idx] = act
        return actions

    def clone_weights(
        self,
        device: str | torch.device | None = None,
        name: str | None = None,
    ) -> NeuralPolicyAgent:
        """Create an independent deep copy of this policy and its weights."""
        target_device = self.device if device is None else torch.device(device)
        cloned_model = MaskedActorCritic(**self.model.config_dict())
        state_copy = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }
        cloned_model.load_state_dict(state_copy)
        cloned_model.to(target_device)
        cloned_model.eval()
        return NeuralPolicyAgent(
            model=cloned_model,
            device=target_device,
            name=self._name if name is None else name,
            metadata=copy.deepcopy(self.checkpoint_metadata),
        )

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Serialize model architecture config, weights, and metadata to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged_meta = dict(self.checkpoint_metadata)
        if metadata is not None:
            merged_meta.update(metadata)
        payload: dict[str, Any] = {
            "format_version": 1,
            "agent_name": self._name,
            "model_config": self.model.config_dict(),
            "state_dict": {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            },
            "metadata": _sanitize_metadata(merged_meta),
        }
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(out_path)
        self.checkpoint_metadata = _sanitize_metadata(merged_meta)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
        name: str | None = None,
        *,
        allow_unsafe_pickle: bool = False,
    ) -> NeuralPolicyAgent:
        """Load a saved NeuralPolicyAgent checkpoint onto ``map_location``."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

        target_device = torch.device(map_location)
        if allow_unsafe_pickle:
            try:
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception:
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        else:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        if not isinstance(payload, Mapping) or "state_dict" not in payload:
            raise ValueError(f"Invalid PokerGuac checkpoint format at {ckpt_path}")

        cfg = dict(payload.get("model_config") or {})
        model = MaskedActorCritic(**cfg)
        model.load_state_dict(payload["state_dict"])
        model.to(target_device)
        model.eval()

        resolved_name = (
            name
            if name is not None
            else str(payload.get("agent_name", "UniversalPPO"))
        )
        meta = payload.get("metadata")
        resolved_meta = dict(meta) if isinstance(meta, Mapping) else {}
        return cls(
            model=model,
            device=target_device,
            name=resolved_name,
            metadata=resolved_meta,
        )


__all__ = [
    "MASK_FILL_VALUE",
    "ResidualMLPBlock",
    "MaskedActorCritic",
    "NeuralPolicyAgent",
]
