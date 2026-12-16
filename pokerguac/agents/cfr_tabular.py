"""Exact Tabular Discounted CFR (DCFR) & CFR+ solver and Best-Response exploitability on Leduc Hold'em."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import math
from numbers import Integral
from typing import Literal, TypeAlias

import numpy as np

from pokerguac.agents.base import AgentPolicy
from pokerguac.agents.heuristics import CallingStationAgent, RandomLegalAgent
from pokerguac.envs.leduc import (
    LEDUC_ACTION_DIM,
    LEDUC_NUM_CARDS,
    LEDUC_OBS_DIM,
    LEDUC_RANK_NAMES,
    LeducAction,
    LeducHoldemGame,
)

_ACTION_CHARS: tuple[str, str, str] = ("f", "c", "r")
_MAX_ACTIONS_PER_ROUND: int = 4

LeducPolicyFn: TypeAlias = (
    Callable[[str, np.ndarray], np.ndarray | Sequence[float]]
    | Callable[[str], np.ndarray | Sequence[float]]
)


@dataclass(frozen=True)
class LeducExploitabilityResult:
    """Exact Best-Response values, NashConv, exploitability, and P0 EV on Leduc Hold'em."""

    br_p0: float
    br_p1: float
    nash_conv: float
    exploitability: float
    p0_ev: float


def _sanitize_leduc_action_probs_f64(
    probs: np.ndarray | Sequence[float],
    action_mask: np.ndarray,
) -> np.ndarray:
    """Project raw 3-action Leduc probabilities onto ``action_mask`` in full float64 precision."""
    mask = np.asarray(action_mask, dtype=bool)
    if mask.shape != (LEDUC_ACTION_DIM,):
        raise ValueError(
            f"Leduc action_mask must have shape ({LEDUC_ACTION_DIM},), got {mask.shape}"
        )
    if not np.any(mask):
        raise ValueError("Leduc action_mask must have at least one legal action")

    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape != (LEDUC_ACTION_DIM,):
        raise ValueError(
            f"Leduc action_probs must have shape ({LEDUC_ACTION_DIM},), got {arr.shape}"
        )

    arr = np.where(np.isfinite(arr) & mask, np.maximum(arr, 0.0), 0.0)
    total = float(arr.sum())
    if total <= 0.0:
        legal_cnt = float(np.count_nonzero(mask))
        return np.where(mask, 1.0 / legal_cnt, 0.0).astype(np.float64)
    return (arr / total).astype(np.float64)


def sanitize_leduc_action_probs(
    probs: np.ndarray | Sequence[float],
    action_mask: np.ndarray,
) -> np.ndarray:
    """Project raw 3-action Leduc probabilities onto ``action_mask`` as a float32 distribution."""
    out = _sanitize_leduc_action_probs_f64(probs, action_mask).astype(np.float32)
    mask = np.asarray(action_mask, dtype=bool)
    out = np.where(mask, out, np.float32(0.0))
    renorm = float(out.sum())
    if renorm > 0.0:
        out = (out / np.float32(renorm)).astype(np.float32)
    return out


def decode_leduc_obs_to_info_state(obs: np.ndarray) -> str:
    """Decode a lossless 39-float Leduc observation back into canonical ``info_state_str``."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape != (LEDUC_OBS_DIM,):
        raise ValueError(
            f"Expected Leduc observation shape ({LEDUC_OBS_DIM},), got {arr.shape}"
        )

    priv_slice = arr[0:3]
    if float(priv_slice.max()) <= 0.5:
        raise ValueError("Invalid Leduc observation: missing private card one-hot in [0:3]")
    priv = LEDUC_RANK_NAMES[int(np.argmax(priv_slice))]

    board_slice = arr[3:6]
    board = (
        LEDUC_RANK_NAMES[int(np.argmax(board_slice))]
        if float(board_slice.max()) > 0.5
        else "-"
    )

    round_slice = arr[6:8]
    if float(round_slice.max()) <= 0.5:
        raise ValueError("Invalid Leduc observation: missing round one-hot in [6:8]")
    round_idx = int(np.argmax(round_slice))

    seat_slice = arr[8:10]
    if float(seat_slice.max()) <= 0.5:
        raise ValueError("Invalid Leduc observation: missing seat one-hot in [8:10]")
    player = int(np.argmax(seat_slice))

    round_strs: list[str] = []
    for r_idx in range(2):
        base = 15 + r_idx * (_MAX_ACTIONS_PER_ROUND * LEDUC_ACTION_DIM)
        chars: list[str] = []
        for slot_i in range(_MAX_ACTIONS_PER_ROUND):
            slot = arr[
                base + slot_i * LEDUC_ACTION_DIM : base + (slot_i + 1) * LEDUC_ACTION_DIM
            ]
            if float(slot.max()) <= 0.5:
                break
            chars.append(_ACTION_CHARS[int(np.argmax(slot))])
        round_strs.append("".join(chars))

    r1, r2 = round_strs[0], round_strs[1]
    hist = r1 if (round_idx == 0 and not r2) else f"{r1}/{r2}"
    return f"p{player}:{priv}|{board}|{hist}"


@dataclass(frozen=True)
class _DepthLayer:
    p_chance: np.ndarray
    c_chance: np.ndarray
    w_chance: np.ndarray
    u_p0: np.ndarray
    v_p0: np.ndarray
    i_p0: np.ndarray
    a_p0: np.ndarray
    u_p1: np.ndarray
    v_p1: np.ndarray
    i_p1: np.ndarray
    a_p1: np.ndarray


class _CompiledLeducTree:
    """Vectorized exact Leduc Hold'em game tree over 30 private deals and 4 flop chance cards."""

    def __init__(self) -> None:
        info_to_idx: dict[str, int] = {}
        idx_to_info: list[str] = []
        info_player: list[int] = []
        info_legal_mask: list[np.ndarray] = []
        info_depths: dict[int, int] = {}
        canonical_obs: dict[str, np.ndarray] = {}
        canonical_mask: dict[str, np.ndarray] = {}

        node_type: list[int] = []  # 0 = terminal, 1 = chance, 2 = decision
        node_depth: list[int] = []
        node_player: list[int] = []
        node_info: list[int] = []
        node_payoff: list[float] = []
        node_chance_w: list[float] = []
        node_children: list[list[tuple[int, int]]] = []

        def new_node(
            ntype: int,
            depth: int,
            player: int = -1,
            info_idx: int = -1,
            payoff: float = 0.0,
            chance_w: float = 0.0,
        ) -> int:
            nid = len(node_type)
            node_type.append(ntype)
            node_depth.append(depth)
            node_player.append(player)
            node_info.append(info_idx)
            node_payoff.append(payoff)
            node_chance_w.append(chance_w)
            node_children.append([])
            return nid

        def register_info_state(game: LeducHoldemGame, player: int, depth: int) -> int:
            info_str = game.info_state_str(player)
            obs = game.encode_observation(player)
            mask = game.action_mask(player)
            decoded = decode_leduc_obs_to_info_state(obs)
            if decoded != info_str:
                raise RuntimeError(
                    f"Lossless Leduc obs decode mismatch: {decoded!r} != {info_str!r}"
                )

            existing = info_to_idx.get(info_str)
            if existing is not None:
                if info_depths[existing] != depth:
                    raise RuntimeError(
                        f"Inconsistent depth for info state {info_str!r}: "
                        f"{info_depths[existing]} vs {depth}"
                    )
                return existing

            idx = len(idx_to_info)
            info_to_idx[info_str] = idx
            idx_to_info.append(info_str)
            info_player.append(player)
            info_legal_mask.append(mask.astype(bool))
            info_depths[idx] = depth

            obs_ro = obs.copy()
            obs_ro.setflags(write=False)
            mask_ro = mask.copy()
            mask_ro.setflags(write=False)
            canonical_obs[info_str] = obs_ro
            canonical_mask[info_str] = mask_ro
            return idx

        def build_subtree(
            game: LeducHoldemGame,
            c0: int,
            c1: int,
            depth: int,
        ) -> int:
            if game.is_terminal:
                return new_node(0, depth, payoff=float(game.payoffs[0]))

            assert game.current_player is not None
            player = int(game.current_player)
            i_idx = register_info_state(game, player, depth)
            nid = new_node(2, depth, player=player, info_idx=i_idx)
            prev_round = game.round_idx

            for action in game.legal_actions():
                nxt = game.clone()
                nxt.step(action)
                if prev_round == 0 and not nxt.is_terminal and nxt.round_idx == 1:
                    # Explicit Round-1 -> Round-2 chance transition over all 4 remaining flop cards.
                    chance_nid = new_node(1, depth + 1, chance_w=0.25)
                    for cb in range(LEDUC_NUM_CARDS):
                        if cb == c0 or cb == c1:
                            continue
                        flop_game = nxt.clone()
                        flop_game._hidden_board_card = cb
                        flop_game.board_card = cb
                        child_id = build_subtree(flop_game, c0, c1, depth + 2)
                        node_children[chance_nid].append((child_id, -1))
                    node_children[nid].append((chance_nid, action))
                else:
                    child_id = build_subtree(nxt, c0, c1, depth + 1)
                    node_children[nid].append((child_id, action))
            return nid

        # Root chance node over all 30 ordered private deals (c0, c1) with uniform weight 1/30.
        self.root_id: int = new_node(1, 0, chance_w=1.0 / 30.0)
        for c0 in range(LEDUC_NUM_CARDS):
            for c1 in range(LEDUC_NUM_CARDS):
                if c1 == c0:
                    continue
                placeholder_cb = next(
                    cb for cb in range(LEDUC_NUM_CARDS) if cb != c0 and cb != c1
                )
                init_game = LeducHoldemGame().reset(cards=(c0, c1, placeholder_cb))
                deal_child = build_subtree(init_game, c0, c1, depth=1)
                node_children[self.root_id].append((deal_child, -1))

        self.num_nodes: int = len(node_type)
        self.num_info_states: int = len(idx_to_info)
        if self.num_info_states != 288:
            raise RuntimeError(
                f"Expected 288 canonical Leduc info states, got {self.num_info_states}"
            )

        self.info_states: tuple[str, ...] = tuple(idx_to_info)
        self.info_to_idx: dict[str, int] = info_to_idx
        self.info_player: np.ndarray = np.asarray(info_player, dtype=np.int64)
        self.p0_info_mask: np.ndarray = (self.info_player == 0)[:, None]
        self.p1_info_mask: np.ndarray = (self.info_player == 1)[:, None]
        self.legal_mask: np.ndarray = np.stack(info_legal_mask, axis=0)
        self.uniform_strategy: np.ndarray = np.where(
            self.legal_mask,
            1.0 / self.legal_mask.sum(axis=1, keepdims=True),
            0.0,
        )
        self.canonical_obs: dict[str, np.ndarray] = canonical_obs
        self.canonical_mask: dict[str, np.ndarray] = canonical_mask

        max_depth = max(node_depth)
        chance_reach = np.zeros(self.num_nodes, dtype=np.float64)
        chance_reach[self.root_id] = 1.0
        layers: list[_DepthLayer] = []

        for d in range(max_depth):
            pc, cc, wc = [], [], []
            u0, v0, i0, a0 = [], [], [], []
            u1, v1, i1, a1 = [], [], [], []
            for u in range(self.num_nodes):
                if node_depth[u] != d:
                    continue
                nt = node_type[u]
                if nt == 1:
                    w = node_chance_w[u]
                    for v, _ in node_children[u]:
                        chance_reach[v] = chance_reach[u] * w
                        pc.append(u)
                        cc.append(v)
                        wc.append(w)
                elif nt == 2:
                    pl = node_player[u]
                    inf = node_info[u]
                    for v, a in node_children[u]:
                        chance_reach[v] = chance_reach[u]
                        if pl == 0:
                            u0.append(u)
                            v0.append(v)
                            i0.append(inf)
                            a0.append(a)
                        else:
                            u1.append(u)
                            v1.append(v)
                            i1.append(inf)
                            a1.append(a)

            layers.append(
                _DepthLayer(
                    p_chance=np.asarray(pc, dtype=np.int64),
                    c_chance=np.asarray(cc, dtype=np.int64),
                    w_chance=np.asarray(wc, dtype=np.float64),
                    u_p0=np.asarray(u0, dtype=np.int64),
                    v_p0=np.asarray(v0, dtype=np.int64),
                    i_p0=np.asarray(i0, dtype=np.int64),
                    a_p0=np.asarray(a0, dtype=np.int64),
                    u_p1=np.asarray(u1, dtype=np.int64),
                    v_p1=np.asarray(v1, dtype=np.int64),
                    i_p1=np.asarray(i1, dtype=np.int64),
                    a_p1=np.asarray(a1, dtype=np.int64),
                )
            )

        self.chance_reach: np.ndarray = chance_reach
        self.layers: tuple[_DepthLayer, ...] = tuple(layers)
        self.terminal_mask: np.ndarray = np.asarray(node_type, dtype=np.int64) == 0
        self.terminal_payoffs: np.ndarray = np.asarray(node_payoff, dtype=np.float64)

        self.dec_p0_nodes: np.ndarray = np.asarray(
            [u for u in range(self.num_nodes) if node_type[u] == 2 and node_player[u] == 0],
            dtype=np.int64,
        )
        self.dec_p0_infos: np.ndarray = np.asarray(
            [node_info[int(u)] for u in self.dec_p0_nodes],
            dtype=np.int64,
        )
        self.dec_p1_nodes: np.ndarray = np.asarray(
            [u for u in range(self.num_nodes) if node_type[u] == 2 and node_player[u] == 1],
            dtype=np.int64,
        )
        self.dec_p1_infos: np.ndarray = np.asarray(
            [node_info[int(u)] for u in self.dec_p1_nodes],
            dtype=np.int64,
        )

        self.all_p0_u: np.ndarray = np.concatenate(
            [layer.u_p0 for layer in layers if len(layer.u_p0)]
        )
        self.all_p0_v: np.ndarray = np.concatenate(
            [layer.v_p0 for layer in layers if len(layer.v_p0)]
        )
        self.all_p0_i: np.ndarray = np.concatenate(
            [layer.i_p0 for layer in layers if len(layer.i_p0)]
        )
        self.all_p0_a: np.ndarray = np.concatenate(
            [layer.a_p0 for layer in layers if len(layer.a_p0)]
        )

        self.all_p1_u: np.ndarray = np.concatenate(
            [layer.u_p1 for layer in layers if len(layer.u_p1)]
        )
        self.all_p1_v: np.ndarray = np.concatenate(
            [layer.v_p1 for layer in layers if len(layer.v_p1)]
        )
        self.all_p1_i: np.ndarray = np.concatenate(
            [layer.i_p1 for layer in layers if len(layer.i_p1)]
        )
        self.all_p1_a: np.ndarray = np.concatenate(
            [layer.a_p1 for layer in layers if len(layer.a_p1)]
        )

    def evaluate_profile(
        self,
        strategy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute top-down player reaches ``(p0_reach, p1_reach)`` and bottom-up P0 node EVs."""
        p0_reach = np.zeros(self.num_nodes, dtype=np.float64)
        p1_reach = np.zeros(self.num_nodes, dtype=np.float64)
        p0_reach[self.root_id] = 1.0
        p1_reach[self.root_id] = 1.0

        for layer in self.layers:
            if len(layer.p_chance):
                p0_reach[layer.c_chance] = p0_reach[layer.p_chance]
                p1_reach[layer.c_chance] = p1_reach[layer.p_chance]
            if len(layer.u_p0):
                p0_reach[layer.v_p0] = p0_reach[layer.u_p0] * strategy[layer.i_p0, layer.a_p0]
                p1_reach[layer.v_p0] = p1_reach[layer.u_p0]
            if len(layer.u_p1):
                p0_reach[layer.v_p1] = p0_reach[layer.u_p1]
                p1_reach[layer.v_p1] = p1_reach[layer.u_p1] * strategy[layer.i_p1, layer.a_p1]

        node_ev = np.where(self.terminal_mask, self.terminal_payoffs, 0.0)
        for layer in reversed(self.layers):
            if len(layer.p_chance):
                np.add.at(
                    node_ev,
                    layer.p_chance,
                    layer.w_chance * node_ev[layer.c_chance],
                )
            if len(layer.u_p0):
                np.add.at(
                    node_ev,
                    layer.u_p0,
                    strategy[layer.i_p0, layer.a_p0] * node_ev[layer.v_p0],
                )
            if len(layer.u_p1):
                np.add.at(
                    node_ev,
                    layer.u_p1,
                    strategy[layer.i_p1, layer.a_p1] * node_ev[layer.v_p1],
                )

        return p0_reach, p1_reach, node_ev

    def compute_exploitability_from_array(
        self,
        strategy: np.ndarray,
    ) -> LeducExploitabilityResult:
        """Compute exact infoset Best-Response values, NashConv, exploitability, and P0 EV."""
        p0_reach, p1_reach, node_ev = self.evaluate_profile(strategy)
        p0_ev = float(node_ev[self.root_id])

        # Exact P0 Best Response against fixed P1 strategy (maximizing P0 payoff).
        br0_val = np.where(self.terminal_mask, self.terminal_payoffs, 0.0)
        for layer in reversed(self.layers):
            if len(layer.p_chance):
                np.add.at(
                    br0_val,
                    layer.p_chance,
                    layer.w_chance * br0_val[layer.c_chance],
                )
            if len(layer.u_p1):
                np.add.at(
                    br0_val,
                    layer.u_p1,
                    strategy[layer.i_p1, layer.a_p1] * br0_val[layer.v_p1],
                )
            if len(layer.u_p0):
                q_p0 = np.zeros((self.num_info_states, LEDUC_ACTION_DIM), dtype=np.float64)
                cf_weights = self.chance_reach[layer.u_p0] * p1_reach[layer.u_p0]
                np.add.at(
                    q_p0,
                    (layer.i_p0, layer.a_p0),
                    cf_weights * br0_val[layer.v_p0],
                )
                best_actions = np.argmax(
                    np.where(self.legal_mask, q_p0, -np.inf),
                    axis=1,
                )
                chosen = best_actions[layer.i_p0] == layer.a_p0
                br0_val[layer.u_p0[chosen]] = br0_val[layer.v_p0[chosen]]

        # Exact P1 Best Response against fixed P0 strategy (maximizing P1 payoff = -P0 payoff).
        br1_val = np.where(self.terminal_mask, -self.terminal_payoffs, 0.0)
        for layer in reversed(self.layers):
            if len(layer.p_chance):
                np.add.at(
                    br1_val,
                    layer.p_chance,
                    layer.w_chance * br1_val[layer.c_chance],
                )
            if len(layer.u_p0):
                np.add.at(
                    br1_val,
                    layer.u_p0,
                    strategy[layer.i_p0, layer.a_p0] * br1_val[layer.v_p0],
                )
            if len(layer.u_p1):
                q_p1 = np.zeros((self.num_info_states, LEDUC_ACTION_DIM), dtype=np.float64)
                cf_weights = self.chance_reach[layer.u_p1] * p0_reach[layer.u_p1]
                np.add.at(
                    q_p1,
                    (layer.i_p1, layer.a_p1),
                    cf_weights * br1_val[layer.v_p1],
                )
                best_actions = np.argmax(
                    np.where(self.legal_mask, q_p1, -np.inf),
                    axis=1,
                )
                chosen = best_actions[layer.i_p1] == layer.a_p1
                br1_val[layer.u_p1[chosen]] = br1_val[layer.v_p1[chosen]]

        br_p0 = float(br0_val[self.root_id])
        br_p1 = float(br1_val[self.root_id])
        raw_nash_conv = br_p0 + br_p1
        nash_conv = 0.0 if (-1e-12 < raw_nash_conv < 0.0) else float(raw_nash_conv)
        exploitability = 0.5 * nash_conv
        return LeducExploitabilityResult(
            br_p0=br_p0,
            br_p1=br_p1,
            nash_conv=nash_conv,
            exploitability=exploitability,
            p0_ev=p0_ev,
        )


_CACHED_LEDUC_TREE: _CompiledLeducTree | None = None


def _get_leduc_tree() -> _CompiledLeducTree:
    global _CACHED_LEDUC_TREE
    if _CACHED_LEDUC_TREE is None:
        _CACHED_LEDUC_TREE = _CompiledLeducTree()
    return _CACHED_LEDUC_TREE


def _resolve_callable_arity(fn: Callable[..., object]) -> int:
    """Determine whether ``policy_fn`` accepts ``(info_state, legal_mask)`` (2) or ``(info_state,)`` (1)."""
    sig = inspect.signature(fn)
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 2
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    if pos_count >= 2:
        return 2
    if pos_count == 1:
        return 1
    raise TypeError(
        "policy_fn must accept (info_state) or (info_state, legal_mask)"
    )


def agent_to_leduc_policy_fn(
    agent: AgentPolicy,
) -> Callable[[str, np.ndarray], np.ndarray]:
    """Wrap any ``AgentPolicy`` into a canonical Leduc ``policy_fn(info_state, legal_mask)``."""
    if not isinstance(agent, AgentPolicy):
        raise TypeError(f"Expected an AgentPolicy instance, got {agent!r}")

    tree = _get_leduc_tree()

    def _policy_fn(
        info_state: str,
        legal_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        obs = tree.canonical_obs.get(info_state)
        if obs is None:
            raise KeyError(f"Unknown Leduc info_state {info_state!r}")
        mask = (
            tree.canonical_mask[info_state]
            if legal_mask is None
            else np.asarray(legal_mask, dtype=np.int8)
        )

        if isinstance(agent, RandomLegalAgent):
            return sanitize_leduc_action_probs(
                np.ones(LEDUC_ACTION_DIM, dtype=np.float64),
                mask,
            )
        if isinstance(agent, CallingStationAgent):
            raw = np.zeros(LEDUC_ACTION_DIM, dtype=np.float64)
            if mask[LeducAction.CHECK_CALL]:
                raw[LeducAction.CHECK_CALL] = 1.0
            return sanitize_leduc_action_probs(raw, mask)

        probs = agent.action_probs(
            {"observation": obs.copy(), "action_mask": mask.copy()}
        )
        return sanitize_leduc_action_probs(probs, mask)

    return _policy_fn


def compute_leduc_exploitability(
    policy_fn: LeducPolicyFn | Mapping[str, np.ndarray | Sequence[float]] | AgentPolicy,
) -> LeducExploitabilityResult:
    """Compute exact information-set Best-Response exploitability (NashConv) on Leduc Hold'em."""
    tree = _get_leduc_tree()
    strategy = np.empty((tree.num_info_states, LEDUC_ACTION_DIM), dtype=np.float64)

    if isinstance(policy_fn, AgentPolicy):
        resolved_fn = agent_to_leduc_policy_fn(policy_fn)
        arity = 2
        is_mapping = False
    elif isinstance(policy_fn, Mapping):
        resolved_fn = None
        arity = 0
        is_mapping = True
    elif callable(policy_fn):
        resolved_fn = policy_fn
        arity = _resolve_callable_arity(policy_fn)
        is_mapping = False
    else:
        raise TypeError(
            "policy_fn must be a callable, Mapping[str, Sequence[float]], or AgentPolicy"
        )

    for idx, info_state in enumerate(tree.info_states):
        mask = tree.legal_mask[idx]
        if is_mapping:
            assert isinstance(policy_fn, Mapping)
            raw_probs = policy_fn.get(info_state)
            if raw_probs is None:
                strategy[idx] = tree.uniform_strategy[idx]
                continue
        else:
            assert resolved_fn is not None
            if arity == 2:
                raw_probs = resolved_fn(info_state, mask.astype(np.int8))  # type: ignore[call-arg]
            else:
                raw_probs = resolved_fn(info_state)  # type: ignore[call-arg]

        strategy[idx] = _sanitize_leduc_action_probs_f64(raw_probs, mask)

    return tree.compute_exploitability_from_array(strategy)


def _regret_discount_factor(t: int, exponent: float) -> float:
    if math.isinf(exponent):
        return 1.0 if exponent > 0.0 else 0.0
    t_pow = float(t) ** exponent
    return t_pow / (t_pow + 1.0)


class TabularDCFRSolver:
    """Exact Tabular Discounted CFR (Brown & Sandholm AAAI 2019) and CFR+ solver on Leduc Hold'em.

    Enumerates all 30 private deals ``(c0, c1)`` (weight ``1/30``) and all 4 public flop
    cards at Round-1 -> Round-2 chance transitions (weight ``1/4``) across all 288 canonical
    information states.
    """

    def __init__(
        self,
        variant: Literal["dcfr", "cfr+", "cfr_plus", "cfr"] = "dcfr",
        alpha: float = 1.5,
        beta: float = 0.0,
        gamma: float = 2.0,
        alternating: bool = True,
    ) -> None:
        key = variant.strip().lower()
        if key not in ("dcfr", "cfr+", "cfr_plus", "cfr"):
            raise ValueError(
                f"Unknown CFR variant {variant!r}; expected 'dcfr', 'cfr+', 'cfr_plus', or 'cfr'"
            )
        if key == "cfr_plus":
            key = "cfr+"

        if key == "dcfr":
            resolved_alpha = float(alpha)
            resolved_beta = float(beta)
            resolved_gamma = float(gamma)
        elif key == "cfr+":
            resolved_alpha = math.inf
            resolved_beta = -math.inf
            resolved_gamma = 1.0
        else:
            resolved_alpha = math.inf
            resolved_beta = math.inf
            resolved_gamma = 0.0

        if resolved_gamma < 0.0 or math.isnan(resolved_gamma):
            raise ValueError(f"gamma must be >= 0.0, got {gamma}")
        if math.isnan(resolved_alpha) or math.isnan(resolved_beta):
            raise ValueError("alpha and beta must not be NaN")

        self._tree: _CompiledLeducTree = _get_leduc_tree()
        self.variant: str = key
        self.alpha: float = resolved_alpha
        self.beta: float = resolved_beta
        self.gamma: float = resolved_gamma
        self.alternating: bool = bool(alternating)

        self.iterations: int = 0
        self.regrets: np.ndarray = np.zeros(
            (self._tree.num_info_states, LEDUC_ACTION_DIM),
            dtype=np.float64,
        )
        self.strategy_sums: np.ndarray = np.zeros(
            (self._tree.num_info_states, LEDUC_ACTION_DIM),
            dtype=np.float64,
        )

    @property
    def num_info_states(self) -> int:
        return self._tree.num_info_states

    @property
    def info_states(self) -> tuple[str, ...]:
        return self._tree.info_states

    def reset(self) -> None:
        """Reset accumulated regrets, strategy sums, and iteration counter to zero."""
        self.iterations = 0
        self.regrets.fill(0.0)
        self.strategy_sums.fill(0.0)

    def current_strategy_array(self) -> np.ndarray:
        """Return ``float64[288, 3]`` current regret-matched strategy profile."""
        pos = np.where(self._tree.legal_mask, np.maximum(self.regrets, 0.0), 0.0)
        row_sums = pos.sum(axis=1, keepdims=True)
        return np.where(
            row_sums > 0.0,
            pos / np.where(row_sums > 0.0, row_sums, 1.0),
            self._tree.uniform_strategy,
        )

    def average_strategy_array(self) -> np.ndarray:
        """Return ``float64[288, 3]`` accumulated average strategy profile."""
        masked = np.where(self._tree.legal_mask, np.maximum(self.strategy_sums, 0.0), 0.0)
        row_sums = masked.sum(axis=1, keepdims=True)
        return np.where(
            row_sums > 0.0,
            masked / np.where(row_sums > 0.0, row_sums, 1.0),
            self._tree.uniform_strategy,
        )

    def average_strategy_table(self) -> dict[str, np.ndarray]:
        """Return ``{info_state_str: float32[3]}`` dictionary for all 288 Leduc info states."""
        avg = self.average_strategy_array()
        return {
            info_state: sanitize_leduc_action_probs(avg[idx], self._tree.legal_mask[idx])
            for idx, info_state in enumerate(self._tree.info_states)
        }

    def policy_fn(
        self,
        info_state: str,
        legal_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the solver's current average strategy at ``info_state``."""
        idx = self._tree.info_to_idx.get(info_state)
        if idx is None:
            raise KeyError(f"Unknown Leduc info_state {info_state!r}")
        mask = self._tree.legal_mask[idx] if legal_mask is None else legal_mask
        return _sanitize_leduc_action_probs_f64(self.strategy_sums[idx], mask)

    def _discount_regrets(self, updated_regrets: np.ndarray, t: int) -> np.ndarray:
        pos_disc = _regret_discount_factor(t, self.alpha)
        neg_disc = _regret_discount_factor(t, self.beta)
        out = np.where(
            updated_regrets > 0.0,
            updated_regrets * pos_disc,
            updated_regrets * neg_disc,
        )
        return np.where(self._tree.legal_mask, out, 0.0)

    def step(self) -> int:
        """Execute one full exact CFR iteration across all 30 deals and 4 flop cards."""
        self.iterations += 1
        t = self.iterations
        tree = self._tree
        strat_discount = (float(t) / float(t + 1)) ** self.gamma

        if self.alternating:
            # Player 0 traversal & update
            strat = self.current_strategy_array()
            p0_r, p1_r, node_ev = tree.evaluate_profile(strat)

            inst_p0 = np.zeros_like(self.regrets)
            np.add.at(
                inst_p0,
                (tree.all_p0_i, tree.all_p0_a),
                tree.chance_reach[tree.all_p0_u]
                * p1_r[tree.all_p0_u]
                * (node_ev[tree.all_p0_v] - node_ev[tree.all_p0_u]),
            )
            disc_p0 = self._discount_regrets(self.regrets + inst_p0, t)
            self.regrets = np.where(tree.p0_info_mask, disc_p0, self.regrets)

            own_p0 = np.zeros(tree.num_info_states, dtype=np.float64)
            np.add.at(
                own_p0,
                tree.dec_p0_infos,
                tree.chance_reach[tree.dec_p0_nodes] * p0_r[tree.dec_p0_nodes],
            )
            upd_sum_p0 = (self.strategy_sums + own_p0[:, None] * strat) * strat_discount
            self.strategy_sums = np.where(tree.p0_info_mask, upd_sum_p0, self.strategy_sums)

            # Player 1 traversal & update
            strat = self.current_strategy_array()
            p0_r, p1_r, node_ev = tree.evaluate_profile(strat)

            inst_p1 = np.zeros_like(self.regrets)
            np.add.at(
                inst_p1,
                (tree.all_p1_i, tree.all_p1_a),
                tree.chance_reach[tree.all_p1_u]
                * p0_r[tree.all_p1_u]
                * (node_ev[tree.all_p1_u] - node_ev[tree.all_p1_v]),
            )
            disc_p1 = self._discount_regrets(self.regrets + inst_p1, t)
            self.regrets = np.where(tree.p1_info_mask, disc_p1, self.regrets)

            own_p1 = np.zeros(tree.num_info_states, dtype=np.float64)
            np.add.at(
                own_p1,
                tree.dec_p1_infos,
                tree.chance_reach[tree.dec_p1_nodes] * p1_r[tree.dec_p1_nodes],
            )
            upd_sum_p1 = (self.strategy_sums + own_p1[:, None] * strat) * strat_discount
            self.strategy_sums = np.where(tree.p1_info_mask, upd_sum_p1, self.strategy_sums)
        else:
            strat = self.current_strategy_array()
            p0_r, p1_r, node_ev = tree.evaluate_profile(strat)

            inst_reg = np.zeros_like(self.regrets)
            np.add.at(
                inst_reg,
                (tree.all_p0_i, tree.all_p0_a),
                tree.chance_reach[tree.all_p0_u]
                * p1_r[tree.all_p0_u]
                * (node_ev[tree.all_p0_v] - node_ev[tree.all_p0_u]),
            )
            np.add.at(
                inst_reg,
                (tree.all_p1_i, tree.all_p1_a),
                tree.chance_reach[tree.all_p1_u]
                * p0_r[tree.all_p1_u]
                * (node_ev[tree.all_p1_u] - node_ev[tree.all_p1_v]),
            )
            self.regrets = self._discount_regrets(self.regrets + inst_reg, t)

            own_reach = np.zeros(tree.num_info_states, dtype=np.float64)
            np.add.at(
                own_reach,
                tree.dec_p0_infos,
                tree.chance_reach[tree.dec_p0_nodes] * p0_r[tree.dec_p0_nodes],
            )
            np.add.at(
                own_reach,
                tree.dec_p1_infos,
                tree.chance_reach[tree.dec_p1_nodes] * p1_r[tree.dec_p1_nodes],
            )
            self.strategy_sums = (
                self.strategy_sums + own_reach[:, None] * strat
            ) * strat_discount

        return self.iterations

    def solve(self, num_iterations: int = 1000) -> dict[str, np.ndarray]:
        """Run ``num_iterations`` CFR steps and return the solved ``{info_state: probs}`` table."""
        if isinstance(num_iterations, bool) or not isinstance(
            num_iterations, (Integral, np.integer)
        ):
            raise ValueError(
                f"num_iterations must be an integer >= 1, got {num_iterations!r}"
            )
        n_iters = int(num_iterations)
        if n_iters < 1:
            raise ValueError(f"num_iterations must be >= 1, got {n_iters}")

        for _ in range(n_iters):
            self.step()
        return self.average_strategy_table()

    def run(self, num_iterations: int = 1000) -> dict[str, np.ndarray]:
        """Alias for ``solve(num_iterations)``."""
        return self.solve(num_iterations=num_iterations)

    def exploitability(self) -> LeducExploitabilityResult:
        """Compute exact Best-Response exploitability of the current average strategy."""
        return self._tree.compute_exploitability_from_array(
            self.average_strategy_array()
        )

    def to_agent(self, name: str | None = None) -> TabularLeducCFRAgent:
        """Export the solved average strategy table as a strict-POMDP ``TabularLeducCFRAgent``."""
        default_name = (
            "TabularLeducCFRPlus" if self.variant == "cfr+" else "TabularLeducDCFR"
        )
        return TabularLeducCFRAgent(
            strategy_table=self.average_strategy_table(),
            name=default_name if name is None else name,
        )


class TabularCFRPlusSolver(TabularDCFRSolver):
    """Convenience Tabular CFR+ solver (Tammelin 2014) over Leduc Hold'em."""

    def __init__(self, alternating: bool = True) -> None:
        super().__init__(variant="cfr+", alternating=alternating)


class TabularLeducCFRAgent(AgentPolicy):
    """Strict-POMDP ``AgentPolicy`` wrapping a solved 288-state Leduc CFR strategy table."""

    def __init__(
        self,
        strategy_table: Mapping[str, np.ndarray | Sequence[float]],
        name: str = "TabularLeducCFR",
    ) -> None:
        self._name: str = str(name)
        tree = _get_leduc_tree()
        cleaned: dict[str, np.ndarray] = {}
        for info_state, raw_probs in strategy_table.items():
            idx = tree.info_to_idx.get(info_state)
            if idx is not None:
                probs = sanitize_leduc_action_probs(raw_probs, tree.legal_mask[idx])
            else:
                arr = np.asarray(raw_probs, dtype=np.float32)
                if arr.shape != (LEDUC_ACTION_DIM,):
                    raise ValueError(
                        f"Expected probs shape ({LEDUC_ACTION_DIM},) for {info_state!r}, "
                        f"got {arr.shape}"
                    )
                probs = arr.copy()
            probs.setflags(write=False)
            cleaned[str(info_state)] = probs
        self._strategy_table: dict[str, np.ndarray] = cleaned

    @classmethod
    def from_solver(
        cls,
        solver: TabularDCFRSolver,
        name: str = "TabularLeducCFR",
    ) -> TabularLeducCFRAgent:
        """Construct a ``TabularLeducCFRAgent`` directly from a ``TabularDCFRSolver``."""
        return cls(strategy_table=solver.average_strategy_table(), name=name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def strategy_table(self) -> dict[str, np.ndarray]:
        """Return a shallow copy of the underlying ``{info_state_str: float32[3]}`` table."""
        return dict(self._strategy_table)

    def action_probs(self, obs_dict: Mapping[str, np.ndarray]) -> np.ndarray:
        """Decode 39-float Leduc observation to ``info_state_str`` and return masked float32[3] probs."""
        obs = np.asarray(obs_dict["observation"], dtype=np.float32)
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
        if mask.shape != (LEDUC_ACTION_DIM,):
            raise ValueError(
                f"Expected Leduc action_mask shape ({LEDUC_ACTION_DIM},), got {mask.shape}"
            )
        if not np.any(mask):
            raise ValueError("Leduc action_mask must have at least one legal action")

        info_state = decode_leduc_obs_to_info_state(obs)
        stored = self._strategy_table.get(info_state)
        if stored is None:
            return sanitize_leduc_action_probs(
                np.ones(LEDUC_ACTION_DIM, dtype=np.float64),
                mask,
            )
        return sanitize_leduc_action_probs(stored, mask)

    def act(
        self,
        obs_dict: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> int:
        """Select a legal Leduc discrete action index in ``0..2``."""
        mask = np.asarray(obs_dict["action_mask"], dtype=bool)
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
        action = int(generator.choice(LEDUC_ACTION_DIM, p=probs_64))
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])
        return action


__all__ = [
    "LeducPolicyFn",
    "LeducExploitabilityResult",
    "sanitize_leduc_action_probs",
    "decode_leduc_obs_to_info_state",
    "agent_to_leduc_policy_fn",
    "compute_leduc_exploitability",
    "TabularDCFRSolver",
    "TabularCFRPlusSolver",
    "TabularLeducCFRAgent",
]
