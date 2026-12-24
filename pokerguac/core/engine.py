"""Step-based 2-9 seat No-Limit Texas Hold'em state machine."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

from pokerguac.core.cards import Deck, evaluate_7cards
from pokerguac.core.pots import (
    DEFAULT_ANTE,
    DEFAULT_BB,
    DEFAULT_SB,
    SidePot,
    build_side_pots,
    settle_pots,
)
from pokerguac.core.state import (
    MAX_SEATS,
    MIN_SEATS,
    ActionRecord,
    AnteMode,
    LegalActionSpec,
    PokerAction,
    RawAction,
    SeatState,
    Street,
)

_POT_BUCKETS: tuple[tuple[PokerAction, int, int], ...] = (
    (PokerAction.BET_33_POT, 1, 3),
    (PokerAction.BET_75_POT, 3, 4),
    (PokerAction.BET_POT, 1, 1),
)


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _validate_non_negative_int(value: object, name: str) -> int:
    iv = _validate_int(value, name)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative, got {iv}")
    return iv


def _validate_ante_mode(ante_mode: object) -> AnteMode:
    if not isinstance(ante_mode, str) or ante_mode not in ("individual", "bba"):
        raise ValueError(
            f"ante_mode must be 'individual' or 'bba', got {ante_mode!r}"
        )
    return ante_mode  # type: ignore[return-value]


def _half_up_pot_fraction(pot_after_call: int, num: int, den: int) -> int:
    """Compute round-half-up of ``(pot_after_call * num) / den`` using exact integer math."""
    return (2 * pot_after_call * num + den) // (2 * den)


class PokerEngine:
    """Authoritative 2-9 player No-Limit Texas Hold'em engine with exact integer chip accounting."""

    ante_mode: AnteMode = "individual"
    _dead_pot: int = 0

    def __init__(
        self,
        max_seats: int = MAX_SEATS,
        sb: int = DEFAULT_SB,
        bb: int = DEFAULT_BB,
        ante: int = DEFAULT_ANTE,
        ante_mode: str = "individual",
    ) -> None:
        max_seats_int = _validate_int(max_seats, "max_seats")
        if not (MIN_SEATS <= max_seats_int <= MAX_SEATS):
            raise ValueError(
                f"max_seats must be in {MIN_SEATS}..{MAX_SEATS}, got {max_seats_int}"
            )
        self.max_seats: int = max_seats_int
        self.sb: int = 0
        self.bb: int = 0
        self.ante: int = 0
        self.ante_mode = _validate_ante_mode(ante_mode)
        self._apply_blinds(sb, bb, ante, ante_mode)

        self._clockwise_from: tuple[tuple[int, ...], ...] = tuple(
            tuple((seat + offset) % max_seats_int for offset in range(1, max_seats_int + 1))
            for seat in range(max_seats_int)
        )
        self.seats: list[SeatState] = [SeatState(seat_idx=i) for i in range(max_seats_int)]
        self._deck: Deck = Deck()

        self.hand_in_progress: bool = False
        self.hand_number: int = 0
        self.street: Street = Street.PREFLOP
        self.board: list[int] = []
        self.button_seat: int | None = None
        self.sb_seat: int | None = None
        self.bb_seat: int | None = None
        self.actor_seat: int | None = None

        self.current_street_bet: int = 0
        self.last_full_raise_increment: int = self.bb
        self.full_raise_count: int = 0
        self.last_acted_full_raise_count: dict[int, int] = {}
        self.pending_to_act: set[int] = set()
        self.action_history: list[ActionRecord] = []

        self._total_pot: int = 0
        self._dead_pot = 0
        self.side_pots: list[SidePot] = []
        self.payouts: dict[int, int] = {}
        self.hand_scores: dict[int, int] = {}
        self.net_chips: dict[int, int] = {}
        self.rewards_bb: dict[int, float] = {}

    @property
    def total_pot(self) -> int:
        """Total chips committed across all seats in the current/most recent hand."""
        return self._total_pot

    @property
    def dead_pot(self) -> int:
        """Dead chips posted to the main pot (e.g. BBA) in the current/most recent hand."""
        return self._dead_pot

    @property
    def hand_over(self) -> bool:
        """True once at least one hand has started and the current hand has terminated."""
        return self.hand_number > 0 and not self.hand_in_progress

    def clone(self) -> PokerEngine:
        """Return an independent deep copy of this engine state for tree search and MCCFR."""
        cloned = PokerEngine.__new__(PokerEngine)
        cloned.max_seats = int(self.max_seats)
        cloned.sb = int(self.sb)
        cloned.bb = int(self.bb)
        cloned.ante = int(self.ante)
        cloned.ante_mode = _validate_ante_mode(self.ante_mode)
        cloned._clockwise_from = tuple(tuple(row) for row in self._clockwise_from)
        cloned.seats = [
            SeatState(
                seat_idx=int(s.seat_idx),
                player_id=s.player_id,
                occupied=bool(s.occupied),
                stack=int(s.stack),
                initial_hand_stack=int(s.initial_hand_stack),
                in_hand=bool(s.in_hand),
                folded=bool(s.folded),
                all_in=bool(s.all_in),
                street_bet=int(s.street_bet),
                total_committed=int(s.total_committed),
                dead_committed=int(s.dead_committed),
                hole_cards=(int(s.hole_cards[0]), int(s.hole_cards[1]))
                if s.hole_cards is not None
                else None,
            )
            for s in self.seats
        ]
        cloned._deck = self._deck.clone()

        cloned.hand_in_progress = bool(self.hand_in_progress)
        cloned.hand_number = int(self.hand_number)
        cloned.street = Street(int(self.street))
        cloned.board = [int(c) for c in self.board]
        cloned.button_seat = int(self.button_seat) if self.button_seat is not None else None
        cloned.sb_seat = int(self.sb_seat) if self.sb_seat is not None else None
        cloned.bb_seat = int(self.bb_seat) if self.bb_seat is not None else None
        cloned.actor_seat = int(self.actor_seat) if self.actor_seat is not None else None

        cloned.current_street_bet = int(self.current_street_bet)
        cloned.last_full_raise_increment = int(self.last_full_raise_increment)
        cloned.full_raise_count = int(self.full_raise_count)
        cloned.last_acted_full_raise_count = {
            int(k): int(v) for k, v in self.last_acted_full_raise_count.items()
        }
        cloned.pending_to_act = {int(s_idx) for s_idx in self.pending_to_act}
        cloned.action_history = [
            ActionRecord(
                seat=int(r.seat),
                street=Street(int(r.street)),
                kind=str(r.kind),
                chip_delta=int(r.chip_delta),
                street_total=int(r.street_total),
                pot_after=int(r.pot_after),
                discrete_action=r.discrete_action,
            )
            for r in self.action_history
        ]

        cloned._total_pot = int(self._total_pot)
        cloned._dead_pot = int(self._dead_pot)
        cloned.side_pots = [
            SidePot(
                amount=int(p.amount),
                eligible_seats=tuple(int(e) for e in p.eligible_seats),
            )
            for p in self.side_pots
        ]
        cloned.payouts = {int(k): int(v) for k, v in self.payouts.items()}
        cloned.hand_scores = {int(k): int(v) for k, v in self.hand_scores.items()}
        cloned.net_chips = {int(k): int(v) for k, v in self.net_chips.items()}
        cloned.rewards_bb = {int(k): float(v) for k, v in self.rewards_bb.items()}
        return cloned

    def _validate_seat_idx(self, seat_idx: int) -> int:
        idx = _validate_int(seat_idx, "seat_idx")
        if not (0 <= idx < self.max_seats):
            raise ValueError(f"seat_idx must be in 0..{self.max_seats - 1}, got {idx}")
        return idx

    def _ensure_hand_boundary(self, operation: str) -> None:
        if self.hand_in_progress:
            raise RuntimeError(f"Cannot call {operation} while a hand is in progress")

    def _apply_blinds(
        self,
        sb: int,
        bb: int,
        ante: int,
        ante_mode: str | None = None,
    ) -> None:
        sb_int = _validate_int(sb, "sb")
        bb_int = _validate_int(bb, "bb")
        ante_int = _validate_non_negative_int(ante, "ante")
        if sb_int <= 0:
            raise ValueError(f"sb must be > 0, got {sb_int}")
        if bb_int < sb_int:
            raise ValueError(f"bb ({bb_int}) must be >= sb ({sb_int})")
        new_ante_mode = (
            _validate_ante_mode(ante_mode)
            if ante_mode is not None
            else self.ante_mode
        )
        self.sb = sb_int
        self.bb = bb_int
        self.ante = ante_int
        self.ante_mode = new_ante_mode

    def seat_player(self, seat_idx: int, player_id: str, stack: int) -> None:
        """Seat a player at ``seat_idx`` between hands."""
        self._ensure_hand_boundary("seat_player")
        idx = self._validate_seat_idx(seat_idx)
        if not isinstance(player_id, str) or not player_id.strip():
            raise ValueError(f"player_id must be a non-empty string, got {player_id!r}")
        stack_int = _validate_non_negative_int(stack, "stack")

        seat = self.seats[idx]
        if seat.occupied:
            raise ValueError(
                f"Seat {idx} is already occupied by {seat.player_id!r}; unseat_player first"
            )
        for other in self.seats:
            if other.occupied and other.player_id == player_id:
                raise ValueError(
                    f"player_id {player_id!r} is already seated at seat {other.seat_idx}"
                )

        seat.player_id = player_id
        seat.occupied = True
        seat.stack = stack_int
        seat.initial_hand_stack = stack_int
        seat.in_hand = False
        seat.folded = False
        seat.all_in = False
        seat.street_bet = 0
        seat.total_committed = 0
        seat.dead_committed = 0
        seat.hole_cards = None

    def unseat_player(self, seat_idx: int) -> int:
        """Remove the player at ``seat_idx`` between hands and return their exact stack."""
        self._ensure_hand_boundary("unseat_player")
        idx = self._validate_seat_idx(seat_idx)
        seat = self.seats[idx]
        if not seat.occupied:
            raise ValueError(f"Seat {idx} is not occupied")

        remaining_stack = seat.stack
        seat.player_id = None
        seat.occupied = False
        seat.stack = 0
        seat.initial_hand_stack = 0
        seat.in_hand = False
        seat.folded = False
        seat.all_in = False
        seat.street_bet = 0
        seat.total_committed = 0
        seat.dead_committed = 0
        seat.hole_cards = None
        if not any(s.occupied for s in self.seats):
            self.button_seat = None
        return remaining_stack

    def set_blinds(
        self,
        sb: int,
        bb: int,
        ante: int = 0,
        ante_mode: str | None = None,
    ) -> None:
        """Update small blind, big blind, ante, and optional ante_mode between hands."""
        self._ensure_hand_boundary("set_blinds")
        self._apply_blinds(sb, bb, ante, ante_mode)

    def live_pots(self) -> list[SidePot]:
        """Build main and side pot slices from current commitments and folded seats."""
        committed = [s.total_committed for s in self.seats]
        folded = {s.seat_idx for s in self.seats if s.folded or not s.in_hand}
        return build_side_pots(committed, folded, dead_pot=self._dead_pot)

    def _next_in_hand(self, from_seat: int) -> int:
        for candidate in self._clockwise_from[from_seat]:
            if self.seats[candidate].in_hand:
                return candidate
        raise RuntimeError("No active seats in hand")

    def _next_pending(self, from_seat: int) -> int:
        for candidate in self._clockwise_from[from_seat]:
            if candidate in self.pending_to_act:
                return candidate
        raise RuntimeError("No pending seats left to act")

    def _commit_chips(
        self,
        seat_idx: int,
        amount: int,
        *,
        add_to_street_bet: bool,
    ) -> int:
        seat = self.seats[seat_idx]
        actual = min(amount, seat.stack)
        seat.stack -= actual
        seat.total_committed += actual
        if add_to_street_bet:
            seat.street_bet += actual
        if seat.stack == 0 and seat.in_hand:
            seat.all_in = True
        self._total_pot += actual
        return actual

    def _prune_redundant_sole_actor(self) -> None:
        """If <= 1 live player still has chips behind, prune seats that already cover all other live bets."""
        non_allin_live = sum(
            1 for s in self.seats if s.in_hand and not s.folded and not s.all_in
        )
        if non_allin_live <= 1 and self.pending_to_act:
            for seat_idx in list(self.pending_to_act):
                max_other_bet = max(
                    (
                        s.street_bet
                        for s in self.seats
                        if s.in_hand and not s.folded and s.seat_idx != seat_idx
                    ),
                    default=0,
                )
                if self.seats[seat_idx].street_bet >= max_other_bet:
                    self.pending_to_act.discard(seat_idx)

    def start_hand(
        self,
        seed: int | None = None,
        reset_stacks: int | Mapping[int, int] | None = None,
    ) -> None:
        """Start a new NLHE hand, advancing button, posting antes/blinds, and dealing hole cards."""
        if self.hand_in_progress and reset_stacks is None:
            raise RuntimeError(
                "Cannot start a new hand without reset_stacks while a hand is in progress"
            )
        seed_int: int | None = None
        if seed is not None:
            seed_int = _validate_int(seed, "seed")

        if self.hand_in_progress:
            for s in self.seats:
                if s.occupied:
                    s.stack = s.initial_hand_stack

        if reset_stacks is not None:
            if not isinstance(reset_stacks, bool) and isinstance(reset_stacks, Integral):
                uniform_stack = _validate_non_negative_int(reset_stacks, "reset_stacks")
                for s in self.seats:
                    if s.occupied:
                        s.stack = uniform_stack
            elif isinstance(reset_stacks, Mapping):
                updates: list[tuple[int, int]] = []
                for raw_idx, raw_stack in reset_stacks.items():
                    idx = self._validate_seat_idx(raw_idx)
                    if not self.seats[idx].occupied:
                        raise ValueError(
                            f"Cannot reset stack for unoccupied seat {idx}"
                        )
                    val = _validate_non_negative_int(
                        raw_stack, f"reset_stacks[{idx}]"
                    )
                    updates.append((idx, val))
                for idx, val in updates:
                    self.seats[idx].stack = val
            else:
                raise ValueError(
                    f"reset_stacks must be int, Mapping[int, int], or None, got {reset_stacks!r}"
                )

        active_seats = [
            s.seat_idx for s in self.seats if s.occupied and s.stack > 0
        ]
        active_count = len(active_seats)
        if not (MIN_SEATS <= active_count <= self.max_seats):
            raise ValueError(
                f"Need between {MIN_SEATS} and {self.max_seats} occupied seats with stack > 0 "
                f"to start a hand, got {active_count}"
            )

        if seed_int is not None:
            self._deck.reset(seed=seed_int)
        else:
            self._deck.shuffle()

        active_set = set(active_seats)
        for s in self.seats:
            s.initial_hand_stack = s.stack
            s.in_hand = s.seat_idx in active_set
            s.folded = False
            s.all_in = False
            s.street_bet = 0
            s.total_committed = 0
            s.dead_committed = 0
            s.hole_cards = None

        if self.button_seat is None:
            self.button_seat = active_seats[0]
        else:
            self.button_seat = self._next_in_hand(self.button_seat)

        if active_count == 2:
            self.sb_seat = self.button_seat
            self.bb_seat = self._next_in_hand(self.button_seat)
        else:
            self.sb_seat = self._next_in_hand(self.button_seat)
            self.bb_seat = self._next_in_hand(self.sb_seat)

        self.hand_number += 1
        self.hand_in_progress = True
        self.street = Street.PREFLOP
        self.board = []
        self.action_history = []
        self._total_pot = 0
        self._dead_pot = 0
        self.side_pots = []
        self.payouts = {}
        self.hand_scores = {}
        self.net_chips = {}
        self.rewards_bb = {}

        if self.ante_mode == "individual":
            if self.ante > 0:
                for s_idx in active_seats:
                    self._commit_chips(s_idx, self.ante, add_to_street_bet=False)
            sb_posted = self._commit_chips(self.sb_seat, self.sb, add_to_street_bet=True)
            bb_posted = self._commit_chips(self.bb_seat, self.bb, add_to_street_bet=True)
        else:
            sb_posted = self._commit_chips(self.sb_seat, self.sb, add_to_street_bet=True)
            bb_posted = self._commit_chips(self.bb_seat, self.bb, add_to_street_bet=True)
            if self.ante > 0 and self.seats[self.bb_seat].stack > 0:
                bb_state = self.seats[self.bb_seat]
                actual_bba = min(self.ante, bb_state.stack)
                bb_state.stack -= actual_bba
                bb_state.dead_committed += actual_bba
                self._dead_pot += actual_bba
                self._total_pot += actual_bba
                if bb_state.stack == 0 and bb_state.in_hand:
                    bb_state.all_in = True

        non_allin_live = sum(
            1 for s in self.seats if s.in_hand and not s.folded and not s.all_in
        )
        self.current_street_bet = (
            self.bb if non_allin_live >= 2 else max(sb_posted, bb_posted)
        )
        self.last_full_raise_increment = self.bb
        self.full_raise_count = 0
        self.last_acted_full_raise_count = {s_idx: -1 for s_idx in active_seats}

        # Deal 2 hole cards clockwise starting at small blind.
        deal_order = [
            self.sb_seat,
            *(
                s_idx
                for s_idx in self._clockwise_from[self.sb_seat]
                if s_idx != self.sb_seat and self.seats[s_idx].in_hand
            ),
        ]
        for s_idx in deal_order:
            c0, c1 = self._deck.deal(2)
            self.seats[s_idx].hole_cards = (c0, c1)

        self.pending_to_act = {
            s_idx for s_idx in active_seats if not self.seats[s_idx].all_in
        }
        self._prune_redundant_sole_actor()

        if not self.pending_to_act:
            self._runout_and_settle_showdown()
            return

        if active_count == 2:
            self.actor_seat = (
                self.button_seat
                if self.button_seat in self.pending_to_act
                else self._next_pending(self.button_seat)
            )
        else:
            self.actor_seat = self._next_pending(self.bb_seat)

    def legal_actions(self) -> LegalActionSpec:
        """Compute legal raw bounds and discrete 6-action mask for the acting seat."""
        if not self.hand_in_progress or self.actor_seat is None:
            raise RuntimeError("No hand currently in progress")

        actor = self.actor_seat
        seat = self.seats[actor]
        cost_to_call = max(0, self.current_street_bet - seat.street_bet)
        call_delta = min(cost_to_call, seat.stack)
        can_fold = cost_to_call > 0
        has_raisable_opponent = any(
            s.in_hand and not s.folded and not s.all_in and s.seat_idx != actor
            for s in self.seats
        )
        can_raise_open = (
            has_raisable_opponent
            and (seat.stack > cost_to_call)
            and (self.last_acted_full_raise_count[actor] < self.full_raise_count)
        )

        if can_raise_open:
            max_raise_to = seat.street_bet + seat.stack
            min_raise_to = min(
                self.current_street_bet + self.last_full_raise_increment,
                max_raise_to,
            )
        else:
            min_raise_to = 0
            max_raise_to = 0

        pot_after_call = self._total_pot + call_delta
        bucket_targets: dict[int, int] = {}
        mask_b33 = False
        mask_b75 = False
        mask_b100 = False
        mask_all_in = False

        if can_raise_open:
            prev_targets: set[int] = set()
            for bucket_action, num, den in _POT_BUCKETS:
                target = self.current_street_bet + _half_up_pot_fraction(
                    pot_after_call, num, den
                )
                is_legal_bucket = (
                    min_raise_to <= target < max_raise_to and target not in prev_targets
                )
                prev_targets.add(target)
                if is_legal_bucket:
                    bucket_targets[int(bucket_action)] = target
                    if bucket_action == PokerAction.BET_33_POT:
                        mask_b33 = True
                    elif bucket_action == PokerAction.BET_75_POT:
                        mask_b75 = True
                    else:
                        mask_b100 = True

            if seat.stack > cost_to_call:
                mask_all_in = True
                bucket_targets[int(PokerAction.ALL_IN)] = max_raise_to

        action_mask: tuple[bool, bool, bool, bool, bool, bool] = (
            can_fold,
            True,
            mask_b33,
            mask_b75,
            mask_b100,
            mask_all_in,
        )

        return LegalActionSpec(
            actor_seat=actor,
            cost_to_call=cost_to_call,
            call_delta=call_delta,
            can_fold=can_fold,
            can_raise_open=can_raise_open,
            min_raise_to=min_raise_to,
            max_raise_to=max_raise_to,
            action_mask=action_mask,
            bucket_targets=bucket_targets,
        )

    def step(self, action: int | PokerAction) -> ActionRecord:
        """Validate and execute one of the 6 discrete ``PokerAction`` buckets."""
        spec = self.legal_actions()
        act_int = _validate_int(action, "action")
        if not (0 <= act_int < len(spec.action_mask)):
            raise ValueError(f"Discrete action must be in 0..5, got {act_int}")
        discrete = PokerAction(act_int)
        if not spec.action_mask[act_int]:
            raise ValueError(
                f"Illegal discrete action {discrete.name} for seat {spec.actor_seat}; "
                f"action_mask={spec.action_mask}"
            )

        if discrete == PokerAction.FOLD:
            raw = RawAction(kind="fold")
        elif discrete == PokerAction.CHECK_CALL:
            raw = RawAction(kind="check_call")
        else:
            raw = RawAction(kind="raise_to", raise_to=spec.bucket_targets[act_int])

        return self._apply_validated_action(spec, raw, discrete_action=discrete)

    def step_raw(self, action: RawAction) -> ActionRecord:
        """Validate and execute an exact chip ``RawAction`` against ``legal_actions()``."""
        spec = self.legal_actions()
        if not isinstance(action, RawAction):
            raise ValueError(f"Expected RawAction instance, got {action!r}")

        if action.kind == "fold":
            if action.raise_to is not None:
                raise ValueError("fold RawAction must have raise_to=None")
            if not spec.can_fold:
                raise ValueError(
                    f"Seat {spec.actor_seat} cannot fold when cost_to_call == 0"
                )
            validated = action
        elif action.kind == "check_call":
            if action.raise_to is not None:
                raise ValueError("check_call RawAction must have raise_to=None")
            validated = action
        elif action.kind == "raise_to":
            if not spec.can_raise_open:
                raise ValueError(
                    f"Raising is closed for seat {spec.actor_seat}"
                )
            if action.raise_to is None:
                raise ValueError("raise_to RawAction requires an integer target")
            target = _validate_int(action.raise_to, "raise_to")
            if not (spec.min_raise_to <= target <= spec.max_raise_to):
                raise ValueError(
                    f"Illegal raise_to={target} for seat {spec.actor_seat}; "
                    f"expected [{spec.min_raise_to}, {spec.max_raise_to}]"
                )
            validated = RawAction(kind="raise_to", raise_to=target)
        else:
            raise ValueError(f"Invalid RawAction kind: {action.kind!r}")

        return self._apply_validated_action(spec, validated, discrete_action=None)

    def _apply_validated_action(
        self,
        spec: LegalActionSpec,
        action: RawAction,
        *,
        discrete_action: PokerAction | None,
    ) -> ActionRecord:
        actor = spec.actor_seat
        seat = self.seats[actor]
        action_street = self.street
        self.pending_to_act.discard(actor)

        if action.kind == "fold":
            seat.folded = True
            chip_delta = 0
            record_kind = "fold"
            self.last_acted_full_raise_count[actor] = self.full_raise_count
        elif action.kind == "check_call":
            chip_delta = self._commit_chips(
                actor, spec.call_delta, add_to_street_bet=True
            )
            record_kind = "check" if spec.cost_to_call == 0 else "call"
            self.last_acted_full_raise_count[actor] = self.full_raise_count
        else:
            assert action.raise_to is not None
            target_bet = action.raise_to
            prev_street_bet = self.current_street_bet
            record_kind = "bet" if prev_street_bet == 0 else "raise"

            needed = target_bet - seat.street_bet
            chip_delta = self._commit_chips(actor, needed, add_to_street_bet=True)
            increment = target_bet - prev_street_bet
            self.current_street_bet = target_bet

            if increment >= self.last_full_raise_increment:
                self.full_raise_count += 1
                self.last_full_raise_increment = increment
                self.last_acted_full_raise_count[actor] = self.full_raise_count
                self.pending_to_act = {
                    s.seat_idx
                    for s in self.seats
                    if s.in_hand
                    and not s.folded
                    and not s.all_in
                    and s.seat_idx != actor
                }
            else:
                # Non-reopening short all-in: do NOT increment full_raise_count or shrink min-raise increment.
                self.last_acted_full_raise_count[actor] = self.full_raise_count
                for s in self.seats:
                    if (
                        s.in_hand
                        and not s.folded
                        and not s.all_in
                        and s.seat_idx != actor
                        and s.street_bet < self.current_street_bet
                    ):
                        self.pending_to_act.add(s.seat_idx)

        record = ActionRecord(
            seat=actor,
            street=action_street,
            kind=record_kind,
            chip_delta=chip_delta,
            street_total=seat.street_bet,
            pot_after=self._total_pot,
            discrete_action=discrete_action,
        )
        self.action_history.append(record)

        # 1. Check immediate fold win (only 1 non-folded player remaining).
        live_seats = [s.seat_idx for s in self.seats if s.in_hand and not s.folded]
        if len(live_seats) == 1:
            self._settle_hand(hand_scores={})
            return record

        # 2. Prune sole non-all-in player if they already cover current_street_bet.
        self._prune_redundant_sole_actor()

        # 3. Continue current street if seats remain pending to act.
        if self.pending_to_act:
            self.actor_seat = self._next_pending(actor)
            return record

        # 4. Street betting closed: check showdown/runout condition vs advancing to next street.
        non_allin_live = [
            s.seat_idx
            for s in self.seats
            if s.in_hand and not s.folded and not s.all_in
        ]
        if self.street == Street.RIVER or len(non_allin_live) <= 1:
            self._runout_and_settle_showdown()
        else:
            self._advance_to_next_betting_street(non_allin_live)

        return record

    def _advance_to_next_betting_street(self, non_allin_live: list[int]) -> None:
        assert self.button_seat is not None
        for s in self.seats:
            s.street_bet = 0
        self.current_street_bet = 0
        self.last_full_raise_increment = self.bb
        self.full_raise_count = 0
        self.last_acted_full_raise_count = {
            s.seat_idx: -1 for s in self.seats if s.in_hand
        }

        if self.street == Street.PREFLOP:
            self.street = Street.FLOP
            self.board.extend(self._deck.deal(3))
        elif self.street == Street.FLOP:
            self.street = Street.TURN
            self.board.append(self._deck.deal_one())
        elif self.street == Street.TURN:
            self.street = Street.RIVER
            self.board.append(self._deck.deal_one())
        else:
            raise RuntimeError(f"Cannot advance betting street from {self.street!r}")

        self.pending_to_act = set(non_allin_live)
        self.actor_seat = self._next_pending(self.button_seat)

    def _runout_and_settle_showdown(self) -> None:
        missing_cards = 5 - len(self.board)
        if missing_cards > 0:
            self.board.extend(self._deck.deal(missing_cards))
        self.street = Street.SHOWDOWN

        b0, b1, b2, b3, b4 = (
            self.board[0],
            self.board[1],
            self.board[2],
            self.board[3],
            self.board[4],
        )
        scores: dict[int, int] = {}
        for s in self.seats:
            if s.in_hand and not s.folded:
                assert s.hole_cards is not None
                h0, h1 = s.hole_cards
                scores[s.seat_idx] = evaluate_7cards(h0, h1, b0, b1, b2, b3, b4)

        self._settle_hand(hand_scores=scores)

    def _settle_hand(self, hand_scores: dict[int, int]) -> None:
        assert self.button_seat is not None
        committed = [s.total_committed for s in self.seats]
        folded = {s.seat_idx for s in self.seats if s.folded or not s.in_hand}
        payout_list, pots = settle_pots(
            total_committed=committed,
            folded_seats=folded,
            hand_scores=hand_scores,
            button_seat=self.button_seat,
            max_seats=self.max_seats,
            dead_pot=self._dead_pot,
        )

        for idx, amount in enumerate(payout_list):
            if amount > 0:
                self.seats[idx].stack += amount
            self.seats[idx].street_bet = 0

        self.current_street_bet = 0
        self.pending_to_act.clear()
        self.actor_seat = None
        self.hand_in_progress = False

        self.side_pots = pots
        self.hand_scores = dict(hand_scores)
        self.payouts = {
            s.seat_idx: payout_list[s.seat_idx] for s in self.seats if s.in_hand
        }
        self.net_chips = {
            s.seat_idx: s.stack - s.initial_hand_stack
            for s in self.seats
            if s.in_hand
        }
        inv_bb = 1.0 / self.bb
        self.rewards_bb = {
            seat_idx: delta * inv_bb for seat_idx, delta in self.net_chips.items()
        }


__all__ = ["PokerEngine"]
