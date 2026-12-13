import time

from ..poker import PokerTable, PokerPlayer
from typing import List, Dict, Tuple, TypedDict
from .prize_pool import get_prize_pool
from .poker_manager import PokerGameManager, GameConfig
from .blind_manager import (
    BlindManager,
    HandBlindManager,
    TimeBlindManager,
    build_blind_manager,
)
from ..config import TournamentConfig, TableGameConfig

__all__ = ["TournamentManager"]


class TournamentGameStatus(TypedDict):
    cfg: TableGameConfig
    num_entries: int
    num_players: int
    average_stack: float
    chip_leader: PokerPlayer
    next_blind: Tuple[float, float]  # Bigblind, Smallblind
    until_next_blind: Tuple[float, str]  # numeric value, unit


class TournamentManager(PokerGameManager):
    tables: List[PokerTable]
    num_entries: int
    player_table_assignments: Dict[PokerPlayer, PokerTable]
    waitlist: Dict[TableGameConfig, List[PokerPlayer]]
    blind_manager: BlindManager
    elminated_players: List[PokerPlayer]
    player_ranks: List[PokerPlayer]
    cfg: TournamentConfig
    table_cfg: TableGameConfig

    def __init__(self, cfg: GameConfig):
        """
        Args
        ----
        target_duration (float): target duration of tournament
        target_num_entries (int): target number of entries
        blind_update_period (float): blind update period
        base_starting_stack (int): Base unit for starting stack. (default = 5000)
        start_effective_stack (int): Starting stack (in BBs) that participants start with on entry. (default 100 BB)
        """
        assert isinstance(cfg, TournamentConfig)
        assert len(cfg["table_configs"]) == 1
        assert (
            cfg["table_configs"][0]["min_buy_in"]
            == cfg["table_configs"][0]["max_buy_in"]
        )
        self.cfg = cfg
        self.tables = []
        self.players = []
        self.player_table_assignments = {}
        self.hand_num = 0
        self.num_entries = 0
        self.buy_in = cfg["table_configs"][0]["min_buy_in"]

        self.blind_type = self.cfg["blind_manager_type"]
        self.blind_manager = build_blind_manager(self.cfg)
        self.table_cfg = self.cfg["table_configs"][0]
        self.waitlist = {self.table_cfg: []}
        self.elminated_players = []
        self.player_ranks = []

    def update_tables(self) -> None:
        # Handle eliminated players
        for table in self.tables:
            for i, player in enumerate(table.players):
                if player is not None and player.is_eliminated():
                    table.players[i] = None
                    self.elminated_players.insert(0, player)
        # Rebalance tables
        # TODO: need to implement rebalance tables
        return super().update_tables()

    def update_blind(self) -> None:
        self.blind_manager.try_update_blind(self.get_game_progress())
        self.table_cfg["big_blind"] = self.blind_manager.blind
        self.table_cfg["small_blind"] = self.blind_manager.blind // 2

    def update_waitlist(self) -> None:
        assert len(self.waitlist) == 1
        old_table_cfg = list(self.waitlist.keys())[0]
        if old_table_cfg != self.table_cfg:
            self.waitlist[self.table_cfg] = self.waitlist[old_table_cfg]
            del self.waitlist[old_table_cfg]

    def update_rankings(self) -> None:
        all_live_players = []
        for table in self.tables:
            for player in table.players:
                if player is not None and not player.is_eliminated():
                    all_live_players.append(player)
        self.player_ranks = sorted(all_live_players) + self.elminated_players

    def compute_prize_pool(self) -> None:
        self.prize_pool = get_prize_pool(
            self.buy_in * self.num_entries * self.cfg["prize_pool_ratio"],
            self.buy_in,
            len(self.player_ranks),
        )

    def get_game_progress(self):
        if isinstance(self.blind_manager, HandBlindManager):
            game_progress = self.hand_num
        elif isinstance(self.blind_manager, TimeBlindManager):
            game_progress = time.time()
        else:
            raise ValueError("Unsupported type of blind manager")
        return game_progress

    def get_game_status(self) -> TournamentGameStatus:
        total_stack = 0
        num_players = 0
        chip_leader = None
        for table in self.tables:
            for player in table.players:
                if player is not None:
                    total_stack += player.stack
                    num_players += 1
                    if chip_leader is None:
                        chip_leader = player
                    elif player.stack > chip_leader.stack:
                        chip_leader = player
        assert chip_leader is not None
        average_stack = total_stack / num_players

        return TournamentGameStatus(
            cfg=self.table_cfg,
            num_entries=self.num_entries,
            num_players=len(self.player_ranks),
            average_stack=average_stack,
            chip_leader=chip_leader,
            next_blind=self.blind_manager.next_blind(),
            until_next_blind=(
                self.blind_manager.until_next_blind(self.get_game_progress()),
                self.blind_type,
            ),
        )

    def pause(self):
        self.blind_manager.pause()

    def reentry_available(self):
        return self.blind_manager.blind <= self.blind_manager.starting_stack

    def finished(self):
        if self.reentry_available():
            return False
        else:
            num_living_players = 0
            for player in self.player_ranks:
                if not player.is_eliminated():
                    num_living_players += 1
            return num_living_players > 1

    def start(self):
        self.blind_manager.start()
        for table in self.tables:
            if table.can_activate():
                table.activate_table()

    def update(self):
        # Update player seatings
        self.update_waitlist()
        self.try_seat_player()
        self.update_tables()

        # Update Blind (if criteria met)
        self.update_blind()

        # Update Player rankings
        self.update_rankings()

        # Update Prize Pool
        self.compute_prize_pool()

    def run(self):
        self.start()
        while not self.finished():
            self.update()
