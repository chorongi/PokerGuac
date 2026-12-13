from typing import Union, Literal, TypedDict, Mapping, Sequence, OrderedDict
from .poker import PokerGameType

BlindManagerType = Literal["hand", "time"]


class TableGameConfig(OrderedDict):
    big_blind: float
    small_blind: float
    min_buy_in: float
    max_buy_in: float
    game_type: PokerGameType

    def __hash__(self):
        # Creating a tuple of hashable elements to use as the hash
        hashable_state = (
            self.big_blind,
            self.small_blind,
            self.min_buy_in,
            self.max_buy_in,
            self.game_type.value,  # Using the enum value for hashing
        )
        return hash(hashable_state)


class CacheGameConfig(TypedDict):
    table_configs: Sequence[TableGameConfig]
    max_num_tables: Mapping[TableGameConfig, int]


class TournamentConfig(TypedDict):
    table_configs: Sequence[TableGameConfig]
    target_duration: float
    target_num_entries: int
    blind_update_period: float
    prize_pool_ratio: float
    base_starting_stack: int
    start_effective_stack: int
    blind_manager_type: BlindManagerType


# Default   values
# prize_pool_ratio: float = (0.5,)
# base_starting_stack: int = (5000,)
# start_effective_stack: int = (100,)
# blind_manager_type: BlindManagerType = ("time",)

GameConfig = Union[CacheGameConfig, TournamentConfig]
