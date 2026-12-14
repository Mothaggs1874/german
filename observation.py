from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    player: int
    leader: int
    tricks_played: int
    hand: tuple[int, ...]
    trump_suit: int
    opposing_card: int | None = None
    face_up_card: int | None = None
    scores: tuple[int, int] = (0, 0)
    player_history: tuple[int, ...] = ()
    other_player_history: tuple[int, ...] = ()
    seen_cards: tuple[int, ...] = ()
    round_winners: tuple[int, ...] = ()

    @property
    def phase(self) -> int:
        return 1 if self.tricks_played < 13 else 2