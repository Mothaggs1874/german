from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    player: int
    leader: int
    tricks_played: int
    hand: tuple[int, ...]
    trump_suit: int
    opposing_card: int | None = None
    card_to_win: int | None = None
    scores: tuple[int, int] = (0, 0)
    player_history: tuple[int, ...] = ()
    other_player_history: tuple[int, ...] = ()
    seen_cards: tuple[int, ...] = ()
    round_winners: tuple[int, ...] = ()

    @property
    def phase(self) -> int:
        return 1 if self.tricks_played < 13 else 2


def observation_to_vector(observation: Observation) -> list[float]:
    vector = [0] * 265

    # Own hand: indices 0-51
    for card in observation.hand:
        vector[card] = 1

    # Previously played cards: indices 52-103
    for card in observation.player_history:
        vector[52 + card] = 1

    for card in observation.other_player_history:
        vector[52 + card] = 1

    # Known opponent cards: indices 104-155
    for card, winner in zip(observation.seen_cards, observation.round_winners):
        if winner != observation.player:
            vector[104 + card] = 1

    for card in observation.other_player_history:
        vector[104 + card] = 0

    # Opposing card: indices 156-207
    if observation.opposing_card is not None:
        vector[156 + observation.opposing_card] = 1
        vector[104 + observation.opposing_card] = 0

    # Card to win: indices 208-259
    if observation.card_to_win is not None:
        vector[208 + observation.card_to_win] = 1

    # Trump suit: indices 260-263
    vector[260 + observation.trump_suit] = 1

    # Tricks played: index 264
    vector[264] = observation.tricks_played

    # History: indices 265-953
    vector.extend([0] * (13 * 53))

    leader = 0

    for i, (seen_card, own_card, opponent_card, winner) in enumerate(zip(
        observation.seen_cards,
        observation.player_history,
        observation.other_player_history,
        observation.round_winners
    )):
        offset = 265 + i * 53

        # Did we lead and did we win?
        vector[offset] = int(leader == observation.player)
        vector[offset + 1] = int(winner == observation.player)

        # Encode each card using 4 suit and 13 rank inputs
        for j, card in enumerate((seen_card, own_card, opponent_card)):
            start = offset + 2 + j * 17

            vector[start + card // 13] = 1
            vector[start + 4 + card % 13] = 1

        leader = winner 

    return vector