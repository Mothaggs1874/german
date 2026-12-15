import random
from observation import Observation
from agents import Agent, Human, RandomAgent
from cards import suit, rank, beats, validate_card


class Game:

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.game_reset()

    def game_reset(self) -> None:
        self.cards: list[int] = [i for i in range(0, 52)] # might keep for checking purposes
        self.rng.shuffle(self.cards)

        self.player_cards: list[list[int]] = [
            self.cards[:13],
            self.cards[13:26]
        ]

        self.played_cards: list[list[int]] = [[], []]

        self.pile: list[int] = self.cards[26:]
        self.tracker: int = 0 # tracks the index of where we are on the pile
        self.trump_suit = self.pile[0] // 13 # 0 spade, 1 heart, 2 club, 3 diamond

        self.leader: int = 0 

        self.seen_cards: list[int] = []

        self.tricks_played: int = 0

        self.round_winners: list[int] = []

        self.trick_winners: list[list[int]] = [[], []] # for round 2, although does this even need to exist
        # could replace this by using function get winners which passes in round_winners and then calculates the winners but
        # do this later as phase 2 is not important

    
    def get_scores(self):
        scores = self.round_winners[13:]
        return (scores.count(0), scores.count(1))

    
    def get_observation(self, player: int, opposing_card: int | None = None, card_to_win: int | None = None) -> Observation:
        return Observation(
            player=player,
            leader=self.leader,
            tricks_played=self.tricks_played,
            hand=tuple(self.player_cards[player]),
            trump_suit=self.trump_suit,
            opposing_card=opposing_card,
            card_to_win=card_to_win,
            scores=self.get_scores(),
            player_history=tuple(self.played_cards[player]),
            other_player_history=tuple(self.played_cards[1 - player]),
            seen_cards=tuple(self.seen_cards),
            round_winners=tuple(self.round_winners)
        )


    def get_legal_moves(self, player: int, lead_card: int | None = None) -> list[int]:
        hand = self.player_cards[player]

        if lead_card is None:
            return hand.copy()

        lead_suit = suit(lead_card)

        legal = [i for i in hand if i // 13 == lead_suit]

        return legal if legal else hand.copy()


    def play_card(self, player: int, card: int, legal_moves: list[int]) -> None:
        if validate_card(card, legal_moves):
            self.player_cards[player].remove(card)
        else:
            raise ValueError("non legal card played")


    def resolve_trick(self, leader_card: int, follower_card: int) -> None:
        self.played_cards[self.leader].append(leader_card)
        self.played_cards[1 - self.leader].append(follower_card)

        if beats(follower_card, leader_card, self.trump_suit):
            self.leader = 1 - self.leader

        self.player_cards[self.leader].append(self.pile[self.tracker])
        self.player_cards[1 - self.leader].append(self.pile[self.tracker + 1])

        self.seen_cards.append(self.pile[self.tracker])

        self.round_winners.append(self.leader)
        self.tracker += 2
        self.tricks_played += 1


    def check_state_phase_1(self) -> None:
        assert len(self.player_cards) == 2
        assert len(self.player_cards[0]) == 13
        assert len(self.player_cards[1]) == 13
        assert len(self.played_cards) == 2
        assert 0 < self.tricks_played <= 13 # since we do not call check state until first trick is played it is zero
        assert len(self.played_cards[0]) == self.tricks_played
        assert len(self.played_cards[1]) == self.tricks_played
        assert len(self.round_winners) == self.tricks_played
        assert len(self.seen_cards) == self.tricks_played
        assert self.trump_suit == self.pile[0] // 13
        assert self.leader in (0, 1)
        assert self.tracker == 2 * self.tricks_played
        assert self.seen_cards == self.pile[:self.tracker:2]
        cards = (
            self.player_cards[0]
            + self.player_cards[1]
            + self.played_cards[0]
            + self.played_cards[1]
            + self.pile[self.tracker:]
        )

        assert len(cards) == 52
        assert set(cards) == set(range(52))


    def play_first_phase(self, player1: Agent, player2: Agent) -> None: #not decided output
        self.game_reset()
        agents = [player1, player2]

        while self.tricks_played < 13:
            card_to_win = self.pile[self.tracker]
            legal_moves1 = self.get_legal_moves(self.leader)
            card1 = agents[self.leader].move(self.get_observation(self.leader, None, card_to_win), legal_moves1)
            self.play_card(self.leader, card1, legal_moves1) 

            
            follower = 1 - self.leader
            legal_moves2 = self.get_legal_moves(follower, card1)
            card2 = agents[follower].move(self.get_observation(follower, card1, card_to_win), legal_moves2)
            self.play_card(follower, card2, legal_moves2)

            self.resolve_trick(card1, card2)
            self.check_state_phase_1()
            
            for agent in agents:
                agent.on_trick_end(1 - follower, card1, card2, self.leader)


    def seed_(self, seed: int) -> None:
        self.rng = random.Random(seed)






if __name__ == "__main__":
    game = Game()
    me = RandomAgent()
    bot = RandomAgent()

    for i in range(0, 10**5):
        game.play_first_phase(me, bot)
            



