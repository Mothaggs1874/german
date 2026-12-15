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

    
    def get_observation(self, player: int, opposing_card: int | None = None, card_to_win: int | None = None) -> Observation:
        # see observation.py for the layout

        return Observation(
            player,
            self.leader,
            self.tricks_played,
            tuple(self.player_cards[player]),
            self.trump_suit,
            opposing_card,
            card_to_win,
            (0, 0), # for now, I might just delete it
            tuple(self.played_cards[player]),
            tuple(self.played_cards[1 - player]),
            tuple(self.seen_cards),
            tuple(self.round_winners)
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


    def resolve_round(self, leader_card: int, follower_card: int) -> None:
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
        assert 0 < self.tricks_played < 14 # since we do not call check state until first trick is played it is zero
        assert len(self.played_cards[0]) == self.tricks_played
        assert len(self.played_cards[1]) == self.tricks_played
        assert len(self.round_winners) == self.tricks_played
        assert len(self.seen_cards) == self.tricks_played
        assert self.trump_suit == self.pile[0] // 13
        assert self.tracker % 2 == 0 and 2 <= self.tracker <= 26 # again not zero since check is called after first trick


    def play_first_phase(self, player1: Agent, player2: Agent) -> None: #not decided output
        self.game_reset()

        while self.tricks_played < 13:
            card_to_win = self.pile[self.tracker]
            legal_moves1 = self.get_legal_moves(self.leader)
            card1 = player1.move(self.get_observation(self.leader, None, card_to_win), legal_moves1)
            self.play_card(self.leader, card1, legal_moves1) 

            
            non_leader = 1 - self.leader
            legal_moves2 = self.get_legal_moves(non_leader)
            card2 = player2.move(self.get_observation(non_leader, card1, card_to_win), legal_moves2)
            self.play_card(non_leader, card2, legal_moves2)

            self.resolve_round(card1, card2)
            self.check_state_phase_1()
            player1.on_trick_end(1 - non_leader, card1, card2, self.leader) #assumes human is first. which is fine for now
        
        return 0 #actually want to just return everything, maybe just do not return.  since can just acess class attributes.
        # honestly should have made all attributes private.


    def seed_(self, seed: int) -> None:
        self.rng = random.Random(seed)






game = Game()
me = RandomAgent(1)
bot = RandomAgent(2)
for i in range(0, 100000):
    game.play_first_phase(me, bot)
            



