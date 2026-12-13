import random
from agents import human


class Game:

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.game_reset()

    def game_reset() -> None:
        self.cards: List[int] = [i for i in range(0, 52)] # might keep for checking purposes
        self.rng.shuffle(self.cards)

        self.player1_cards: List[int] = [0:13]
        self.player2_cards: List[int] = [13:26]

        self.pile: List[int] = [26:]
        self.tracker: int = 0 # tracks the index of where we are on the pile
        self.trump_suit = self.pile[0] // 13 # 0 spade, 1 heart, 2 club, 3 diamond

        self.played_cards_1: List[int] = []
        self.played_cards_2: List[int] = []
        self.leader: int = 0 

        self.seen_cards: List[int] = []

        self.tricks_played: int = 0

        self.round_winners: List[int] = []

    
    def get_observation(self, player: int, opposing_card: int | None = None) -> List[int]:
        # [leader, tricks played, player_history, other_player_history, 
        #player cards, seen cards, round winners, trump suit, opposing card]

        return [self.leader
                self.tricks_played,
                self.played_cards_2* if player else self.played_cards_1*,
                self.played_cards_1* if player else self.played_cards_2*,
                self.player2_cards* if player else self.player1_cards*,
                self.round_winners*,
                self.trump_suit,
                opposing_card]


    def get_legal_moves(self, player: int, lead_card: int | None = None) -> list[int]:
        hand = self.player2_cards if player else self.player1_cards

        if lead_card is None:
            return hand.copy()

        lead_suit = lead_card // 13

        legal = [i for i in hand if i // 13 == lead_suit]

        return legal if legal else hand.copy()


    def play_card(selfplayer: int, card: int) -> None:
        if player:
            self.player2_cards.remove(card)
            self.played_cards_2.append(card)
        else:
            self.player1_cards.remove(card)
            self.played_cards_1.append(card)

    
    def get_suit_value(card: int) -> tuple[int, int]:
        suit = card // 13
        value = card % 13
        if value:
            value -= 1
        else:
            value = 12 #ace is the highest
        
        return value, suit


    def play_game(self, player1, player2) -> None: #not decided output
        self.game_reset()

        while self.tricks_played < 13:
            self.seen.append(self.pile[self.tracker])
            card1 = player1.move(self.get_observation(self.leader), get_legal_moves(self.leader))
            play_card(self.leader, card1)

            card2 = player2.move(self.get_observation(1 - self.leader), get_legal_moves(1 - self.leader))
            play_card(1 - self.leader, card2)

            get_winner(card1, card2)
            self.round_winners.append(self.leader)
            self.tracker += 2
            self.tricks_played += 1
        
        return 0 #actually want to just return everything


    def seed_(self, seed: int) -> None:
        self.rng = random.Random(seed)






game = Game()

game.play_game()






            



