import random
from abc import ABC, abstractmethod
from dataclasses import dataclass


SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")
SYMBOLS = ("♠", "♥", "♣", "♦")
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")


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


def suit(card: int) -> int:
    return card // 13


def rank(card: int) -> int:
    return (card % 13 - 1) % 13  # 2 = 0, ..., K = 11, A = 12


def card_name(card: int) -> str:
    return RANKS[card % 13] + SYMBOLS[suit(card)]


def beats(card: int, lead_card: int, trump_suit: int) -> bool:
    if suit(card) == suit(lead_card):
        return rank(card) > rank(lead_card)
    return suit(card) == trump_suit


class Agent(ABC):
    @abstractmethod
    def move(self, observation: Observation, l: list[int]) -> int:
        pass

    def on_trick_end(self, leader: int, lead_card: int,
                     follower_card: int, winner: int) -> None:
        pass


class GreedyGreedy(Agent):
    def move(self, observation: Observation, l: list[int]) -> int:
        if observation.opposing_card is None:
            # Lead with the strongest trump, or highest non-trump.
            return max(l, key=lambda c: (suit(c) == observation.trump_suit, rank(c)))

        winning = [c for c in l if beats(c, observation.opposing_card, observation.trump_suit)]
        # Win as cheaply as possible, or discard the lowest legal card.
        return min(winning or l, key=lambda c: (rank(c), suit(c) == observation.trump_suit, c))


class Greedy(GreedyGreedy):
    def move(self, observation: Observation, l: list[int]) -> int:
        # Save trumps whenever a non-trump is legal.
        non_trumps = [c for c in l if suit(c) != observation.trump_suit]
        return super().move(o, non_trumps or l)


class RandomAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def move(self, observation: Observation, l: list[int]) -> int:
        return self.rng.choice(l)


class Human(Agent):
    def move(self, observation: Observation, l: list[int]) -> int:
        print("\n" + "-" * 45)
        print(f"Player {observation.player + 1} | Phase {observation.phase} | Trick {observation.tricks_played % 13 + 1}/13")
        print(f"Trump: {SUITS[observation.trump_suit]} {SYMBOLS[observation.trump_suit]}")

        if observation.phase == 1 and observation.face_up_card is not None:
            print(f"Face-up card: {card_name(observation.face_up_card)}")
        elif observation.phase == 2:
            print(f"Score: You {observation.scores[observation.player]} - {observation.scores[1 - observation.player]} Opponent")

        if observation.opposing_card is None:
            print("You are leading.")
        else:
            print(f"Opponent played: {card_name(observation.opposing_card)}")

        legal = set(l)
        choices = {}
        print("Your hand (numbered cards are legal):")

        for s in range(4):
            cards = sorted((c for c in observation.hand if suit(c) == s), key=rank)
            labels = []
            for card in cards:
                if card in legal:
                    number = len(choices) + 1
                    choices[number] = card
                    labels.append(f"[{number}] {card_name(card)}")
                else:
                    labels.append(card_name(card))
            print(f"  {SUITS[s]:8}: {'  '.join(labels) or '-'}")

        while True:
            try:
                choice = int(input("Choose a card number: "))
            except ValueError:
                print("Enter one of the numbered choices.")
                continue

            if choice in choices:
                return choices[choice]
            print("That is not a legal choice.")

    def on_trick_end(self, leader: int, lead_card: int,
                     follower_card: int, winner: int) -> None:
        print(f"\nPlayer {leader + 1} played {card_name(lead_card)}; "
              f"Player {2 - leader} played {card_name(follower_card)}.")
        print(f"Player {winner + 1} wins the trick.")
