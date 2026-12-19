import random
from abc import ABC, abstractmethod
from observation import Observation, observation_to_vector
from cards import suit, rank, card_name, beats, SUITS, SYMBOLS
from network import NeuralNetwork
import torch


class Agent(ABC):
    @abstractmethod
    def move(self, observation: Observation, legal: list[int]) -> int:
        pass

    def on_trick_end(self, leader: int, lead_card: int,
                     follower_card: int, winner: int) -> None:
        pass


class GreedyGreedy(Agent):
    def move(self, observation: Observation, legal: list[int]) -> int:
        if observation.opposing_card is None:
            # Lead with the strongest trump, or highest non-trump.
            return max(legal, key=lambda c: (suit(c) == observation.trump_suit, rank(c)))

        winning = [c for c in legal if beats(c, observation.opposing_card, observation.trump_suit)]
        # Win as cheaply as possible, or discard the lowest legal card.
        return min(winning or legal, key=lambda c: (rank(c), suit(c) == observation.trump_suit, c))


class Greedy(GreedyGreedy):
    def move(self, observation: Observation, legal: list[int]) -> int:
        # Save trumps whenever a non-trump is legal.
        non_trumps = [c for c in legal if suit(c) != observation.trump_suit]
        return super().move(observation, non_trumps or legal)


class RandomAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def move(self, observation: Observation, legal: list[int]) -> int:
        return self.rng.choice(legal)


class Human(Agent):
    def move(self, observation: Observation, legal: list[int]) -> int:
        print("\n" + "-" * 45)
        print(f"Player {observation.player + 1} | Phase {observation.phase} | Trick {observation.tricks_played % 13 + 1}/13")
        print(f"Trump: {SUITS[observation.trump_suit]} {SYMBOLS[observation.trump_suit]}")

        if observation.phase == 1 and observation.card_to_win is not None:
            print(f"card to win: {card_name(observation.card_to_win)}")
        elif observation.phase == 2:
            print(f"Score: You {observation.scores[observation.player]} - {observation.scores[1 - observation.player]} Opponent")

        if observation.opposing_card is None:
            print("You are leading.")
        else:
            print(f"Opponent played: {card_name(observation.opposing_card)}")

        legal = set(legal)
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


class NeuralNetworkAgent(Agent):
    def __init__(self, model: NeuralNetwork, training: bool = True):
        self.model = model
        self.training = training
        self.history = []


    def evaluate_phase_move(self, input_vector: torch.Tensor, legal: list[int]) -> int:
        # this one is move when not in training
        with torch.no_grad():
            logits = self.model(input_vector)
            masked_logits = self.model.mask_logits(logits, legal)
            move = torch.argmax(masked_logits).item()

        return move


    def training_phase_move(self, input_vector: torch.Tensor, legal: list[int]) -> int:
        with torch.no_grad():
            logits = self.model(input_vector)
            masked_logits = self.model.mask_logits(logits, legal)
            distribution = torch.distributions.Categorical(logits=masked_logits)
            move = distribution.sample().item()

        self.history.append([move, input_vector, legal])
        return move
        

    def move(self, observation: Observation, legal: list[int]) -> int:
        input_vector = torch.tensor(observation_to_vector(observation), dtype=torch.float32)
        if self.training: return self.training_phase_move(input_vector, legal)
        return self.evaluate_phase_move(input_vector, legal)

    
    def clear_history(self):
        self.history = []








