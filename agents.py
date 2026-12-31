import random
from abc import ABC, abstractmethod
from observation import Observation, observation_to_vector
from cards import suit, rank, card_name, beats, SUITS, SYMBOLS
from network import NeuralNetwork
import torch
from math import comb


class Agent(ABC):
    @abstractmethod
    def move(self, observation: Observation, legal: list[int]) -> int:
        pass

    def on_trick_end(self, leader: int, lead_card: int,
                     follower_card: int, winner: int) -> None:
        pass

    def who_am_I(self):
        return "agent"


class GreedyGreedy(Agent):
    def move(self, observation: Observation, legal: list[int]) -> int:
        if observation.opposing_card is None:
            # Lead with the strongest trump, or highest non-trump.
            return max(legal, key=lambda c: (suit(c) == observation.trump_suit, rank(c)))

        winning = [c for c in legal if beats(c, observation.opposing_card, observation.trump_suit)]
        # Win as cheaply as possible, or discard the lowest legal card.
        return min(winning or legal, key=lambda c: (rank(c), suit(c) == observation.trump_suit, c))
    
    def who_am_I(self):
        return "GreedyGreedy agent"


class Greedy(GreedyGreedy):
    def move(self, observation: Observation, legal: list[int]) -> int:
        # Save trumps whenever a non-trump is legal.
        non_trumps = [c for c in legal if suit(c) != observation.trump_suit]
        return super().move(observation, non_trumps or legal)
    
    def who_am_I(self):
        return "Greedy agent"


class RandomAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def move(self, observation: Observation, legal: list[int]) -> int:
        return self.rng.choice(legal)

    def who_am_I(self):
        return "Random agent"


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

    def who_am_I(self):
        return "human player"


class NeuralNetworkAgent(Agent):
    def __init__(self, model: NeuralNetwork, training: bool = True):
        self.model = model
        self.training = training
        self.history = []


    def evaluate_phase_move(self, input_vector: torch.Tensor, legal: list[int]) -> int:
        # this one is move when not in training
        # although the deterministic approach may be bad

        with torch.no_grad():
            logits = self.model(input_vector)
            masked_logits = self.model.mask_logits(logits, legal)

            # deterministic
            # move = torch.argmax(masked_logits).item()

            # temperature sampling
            # temperature = 1, normal sampling.
            # higher temperature, more uniform

            temperature = 0.6
            distribution = torch.distributions.Categorical(logits=masked_logits / temperature)
            move = distribution.sample().item()

            # threshold sampling
            # if one dominates then pick that
            # if multiple are competing sample from them only

            # probs = torch.softmax(masked_logits, dim=-1)

            # threshold = 0.75 * probs.max()
            # probs[probs < threshold] = 0
            # move = torch.multinomial(probs, 1).item()

            # move = torch.multinomial(probs, 1).item()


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
        #makes forced moves quicker but also makes rewarding better
        if len(legal) == 1: return legal[0]
        
        input_vector = torch.tensor(observation_to_vector(observation), dtype=torch.float32)
        if self.training: return self.training_phase_move(input_vector, legal)
        return self.evaluate_phase_move(input_vector, legal)

    
    def clear_history(self):
        self.history = []
    

    def who_am_I(self):
        return "neural network"


class SmartAgent(Agent):
    def move(self, observation: Observation, legal: list[int]) -> int:
        if len(legal) == 1:
            return legal[0]

        o = observation
        trump = o.trump_suit
        hand = set(o.hand)
        played = set(o.player_history) | set(o.other_player_history)
        if o.opposing_card is not None:
            played.add(o.opposing_card)
        live = set(range(52)) - played
        prize = o.card_to_win if o.phase == 1 else None

        # Face-up cards won by the opponent that have not since been played.
        known = {c for c, w in zip(o.seen_cards, o.round_winners)
                 if w != o.player and c in live} - hand
        unknown = live - hand - known
        if prize is not None:
            unknown.discard(prize)

        # At a decision both players started the trick with equally many cards.
        opponent_size = len(hand) - (o.opposing_card is not None)
        slots = opponent_size - len(known)
        counts = [sum(suit(c) == s for c in hand) for s in range(4)]
        remaining = [[c for c in live if suit(c) == s] for s in range(4)]

        def value(c: int) -> float:
            s, r = suit(c), rank(c)
            higher = sum(rank(d) > r for d in remaining[s])
            # Top surviving cards are valuable even if their printed rank is low.
            strength = max((r / 12) ** 3, 0.85 ** higher if higher < 5 else 0.0)
            return 1.05 + 0.9 * strength if s == trump else 0.08 + 0.95 * strength

        values = {c: value(c) for c in live}

        def cost(c: int) -> float:
            # Discarding the last non-trump in a suit creates a possible ruff.
            void_bonus = 0.13 if suit(c) != trump and counts[suit(c)] == 1 else 0.0
            # On otherwise similar discards, shed middle cards before tiny cards.
            duck_bonus = 0.045 * (rank(c) / 7) if o.phase == 1 and rank(c) < 8 and suit(c) != trump else 0.0
            return values[c] - void_bonus - duck_bonus

        if prize is not None:
            average = sum(values[c] for c in unknown) / len(unknown) if unknown else 0.0
            # Winning gets the visible card instead of a blind draw, and denies
            # the same advantage to the opponent. The lead is worth a little.
            reward = 2.0 * (values[prize] - average) + 0.10
        else:
            # Phase 2: winning the current trick is the objective.
            reward = 2.1

        if o.opposing_card is not None:
            return max(legal, key=lambda c: (
                reward * beats(c, o.opposing_card, trump) - cost(c),
                -cost(c), -c))

        # Probability that the opponent holds none of the supplied cards.
        # Unknown cards are treated as a uniform subset, conditional on the
        # publicly known opponent cards. No private game state is accessed.
        pool = known | unknown
        n = len(unknown)
        slots = max(0, min(slots, n))
        denominator = comb(n, slots)

        def absent(group: set[int]) -> float:
            if known & group:
                return 0.0
            available = n - len(unknown & group)
            return comb(available, slots) / denominator if available >= slots else 0.0

        
        def lead_score(c: int) -> float:
            s = suit(c)
            same = {d for d in pool if suit(d) == s}
            higher = {d for d in same if rank(d) > rank(c)}
            lower = same - higher
            no_suit = absent(same)
            can_win = 1.0 - absent(higher)
            can_lose = 1.0 - absent(lower)
            if s != trump:
                trumps = {d for d in pool if suit(d) == trump}
                discards = pool - same - trumps
                can_win += no_suit - absent(same | trumps)
                can_lose += no_suit - absent(same | discards)
            else:
                can_lose += no_suit
            # Opponents may actively seek or avoid winning the visible card.
            # Mix possible and forced outcomes rather than assuming cooperation.
            wants_win = 0.90 if reward > 0.0 else 0.65
            p_lose = wants_win * can_win + (1.0 - wants_win) * (1.0 - can_lose)
            p_win = 1.0 - max(0.0, min(1.0, p_lose))
            return reward * p_win - cost(c)

        return max(legal, key=lambda c: (lead_score(c), -cost(c), -c))
    

    def who_am_I(self):
        return "Smart agent"



def get_opponents():
    random_agent = RandomAgent()
    very_greedy = GreedyGreedy()
    greedy = Greedy()
    smart = SmartAgent()

    return [random_agent, very_greedy, greedy, smart]




