import torch
import numpy as np

from game import Game
from agents import * # could change later
from network import NeuralNetwork
from phase2_table import compress_mask_list, wins_phase_2
from random import randint


def collect_batch(game, agent, opponent, compression_list, layer_13, batch_size):

    batch = []
    wins = 0

    for i in range(batch_size):
        agent.clear_history()

        # Alternate which player starts the game
        player = i % 2

        if player == 0:
            game.play_first_phase(agent, opponent, debug=True)
        else:
            game.play_first_phase(opponent, agent, debug=True)

        observation = game.get_observation(player)

        tricks = wins_phase_2(
            observation, compression_list, layer_13
        )

        reward = 1 if tricks >= 7 else -1
        wins += int(tricks >= 7)

        for move, input_vector, legal in agent.history:
            batch.append((move, input_vector, legal, reward))

    return batch, wins / batch_size


def train_batch(model, optimizer, batch):
    observations = torch.stack([entry[1] for entry in batch])
    logits = model(observations)
    mask = torch.zeros_like(logits, dtype=torch.bool)

    for i, entry in enumerate(batch):
        legal = entry[2]
        mask[i, legal] = True

    masked_logits = logits.masked_fill(~mask, float("-inf"))

    distribution = torch.distributions.Categorical(logits=masked_logits)

    actions = torch.tensor([entry[0] for entry in batch], dtype=torch.long)
    log_probs = distribution.log_prob(actions)

    rewards = torch.tensor([entry[3] for entry in batch], dtype=torch.float32)
    loss = -(rewards * log_probs).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def evaluate_model_vs_agents(agent, game, compression_list, layer_13, games=100, seed=None):
    opponents = get_opponents()
    win_percent = []
    previous_mode = agent.training
    agent.training = False
    if not seed: seed = randint(0, 1000)

    for opponent in opponents:
        w = 0
        game.seed_(seed)
        for i in range(games):
            if i % 2:
                game.play_first_phase(agent, opponent, debug=True)
            else:
                game.play_first_phase(opponent, agent, debug=True)

            observation = game.get_observation(0) if i % 2 else game.get_observation(1)

            tricks = wins_phase_2(observation, compression_list, layer_13)

            if tricks >= 7: w += 1

        print("wins : ", w, "\n", "vs ", opponent.who_am_I())
        win_percent.append((w / games, opponent.who_am_I()))
        print("win ratio: ", w / games)
        print()
    
    print()
    print()
    agent.training = previous_mode
    return win_percent


def evaluate_agent(agent, game, compression_list, layer_13, games=100, seed=None):
    opponents = get_opponents()
    win_percent = []
    if not seed: seed = randint(0, 1000)

    for opponent in opponents:
        w = 0
        game.seed_(seed)
        for i in range(games):
            if i % 2:
                game.play_first_phase(agent, opponent, debug=True)
            else:
                game.play_first_phase(opponent, agent, debug=True)

            observation = game.get_observation(0) if i % 2 else game.get_observation(1)

            tricks = wins_phase_2(observation, compression_list, layer_13)

            if tricks >= 7: w += 1

        print("wins : ", w, "\n", "vs ", opponent.who_am_I())
        win_percent.append((w / games, opponent.who_am_I()))
        print("win ratio: ", w / games)
        print()
    
    print()
    print()
    return win_percent


if __name__ == "__main__":
    torch.set_num_threads(1)

    model = NeuralNetwork()
    agent = NeuralNetworkAgent(model, training=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    opponent = SmartAgent()
    game = Game()

    compression_list = compress_mask_list(13)
    layer_13 = np.memmap("layer_13.bin", dtype=np.uint8, mode="r")

    print("training starts")
    for i in range(10):
        batch, win_rate = collect_batch(
            game, agent, opponent, compression_list,
            layer_13, batch_size=128
        )

        
        if (i + 1) % 10 == 0:
            print("Decisions collected:", len(batch))
            print("Win rate:", win_rate)

        train_batch(model, optimizer, batch)

    evaluate_model_vs_agents(agent, game, compression_list, layer_13, 100)
    evaluate_agent(opponent, game, compression_list, layer_13, games=1000)
    









