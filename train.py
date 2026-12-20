import torch
import numpy as np

from game import Game
from agents import NeuralNetworkAgent, Greedy
from network import NeuralNetwork
from phase2_table import compress_mask_list, wins_phase_2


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


if __name__ == "__main__":
    torch.set_num_threads(1)

    model = NeuralNetwork()
    agent = NeuralNetworkAgent(model, training=True)
    opponent = Greedy()
    game = Game()

    compression_list = compress_mask_list(13)
    layer_13 = np.memmap("layer_13.bin", dtype=np.uint8, mode="r")

    print("training starts")

    batch, win_rate = collect_batch(
        game, agent, opponent, compression_list,
        layer_13, batch_size=128
    )

    print("Decisions collected:", len(batch))
    print("Win rate:", win_rate)






