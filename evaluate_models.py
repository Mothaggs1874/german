import torch
import numpy as np

from game import Game
from agents import * # could change later
from network import NeuralNetwork
from phase2_table import compress_mask_list, wins_phase_2, generate_shape_compression
from random import randint
from train import *



if __name__ == "__main__":
    torch.set_num_threads(1)

    compression_list = compress_mask_list(13)
    shape_compression = generate_shape_compression(13)
    layer_13 = np.memmap(
        "layers/layer_13.bin", dtype=np.uint8, mode="r"
    )

    filenames = [
        "models/first_test_smart100.pt",
        "models/first_test_smart1000.pt",
        "models/first_test_self_play500.pt",
        "models/first_test_self_play1000.pt"
    ]

    model = NeuralNetwork()
    agent = NeuralNetworkAgent(model, training=False)

    for filename in filenames:
        print(f"\nEvaluating {filename}")

        load_checkpoint(model, filename)
        model.eval()
        torch.manual_seed(12)

        evaluate_model_vs_agents(
            agent,
            shape_compression,
            compression_list,
            layer_13,
            games=1000,
            seed=12
        )