import torch
from torch import nn


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(954, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 52)
        )


    def forward(self, x: torch.Tensor):
        return self.layers(x)


    def mask_logits(self, logits: torch.Tensor, legal: list[int]) -> torch.Tensor:
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[legal] = True
    
        return logits.masked_fill(~mask, float("-inf"))