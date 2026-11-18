from pathlib import Path
import torch
from torch import nn

class LinearProbe(nn.Module):
    """Independent binary linear classifier on each frozen mid-layer token state."""
    def __init__(self, D=4096):
        super().__init__()
        self.head = nn.Linear(D, 2)

    def forward(self, x, lengths):
        return self.head(x)

