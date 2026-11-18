from pathlib import Path
import torch
from torch import nn

class SAPLMAProbe(nn.Module):
    """Original three hidden widths (256/128/64), ReLU, scalar binary logit."""
    def __init__(self, D=4096):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self, x, lengths):
        score = self.net(x).squeeze(-1)
        # Softmax([0,s]) == sigmoid(s); retain the baseline's weighted CE.
        return torch.stack((torch.zeros_like(score),score),dim=-1)

