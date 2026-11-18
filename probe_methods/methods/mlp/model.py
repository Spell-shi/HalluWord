from pathlib import Path
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self,D=4096):
        super().__init__();self.inp=nn.Linear(D,512);self.head=nn.Linear(512,2)
    def forward(self,x,lengths):return self.head(torch.relu(self.inp(x)))

