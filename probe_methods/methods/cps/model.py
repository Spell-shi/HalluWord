from pathlib import Path
import torch
from torch import nn

class Conv1DProbe(nn.Module):
    """CPS Lab head adapted to two-class HalluWord labels and frozen raw mid-layer.

    Paper Appendix A.1: Dropout(.2), Conv1d(D,D,5,padding=2), GELU,
    Linear(D,C). Only C changes (5 types -> 2 binary logits).
    """
    def __init__(self, D=4096):
        super().__init__()
        self.dropout = nn.Dropout(.2)
        self.conv = nn.Conv1d(D, D, kernel_size=5, padding=2)
        self.activation = nn.GELU()
        self.head = nn.Linear(D, 2)

    def forward(self, x, lengths):
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        x = x.masked_fill(~mask[..., None], 0.)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.dropout(x).transpose(1, 2)
            z = self.activation(self.conv(z)).transpose(1, 2)
            return self.head(z).float()

