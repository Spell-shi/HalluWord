from pathlib import Path
import torch
from torch import nn

class MassMeanProbe(nn.Module):
    """Plain mass-mean direction (not covariance-adjusted IID-MM).

    Global centering and class means are fitted on usable training tokens only.
    Hallucination=1 sets the positive direction, with unit sigmoid temperature.
    Float64 arithmetic avoids avoidable projection/sigmoid rounding ties.
    """
    def __init__(self, D=4096):
        super().__init__()
        self.register_buffer('center',torch.zeros(D,dtype=torch.float64))
        self.register_buffer('direction',torch.zeros(D,dtype=torch.float64))
        self.register_buffer('mean_clean',torch.zeros(D,dtype=torch.float64))
        self.register_buffer('mean_hallucinated',torch.zeros(D,dtype=torch.float64))

    @torch.no_grad()
    def fit(self, rows):
        sums=torch.zeros(2,self.center.numel(),dtype=torch.float64);counts=torch.zeros(2,dtype=torch.long)
        for row in rows:
            x=row['x'].double();y=row['y']
            for c in [0,1]:
                mask=y==c;sums[c]+=x[mask].sum(0);counts[c]+=mask.sum()
        assert (counts>0).all()
        means=sums/counts[:,None]
        self.center.copy_(sums.sum(0)/counts.sum());self.direction.copy_(means[1]-means[0])
        self.mean_clean.copy_(means[0]);self.mean_hallucinated.copy_(means[1])
        return dict(clean=int(counts[0]),hallucinated=int(counts[1]),direction_norm=float(self.direction.norm()))

    def forward(self, x, lengths):
        score=(x.double()-self.center)@self.direction
        return torch.stack((torch.zeros_like(score),score),dim=-1)

