from pathlib import Path
import torch
from torch import nn

class Probe(nn.Module):
 def __init__(self,D,width=512):
  super().__init__();self.inp=nn.Linear(D,width)
  self.seq=nn.GRU(width,width//2,batch_first=True,bidirectional=True)
  self.head=nn.Linear(width,2)
 def forward(self,x,lengths):
  u=torch.relu(self.inp(x))
  packed=nn.utils.rnn.pack_padded_sequence(u,lengths.cpu(),batch_first=True,enforce_sorted=False)
  o,_=self.seq(packed)
  o,_=nn.utils.rnn.pad_packed_sequence(o,batch_first=True,total_length=x.shape[1])
  return self.head(o)

