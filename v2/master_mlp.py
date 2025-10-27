import torch.nn as nn
import torch
import math

class GELU(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi, device=x.device)) * (x + 0.044715 * x**3)))


class MasterMLP(nn.Module):
    def __init__(self,embedding_dim,hidden_dim,output_dim,device):
        super().__init__()
        self.device = device

        self.gate_proj = nn.Linear(embedding_dim,hidden_dim,device=device)
        self.up_proj = nn.Linear(embedding_dim,hidden_dim,device=device)
        self.down_proj = nn.Linear(hidden_dim,output_dim,device=device)
        self.gelu = GELU()

    def forward(self,x):
        gate = self.gate_proj(x)
        gate = self.gelu(gate)
        up = self.up_proj(x)
        fused = gate * up
        out = self.down_proj(fused)
        return out