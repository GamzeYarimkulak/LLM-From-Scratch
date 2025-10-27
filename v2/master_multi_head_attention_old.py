import torch
import torch.nn as nn

from master_causal_attention import MasterCausalAttention

class MasterMultiHeadAttention(nn.Module):
    def __init__(self,embedding_dim,output_dim,context_length,num_heads,dropout_rate=0):
        super().__init__()

        self.hands = nn.ModuleList(
            [MasterCausalAttention(embedding_dim,output_dim,context_length,dropout_rate) for _ in range(num_heads)]
        )
        self.projection = nn.Linear(embedding_dim*num_heads,output_dim)

    def forward(self,x):
        attentions_outs= []
        for head in self.heads:
            head_out = head(x)
            attentions_outs.append(head_out)

        return torch.cat(attentions_outs,dim=1)