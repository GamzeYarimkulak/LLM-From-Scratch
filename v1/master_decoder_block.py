import torch
import torch.nn as nn
from .master_multi_head_attention import MasterMultiHeadAttention   
from .master_norm import MasterLayerNorm
from .master_mlp import MasterMLP

class MasterDecoderBlock(nn.Module):
    def __init__(self,embedding_dim,hidden_dim,output_dim,num_heads=None):
        super().__init__()

        # num_heads otomatik hesapla - embedding_dim'e bölünebilir en uygun değer
        if num_heads is None:
            # embedding_dim'e göre uygun num_heads seç (2, 4, 8, 16...)
            if embedding_dim >= 64:
                num_heads = 8
            elif embedding_dim >= 16:
                num_heads = 4
            else:
                num_heads = max(1, embedding_dim // 4)  # minimum 1, embedding_dim'in 1/4'ü
        
        self.self_attention = MasterMultiHeadAttention(embedding_dim,output_dim,context_length=512,num_heads=num_heads)
        self.input_layernorm = MasterLayerNorm(embedding_dim)
        self.post_attention_layernorm = MasterLayerNorm(embedding_dim)
        self.mlp = MasterMLP(embedding_dim,hidden_dim,output_dim)
        self.final_layernorm = MasterLayerNorm(embedding_dim)

    def forward(self,x):
        res = x  # res'i başlangıçta x olarak tanımla
        x = self.self_attention(x)
        x = self.input_layernorm(x)

        x =x + res

        res =self.final_layernorm(x)
        x = self.mlp(x)
        x = self.final_layernorm(x)

        x = x + res
        return x