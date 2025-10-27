import torch
import torch.nn as nn

class MasterMultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, output_dim, context_length, num_heads, device, dropout_rate=0):
        super().__init__()
        
        self.context_length = context_length
        self.num_heads = num_heads  # Bu satırı ekledik
        self.device = device
        
        # PyTorch'un built-in MultiheadAttention kullan
        self.multi_head_attention = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout_rate, device=device)
        
        # Output projection
        self.projection = nn.Linear(embedding_dim, output_dim, device=device)
        
        # Causal mask
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1).bool())

    def forward(self, x):
        number_of_tokens = x.shape[0]
        x = x[:self.context_length]
        
        # Attention mask
        attention_mask = self.mask[:number_of_tokens, :number_of_tokens]
        
        # Multi-head attention
        out, _ = self.multi_head_attention(x, x, x, attn_mask=attention_mask)
        
        # Output projection
        out = self.projection(out)
        
        return out