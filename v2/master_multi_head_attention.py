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
        
        # Causal mask - device'ı doğru ayarla
        mask = torch.triu(torch.ones(context_length, context_length, device=device), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        # x shape: (batch, seq_len, embed_dim)
        seq_len = min(x.shape[1], self.context_length)
        x = x[:, :seq_len, :]  # Truncate if necessary
        
        # PyTorch MultiheadAttention expects (seq_len, batch, embed_dim)
        x = x.permute(1, 0, 2)  # (seq_len, batch, embed_dim)
        
        # Attention mask
        attention_mask = self.mask[:seq_len, :seq_len]
        
        # Multi-head attention
        out, _ = self.multi_head_attention(x, x, x, attn_mask=attention_mask)
        
        # Convert back to (batch, seq_len, embed_dim)
        out = out.permute(1, 0, 2)
        
        # Output projection
        out = self.projection(out)
        
        return out