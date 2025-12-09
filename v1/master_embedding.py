import torch
import torch.nn as nn

def get_rotary_position_encoding(input: torch.Tensor, base=1000, device="cpu"):
    context_length, dimension = input.shape

    assert dimension % 2 == 0, "dimension must be even"

    half_dimension = dimension // 2

    freqs_indices = torch.arange(0, half_dimension, device=device, dtype=torch.float32)

    freqs = 1.0 / (base ** (freqs_indices / half_dimension))

    positions = torch.arange(0, context_length, device=device, dtype=torch.float32).unsqueeze(1)

    angles = positions * freqs

    sin_angles = torch.sin(angles)
    cos_angles = torch.cos(angles)

    input_even = input[:, :dimension // 2]
    input_odd = input[:, dimension // 2:]

    input_even_rotated = input_even * cos_angles - input_odd * sin_angles
    input_odd_rotated = input_even * sin_angles + input_odd * cos_angles

    input_rotated = torch.empty_like(input)
    input_rotated[:, :dimension // 2] = input_even_rotated
    input_rotated[:, dimension // 2:] = input_odd_rotated

    return input_rotated


class MasterEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, embedding_dim)
        self.pos = nn.Embedding(19, embedding_dim)  # context_length = 19
        
    def forward(self, x):
        # Token embeddings
        tok_emb = self.tok(x)
        
        # Position embeddings
        # Input'un shape'ini kontrol et - 1D veya 2D olabilir
        if len(x.shape) == 1:
            # 1D input: (seq_len,)
            seq_len = x.shape[0]
            positions = torch.arange(seq_len, device=x.device)
            pos_emb = self.pos(positions)
        else:
            # 2D input: (batch, seq_len)
            seq_len = x.shape[1]
            positions = torch.arange(seq_len, device=x.device)
            pos_emb = self.pos(positions)
            # Position embedding'i broadcast et (batch, seq_len, embed_dim)
            pos_emb = pos_emb.unsqueeze(0).expand(tok_emb.shape[0], -1, -1)
        
        # Combine token and position embeddings
        return tok_emb + pos_emb