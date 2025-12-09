import torch
import torch.nn as nn

from .master_decoder_block import MasterDecoderBlock
from .master_norm import MasterLayerNorm
from .master_embedding import MasterEmbedding   


def get_rotary_position_encoding(input: torch.Tensor, base=1000, device="cpu"):
    batch_size, context_length, dimension = input.shape

    assert dimension % 2 == 0, "dimension must be even"

    half_dimension = dimension // 2

    freqs_indices = torch.arange(0, half_dimension, device=device, dtype=torch.float32)
    freqs = 1.0 / (base ** (freqs_indices / half_dimension))

    positions = torch.arange(0, context_length, device=device, dtype=torch.float32).unsqueeze(1)
    angles = positions * freqs  # (context_length, half_dimension)

    sin_angles = torch.sin(angles)  # (context_length, half_dimension)
    cos_angles = torch.cos(angles)  # (context_length, half_dimension)

    # 3D tensor'dan doğrudan slice al: (batch, seq, half_dim)
    input_even = input[:, :, :half_dimension]
    input_odd = input[:, :, half_dimension:]

    # Broadcasting için reshape: angles (1, seq, half_dim) olmalı
    cos_angles = cos_angles.unsqueeze(0)  # (1, context_length, half_dimension)
    sin_angles = sin_angles.unsqueeze(0)  # (1, context_length, half_dimension)

    input_even_rotated = input_even * cos_angles - input_odd * sin_angles
    input_odd_rotated = input_even * sin_angles + input_odd * cos_angles

    input_rotated = torch.empty_like(input)
    input_rotated[:, :, :half_dimension] = input_even_rotated
    input_rotated[:, :, half_dimension:] = input_odd_rotated

    return input_rotated


class MasterModel(nn.Module): 
    def __init__(self,vocab_size,num_heads,embedding_dim,context_length,num_layers,device):
        super().__init__()
        self.vocab_size = vocab_size  # vocab_size'ı kaydet
        self.device = device
        ##self.embedding = nn.Embedding(vocab_size,embedding_dim)
        ##self.get_pos =get_rotary_position_encoding
        self.embedding = MasterEmbedding(vocab_size,embedding_dim,device,context_length)
        self.get_pos = get_rotary_position_encoding
        self.layers = nn.ModuleList([MasterDecoderBlock(embedding_dim,embedding_dim,embedding_dim,device,num_heads) for _ in range(num_layers)])
        
        self.lm_head = nn.Linear(embedding_dim,vocab_size,device=device)

    
    def forward(self,x):
        # Token indekslerini vocab_size ile sınırla ve long type'a çevir
        x = x.long()
        x = torch.clamp(x, 0, self.vocab_size - 1)
        x = self.embedding(x) #dictionary meaning of the tokens(words)
        # Input tensor'ın device'ını kullan
        x = self.get_pos(x, device=x.device) #meaning of the tokens in the sentence according to their position
        for layer in self.layers:
            x = layer(x)
        x = self.lm_head(x)  # vocab_size'a dönüştür
        return x

    def generate(self, x: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        # Input'un device'ını al
        input_device = x.device
        
        # Batch ise ilk sequence'i al, değilse olduğu gibi kullan
        if len(x.shape) == 2:
            # Batch formatında: (batch_size, seq_len) -> ilk sequence'i al
            tokens = x[0].detach().cpu().numpy().tolist()
        else:
            # Tek sequence: (seq_len,)
            tokens = x.detach().cpu().numpy().tolist()

        for _ in range(max_new_tokens):
            # Son token'ı al - tensor'ı model'in device'ına taşı
            current_input = torch.tensor([tokens], dtype=torch.long, device=input_device)
            out = self.forward(current_input)
            
            # Son token'ın logits'ini al (3D tensor'dan)
            if len(out.shape) == 3:
                last_logits = out[0, -1, :]  # (batch=0, son_token, vocab_size)
            else:
                last_logits = out[-1, :]  # 2D tensor ise
            
            # Softmax uygula
            probs = torch.softmax(last_logits, dim=-1)
            
            # En yüksek olasılıklı token'ı seç
            _, max_index = torch.max(probs, dim=-1)
            next_token = max_index.item()
            
            tokens.append(next_token)
            
            # EOS token (61) veya maksimum uzunluk kontrolü
            if next_token == 61 or len(tokens) > 30:
                break
                
        return torch.tensor([tokens], dtype=torch.long, device=input_device)
