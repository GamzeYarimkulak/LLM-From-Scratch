import torch
import torch.nn as nn

from .master_decoder_block import MasterDecoderBlock
from .master_norm import MasterLayerNorm
from .master_embedding import MasterEmbedding    
def get_rotary_position_encoding(input: torch.Tensor, base=1000, device="cpu"):
    # Input shape'ini kontrol et
    if len(input.shape) == 3:
        batch_size, context_length, dimension = input.shape
        # 3D tensor'ı 2D'ye çevir
        input_2d = input.view(-1, dimension)  # (batch*seq_len, embed_dim)
    else:
        context_length, dimension = input.shape
        input_2d = input
        batch_size = 1

    assert dimension % 2 == 0, "dimension must be even"

    half_dimension = dimension // 2

    freqs_indices = torch.arange(0, half_dimension, device=device, dtype=torch.float32)
    freqs = 1.0 / (base ** (freqs_indices / half_dimension))

    positions = torch.arange(0, context_length, device=device, dtype=torch.float32).unsqueeze(1)
    angles = positions * freqs

    sin_angles = torch.sin(angles)
    cos_angles = torch.cos(angles)

    input_even = input_2d[:, :dimension // 2]
    input_odd = input_2d[:, dimension // 2:]

    input_even_rotated = input_even * cos_angles - input_odd * sin_angles
    input_odd_rotated = input_even * sin_angles + input_odd * cos_angles

    input_rotated = torch.empty_like(input_2d)
    input_rotated[:, :dimension // 2] = input_even_rotated
    input_rotated[:, dimension // 2:] = input_odd_rotated

    # Eğer orijinal input 3D ise, sonucu da 3D olarak döndür
    if len(input.shape) == 3:
        input_rotated = input_rotated.view(batch_size, context_length, dimension)
    
    return input_rotated


class MasterModel(nn.Module): 
    def __init__(self,vocab_size,embedding_dim,context_length,num_layers,device):
        super().__init__()
        self.vocab_size = vocab_size  # vocab_size'ı kaydet
        self.device = device
        ##self.embedding = nn.Embedding(vocab_size,embedding_dim)
        ##self.get_pos =get_rotary_position_encoding
        self.embedding = MasterEmbedding(vocab_size,embedding_dim,device,context_length)
        self.get_pos = get_rotary_position_encoding
        self.layers = nn.ModuleList([MasterDecoderBlock(embedding_dim,embedding_dim,embedding_dim,device) for _ in range(num_layers)])
        
        self.lm_head = nn.Linear(embedding_dim,vocab_size,device=device)

    
    def forward(self,x):
        x =self.embedding(x) #dictionary meaning of the tokens(words)
        x =self.get_pos(x, device=self.device) #meaning of the tokens in the sentence according to their position
        for layer in self.layers:
            x = layer(x)
        x = self.lm_head(x)  # vocab_size'a dönüştür
        return x

    def generate(self, x: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        tokens = x.detach().cpu().numpy().tolist()

        for _ in range(max_new_tokens):
            # Son token'ı al
            current_input = torch.tensor([tokens], dtype=torch.long)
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
                
        return torch.tensor([tokens], dtype=torch.long)
