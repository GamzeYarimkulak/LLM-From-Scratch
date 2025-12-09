import torch
import torch.nn as nn

from master_decoder_block import MasterDecoderBlock
from master_norm import MasterLayerNorm
from master_embedding import MasterEmbedding    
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
    def __init__(self,vocab_size,embedding_dim,context_length,num_layers):
        super().__init__()
        self.vocab_size = vocab_size  # vocab_size'ı kaydet
        ##self.embedding = nn.Embedding(vocab_size,embedding_dim)
        ##self.get_pos =get_rotary_position_encoding
        self.embedding = MasterEmbedding(vocab_size,embedding_dim)
        self.get_pos = get_rotary_position_encoding
        self.layers = nn.ModuleList([MasterDecoderBlock(embedding_dim,embedding_dim,embedding_dim) for _ in range(num_layers)])
        
        self.lm_head = nn.Linear(embedding_dim,vocab_size)

    
    def forward(self,x):
        x = self.embedding(x) #dictionary meaning of the tokens(words)
        # Input tensor'ın device'ını kullan
        x = self.get_pos(x, device=x.device) #meaning of the tokens in the sentence according to their position
        for layer in self.layers:
            x = layer(x)
        x = self.lm_head(x)  # vocab_size'a dönüştür
        return x

    def generate(self,
                x: torch.Tensor,
                max_new_tokens: int,
                temperature: float = 1.0,
                top_k: int = None,
                top_p: float = 1.0,
                ) -> torch.Tensor:
        """
        Text generation fonksiyonu - her çalıştırmada farklı sonuçlar üretir
        
        Args:
            x: Input token tensor (1D veya 2D)
            max_new_tokens: Üretilecek maksimum yeni token sayısı
            temperature: Sampling sıcaklığı (1.0 = normal, >1.0 = daha çeşitli, <1.0 = daha deterministik)
            top_k: Sadece en yüksek k logits'ten seçim yap (None = tüm logits)
            top_p: Nucleus sampling - kümülatif olasılığı top_p'ye ulaşan token'ları kullan (0.0-1.0)
        
        Returns:
            Generated token tensor
        """
        # Model'in device'ını al (parametrelerin bulunduğu device)
        device = next(self.parameters()).device
        
        # Input'u listeye çevir
        if len(x.shape) == 2:
            tokens = x[0].tolist()
        else:
            tokens = x.tolist()
        
        # x'i tensor olarak başlat (loop içinde güncellenecek)
        x = torch.tensor(tokens, dtype=torch.long)

        for _ in range(max_new_tokens):
            # x'i batch dimension ekleyip model'in device'ına taşı
            x = x.unsqueeze(0).to(device)
            
            # Forward pass
            out = self.forward(x)
            
            # Batch dimension'ı kaldır
            out = out.squeeze(0)
            
            # Son token'ın logits'ini al
            last_logits = out[-1]
            
            # Top-k filtering: Sadece en yüksek k logits'i kullan
            if top_k is not None and top_k > 0:
                # En yüksek k logits'i bul, diğerlerini -inf yap
                top_k_logits, top_k_indices = torch.topk(last_logits, k=min(top_k, last_logits.size(-1)))
                # Yeni bir tensor oluştur, sadece top-k logits'i tut
                filtered_logits = torch.full_like(last_logits, float('-inf'))
                filtered_logits.scatter_(-1, top_k_indices, top_k_logits)
                last_logits = filtered_logits
            
            # Top-p filtering (Nucleus Sampling): Kümülatif olasılığı top_p'ye ulaşan token'ları kullan
            if top_p > 0.0 and top_p < 1.0:
                # Logits'leri olasılıklara çevir
                probs = torch.softmax(last_logits, dim=-1)
                # Olasılıkları ve indeksleri büyükten küçüğe sırala
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                # Kümülatif toplamı hesapla
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                
                # top_p eşiğini aşan token'ları belirle
                # Eşiği aşan ilk token'ı da dahil etmek için maskeyi ayarla
                sorted_indices_to_remove = cumulative_probs > top_p
                # Eşiği aşan ilk token'ı korumak için maskeyi bir sağa kaydır
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                
                # Kaldırılacak token'ların logits'lerini -inf yap
                sorted_logits = torch.gather(last_logits, -1, sorted_indices)
                sorted_logits[sorted_indices_to_remove] = float('-inf')
                
                # Filtrelenmiş logits'leri orijinal konumlarına geri koy
                filtered_logits = torch.full_like(last_logits, float('-inf'))
                filtered_logits.scatter_(-1, sorted_indices, sorted_logits)
                last_logits = filtered_logits
            
            # Temperature kontrolü ve sampling
            if temperature <= 0:
                # Temperature 0 veya negatif ise direkt argmax (en yüksek olasılıklı token)
                argmax_result = torch.argmax(last_logits)
                max_index = argmax_result.item() if argmax_result.numel() == 1 else int(argmax_result)
            elif temperature < 0.01:
                # Çok düşük temperature (< 0.01) - numeric stability için direkt argmax
                argmax_result = torch.argmax(last_logits)
                max_index = argmax_result.item() if argmax_result.numel() == 1 else int(argmax_result)
            elif temperature != 1.0:
                # Temperature scaling uygula
                adjusted_outs = last_logits / temperature
                # Softmax uygula - probability distribution oluştur
                probs = torch.softmax(adjusted_outs, dim=-1)
                # Probability distribution'dan sample al
                sample = torch.multinomial(probs, 1)
                # Ensure sample is a single element tensor before calling .item()
                if sample.numel() == 1:
                    max_index = sample.item()
                else:
                    max_index = sample[0].item() if len(sample) > 0 else 0
            else:
                # Temperature 1.0 ise direkt softmax uygula
                probs = torch.softmax(last_logits, dim=-1)
                # Probability distribution'dan sample al
                sample = torch.multinomial(probs, 1)
                # Ensure sample is a single element tensor before calling .item()
                if sample.numel() == 1:
                    max_index = sample.item()
                else:
                    max_index = sample[0].item() if len(sample) > 0 else 0
            
            # Yeni token'ı ekle
            tokens.append(max_index)
            
            # EOS token (61) veya maksimum uzunluk kontrolü
            if max_index == 61 or len(tokens) > 32:
                break
            
            # x'i yeni token'larla güncelle (bir sonraki iterasyon için)
            x = torch.tensor(tokens, dtype=torch.long)
                
        return torch.tensor([tokens], dtype=torch.long)
