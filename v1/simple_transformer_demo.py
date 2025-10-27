import torch
import torch.nn as nn
import numpy as np

class SimpleTransformerDemo:
    def __init__(self, vocab_size=50, embedding_dim=8, context_length=10):
        """
        Basit transformer demo sınıfı - import sorunları olmaması için
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.context_length = context_length
        
        # Model bileşenleri
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.q_weights = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.k_weights = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.v_weights = nn.Linear(embedding_dim, embedding_dim, bias=False)
        
        # Causal mask
        self.causal_mask = torch.tril(torch.ones(context_length, context_length))
        
        print("🔧 Model parametreleri:")
        print(f"   Vocab Size: {vocab_size}")
        print(f"   Embedding Dim: {embedding_dim}")
        print(f"   Context Length: {context_length}")
        print()
    
    def get_rotary_position_encoding(self, input_tensor, base=1000):
        """
        RoPE (Rotary Position Embedding) hesaplama
        """
        context_length, dimension = input_tensor.shape
        
        # Frequency hesaplama
        half_dimension = dimension // 2
        freqs_indices = torch.arange(0, half_dimension, dtype=torch.float32)
        freqs = 1.0 / (base ** (freqs_indices / half_dimension))
        
        # Position hesaplama
        positions = torch.arange(0, context_length, dtype=torch.float32).unsqueeze(1)
        
        # Angle hesaplama
        angles = positions * freqs
        
        # Sin ve Cos hesaplama
        sin_angles = torch.sin(angles)
        cos_angles = torch.cos(angles)
        
        # Input'u even ve odd parçalara böl
        input_even = input_tensor[:, :dimension // 2]
        input_odd = input_tensor[:, dimension // 2:]
        
        # RoPE formülü uygula
        input_even_rotated = input_even * cos_angles - input_odd * sin_angles
        input_odd_rotated = input_even * sin_angles + input_odd * cos_angles
        
        # Sonuç birleştir
        input_rotated = torch.empty_like(input_tensor)
        input_rotated[:, :dimension // 2] = input_even_rotated
        input_rotated[:, dimension // 2:] = input_odd_rotated
        
        return input_rotated
    
    def step1_tokenization_and_embedding(self, sentence="YOUR CAT IS A LOVELY CAT"):
        """
        ADIM 1: Tokenization ve Embedding
        """
        print("=" * 80)
        print("🔤 ADIM 1: TOKENIZATION VE EMBEDDING")
        print("=" * 80)
        
        # Basit tokenization
        words = sentence.split()
        print(f"📝 Cümle: '{sentence}'")
        print(f"📝 Kelimeler: {words}")
        
        # Her kelimeye token ID atama
        word_to_token = {word: i for i, word in enumerate(set(words))}
        word_to_token['<PAD>'] = len(word_to_token)
        
        print(f"📝 Kelime -> Token ID mapping:")
        for word, token_id in word_to_token.items():
            print(f"   '{word}' -> {token_id}")
        
        # Token IDs
        token_ids = [word_to_token[word] for word in words]
        print(f"📝 Token IDs: {token_ids}")
        
        # Token tensor
        token_tensor = torch.tensor(token_ids, dtype=torch.long)
        print(f"📝 Token Tensor Shape: {token_tensor.shape}")
        print(f"📝 Token Tensor: {token_tensor}")
        
        # Embedding lookup
        embeddings = self.embedding(token_tensor)
        print(f"\n🎯 EMBEDDING MATRİSİ:")
        print(f"   Shape: {embeddings.shape}")
        print(f"   Her satır bir token'ın embedding'i")
        
        # Embedding matrisini göster
        print(f"\n📊 Embedding Matrisi (Token x Embedding_Dim):")
        for i, (word, embedding) in enumerate(zip(words, embeddings)):
            print(f"   Token {i} ('{word}'): {embedding.detach().numpy()}")
        
        return embeddings, words, token_ids
    
    def step2_positional_encoding(self, embeddings):
        """
        ADIM 2: Positional Encoding (RoPE)
        """
        print("\n" + "=" * 80)
        print("📍 ADIM 2: POSITIONAL ENCODING (RoPE)")
        print("=" * 80)
        
        print("🔍 RoPE Formülü:")
        print("   even_indices: x_even * cos(θ) - x_odd * sin(θ)")
        print("   odd_indices:  x_even * sin(θ) + x_odd * cos(θ)")
        print("   θ = position * frequency")
        print()
        
        # RoPE uygula
        positional_embeddings = self.get_rotary_position_encoding(embeddings)
        
        print(f"🎯 POSITIONAL ENCODING SONUCU:")
        print(f"   Shape: {positional_embeddings.shape}")
        print(f"   Her token artık pozisyon bilgisi içeriyor")
        
        print(f"\n📊 Positional Embedding Matrisi:")
        for i, pos_emb in enumerate(positional_embeddings):
            print(f"   Token {i}: {pos_emb.detach().numpy()}")
        
        return positional_embeddings
    
    def step3_qkv_calculation(self, positional_embeddings):
        """
        ADIM 3: Q, K, V Matrislerinin Hesaplanması
        """
        print("\n" + "=" * 80)
        print("🔑 ADIM 3: Q, K, V MATRİSLERİNİN HESAPLANMASI")
        print("=" * 80)
        
        print("🔍 Q, K, V Formülü:")
        print("   Q = X × W_q  (Query)")
        print("   K = X × W_k  (Key)")
        print("   V = X × W_v  (Value)")
        print()
        
        # Weight matrislerini göster
        print("🔧 Weight Matrisleri:")
        print(f"   W_q shape: {self.q_weights.weight.shape}")
        print(f"   W_k shape: {self.k_weights.weight.shape}")
        print(f"   W_v shape: {self.v_weights.weight.shape}")
        
        print(f"\n📊 W_q (Query Weights):")
        print(self.q_weights.weight.detach().numpy())
        
        # Q, K, V hesaplama
        Q = self.q_weights(positional_embeddings)
        K = self.k_weights(positional_embeddings)
        V = self.v_weights(positional_embeddings)
        
        print(f"\n🎯 Q, K, V MATRİSLERİ:")
        print(f"   Q shape: {Q.shape}")
        print(f"   K shape: {K.shape}")
        print(f"   V shape: {V.shape}")
        
        print(f"\n📊 Query (Q) Matrisi:")
        for i, q_row in enumerate(Q):
            print(f"   Token {i} Q: {q_row.detach().numpy()}")
        
        print(f"\n📊 Key (K) Matrisi:")
        for i, k_row in enumerate(K):
            print(f"   Token {i} K: {k_row.detach().numpy()}")
        
        print(f"\n📊 Value (V) Matrisi:")
        for i, v_row in enumerate(V):
            print(f"   Token {i} V: {v_row.detach().numpy()}")
        
        return Q, K, V
    
    def step4_attention_scores(self, Q, K):
        """
        ADIM 4: Attention Scores Hesaplama
        """
        print("\n" + "=" * 80)
        print("⚡ ADIM 4: ATTENTION SCORES HESAPLAMA")
        print("=" * 80)
        
        print("🔍 Attention Scores Formülü:")
        print("   Attention_Scores = Q × K^T")
        print("   Attention_Weights = softmax(Attention_Scores / √d_k)")
        print()
        
        # Attention scores hesaplama
        attention_scores = Q @ K.T
        
        print(f"🎯 ATTENTION SCORES MATRİSİ:")
        print(f"   Shape: {attention_scores.shape}")
        print(f"   Her (i,j) elemanı: Token i'nin Token j'ye olan dikkati")
        
        print(f"\n📊 Attention Scores (Q × K^T):")
        scores_np = attention_scores.detach().numpy()
        for i in range(attention_scores.shape[0]):
            row_str = " ".join([f"{score:6.2f}" for score in scores_np[i]])
            print(f"   Token {i}: [{row_str}]")
        
        # Scaling (√d_k)
        d_k = K.shape[-1]
        scaled_scores = attention_scores / (d_k ** 0.5)
        
        print(f"\n🔧 Scaling:")
        print(f"   d_k (key dimension): {d_k}")
        print(f"   Scaling factor: √{d_k} = {d_k ** 0.5:.3f}")
        
        print(f"\n📊 Scaled Attention Scores:")
        scaled_np = scaled_scores.detach().numpy()
        for i in range(scaled_scores.shape[0]):
            row_str = " ".join([f"{score:6.2f}" for score in scaled_np[i]])
            print(f"   Token {i}: [{row_str}]")
        
        return attention_scores, scaled_scores
    
    def step5_causal_masking(self, scaled_scores):
        """
        ADIM 5: Causal Masking
        """
        print("\n" + "=" * 80)
        print("🎭 ADIM 5: CAUSAL MASKING")
        print("=" * 80)
        
        print("🔍 Causal Masking Amacı:")
        print("   Gelecekteki tokenlara bakmayı engeller")
        print("   Sadece geçmiş tokenlara dikkat eder")
        print()
        
        # Causal mask
        mask = self.causal_mask[:scaled_scores.shape[0], :scaled_scores.shape[1]]
        
        print(f"🎭 Causal Mask:")
        print(f"   Shape: {mask.shape}")
        print(f"   1 = dikkat edilebilir, 0 = dikkat edilemez")
        
        mask_np = mask.detach().numpy()
        for i in range(mask.shape[0]):
            row_str = " ".join([f"{int(val):1d}" for val in mask_np[i]])
            print(f"   Token {i}: [{row_str}]")
        
        # Masking uygulama
        masked_scores = scaled_scores.masked_fill(mask == 0, float("-inf"))
        
        print(f"\n📊 Masked Scores (-inf = masked):")
        masked_np = masked_scores.detach().numpy()
        for i in range(masked_scores.shape[0]):
            row_str = " ".join([f"{score:6.2f}" if score != float("-inf") else "  -inf" for score in masked_np[i]])
            print(f"   Token {i}: [{row_str}]")
        
        return masked_scores
    
    def step6_softmax_and_attention_weights(self, masked_scores):
        """
        ADIM 6: Softmax ve Attention Weights
        """
        print("\n" + "=" * 80)
        print("🧮 ADIM 6: SOFTMAX VE ATTENTION WEIGHTS")
        print("=" * 80)
        
        print("🔍 Softmax Formülü:")
        print("   softmax(x_i) = exp(x_i) / Σ(exp(x_j))")
        print("   Sonuç: Her satır toplamı 1 olan olasılık dağılımı")
        print()
        
        # Softmax hesaplama
        attention_weights = torch.softmax(masked_scores, dim=1)
        
        print(f"🎯 ATTENTION WEIGHTS MATRİSİ:")
        print(f"   Shape: {attention_weights.shape}")
        print(f"   Her satır bir token'ın diğer tokenlara olan dikkat dağılımı")
        
        weights_np = attention_weights.detach().numpy()
        print(f"\n📊 Attention Weights (Softmax sonrası):")
        for i in range(attention_weights.shape[0]):
            row_str = " ".join([f"{weight:6.3f}" for weight in weights_np[i]])
            row_sum = np.sum(weights_np[i])
            print(f"   Token {i}: [{row_str}] (toplam: {row_sum:.3f})")
        
        # Her token için en yüksek dikkat
        print(f"\n🔍 Her Token'ın En Yüksek Dikkat Ettiği Token:")
        for i in range(attention_weights.shape[0]):
            max_attention_idx = torch.argmax(attention_weights[i]).item()
            max_attention_value = attention_weights[i, max_attention_idx].item()
            print(f"   Token {i} -> Token {max_attention_idx} (dikkat: {max_attention_value:.3f})")
        
        return attention_weights
    
    def step7_final_output(self, attention_weights, V):
        """
        ADIM 7: Final Output Hesaplama
        """
        print("\n" + "=" * 80)
        print("🎯 ADIM 7: FINAL OUTPUT HESAPLAMA")
        print("=" * 80)
        
        print("🔍 Final Output Formülü:")
        print("   Output = Attention_Weights × V")
        print("   Her token'ın output'u, diğer tokenların value'larının ağırlıklı ortalaması")
        print()
        
        # Final output hesaplama
        output = attention_weights @ V
        
        print(f"🎯 FINAL OUTPUT MATRİSİ:")
        print(f"   Shape: {output.shape}")
        print(f"   Her satır bir token'ın final representation'ı")
        
        output_np = output.detach().numpy()
        print(f"\n📊 Final Output:")
        for i in range(output.shape[0]):
            print(f"   Token {i}: {output_np[i]}")
        
        # Input ile output karşılaştırması
        print(f"\n🔍 Input vs Output Karşılaştırması:")
        print(f"   Her token artık diğer tokenların bilgisini içeriyor")
        print(f"   Self-attention sayesinde context-aware representation elde edildi")
        
        return output
    
    def run_complete_demo(self, sentence="YOUR CAT IS A LOVELY CAT"):
        """
        Tüm adımları sırayla çalıştır
        """
        print("🚀 DETAYLI TRANSFORMER DEMO BAŞLIYOR")
        print("=" * 80)
        
        # Adım 1: Tokenization ve Embedding
        embeddings, words, token_ids = self.step1_tokenization_and_embedding(sentence)
        
        # Adım 2: Positional Encoding
        positional_embeddings = self.step2_positional_encoding(embeddings)
        
        # Adım 3: Q, K, V hesaplama
        Q, K, V = self.step3_qkv_calculation(positional_embeddings)
        
        # Adım 4: Attention scores
        attention_scores, scaled_scores = self.step4_attention_scores(Q, K)
        
        # Adım 5: Causal masking
        masked_scores = self.step5_causal_masking(scaled_scores)
        
        # Adım 6: Softmax ve attention weights
        attention_weights = self.step6_softmax_and_attention_weights(masked_scores)
        
        # Adım 7: Final output
        final_output = self.step7_final_output(attention_weights, V)
        
        print("\n" + "=" * 80)
        print("✅ DEMO TAMAMLANDI!")
        print("=" * 80)
        print("🎉 Tüm matematiksel işlemler adım adım gösterildi")
        print("📊 Matrisler ve hesaplamalar detaylı olarak incelendi")
        
        return {
            'embeddings': embeddings,
            'positional_embeddings': positional_embeddings,
            'Q': Q, 'K': K, 'V': V,
            'attention_scores': attention_scores,
            'attention_weights': attention_weights,
            'final_output': final_output,
            'words': words
        }

# Demo çalıştırma
if __name__ == "__main__":
    # Küçük boyutlarda demo (görselleştirme için)
    demo = SimpleTransformerDemo(vocab_size=50, embedding_dim=8, context_length=10)
    
    # "YOUR CAT IS A LOVELY CAT" cümlesi ile demo
    results = demo.run_complete_demo("YOUR CAT IS A LOVELY CAT")

