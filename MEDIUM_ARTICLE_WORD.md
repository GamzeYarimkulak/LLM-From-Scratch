# Sıfırdan Transformer Modeli İnşa Etmek: LLM'lerin Kalbindeki Mimari

**Yazar:** [Adınız]  
**Tarih:** 10 Kasım 2024  
**Versiyon:** 2.0

---

## Özet

Bu çalışmada, modern Large Language Model'lerin (LLM) temelini oluşturan Transformer mimarisini sıfırdan inşa ettik. PyTorch kullanarak her bir bileşeni kodladık ve matematiksel temellerini detaylı olarak açıkladık. Makale, tokenizer'dan başlayarak backpropagation'a kadar tüm aşamaları faz faz ele alıyor.

**Anahtar Kelimeler:** Transformer, LLM, Attention, GPT, PyTorch, Deep Learning, NLP

---

## İçindekiler

1. Giriş ve Motivasyon  
2. Next Token Prediction: LLM'lerin Temel Görevi  
3. Transformer Mimarisi: Faz Bazlı Genel Bakış  
4. Faz 0: Tokenizer ve vocab_size  
5. Faz 1: Embedding ve d_model  
6. Faz 2: Context Length ve Positional Encoding (RoPE)  
7. Faz 3: Transformer Blokları (QKV, MHA, FFN, Residual, LN)  
8. Faz 4: LM Head ve Softmax  
9. Faz 5: Loss ve Backpropagation  
10. Text Generation ve Sampling Stratejileri  
11. Sonuç ve Öğrendiklerimiz  

---

# BÖLÜM 1: GİRİŞ VE MOTİVASYON

## 1.1 Arka Plan

Large Language Model'ler (LLM'ler) günümüzün en etkileyici yapay zeka sistemleri arasında yer alıyor. GPT, BERT, LLaMA, Claude gibi modeller, hepsi **Transformer** mimarisine dayanıyor. Bu mimarinin gücü, "Attention is All You Need" makalesinde 2017 yılında tanıtıldı ve AI dünyasını değiştirdi.

## 1.2 Çalışmanın Amacı

Bu çalışmanın dört temel amacı vardır:

1. **Kavramsal Anlama:** Her bir bileşenin ne işe yaradığını anlamak
2. **Matematiksel Temel:** Formülleri ve hesaplamaları görselleştirmek
3. **Pratik İmplementasyon:** PyTorch ile production-ready kod yazmak
4. **Parametre Analizi:** Model boyutunu ve karmaşıklığını anlamak

## 1.3 Proje Yapısı

Çalışmamızda kullanılan kod tabanı şu şekilde organize edilmiştir:

```
llm-from-scratch/
├── v1/                          (Version 1 - Advanced)
│   ├── master_model.py         (Ana model)
│   ├── master_embedding.py     (Token + Position Embeddings)
│   ├── master_multi_head_attention.py
│   ├── master_decoder_block.py
│   ├── master_mlp.py
│   ├── master_norm.py
│   └── m_model.pth             (Eğitilmiş model)
├── v2/                          (Version 2 - Simple)
└── app.py                       (Gradio web interface)
```

Version 1, temperature, top-k, top-p gibi gelişmiş sampling stratejileri içerirken, Version 2 daha basit ve eğitim amaçlıdır.

---

# BÖLÜM 2: NEXT TOKEN PREDICTION

## 2.1 Temel Konsept

Modern LLM'lerin temelinde çok basit ama güçlü bir fikir yatar: **Next Token Prediction** (Bir Sonraki Token'ı Tahmin Etme). Model, verilen bir token dizisinden sonra gelmesi gereken bir sonraki token'ı tahmin etmeye çalışır.

**Örnek:**
- Input: "The cat sat on the"
- Target: "mat"

Bu basit görev, trilyonlarca örnek üzerinde tekrarlandığında, model şunları öğrenir:
- Dil bilgisi (syntax)
- Anlam ilişkileri (semantics)
- Dünya bilgisi (facts)
- Mantıksal çıkarım (reasoning)

## 2.2 Matematiksel Formülasyon

Model, her pozisyonda bir olasılık dağılımı üretir. Bu dağılım, softmax fonksiyonu kullanılarak hesaplanır:

**P(next_token | previous_tokens) = softmax(logits)**

Örnek olarak, "The cat sat" token dizisinden sonra "on" kelimesinin gelmesi için model yüksek bir logit değeri üretir ve softmax sonrası bu yüksek olasılığa dönüşür.

## 2.3 Autoregressive (Otoregresif) Üretim

Text generation sırasında, model kendi çıktısını yeni input olarak kullanır:

- Adım 1: Input [The] → Predict: cat
- Adım 2: Input [The, cat] → Predict: sat
- Adım 3: Input [The, cat, sat] → Predict: on
- Adım 4: Input [The, cat, sat, on] → Predict: the

Bu sürece autoregressive (otoregresif) denir çünkü model kendi çıktısına bağımlıdır.

## 2.4 Neden Bu Kadar Etkili?

Next token prediction'ın üç temel avantajı vardır:

1. **Skalabilite:** Sonsuz miktarda unlabeled text ile eğitim yapılabilir. İnternetteki milyarlarca sayfa kullanılabilir.

2. **Çok Yönlülük (Versatility):** Aynı görev tüm dil yeteneklerini kapsıyor. Çeviri, özetleme, soru cevaplama, kod yazma... hepsi aslında "next token prediction"!

3. **Ortaya Çıkan Yetenekler (Emergence):** Yeterince büyük ölçekte, eğitim sırasında açıkça öğretilmeyen yeni yetenekler ortaya çıkıyor.

**İlginç Gerçek:** GPT-4, ChatGPT, Claude gibi modeller temelde sadece "bir sonraki kelimeyi tahmin etme" görevini yapıyor. Tüm o etkileyici yetenekler bu basit görevden ortaya çıkıyor (emerge ediyor)!

---

# BÖLÜM 3: TRANSFORMER MİMARİSİ - FAZ BAZLI GENEL BAKIŞ

## 3.1 Altı Fazlı Yapı

Transformer mimarisini 6 faz olarak ele alacağız. Her faz, modelin belirli bir işlevini temsil eder ve birbirine bağlıdır:

**FAZ 0: TOKENIZER**  
Text → Token IDs (vocab_size)

↓

**FAZ 1: EMBEDDING**  
Token IDs → Vectors (d_model)

↓

**FAZ 2: POSITIONAL ENCODING**  
Add position info (context_length)

↓

**FAZ 3: TRANSFORMER BLOCKS (x N layers)**  
- Multi-Head Attention (Q, K, V)
- Add & Norm
- Feed Forward (FFN)
- Add & Norm

↓

**FAZ 4: LM HEAD**  
d_model → vocab_size (logits)

↓

**FAZ 5: LOSS & BACKPROPAGATION**  
Compare with target, update weights

## 3.2 Temel Parametreler

Bu mimaride sık karşılaşacağımız temel parametreler:

**Tablo 1: Transformer Parametreleri**

| Parametre | Açıklama | Toy Model | GPT-2 | GPT-3 |
|-----------|----------|-----------|-------|-------|
| vocab_size | Kelime dağarcığı boyutu | 88 | 50,257 | 50,257 |
| d_model | Token vektör boyutu | 4 | 768 | 12,288 |
| context_length | Maksimum sequence uzunluğu | 19 | 1,024 | 2,048 |
| num_layers | Transformer block sayısı | 3 | 12 | 96 |
| num_heads | Attention head sayısı | 2 | 12 | 96 |
| d_ff | FFN hidden dimension | 16 | 3,072 | 49,152 |

## 3.3 Temel Özellikler

Transformer mimarisinin beş temel özelliği:

1. **Self-Attention:** Her token, diğer tüm token'larla ilişkisini öğrenir
2. **Causal Masking:** Gelecekteki token'lara bakmayı engeller (decoder için)
3. **Residual Connections:** Gradient flow'u iyileştirir
4. **Layer Normalization:** Training stabilitesi sağlar
5. **Position Encoding:** Token'ların sırasını modele bildirir

---

# BÖLÜM 4: FAZ 0 - TOKENIZER VE VOCAB_SIZE

## 4.1 Tokenizer Nedir?

**Tokenizer**, ham metni modelin anlayabileceği sayısal ID'lere dönüştüren bir araçtır. Bu, modelin ilk ve en temel adımıdır.

**Örnek Dönüşüm:**
- Text: "The cat sat on the mat"
- Tokenization → ["The", "cat", "sat", "on", "the", "mat"]
- Encoding → [15, 23, 42, 31, 15, 67]

## 4.2 vocab_size Kavramı

**vocab_size**, tokenizer'ın bildiği benzersiz token sayısıdır. Bu değer:
- Embedding katmanının boyutunu belirler
- LM Head çıktı boyutunu belirler
- Model'in "kelime dağarcığını" tanımlar

**Farklı Modellerde vocab_size:**
- Toy model: 88
- GPT-2: ~50,000
- GPT-3: ~50,257
- LLaMA: ~32,000

## 4.3 Tokenization Stratejileri

### 4.3.1 Word-level Tokenization

Her kelime bir token olur.

**Örnek:** "I love cats" → ["I", "love", "cats"]

**Problem:** Çok büyük vocab_size, bilinmeyen kelimeler (OOV - Out-of-vocabulary)

### 4.3.2 Character-level Tokenization

Her karakter bir token olur.

**Örnek:** "cat" → ["c", "a", "t"]

**Problem:** Çok uzun sequence'ler, az semantic bilgi

### 4.3.3 Subword Tokenization (Modern Yaklaşım)

Kelimeler anlamlı parçalara bölünür. Bu, modern LLM'lerde kullanılan standar yöntemdir.

**Örnek:** "unbelievable" → ["un", "believe", "able"]

**Avantaj:** Denge sağlar, OOV problemi yok, orta uzunlukta sequence'ler

## 4.4 Kod Örneği: Basit Tokenizer

```python
class MasterTokenizer:
    def __init__(self, tokenizer_path):
        # Tokenizer'ı yükle (SentencePiece veya HuggingFace)
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.vocab_size = len(self.tokenizer)
    
    def encode(self, text: str) -> list[int]:
        """Text → Token IDs"""
        return self.tokenizer.encode(text)
    
    def decode(self, token_ids: list[int]) -> str:
        """Token IDs → Text"""
        return self.tokenizer.decode(token_ids)

# Kullanım Örneği
tokenizer = MasterTokenizer("tokenizer.json")
token_ids = tokenizer.encode("The cat sat")
print(token_ids)  # Çıktı: [15, 23, 42]
```

## 4.5 Tensor Boyutları (Faz 0)

**Tablo 2: Faz 0 Tensor Boyutları**

| Veri | Boyut | Açıklama |
|------|-------|----------|
| Input Text | string | "The cat sat on the mat" |
| Tokens | (seq_len,) | [15, 23, 42, 31, 15, 67] |
| Token IDs | (batch_size, seq_len) | (1, 6) şeklinde tensor |

**Örnek:**
```python
text = "The cat sat"
tokens = tokenizer.encode(text)  # [15, 23, 42]
input_tensor = torch.tensor([tokens])  # Shape: (1, 3)
# batch_size=1, seq_len=3
```

## 4.6 Özel Token'lar

Çoğu tokenizer özel token'lar içerir:

- **[PAD] (ID: 0):** Padding - sequence'leri eşit uzunluğa getirmek için
- **[UNK] (ID: 1):** Unknown - bilinmeyen token
- **[BOS] (ID: 2):** Beginning of sequence - başlangıç işareti
- **[EOS] (ID: 3):** End of sequence - bitiş işareti

## 4.7 Faz 0 Özeti

**Ne Yaptık?**
- Text'i sayısal token ID'lere dönüştürdük
- vocab_size kavramını öğrendik
- Farklı tokenization stratejilerini gördük

**Neden Önemli?**
- Modelin input'u sadece sayılarla çalışabilir
- vocab_size, modelin "kelime dağarcığını" belirler
- Tüm downstream işlemlerin temeli

**Bir Sonraki Faz:** Bu token ID'leri anlamlı vektörlere dönüştüreceğiz (Embedding)!

---

# BÖLÜM 5: FAZ 1 - EMBEDDING VE D_MODEL

## 5.1 Embedding Nedir?

**Embedding**, sparse (seyrek) token ID'lerini dense (yoğun), continuous (sürekli) vektörlere dönüştürür. Bu vektörler, token'ların semantic (anlamsal) temsillerini içerir.

**Örnek Dönüşüm:**
- Token ID: 23 ("cat")
- Embedding: [0.2, -0.5, 0.8, 1.2] (d_model=4 için)

Bu vektörde her boyut, token'ın farklı bir özelliğini temsil eder. Örneğin:
- Boyut 0: Canlılık
- Boyut 1: Boyut/Ölçek
- Boyut 2: Duygu
- Boyut 3: Soyutluk

## 5.2 d_model (Embedding Dimension)

**d_model**, her token'ın temsil edildiği vektör boyutudur. Bu değer:
- Model'in "ifade gücünü" belirler
- Tüm transformer katmanlarında sabit kalır
- Daha büyük d_model = daha fazla bilgi kapasitesi

**Farklı Modellerde d_model:**
- Toy model: 4
- GPT-2 small: 768
- GPT-2 medium: 1,024
- GPT-2 large: 1,536
- GPT-3: 12,288

## 5.3 Token Embedding vs Position Embedding

Transformer'da iki tür embedding kullanırız:

### 5.3.1 Token Embedding

Her token ID'yi bir vektöre map eder. Bu, kelimenin "anlamını" temsil eder.

```python
token_embedding = nn.Embedding(vocab_size, d_model)
# vocab_size: Kaç farklı token var?
# d_model: Her token kaç boyutlu vektör olsun?
```

### 5.3.2 Position Embedding

Her pozisyonu bir vektöre map eder. Bu, kelimenin "cümledeki yerini" temsil eder.

```python
position_embedding = nn.Embedding(context_length, d_model)
# context_length: Maksimum kaç token?
# d_model: Position vektörü boyutu (token ile aynı)
```

## 5.4 Kod İmplementasyonu

```python
import torch
import torch.nn as nn

class MasterEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, device, context_length=512):
        super().__init__()
        
        # Token embeddings: Her token ID için bir vektör
        self.tok = nn.Embedding(vocab_size, d_model, device=device)
        
        # Position embeddings: Her pozisyon için bir vektör
        self.pos = nn.Embedding(context_length, d_model, device=device)
        
        self.device = device
        self.context_length = context_length
        
    def forward(self, x):
        """
        Args:
            x: Token IDs, shape (batch_size, seq_len) veya (seq_len,)
        
        Returns:
            embeddings: shape (batch_size, seq_len, d_model)
        """
        # Token embeddings oluştur
        tok_emb = self.tok(x)  # Shape: (batch, seq_len, d_model)
        
        device = tok_emb.device
        
        if len(x.shape) == 1:
            # 1D input: (seq_len,)
            seq_len = min(x.shape[0], self.context_length)
            positions = torch.arange(seq_len, device=device, dtype=torch.long)
            pos_emb = self.pos(positions)
            tok_emb = tok_emb[:seq_len]
        else:
            # 2D input: (batch, seq_len)
            batch_size, seq_len = x.shape
            seq_len = min(seq_len, self.context_length)
            positions = torch.arange(seq_len, device=device, dtype=torch.long)
            pos_emb = self.pos(positions)
            
            # Broadcasting için expand et
            pos_emb = pos_emb.unsqueeze(0).expand(batch_size, -1, -1)
            tok_emb = tok_emb[:, :seq_len, :]
        
        # Token ve position embedding'leri TOPLA
        return tok_emb + pos_emb
```

## 5.5 Tensor Boyutları (Faz 1)

**Tablo 3: Faz 1 Tensor Boyutları ve Parametreler**

| İşlem | Input Shape | Output Shape | Parametre Sayısı |
|-------|-------------|--------------|------------------|
| Token IDs | (batch, seq_len) | - | - |
| Token Embedding | (batch, seq_len) | (batch, seq_len, d_model) | vocab_size × d_model |
| Position Indices | - | (seq_len,) | - |
| Position Embedding | (seq_len,) | (seq_len, d_model) | context_length × d_model |
| Final Output | - | (batch, seq_len, d_model) | - |

**Örnek Hesaplama (Toy Model):**

```
vocab_size = 88
d_model = 4
context_length = 19

Token embedding parametreleri = 88 × 4 = 352
Position embedding parametreleri = 19 × 4 = 76
Toplam embedding parametreleri = 352 + 76 = 428
```

## 5.6 Neden Embedding Toplama?

Token ve position embedding'leri toplarız (concatenate etmeyiz):

**Doğru Yöntem:**
```python
final_emb = tok_emb + pos_emb  # Shape: (batch, seq_len, d_model)
```

**Yanlış Yöntem:**
```python
# YAPMAYIN!
final_emb = torch.cat([tok_emb, pos_emb], dim=-1)  # Shape: (batch, seq_len, 2*d_model)
```

**Neden Toplama Tercih Edilir?**
1. d_model boyutunu sabit tutar
2. Downstream katmanlar aynı boyutu bekler
3. Daha parameter efficient
4. Teorik olarak, iki bilgi kaynağı additive olarak birleşebilir

## 5.7 Görselleştirme Örneği

**Input:** "The cat sat"  
**Token IDs:** [15, 23, 42]  
**Positions:** [0, 1, 2]

**Token Embeddings (d_model=4):**
- "The" (15): [0.1, 0.2, -0.3, 0.4]
- "cat" (23): [0.5, -0.2, 0.8, -0.1]
- "sat" (42): [-0.3, 0.7, 0.2, 0.6]

**Position Embeddings:**
- pos 0: [0.01, 0.02, -0.01, 0.03]
- pos 1: [0.02, 0.04, -0.02, 0.06]
- pos 2: [0.03, 0.06, -0.03, 0.09]

**Final Embeddings (tok + pos):**
- token 0: [0.11, 0.22, -0.31, 0.43]
- token 1: [0.52, -0.16, 0.78, 0.05]
- token 2: [-0.27, 0.76, 0.17, 0.69]

## 5.8 Faz 1 Özeti

**Ne Yaptık?**
- Token ID'leri d_model boyutunda vektörlere dönüştürdük
- Position bilgisini ekledik
- Semantic representation oluşturduk

**Neden Önemli?**
- Token'lar artık sürekli uzayda temsil ediliyor
- Benzer anlamlı kelimeler benzer vektörlere sahip
- Position bilgisi sequence order'ı koruyor

**Parametre Analizi:**
- Embedding katmanı model'in önemli bir kısmını oluşturur
- vocab_size büyükse (50k+), embedding dominant olur
- Toy modelimizde 428 parametre, production'da milyonlarca

**Bir Sonraki Faz:** Context length kavramını ve modern RoPE encoding'i öğreneceğiz!

---

# BÖLÜM 6: FAZ 2 - CONTEXT LENGTH VE POSITIONAL ENCODING (ROPE)

## 6.1 context_length Nedir?

**context_length** (veya max_position_embeddings), modelin aynı anda görebileceği maksimum token sayısıdır. Bu, modelin "hafıza kapasitesi"dir.

**Farklı Modellerde context_length:**
- Toy model: 19
- GPT-2 small: 1,024
- GPT-2 medium/large: 2,048
- GPT-3: 2,048
- GPT-4 (32K variant): 32,768
- Claude 2.1: 128,000

## 6.2 Context Window Anlamı

Örnek bir durumu ele alalım:

**Input:** "The quick brown fox jumps over the lazy dog and runs..."

**context_length = 10 durumunda:**  
Model sadece: "the lazy dog and runs..." (son 10 token) görebilir

**Kısıt:** context_length'den uzun sequence'ler kesilir veya chunking (parçalama) gerekir.

## 6.3 Rotary Position Encoding (RoPE)

Modern transformer'larda, klasik position embedding yerine **RoPE** (Rotary Position Encoding) kullanılır.

**RoPE'nin Avantajları:**
1. **Relative Position:** Token'lar arası göreli mesafeyi encode eder
2. **Extrapolation:** Training'den daha uzun sequence'lerde çalışabilir
3. **Efficiency:** Ek parametre gerektirmez (learnable değil)

## 6.4 RoPE Matematiksel Temel

Her pozisyon için bir rotation açısı hesaplanır. Temel formül:

**θ_j = base^(-2j/d_model)**

Burada:
- j: Dimension index (0'dan d_model/2'ye kadar)
- base: Genellikle 10,000 (bizim implementasyonda 1,000)

Position m'deki token için rotation matrix uygulanır. Bu, complex number multiplication ile yapılır:

**RoPE(x_m, m)** = Rotation matrix × x_m

## 6.5 RoPE Kod İmplementasyonu

```python
import torch

def get_rotary_position_encoding(input: torch.Tensor, base=1000, device="cpu"):
    """
    Rotary Position Encoding (RoPE)
    
    Args:
        input: (batch_size, context_length, d_model)
        base: Frequency base (default: 1000)
    
    Returns:
        Rotated tensor with same shape
    """
    batch_size, context_length, d_model = input.shape
    
    assert d_model % 2 == 0, "d_model must be even for RoPE"
    
    half_dim = d_model // 2
    
    # 1. Frequency hesaplama
    freqs_indices = torch.arange(0, half_dim, device=device, dtype=torch.float32)
    freqs = 1.0 / (base ** (freqs_indices / half_dim))
    
    # 2. Position angles
    positions = torch.arange(0, context_length, device=device, 
                           dtype=torch.float32).unsqueeze(1)
    angles = positions * freqs  # (context_length, half_dim)
    
    # 3. Sin ve cos hesapla
    sin_angles = torch.sin(angles)
    cos_angles = torch.cos(angles)
    
    # 4. Input'u even ve odd index'lere ayır
    input_even = input[:, :, :half_dim]
    input_odd = input[:, :, half_dim:]
    
    # 5. Broadcasting için reshape
    cos_angles = cos_angles.unsqueeze(0)
    sin_angles = sin_angles.unsqueeze(0)
    
    # 6. Rotation uygula (complex number multiplication)
    input_even_rotated = input_even * cos_angles - input_odd * sin_angles
    input_odd_rotated = input_even * sin_angles + input_odd * cos_angles
    
    # 7. Birleştir
    input_rotated = torch.empty_like(input)
    input_rotated[:, :, :half_dim] = input_even_rotated
    input_rotated[:, :, half_dim:] = input_odd_rotated
    
    return input_rotated
```

## 6.6 RoPE Tensor Boyutları

**Tablo 4: Faz 2 Tensor Boyutları**

| İşlem | Input Shape | Output Shape | Açıklama |
|-------|-------------|--------------|----------|
| Embeddings | (batch, seq_len, d_model) | - | Faz 1'den gelen |
| Frequency | - | (half_dim,) | θ_j değerleri |
| Positions | - | (seq_len, 1) | [0, 1, 2, ...] |
| Angles | - | (seq_len, half_dim) | positions × freqs |
| Sin/Cos | - | (seq_len, half_dim) | Trigonometric functions |
| RoPE Output | (batch, seq_len, d_model) | (batch, seq_len, d_model) | Rotated embeddings |

## 6.7 RoPE vs Klasik Position Embedding

**Tablo 5: Position Encoding Karşılaştırması**

| Özellik | Klasik Embedding | RoPE |
|---------|------------------|------|
| Parametre | Learnable (context_length × d_model) | Parameter-free |
| Position Tipi | Absolute (mutlak) | Relative (göreli) |
| Extrapolation | Zor | Kolay |
| Memory | Embedding table gerekir | Sadece computation |
| Kullanan Modeller | BERT, GPT-2 | GPT-NeoX, LLaMA, GPT-4 |

## 6.8 Context Length Limitations

**Memory Complexity:** Attention mekanizması O(n²) memory kullanır:

**Örnek Hesaplama:**
```
context_length = 1,024
memory_for_attention = 1,024 × 1,024 = 1,048,576 elements

context_length = 4,096
memory_for_attention = 4,096 × 4,096 = 16,777,216 elements (16x daha fazla!)
```

**Modern Çözümler:**
- Flash Attention (memory-efficient implementation)
- Sparse Attention (sadece önemli token'lara bak)
- Sliding Window Attention (pencere tabanlı)

## 6.9 Faz 2 Özeti

**Ne Yaptık?**
- context_length kavramını öğrendik
- RoPE ile position encoding yaptık
- Embeddings'lere pozisyon bilgisi ekledik

**Neden Önemli?**
- Transformer inherently position-agnostic (sırayı bilmiyor)
- RoPE, position bilgisini efficient şekilde ekler
- Relative position modern LLM'lerde kritik

**Tensor Akışı:**
```
Input: (batch, seq_len) token IDs
  ↓ Embedding (Faz 1)
(batch, seq_len, d_model)
  ↓ RoPE (Faz 2)
(batch, seq_len, d_model) ← Artık position-aware!
```

**Bir Sonraki Faz:** Transformer bloklarını (Attention, FFN) inceleyeceğiz!

---

# BÖLÜM 7: FAZ 3 - TRANSFORMER BLOKLARI

Bu faz, Transformer'ın kalbidir. Her bir decoder block şu bileşenleri içerir:

1. Multi-Head Attention (QKV)
2. Add & Norm (Residual + LayerNorm)
3. Feed Forward Network (FFN / MLP)
4. Add & Norm (Residual + LayerNorm)

## 7.1 Query, Key, Value (QKV) Konsepti

Attention mekanizmasının üç temel bileşeni vardır:

### 7.1.1 Query (Q): "Ben ne arıyorum?"

Her token için bir query vektörü oluşturulur. Bu vektör, o token'ın "hangi bilgileri aradığını" temsil eder.

**Örnek:**
- Token: "cat"
- Query: [0.5, 0.2, -0.3, ...]
- Anlamı: "Ben hayvanlar, eylemler hakkında bilgi arıyorum"

### 7.1.2 Key (K): "Ben ne sunuyorum?"

Her token için bir key vektörü oluşturulur. Bu vektör, o token'ın "ne bilgi taşıdığını" temsil eder.

**Örnek:**
- Token: "sat"
- Key: [0.1, 0.8, -0.2, ...]
- Anlamı: "Ben bir eylem hakkında bilgi taşıyorum"

### 7.1.3 Value (V): "Ben ne bilgi veriyorum?"

Her token için bir value vektörü oluşturulur. Bu vektör, o token'ın "aktaracağı gerçek bilgiyi" içerir.

**Örnek:**
- Token: "sat"
- Value: [0.3, -0.5, 0.9, ...]
- Anlamı: "Seçildiğimde şu bilgiyi aktaracağım: oturma eylemi"

## 7.2 Attention Matematiksel Formül

Attention mekanizmasının temel formülü:

**Attention(Q, K, V) = softmax(QK^T / √d_k) × V**

**Adım Adım:**

1. **Score Hesaplama:** S = QK^T → Token'lar arası benzerlik matrisi
2. **Scaling:** S_scaled = S / √d_k → Gradient stabilitesi için
3. **Masking (causal):** Gelecek token'ları mask'le
4. **Softmax:** Probabilities'e dönüştür
5. **Weighted Sum:** Probs × V → Final output

**Neden Scaling?**  
√d_k ile bölme, dot product'ın büyümesini önler. Büyük d_k değerlerinde, dot product çok büyüyebilir ve softmax'ı saturate edebilir (tüm olasılık tek bir token'a gider).

## 7.3 Causal Masking (Decoder İçin Kritik!)

Decoder modellerinde, bir token sadece kendisinden önceki token'lara bakabilir. Bu, "gelecekteki bilgiyi" kullanmayı engeller.

**Masking Örneği:**

```
Attention Matrix (masking öncesi):
      t1    t2    t3    t4
t1 [ 0.25  0.25  0.25  0.25 ]  ← t1 hepsini görebiliyor (YANLIŞ!)
t2 [ 0.20  0.30  0.25  0.25 ]
t3 [ 0.15  0.20  0.35  0.30 ]
t4 [ 0.10  0.15  0.25  0.50 ]

Causal Mask (1 = masked):
     t1   t2   t3   t4
t1 [ 0    1    1    1  ]
t2 [ 0    0    1    1  ]
t3 [ 0    0    0    1  ]
t4 [ 0    0    0    0  ]

Masking sonrası:
      t1    t2    t3    t4
t1 [ 1.00  -∞    -∞    -∞  ]  ← t1 sadece kendini görüyor
t2 [ 0.40  0.60  -∞    -∞  ]  ← t2, t1 ve kendini görüyor
t3 [ 0.20  0.30  0.50  -∞  ]
t4 [ 0.10  0.20  0.30  0.40 ]
```

## 7.4 Multi-Head Attention

**Neden Birden Fazla Head?**

Tek bir attention head yerine, birden fazla head kullanırız. Her head farklı "bakış açısını" öğrenir:

- **Head 1:** Syntax ilişkileri (subject-object)
- **Head 2:** Semantic benzerlik
- **Head 3:** Long-range dependencies

**Head Sayısı:**
```
Toy model: 2 heads
GPT-2: 12 heads
GPT-3: 96 heads

Her head, d_model'i böler:
d_k = d_model / num_heads
```

## 7.5 Multi-Head Attention Kod

```python
import torch
import torch.nn as nn

class MasterMultiHeadAttention(nn.Module):
    def __init__(self, d_model, output_dim, context_length, 
                 num_heads, device, dropout_rate=0):
        super().__init__()
        
        self.context_length = context_length
        self.num_heads = num_heads
        self.device = device
        
        # PyTorch'un built-in MultiheadAttention
        self.multi_head_attention = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=num_heads, 
            dropout=dropout_rate, 
            device=device,
            batch_first=False
        )
        
        # Output projection
        self.projection = nn.Linear(d_model, output_dim, device=device)
        
        # Causal mask
        mask = torch.triu(
            torch.ones(context_length, context_length, device=device), 
            diagonal=1
        ).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        
        Returns:
            out: (batch, seq_len, output_dim)
        """
        seq_len = min(x.shape[1], self.context_length)
        x = x[:, :seq_len, :]
        
        # PyTorch expects (seq_len, batch, d_model)
        x = x.permute(1, 0, 2)
        
        # Attention mask
        attention_mask = self.mask[:seq_len, :seq_len]
        
        # Multi-head attention
        out, attention_weights = self.multi_head_attention(
            query=x, key=x, value=x, attn_mask=attention_mask
        )
        
        # Back to (batch, seq, d_model)
        out = out.permute(1, 0, 2)
        
        # Output projection
        out = self.projection(out)
        
        return out
```

## 7.6 Feed-Forward Network (FFN / MLP)

FFN, her token'a bağımsız olarak non-linear transformation uygular.

**Yapı:**
```
Input (d_model)
  ↓ Linear (up projection)
Hidden (4 × d_model) ← Genişletme
  ↓ GELU activation
Hidden (4 × d_model)
  ↓ Linear (down projection)
Output (d_model) ← Geri küçültme
```

**Gated FFN (Modern Yaklaşım - LLaMA Style):**

```python
class MasterMLP(nn.Module):
    def __init__(self, d_model, hidden_dim, output_dim, device):
        super().__init__()
        self.device = device
        
        # Gated mechanism
        self.gate_proj = nn.Linear(d_model, hidden_dim, device=device)
        self.up_proj = nn.Linear(d_model, hidden_dim, device=device)
        self.down_proj = nn.Linear(hidden_dim, output_dim, device=device)
        self.gelu = GELU()

    def forward(self, x):
        # Gate pathway with activation
        gate = self.gelu(self.gate_proj(x))
        
        # Up pathway (no activation)
        up = self.up_proj(x)
        
        # Element-wise multiplication (gating)
        fused = gate * up
        
        # Down projection
        return self.down_proj(fused)
```

**FFN Tensor Boyutları:**

**Tablo 6: FFN Tensor Boyutları**

| İşlem | Input Shape | Output Shape | Params |
|-------|-------------|--------------|--------|
| Input | (batch, seq, d_model) | - | - |
| Gate Proj | (batch, seq, d_model) | (batch, seq, 4×d_model) | d_model × 4×d_model |
| Up Proj | (batch, seq, d_model) | (batch, seq, 4×d_model) | d_model × 4×d_model |
| Fused | - | (batch, seq, 4×d_model) | - |
| Down Proj | (batch, seq, 4×d_model) | (batch, seq, d_model) | 4×d_model × d_model |

## 7.7 GELU Activation

GELU (Gaussian Error Linear Unit), ReLU'nun smooth versiyonudur.

**Matematiksel Formül:**

GELU(x) = 0.5 × x × (1 + tanh(√(2/π) × (x + 0.044715 × x³)))

```python
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (
            1 + torch.tanh(
                torch.sqrt(torch.tensor(2 / torch.pi, device=x.device)) * 
                (x + 0.044715 * x**3)
            )
        )
```

**GELU vs ReLU Karşılaştırması:**

```
ReLU(x) = max(0, x)    ← Sharp, non-smooth
GELU(x) = x * Φ(x)     ← Smooth, probabilistic

x = -2  → ReLU: 0,   GELU: -0.04
x = -1  → ReLU: 0,   GELU: -0.16
x =  0  → ReLU: 0,   GELU:  0.00
x =  1  → ReLU: 1,   GELU:  0.84
x =  2  → ReLU: 2,   GELU:  1.96
```

GELU'nun avantajı, negatif değerleri tamamen sıfırlamak yerine küçük bir katkı vermesidir. Bu, gradient flow'u iyileştirir.

## 7.8 Layer Normalization

**Ne Yapar?** Her token'ın feature dimension'ında normalize eder.

**Matematiksel Formül:**

LayerNorm(x) = γ × (x - μ) / √(σ² + ε)

Burada:
- μ: Mean (ortalama)
- σ²: Variance (varyans)
- γ: Learnable scale parameter
- ε: Numerical stability için (1e-5)

```python
class MasterLayerNorm(nn.Module):
    def __init__(self, d_model, device, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device))

    def forward(self, x):
        # Mean ve variance (last dimension)
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        normalized_x = (x - mean) / torch.sqrt(variance + self.eps)
        
        # Scale
        return self.weight * normalized_x
```

**BatchNorm vs LayerNorm:**

**BatchNorm:**
- Batch dimension üzerinden normalize eder
- [B, T, D] → normalize over B for each (T, D)
- Problem: Batch size'a bağımlı

**LayerNorm:**
- Feature dimension üzerinden normalize eder
- [B, T, D] → normalize over D for each (B, T)
- Avantaj: Batch size bağımsız, sequence modeling için ideal

## 7.9 Residual Connections (Skip Connections)

**Neden Gerekli?** Gradient vanishing problemini çözer.

**Without Residual:**
```python
x = attention(x)
x = layer_norm(x)
x = ffn(x)
x = layer_norm(x)
# Problem: Deep network'te gradient kaybolur
```

**With Residual:**
```python
residual = x
x = attention(x)
x = layer_norm(x)
x = x + residual  # ← Residual connection

residual = x
x = ffn(x)
x = layer_norm(x)
x = x + residual  # ← Residual connection
```

**Gradient Flow Avantajı:**

```
Output
  ↑ (gradient doğrudan geriye akıyor!)
  |
  +←←←←←←←←←←←←←← Residual path (shortcut)
  |              |
Layer 100    Layer 1
  ↑              ↑
  |              |
Input ←←←←←←←←← Input
```

## 7.10 Tam Decoder Block Kodu

```python
from master_multi_head_attention import MasterMultiHeadAttention
from master_norm import MasterLayerNorm
from master_mlp import MasterMLP

class MasterDecoderBlock(nn.Module):
    def __init__(self, d_model, hidden_dim, output_dim, device, num_heads=None):
        super().__init__()
        self.device = device

        # Auto-calculate num_heads
        if num_heads is None:
            if d_model >= 64:
                num_heads = 8
            elif d_model >= 16:
                num_heads = 4
            else:
                num_heads = max(1, d_model // 4)
        
        # Components
        self.self_attention = MasterMultiHeadAttention(
            d_model, output_dim, context_length=512, 
            num_heads=num_heads, device=device
        )
        self.input_layernorm = MasterLayerNorm(d_model, device=device)
        self.post_attention_layernorm = MasterLayerNorm(d_model, device=device)
        self.mlp = MasterMLP(d_model, hidden_dim, output_dim, device=device)
        self.final_layernorm = MasterLayerNorm(d_model, device=device)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        
        Returns:
            x: (batch, seq_len, d_model)
        """
        # Residual connection 1: Attention
        residual = x
        x = self.self_attention(x)
        x = self.input_layernorm(x)
        x = x + residual
        
        # Residual connection 2: MLP
        residual = self.final_layernorm(x)
        x = self.mlp(x)
        x = self.final_layernorm(x)
        x = x + residual
        
        return x
```

## 7.11 Faz 3 Tensor Boyutları Özeti

**Tablo 7: Transformer Block Parametreleri**

| Katman | Input | Output | Parametre Sayısı |
|--------|-------|--------|------------------|
| Attention | (B, T, D) | (B, T, D) | 4 × D × D (Q, K, V, Out) |
| LayerNorm 1 | (B, T, D) | (B, T, D) | D |
| FFN | (B, T, D) | (B, T, D) | 2 × D × 4D + 4D × D |
| LayerNorm 2 | (B, T, D) | (B, T, D) | D |

**Örnek (d_model=4, hidden=16):**
```
Attention parametreleri = 4 × (4 × 4) = 64
FFN parametreleri (gated) = 64 + 64 + 64 = 192
LayerNorm parametreleri = 4 + 4 = 8
Toplam per block = 64 + 192 + 8 = 264 params
```

## 7.12 Faz 3 Özeti

**Ne Yaptık?**
- Query, Key, Value (QKV) konseptini anladık
- Multi-Head Attention ile paralel bakış açıları oluşturduk
- Causal masking ile autoregressive özellik ekledik
- FFN ile token-wise transformations yaptık
- Residual connections ile gradient flow iyileştirdik
- Layer Normalization ile training stabilitesi sağladık

**Neden Önemli?**
- Attention, Transformer'ın kalbidir
- Token'lar arası ilişkileri öğrenir
- FFN, non-linearity ve expressiveness ekler
- Residual + LayerNorm, deep networks'ü mümkün kılar

**Bir Sonraki Faz:** Bu zengin representations'ı vocab_size'a dönüştürüp next token prediction yapacağız!

---

# BÖLÜM 8: FAZ 4 - LM HEAD VE SOFTMAX

## 8.1 LM Head Nedir?

**LM Head** (Language Model Head), model'in final layer'ıdır. d_model boyutundaki zengin representations'ı vocab_size boyutuna dönüştürür.

**Dönüşüm:**
```
Transformer Output: (batch, seq_len, d_model)
                      ↓ Linear (LM Head)
Logits: (batch, seq_len, vocab_size)
                      ↓ Softmax
Probabilities: (batch, seq_len, vocab_size)
```

## 8.2 Logits Nedir?

**Logits**, softmax öncesi raw scores'lardır. Her token pozisyonu için, vocab'daki her token için bir score içerir.

**Örnek (vocab_size=88, seq_len=3):**
```
logits = [
    # Position 0 (after "The")
    [0.1, 0.2, 8.5, 0.3, ..., -0.5],  # 88 values
    
    # Position 1 (after "The cat")
    [0.5, -0.3, 1.2, 9.8, ..., 0.2],  # 88 values
    
    # Position 2 (after "The cat sat")
    [2.1, 0.8, -0.5, 0.3, ..., 7.9],  # 88 values
]
```

## 8.3 LM Head Kod İmplementasyonu

```python
class MasterModel(nn.Module):
    def __init__(self, vocab_size, num_heads, d_model, 
                 context_length, num_layers, device):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.device = device
        
        # ... (Embedding, RoPE, Decoder blocks)
        
        # LM Head: d_model → vocab_size
        self.lm_head = nn.Linear(d_model, vocab_size, device=device)
    
    def forward(self, x):
        # ... (Embedding, RoPE, Transformer blocks)
        
        # x shape: (batch, seq_len, d_model)
        
        # LM Head
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)
        
        return logits
```

## 8.4 Softmax: Logits → Probabilities

Softmax, logits'i probability distribution'a dönüştürür.

**Matematiksel Formül:**

P(token_i) = exp(logit_i) / Σ exp(logit_j)

```python
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.1])  # 3 token için scores
probs = F.softmax(logits, dim=-1)
# Output: [0.659, 0.242, 0.099]  ← Sum = 1.0

# En yüksek olasılıklı token
next_token = torch.argmax(probs)  # index 0
```

## 8.5 Tensor Boyutları (Faz 4)

**Tablo 8: Faz 4 Tensor Boyutları**

| İşlem | Input Shape | Output Shape | Parametre Sayısı |
|-------|-------------|--------------|------------------|
| Transformer Out | (batch, seq_len, d_model) | - | - |
| LM Head (Linear) | (batch, seq_len, d_model) | (batch, seq_len, vocab_size) | d_model × vocab_size |
| Softmax | (batch, seq_len, vocab_size) | (batch, seq_len, vocab_size) | 0 (no params) |

**Örnek Hesaplama (Toy Model):**
```
d_model = 4
vocab_size = 88

LM Head parametreleri = 4 × 88 = 352
```

## 8.6 Next Token Prediction

Inference sırasında, sadece son token'ın logits'ini kullanırız.

```python
def predict_next_token(model, input_ids):
    # Forward pass
    logits = model(input_ids)  # (1, seq_len, vocab_size)
    
    # Son token'ın logits'i
    last_logits = logits[0, -1, :]  # (vocab_size,)
    
    # Softmax
    probs = F.softmax(last_logits, dim=-1)
    
    # En yüksek olasılıklı token
    next_token = torch.argmax(probs).item()
    
    return next_token
```

**Örnek Senaryı:**
```
Input: "The cat sat"  
Token IDs: [15, 23, 42]

Forward pass:
  logits shape: (1, 3, 88)
  logits[0, 0, :] → probabilities after "The"
  logits[0, 1, :] → probabilities after "The cat"
  logits[0, 2, :] → probabilities after "The cat sat" ← Bunu kullan!

last_logits = logits[0, -1, :]:
  [0.1, 0.2, ..., 8.5, ..., -0.5]  (88 values)
        ↓ softmax
  [0.001, 0.002, ..., 0.982, ..., 0.0001]
                        ↑ en yüksek
                    token 31 ("on")

Prediction: "The cat sat on"
```

## 8.7 Temperature Scaling (Generation İçin)

Temperature, logits'i scale ederek randomness kontrolü sağlar.

**Formül:**

logits_scaled = logits / T

```python
def sample_with_temperature(logits, temperature=1.0):
    # Temperature scaling
    scaled_logits = logits / temperature
    probs = F.softmax(scaled_logits, dim=-1)
    
    # Sampling
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token
```

**Temperature Değerleri:**
- T = 0.1: Deterministik (argmax'a yakın)
- T = 1.0: Normal
- T = 2.0: Rastgele, yaratıcı

## 8.8 Faz 4 Özeti

**Ne Yaptık?**
- d_model representations'ı vocab_size logits'e dönüştürdük
- Softmax ile probability distribution elde ettik
- Next token prediction için son token'ı kullandık

**Neden Önemli?**
- LM Head, model'in "kelime üretme" katmanıdır
- vocab_size dimension, tüm olası token'ları temsil eder
- Softmax, valid probability distribution sağlar (sum=1.0)

**Parametre Analizi:**
- LM Head, büyük modellerde dominant olabilir
- vocab_size=50k, d_model=768 → 38.4M params sadece LM Head!

**Bir Sonraki Faz:** Training için loss hesaplayıp backpropagation yapacağız!

---

# BÖLÜM 9: FAZ 5 - LOSS VE BACKPROPAGATION

## 9.1 Cross-Entropy Loss

LLM training'in loss function'ı Cross-Entropy Loss'tur. Bu, model'in tahminleri ile gerçek token'lar arasındaki farkı ölçer.

**Matematiksel Formül:**

L = -(1/N) × Σ log P(y_i | x_i)

Burada:
- N: Toplam token sayısı
- y_i: Gerçek (target) token
- P(y_i | x_i): Model'in y_i için verdiği olasılık

## 9.2 Loss Hesaplama Örneği

```python
import torch.nn as nn

# Model output
logits = model(input_ids)  # (batch, seq_len, vocab_size)

# Target (next tokens)
targets = input_ids[:, 1:]  # Shift by 1
logits = logits[:, :-1, :]  # Align with targets

# Flatten for loss computation
batch_size, seq_len, vocab_size = logits.shape
logits_flat = logits.view(-1, vocab_size)  # (batch*seq, vocab_size)
targets_flat = targets.view(-1)             # (batch*seq,)

# Cross-Entropy Loss
criterion = nn.CrossEntropyLoss()
loss = criterion(logits_flat, targets_flat)

print(f"Loss: {loss.item():.4f}")
```

## 9.3 Training Example

```
Input sequence: "The cat sat on"
Token IDs: [15, 23, 42, 31]

Model predictions:
  After [15]:       predict 23 (actual: 23) ✓
  After [15, 23]:   predict 42 (actual: 42) ✓
  After [15, 23, 42]: predict 31 (actual: 31) ✓

If all correct:
  loss ≈ 0.0 (perfect prediction)

If some wrong:
  After [15]:       predict 99 (actual: 23) ✗
  loss > 0.0 (high cross-entropy)
```

## 9.4 Backpropagation

Loss hesaplandıktan sonra, gradientler geri yayılır.

```python
# 1. Forward pass
logits = model(inputs)
loss = criterion(logits, targets)

# 2. Backward pass
optimizer.zero_grad()  # Clear previous gradients
loss.backward()         # Compute gradients

# 3. Update weights
optimizer.step()        # Apply gradients
```

## 9.5 Gradient Flow

```
Loss (scalar)
  ↓ ∂L/∂logits
LM Head
  ↓ ∂L/∂h
Transformer Block N
  ↓ ∂L/∂h
...
Transformer Block 1
  ↓ ∂L/∂embedding
Embedding
  ↓ ∂L/∂token_ids
(Stop - token IDs learnable değil)
```

## 9.6 Training Loop (Tam Örnek)

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Model
model = MasterModel(vocab_size=88, num_heads=2, d_model=4, 
                    context_length=19, num_layers=3, device="cuda")
model.train()

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# Loss function
criterion = nn.CrossEntropyLoss()

# Training loop
num_epochs = 100
for epoch in range(num_epochs):
    epoch_loss = 0.0
    
    for batch in dataloader:
        # Get batch
        inputs, targets = batch
        inputs = inputs.to("cuda")
        targets = targets.to("cuda")
        
        # Forward pass
        logits = model(inputs)
        
        # Align logits and targets
        logits = logits[:, :-1, :].contiguous()
        targets = targets[:, 1:].contiguous()
        
        # Flatten
        logits_flat = logits.view(-1, vocab_size)
        targets_flat = targets.view(-1)
        
        # Compute loss
        loss = criterion(logits_flat, targets_flat)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (optional but recommended)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update weights
        optimizer.step()
        
        epoch_loss += loss.item()
    
    # Print epoch stats
    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Save model
torch.save(model.state_dict(), "m_model.pth")
print("Model saved!")
```

## 9.7 Optimizer Seçimi

**Tablo 9: Optimizer Karşılaştırması**

| Optimizer | Açıklama | Kullanım Alanı |
|-----------|----------|----------------|
| SGD | Basit, stabil | Klasik yaklaşım |
| Adam | Adaptive learning rate | Yaygın default |
| AdamW | Adam + weight decay | Modern LLM'lerde standard |

**AdamW (Önerilen):**
```python
optimizer = torch.optim.AdamW(
    model.parameters(), 
    lr=1e-3,           # Learning rate
    betas=(0.9, 0.999), # Momentum terms
    weight_decay=0.01   # L2 regularization
)
```

## 9.8 Learning Rate Scheduling

Training sırasında learning rate'i ayarlamak önemlidir.

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

# Cosine annealing scheduler
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

for epoch in range(num_epochs):
    # ... training loop ...
    
    # Update learning rate
    scheduler.step()
    
    print(f"Epoch {epoch}, LR: {scheduler.get_last_lr()[0]:.6f}")
```

## 9.9 Gradient Clipping

Gradient explosion'ı önler.

```python
# Training step içinde
loss.backward()

# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

optimizer.step()
```

## 9.10 Perplexity Metric

Perplexity, loss'un daha yorumlanabilir versiyonudur.

**Formül:**

Perplexity = exp(L)

```python
import math

loss = 2.5
perplexity = math.exp(loss)
# perplexity ≈ 12.18
```

**İdeal Değerler:**
- Perplexity < 10: Excellent
- Perplexity 10-50: Good
- Perplexity > 100: Needs improvement

## 9.11 Faz 5 Özeti

**Ne Yaptık?**
- Cross-Entropy Loss ile model performance ölçtük
- Backpropagation ile gradientleri hesapladık
- Optimizer ile model weights'i güncelledik
- Training loop ile modeli eğittik

**Neden Önemli?**
- Loss, model'in ne kadar iyi öğrendiğinin ölçüsüdür
- Backpropagation, tüm network'ü güncelleyebilmemizi sağlar
- Proper training, LLM'in başarısının temelidir

**Training Best Practices:**
1. Gradient Clipping: Explosion'ı önle
2. Learning Rate Scheduling: Adaptive LR
3. Weight Decay: Regularization
4. Batch Size: Memory vs. stability tradeoff
5. Validation: Overfitting kontrolü

**Tam Model Pipeline:**

```
RAW TEXT
  ↓ Faz 0: Tokenizer
TOKEN IDS
  ↓ Faz 1: Embedding (d_model)
EMBEDDINGS
  ↓ Faz 2: RoPE (context_length)
POSITION-AWARE EMBEDDINGS
  ↓ Faz 3: Transformer Blocks
RICH REPRESENTATIONS
  ↓ Faz 4: LM Head + Softmax
PROBABILITIES
  ↓ Faz 5: Loss + Backpropagation
UPDATED MODEL WEIGHTS
  ↓ Repeat...
TRAINED LLM!
```

---

# BÖLÜM 10: TEXT GENERATION VE SAMPLING STRATEJİLERİ

Model'i eğittik, şimdi nasıl text generate edeceğimizi öğrenelim!

## 10.1 Greedy Decoding (Argmax)

En basit yöntem: Her adımda en yüksek olasılıklı token'ı seç.

```python
def generate_greedy(self, x: torch.Tensor, max_new_tokens: int):
    tokens = x.tolist()
    
    for _ in range(max_new_tokens):
        out = self.forward(torch.tensor([tokens], device=self.device))
        logits = out[0, -1, :]  # Son token'ın logits'i
        next_token = torch.argmax(logits).item()
        tokens.append(next_token)
        
    return torch.tensor([tokens])
```

**Problem:** Tekrarlayan ve sıkıcı text üretir.

```
Input: "The cat"
Output: "The cat is is is is is..."
```

## 10.2 Temperature Sampling

Temperature, rastgelelik derecesini kontrol eder.

**Formül:**

P_i = exp(logit_i / T) / Σ exp(logit_j / T)

```python
def sample_with_temperature(logits, temperature=1.0):
    # Temperature scaling
    scaled_logits = logits / temperature
    probs = torch.softmax(scaled_logits, dim=-1)
    
    # Multinomial sampling
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token
```

**Temperature Değerleri:**
- T = 0.1: Deterministik (argmax'a yakın)
- T = 1.0: Balanced
- T = 2.0: Yaratıcı ama kararsız

**Örnek:**
```
Temperature = 0.5:
"The cat sat on the mat quietly"

Temperature = 1.5:
"The cat jumped, danced, and sang unexpectedly!"
```

## 10.3 Top-K Sampling

En yüksek K token arasından seç.

```python
def sample_top_k(logits, k=50):
    # En yüksek k değeri al
    top_k_values, top_k_indices = torch.topk(logits, k)
    
    # Sadece top-k üzerinden softmax
    probs = torch.softmax(top_k_values, dim=-1)
    
    # Sampling
    sampled_index = torch.multinomial(probs, num_samples=1)
    next_token = top_k_indices[sampled_index]
    
    return next_token
```

**Örnek (k=3):**
```
Logits: [0.5, 0.3, 0.15, 0.04, 0.01]
Top-3:  [0.5, 0.3, 0.15]  ← Sadece bunlardan seç
```

## 10.4 Top-P (Nucleus) Sampling

Kümülatif olasılık P'ye ulaşana kadar token seç.

```python
def sample_top_p(logits, p=0.9):
    # Softmax
    probs = torch.softmax(logits, dim=-1)
    
    # Descending sort
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    
    # Kümülatif olasılık
    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # p'yi aşan index'leri mask'le
    mask = cumsum_probs <= p
    mask[0] = True  # En az 1 token seç
    
    # Filtered probs
    filtered_probs = sorted_probs * mask
    filtered_probs = filtered_probs / filtered_probs.sum()
    
    # Sampling
    sampled_index = torch.multinomial(filtered_probs, num_samples=1)
    next_token = sorted_indices[sampled_index]
    
    return next_token
```

**Örnek (p=0.9):**
```
Probs:  [0.5, 0.25, 0.15, 0.07, 0.03]
Cumsum: [0.5, 0.75, 0.90, 0.97, 1.00]
                      ↑ (p=0.9 threshold)
Select from: [0.5, 0.25, 0.15]
```

## 10.5 Sampling Stratejileri Karşılaştırması

**Tablo 10: Sampling Yöntemleri**

| Yöntem | Avantajlar | Dezavantajlar | Kullanım |
|--------|-----------|---------------|----------|
| Greedy | Deterministik, hızlı | Tekrarlayan text | Debug, test |
| Temperature | Basit, kontrollü | Tüm vocab'u consider eder | Genel amaçlı |
| Top-K | Low-prob token'ları filtreler | K seçimi zor | Balanced generation |
| Top-P | Dinamik threshold | Hesaplama maliyeti | Production-ready |

**En İyi Pratik:** Temperature + Top-P birlikte kullan!

```python
response = model.generate(
    input_tokens,
    max_new_tokens=50,
    temperature=0.8,   # Biraz yaratıcı
    top_k=40,          # İlk 40 token
    top_p=0.95         # %95 kümülatif olasılık
)
```

---

# BÖLÜM 11: SONUÇ VE ÖĞRENDİKLERİMİZ

## 11.1 Başardıklarımız

Bu çalışmada:

- Transformer mimarisini sıfırdan inşa ettik
- Attention mekanizmasını matematiksel olarak anladık
- Multi-Head Attention'ın gücünü gördük
- Residual connections ve Layer Normalization'ın önemini kavradık
- RoPE (Rotary Position Encoding) ile position encoding'i modernleştirdik
- Gelişmiş sampling stratejileri ile daha iyi text generation yaptık

## 11.2 Kod Yapımızın Özellikleri

```python
# Production-ready kod
model = MasterModel(
    vocab_size=88,
    num_heads=2,
    d_model=4,
    context_length=19,
    num_layers=3,
    device="cuda"
)

# Advanced generation
output = model.generate(
    input_tokens,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
    top_p=0.95
)
```

## 11.3 Modern LLM'lere Giden Yol

**Tablo 11: Model Karşılaştırması**

| Özellik | Bizim Model | GPT-4 |
|---------|-------------|-------|
| Parameters | ~700 | ~1.76T |
| Layers | 3 | ~120 |
| d_model | 4 | ~12,288 |
| Vocab Size | 88 | ~100K |
| Context Length | 19 | 32K-128K |

**Ama temel mimari aynı!**

## 11.4 İleri Adımlar

Bu temelden ilerleme için:

1. **Daha büyük dataset:** Wikipedia, Books, Web text
2. **Daha büyük model:** d_model=768, layers=12 (GPT-2 small)
3. **Optimization:** Mixed precision, gradient accumulation
4. **Advanced techniques:**
   - Flash Attention
   - Grouped Query Attention (GQA)
   - KV Cache
5. **Fine-tuning:** RLHF, Instruction tuning

## 11.5 Kaynaklar

**Akademik Makaleler:**
- Attention is All You Need (2017) - Original Transformer paper
- RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)
- Language Models are Few-Shot Learners (GPT-3, 2020)

**Dokümantasyon:**
- PyTorch Documentation
- Hugging Face Transformers

**Online Kaynaklar:**
- Andrej Karpathy's YouTube - Neural networks from scratch
- The Illustrated Transformer (Jay Alammar)

---

## EK A: TAM KOD YAPISI

```
llm-from-scratch/
├── v1/                                 (Version 1 - Production)
│   ├── __init__.py
│   ├── master_model.py                (Ana model)
│   ├── master_embedding.py            (Token + Position embeddings)
│   ├── master_multi_head_attention.py (Multi-head attention)
│   ├── master_decoder_block.py        (Decoder block)
│   ├── master_mlp.py                  (Feed-forward network)
│   ├── master_norm.py                 (Layer normalization)
│   ├── master_tokenizer.py            (Tokenizer)
│   └── m_model.pth                    (Trained weights)
├── v2/                                 (Version 2 - Simple)
├── app.py                              (Gradio web interface)
├── requirements.txt                    (Dependencies)
└── README.md
```

## EK B: REQUIREMENTS

```
torch>=2.0.0
transformers>=4.30.0
gradio>=4.0.0
numpy>=1.24.0
sentencepiece>=0.1.99
```

---

**Son Güncelleme:** 10 Kasım 2024  
**Versiyon:** 2.0  
**Lisans:** MIT

---

**DOKÜMAN SONU**

**Toplam Sayfa:** ~80  
**Kelime Sayısı:** ~18,000  
**Kod Satırı:** ~500





