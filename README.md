# LLM From Scratch

Sıfırdan PyTorch kullanarak yazılmış bir Transformer tabanlı dil modeli. Bu proje, modern dil modellerinin nasıl çalıştığını anlamak isteyenler için eğitici bir kaynak. Tüm temel bileşenler manuel olarak implement edilmiş durumda.

## Bu Proje Ne Yapıyor?

Bu proje, ChatGPT ve benzeri modellerin arkasındaki teknolojiyi sıfırdan inşa ediyor. Transformer mimarisini kullanarak, metin üretebilen bir dil modeli oluşturduk. Model özellikle coğrafi bilgiler konusunda eğitilmiş, ama kod yapısı sayesinde istediğiniz herhangi bir veri setiyle eğitebilirsiniz.

### Temel Özellikler

- **Transformer Mimarisi**: GPT tarzı decoder-only yapı
- **RoPE (Rotary Position Encoding)**: Pozisyon bilgisini eklemek için modern bir yöntem
- **Multi-Head Attention**: Paralel dikkat mekanizmaları
- **Gelişmiş Metin Üretimi**: Temperature, Top-k, Top-p gibi farklı sampling stratejileri
- **Web Arayüzü**: Gradio ile hazır bir chat arayüzü
- **Eğitici Not Defterleri**: Her adımı anlatan detaylı Jupyter notebook'ları

## Kurulum ve Çalıştırma

### Gereksinimler

Projeyi çalıştırmak için şunlara ihtiyacınız var:

- **Python 3.8 veya üzeri** (Python 3.10 önerilir)
- **PyTorch 2.0 veya üzeri**
- **Gradio 5.0 veya üzeri** (web arayüzü için)

### Adım Adım Kurulum

1. **Projeyi klonlayın veya indirin**

```bash
git clone https://github.com/GamzeYarimkulak/LLM-From-Scratch.git
cd LLM-From-Scratch
```

Eğer git kullanmıyorsanız, GitHub'dan ZIP olarak indirip açabilirsiniz.

2. **Python sanal ortamı oluşturun (önerilir)**

Windows'ta:
```bash
python -m venv venv
venv\Scripts\activate
```

Linux/Mac'te:
```bash
python3 -m venv venv
source venv/bin/activate
```

3. **Gerekli paketleri yükleyin**

```bash
pip install -r requirements.txt
```

Bu komut şunları yükleyecek:
- `torch` (PyTorch) - Derin öğrenme kütüphanesi
- `gradio` - Web arayüzü için
- `requests` - HTTP istekleri için

Eğer PyTorch yüklemesi sırasında sorun yaşarsanız, [PyTorch'un resmi sitesinden](https://pytorch.org/get-started/locally/) sisteminize uygun versiyonu indirebilirsiniz.

4. **Model dosyalarını kontrol edin**

Proje içinde `v1/` klasöründe şu dosyaların olduğundan emin olun:
- `m_model.pth` - Eğitilmiş model ağırlıkları
- `tokenizer.json` - Tokenizer kelime hazinesi

Bu dosyalar projeye dahil olmalı. Eğer yoksa, modeli eğitmeniz gerekecek (aşağıda anlatılıyor).

## Nasıl Çalıştırılır?

### Yöntem 1: Web Arayüzü (En Kolay)

En basit yöntem, hazır web arayüzünü kullanmak:

```bash
python app.py
```

Komutu çalıştırdıktan sonra terminalde şuna benzer bir çıktı göreceksiniz:

```
Running on local URL:  http://127.0.0.1:7860
```

Tarayıcınızda bu adresi açın. Eğer otomatik açılmazsa, manuel olarak `http://localhost:7860` adresine gidin.

Web arayüzünde:
- Sol tarafta chat ekranı var
- Sağ tarafta generation parametrelerini ayarlayabilirsiniz
- "Send" butonuna tıklayarak modelle konuşabilirsiniz

**Örnek sorular:**
- "the capital of the united states"
- "the largest country in the world"
- "the population of france"

### Yöntem 2: Python Kodu ile

Eğer web arayüzü yerine doğrudan Python kodu kullanmak isterseniz:

```python
import torch
from v1.master_model import MasterModel
from v1.master_tokenizer import MasterTokenizer

# Tokenizer'ı yükle
tokenizer = MasterTokenizer("v1/tokenizer.json")

# Model parametrelerini ayarla (bu değerler eğitim sırasında belirlenmiş)
vocab_size = 88
embedding_dim = 4
context_length = 19
num_layers = 3

# Modeli oluştur
model = MasterModel(vocab_size, embedding_dim, context_length, num_layers)

# Eğitilmiş ağırlıkları yükle
model.load_state_dict(torch.load("v1/m_model.pth"))
model.eval()  # Modeli inference moduna al

# Metin üret
prompt = "the capital of the united states"
tokens = tokenizer.encode(prompt)

with torch.no_grad():
    generated = model.generate(
        torch.tensor([tokens]),
        max_new_tokens=10,
        temperature=0.7,    # 0.1-2.0 arası: düşük=deterministik, yüksek=yaratıcı
        top_k=10,           # 0-100 arası: sadece en iyi k token'ı düşün (0=kapalı)
        top_p=0.9           # 0.1-1.0 arası: nucleus sampling eşiği
    )

response = tokenizer.decode(generated)
print(response)
```

### Yöntem 3: Jupyter Notebook ile

Eğitim amaçlı notebook'lar `v1/` klasöründe. Bunları sırayla inceleyerek modelin nasıl çalıştığını öğrenebilirsiniz:

1. `module0_1.ipynb` ve `module0_2.ipynb` - Tokenization (metni token'lara çevirme)
2. `module1_1.ipynb` ve `module1_2.ipynb` - Embeddings ve attention
3. `module2_1.ipynb` ve `module2_2.ipynb` - Multi-head attention ve decoder blokları
4. `module3_1.ipynb`, `module3_2.ipynb`, `module3_3.ipynb` - Model birleştirme, eğitim ve generation

## Proje Yapısı

```
LLM-From-Scratch/
│
├── v1/                              # Versiyon 1 (Önerilen - Production Ready)
│   ├── master_model.py             # Ana transformer modeli
│   ├── master_decoder_block.py     # Transformer decoder bloğu
│   ├── master_multi_head_attention.py  # Multi-head attention implementasyonu
│   ├── master_self_attention.py    # Self-attention mekanizması
│   ├── master_causal_attention.py  # Causal attention (RoPE ile)
│   ├── master_embedding.py         # Token ve pozisyon embedding'leri
│   ├── master_mlp.py               # Feed-forward network
│   ├── master_norm.py              # Layer normalization
│   ├── master_tokenizer.py         # Özel tokenizer
│   ├── text_dataset.py             # Dataset yardımcı fonksiyonları
│   ├── m_model.pth                 # Eğitilmiş model checkpoint'i
│   ├── tokenizer.json              # Tokenizer kelime hazinesi
│   └── module*.ipynb               # Eğitici notebook'lar
│
├── v2/                              # Versiyon 2 (Basitleştirilmiş - Eğitim amaçlı)
│   └── [v1 ile benzer yapı, ama daha basit]
│
├── app.py                           # Gradio web arayüzü
├── demo.ipynb                       # Hızlı demo notebook'u
├── requirements.txt                 # Python bağımlılıkları
└── README.md                        # Bu dosya
```

## Model Parametreleri

Mevcut model şu parametrelerle eğitilmiş:

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| **Vocabulary Size** | 88 | Benzersiz token sayısı |
| **Embedding Dimension** | 4 | Token embedding boyutu |
| **Context Length** | 19 | Maksimum sequence uzunluğu |
| **Number of Layers** | 3 | Transformer decoder katman sayısı |
| **Number of Heads** | 2 | Her katmandaki attention head sayısı |
| **Toplam Parametre** | ~2K | Eğitilebilir parametre sayısı |

Bu küçük bir model - eğitim amaçlı. Gerçek dünyada kullanılan modeller milyarlarca parametreye sahip, ama temel mantık aynı.

## Generation Parametreleri Açıklaması

Web arayüzünde veya kodda kullanabileceğiniz parametreler:

### Temperature (0.1 - 2.0)

Modelin ne kadar "yaratıcı" olacağını kontrol eder.

- **0.1-0.5**: Çok deterministik, aynı girdi için hemen hemen aynı çıktı
- **0.6-1.0**: Dengeli, normal kullanım için ideal
- **1.1-2.0**: Çok rastgele, yaratıcı ama tutarsız olabilir

**Örnek**: Temperature=0.1 ile "the capital" sorusu her zaman aynı cevabı verir. Temperature=1.5 ile farklı formülasyonlar deneyebilir.

### Top-k (0 - 100)

Her adımda sadece en olası k token'ı dikkate alır.

- **0**: Kapalı, tüm token'lar değerlendirilir
- **10-20**: Odaklı generation, en mantıklı seçenekler
- **50+**: Daha çeşitli ama bazen anlamsız seçimler

**Örnek**: Top-k=5 ile model her adımda sadece en iyi 5 seçeneği değerlendirir.

### Top-p / Nucleus Sampling (0.1 - 1.0)

Kümülatif olasılık eşiği. Top-k'den daha akıllı bir yöntem.

- **0.9-1.0**: Çok çeşitli, neredeyse tüm token'lar
- **0.5-0.8**: Dengeli
- **0.1-0.4**: Çok odaklı, sadece en olası token'lar

**Örnek**: Top-p=0.9, modelin olasılık dağılımının %90'ını kapsayan token'ları seçer.

## V1 vs V2: Hangisini Kullanmalı?

### V1 (Önerilen) ⭐

**Ne zaman kullanılır**: Gerçek uygulamalar, en iyi kalite, production

- ✅ Gelişmiş sampling stratejileri (temperature, top-k, top-p)
- ✅ Daha iyi metin üretimi kalitesi
- ✅ Production-ready kod
- ✅ Tam özellik seti

### V2

**Ne zaman kullanılır**: Öğrenme amaçlı, basit kod, başlangıç seviyesi

- ✅ Daha basit implementasyon
- ✅ Daha açık device kontrolü
- ✅ Başlangıç için daha anlaşılır
- ⚠️ Sadece temel argmax sampling

Detaylı karşılaştırma için `V1_V2_DIFFERENCES.md` dosyasına bakabilirsiniz.

## Kendi Modelinizi Eğitmek

Mevcut model coğrafi bilgiler üzerine eğitilmiş. Kendi veri setinizle eğitmek isterseniz:

1. **Veri setinizi hazırlayın**

Bir metin dosyası oluşturun (örneğin `my_data.txt`). Her satır bir örnek olabilir.

2. **Tokenizer'ı eğitin veya mevcut tokenizer'ı kullanın**

```python
from v1.master_tokenizer import MasterTokenizer

# Yeni tokenizer eğitmek için
tokenizer = MasterTokenizer()
tokenizer.train("my_data.txt", vocab_size=88)
tokenizer.save("my_tokenizer.json")
```

3. **Dataset'i hazırlayın**

```python
from v1.text_dataset import TextDataset

dataset = TextDataset("my_data.txt", tokenizer, context_length=19)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
```

4. **Modeli eğitin**

```python
from v1.master_model import MasterModel
import torch.optim as optim

# Modeli oluştur
model = MasterModel(vocab_size=88, embedding_dim=4, context_length=19, num_layers=3)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Eğitim döngüsü
model.train()
for epoch in range(10):
    total_loss = 0
    for batch in dataloader:
        input_ids, target_ids = batch
        
        # Forward pass
        logits = model(input_ids)
        
        # Loss hesapla (cross-entropy)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target_ids.view(-1)
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Average Loss: {total_loss/len(dataloader):.4f}")

# Modeli kaydet
torch.save(model.state_dict(), "my_model.pth")
```

5. **Modeli kullanın**

Eğittiğiniz modeli yükleyip kullanabilirsiniz:

```python
model.load_state_dict(torch.load("my_model.pth"))
model.eval()
# ... generation kodu
```

## Sorun Giderme

### "ModuleNotFoundError" hatası

Eğer import hataları alıyorsanız, Python path'inin doğru olduğundan emin olun. `app.py` dosyası root dizinde çalışmalı.

### Model yüklenmiyor

`v1/m_model.pth` ve `v1/tokenizer.json` dosyalarının mevcut olduğundan emin olun. Eğer yoksa, modeli eğitmeniz gerekiyor.

### CUDA/GPU hataları

Model varsayılan olarak CPU'da çalışır. GPU kullanmak isterseniz, modeli GPU'ya taşımanız gerekir:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

### Port zaten kullanılıyor

Eğer `app.py` çalıştırırken port hatası alırsanız:

```bash
python app.py
```

Yerine farklı bir port belirtebilirsiniz (kodda `PORT` environment variable'ı kullanılıyor):

```bash
set PORT=7861
python app.py
```

## Performans Notları

- **Inference Hızı**: CPU'da token başına ~50ms
- **Bellek Kullanımı**: ~50MB (küçük model)
- **Eğitim Süresi**: Coğrafi veri seti için 10 epoch ~10 dakika (CPU'da)
- **Domain**: Şu an coğrafi bilgiler üzerine uzmanlaşmış

## Öğrenme Yolu

Bu proje eğitim amaçlı tasarlandı. Şu sırayla ilerlemenizi öneririm:

1. **Tokenization** (Module 0): Metni token'lara nasıl çeviriyoruz?
2. **Embeddings** (Module 1): Token'ları sayısal vektörlere nasıl dönüştürüyoruz?
3. **Attention** (Module 1-2): Model hangi kelimelere dikkat ediyor?
4. **Transformer** (Module 2-3): Tüm parçaları nasıl birleştiriyoruz?
5. **Training & Generation** (Module 3): Modeli nasıl eğitiyoruz ve metin üretiyoruz?

Her notebook'u sırayla çalıştırıp, kodları inceleyip, değişiklikler yaparak denemeler yapın.

## Deployment (Yayınlama)

### Hugging Face Spaces'e Yükleme

1. [Hugging Face Spaces](https://huggingface.co/spaces) üzerinde yeni bir Space oluşturun
2. SDK olarak "Gradio" seçin
3. Bu repository'yi Space'e push edin
4. Otomatik olarak deploy edilecek!

### Docker ile

Docker kullanmak isterseniz, bir `Dockerfile` oluşturabilirsiniz:

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 7860

CMD ["python", "app.py"]
```

Sonra:

```bash
docker build -t llm-from-scratch .
docker run -p 7860:7860 llm-from-scratch
```

## Katkıda Bulunma

Katkılarınızı bekliyoruz! Şunları yapabilirsiniz:

- 🐛 Bug bildirimi
- 💡 Özellik önerileri
- 🔧 Pull request'ler
- 📚 Dokümantasyon iyileştirmeleri
- ⭐ Repo'yu yıldızlamak

## Lisans

Bu proje MIT lisansı altında. Detaylar için `LICENSE` dosyasına bakın.

## Teşekkürler

Bu proje şu kaynaklardan ilham aldı:

- **"Attention Is All You Need"** (Vaswani et al., 2017) - Transformer makalesi
- **"Language Models are Few-Shot Learners"** (Brown et al., 2020) - GPT-3 makalesi
- **"RoFormer"** (Su et al., 2021) - RoPE pozisyon encoding'i

Eğitim kaynakları:
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - Transformer'ı görselleştiren harika bir kaynak
- [Andrej Karpathy's minGPT](https://github.com/karpathy/minGPT) - GPT implementasyonu
- [Hugging Face Transformers](https://huggingface.co/transformers/) - Transformer kütüphanesi

## İletişim

Sorularınız mı var? GitHub'da issue açabilirsiniz veya doğrudan iletişime geçebilirsiniz.

---

**Not**: Bu proje eğitim amaçlıdır. Gerçek uygulamalar için daha büyük modeller ve daha fazla veri gerekir, ama temel mantık burada anlatılanlarla aynıdır.
