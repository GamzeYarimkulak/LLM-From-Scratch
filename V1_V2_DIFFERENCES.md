# V1 vs V2 — Kısa Karşılaştırma (Bu Repo İçin)

Bu dosya, `LLM-From-Scratch/v1` ve `LLM-From-Scratch/v2` klasörlerindeki iki toy Transformer implementasyonunun **amaç ve davranış farklarını** özetler.

## Genel amaç

- **`v1/`**: Öğrenme + “daha gerçekçi” inference özellikleri (özellikle sampling).
- **`v2/`**: Daha sade bir yapı; bazı yerlerde daha “paket” (relative import) kullanımı.

## Text generation farkı

- **`v1/master_model.py`**:
  - `generate(...)` içinde **temperature**, **top-k**, **top-p (nucleus)** sampling var.
  - Üretim sırasında `EOS` (id=61) veya max uzunluk gibi durdurma kontrolleri var.
- **`v2/master_model.py`**:
  - `generate(...)` daha sade: softmax sonrası **greedy (argmax)** seçimi yapıyor.

## Kod organizasyonu / import tarzı

- **`v1/`**: Dosyalar çoğunlukla “aynı klasörden import” varsayımıyla (ör. `from master_decoder_block import ...`) yazılmış.
- **`v2/`**: Daha çok “package içi” relative import (ör. `from .master_decoder_block import ...`) kullanıyor.

## Pozisyon bilgisi

- Her iki sürümde de RoPE benzeri bir fonksiyon var.
- `v1` tarafında ayrıca `master_embedding.py` içinde **learned position embedding** de bulunuyor; eğitim/öğrenme açısından iki yaklaşımı yan yana görmek mümkün.

## Hangi sürümü ne zaman?

- **Bir şeyi hızlıca anlamak / basit akış**: `v2/`
- **Sampling ve daha zengin demo**: `v1/`

