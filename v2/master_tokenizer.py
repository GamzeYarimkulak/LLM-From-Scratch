import json
import torch

class MasterTokenizer:
    def __init__(self, vocab_file):
        # UTF-8 ile oku (Türkçe karakterler için güvenli)
        with open(vocab_file, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        
        # SÜPER HIZLI: Tam kelime eşleşmeleri için ayrı set
        self.word_tokens = {k: v for k, v in self.vocab.items() if len(k.split()) == 1 and ' ' not in k}
        self.unk_token = self.vocab.get("<unk>", 0)
        self.space_token = self.vocab.get(" ", None)

    def encode(self, text):
        """SÜPER HIZLI: Sadece tam kelime eşleşmeleri"""
        tokens = []
        words = text.split()
        
        for word_idx, word in enumerate(words):
            # Tam kelime eşleşmesi var mı?
            if word in self.word_tokens:
                tokens.append(self.word_tokens[word])
            else:
                # Yoksa <unk>
                tokens.append(self.unk_token)
            
            # Sadece son kelime değilse boşluk token'i ekle
            if word_idx < len(words) - 1 and self.space_token is not None:
                tokens.append(self.space_token)
                
        return torch.tensor(tokens)


    def tokenize(self, text):
        """Tokenize metodu - encode ile aynı işlevi görür"""
        return self.encode(text)

    def decode(self, ids):
        # Tensor ise listeye çevir
        if hasattr(ids, 'tolist'):
            ids = ids.tolist()
        
        # 2D liste ise (batch format) ilk sequence'i al
        if isinstance(ids, list) and len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]  # İlk sequence'i al
        
        # reverse_vocab'ta olmayan id gelirse <unk> yaz
        return " ".join(self.reverse_vocab.get(i, "<unk>") for i in ids)
