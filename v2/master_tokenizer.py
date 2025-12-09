import json
import torch

class MasterTokenizer:
    def __init__(self, vocab_file):
        
        with open(vocab_file, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        
        # Vocab size'ı maksimum token ID + 1 olarak hesapla
        if self.vocab:
            self.vocab_size = max(self.vocab.values()) + 1
        else:
            self.vocab_size = 0
        
        self.word_tokens = {k: v for k, v in self.vocab.items() if len(k.split()) == 1 and ' ' not in k}
        self.unk_token = self.vocab.get("<unk>", 0)
        self.space_token = self.vocab.get(" ", None)
        self.pad_token = self.vocab.get("<pad>", 0)


    def encode_batch(self, texts, context_length ):
        sentences_tokens =[]
        # Pad token'ı güvenli bir şekilde al
        pad_token = self.vocab.get("<pad>", 0)
        
        for text in texts:
            tokens = self.encode(text).tolist()
            if len(tokens) > context_length:
                tokens = tokens[:context_length]
            else:
                tokens = tokens + [pad_token] * (context_length - len(tokens))

            sentences_tokens.append(tokens)
            
        return torch.tensor(sentences_tokens, dtype=torch.long)

    def encode(self, text):
   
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
                
        return torch.tensor(tokens, dtype=torch.long)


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
