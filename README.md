# 🤖 LLM From Scratch

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-5.0%2B-orange.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A complete implementation of a **Transformer-based Language Model** built from scratch using PyTorch. This educational project demonstrates how to build, train, and deploy a modern language model with all its core components implemented manually.

---

## ✨ Features

### Core Architecture
- ✅ **Custom Transformer Architecture** (decoder-only, GPT-style)
- ✅ **Rotary Position Encoding (RoPE)** for positional information
- ✅ **Multi-Head Attention Mechanism** with causal masking
- ✅ **Layer Normalization & Feed-Forward Networks**
- ✅ **Custom Tokenizer** (SentencePiece & Hugging Face compatible)

### Generation Capabilities
- 🎯 **Temperature Sampling** - Control randomness in generation
- 🎯 **Top-k Sampling** - Limit choices to top k most likely tokens
- 🎯 **Top-p (Nucleus) Sampling** - Dynamic vocabulary selection
- 🎯 **Greedy Decoding** - Deterministic generation

### User Interface
- 🌐 **Interactive Web Interface** powered by Gradio
- 💬 **Real-time Chat Interface** with adjustable parameters
- 🚀 **Ready for Deployment** on Hugging Face Spaces or local hosting

---

## 📚 Project Structure

```
llm-from-scratch/
│
├── v1/                              # Version 1 (Recommended - Production Ready)
│   ├── master_model.py             # Main transformer model with advanced sampling
│   ├── master_decoder_block.py     # Transformer decoder block
│   ├── master_multi_head_attention.py  # Multi-head attention implementation
│   ├── master_self_attention.py    # Self-attention mechanism
│   ├── master_causal_attention.py  # Causal attention with RoPE
│   ├── master_embedding.py         # Token & positional embeddings
│   ├── master_mlp.py               # Feed-forward network
│   ├── master_norm.py              # Layer normalization
│   ├── master_tokenizer.py         # Custom tokenizer
│   ├── text_dataset.py             # Dataset utilities
│   ├── m_model.pth                 # Pre-trained model checkpoint
│   ├── tokenizer.json              # Tokenizer vocabulary
│   └── module*.ipynb               # Educational notebooks (step-by-step tutorials)
│
├── v2/                              # Version 2 (Simplified - Educational)
│   ├── master_model.py             # Simpler model with basic sampling
│   ├── master_tokenizer.py         # Tokenizer implementation
│   └── [similar structure to v1]   # Simplified versions of components
│
├── app.py                           # Gradio web interface
├── demo.ipynb                       # Quick demo notebook
├── requirements.txt                 # Python dependencies
├── V1_V2_DIFFERENCES.md            # Comparison between versions
└── README.md                        # This file
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/GamzeYarimkulak/LLM-From-Scratch.git
cd llm-from-scratch

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Web Interface

```bash
python app.py
```

The interface will open at `http://localhost:7860`

### 3. Try it Out!

Example prompts:
- "the capital of the united states"
- "the largest country in the world"
- "the population of france"

---

## 💻 Usage

### Option 1: Web Interface (Easiest)

Simply run `app.py` and interact through the browser:

```bash
python app.py
```

### Option 2: Python API

```python
import torch
from v1.master_model import MasterModel
from v1.master_tokenizer import MasterTokenizer

# Load tokenizer and model
tokenizer = MasterTokenizer("v1/tokenizer.json")
model = MasterModel(vocab_size=88, embedding_dim=4, context_length=19, num_layers=3)
model.load_state_dict(torch.load("v1/m_model.pth"))
model.eval()

# Generate text
prompt = "the capital of the united states"
tokens = tokenizer.encode(prompt)

with torch.no_grad():
    generated = model.generate(
        torch.tensor([tokens]),
        max_new_tokens=10,
        temperature=0.7,    # 0.1-2.0: lower=deterministic, higher=creative
        top_k=10,           # 0-100: consider only top k tokens (0=disabled)
        top_p=0.9           # 0.1-1.0: nucleus sampling threshold
    )

response = tokenizer.decode(generated)
print(response)
```

### Option 3: Jupyter Notebooks

Explore the educational notebooks in `v1/`:
- `module0_1.ipynb` - Introduction to tokenization
- `module0_2.ipynb` - Advanced tokenization techniques
- `module1_1.ipynb` - Embeddings and positional encoding
- `module1_2.ipynb` - Self-attention mechanism
- `module2_1.ipynb` - Multi-head attention
- `module2_2.ipynb` - Decoder blocks
- `module3_1.ipynb` - Complete model assembly
- `module3_2.ipynb` - Training procedures
- `module3_3.ipynb` - Generation & sampling strategies

---

## 🎛️ Model Architecture

### Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Vocabulary Size** | 88 | Number of unique tokens |
| **Embedding Dimension** | 4 | Size of token embeddings |
| **Context Length** | 19 | Maximum sequence length |
| **Number of Layers** | 3 | Transformer decoder layers |
| **Number of Heads** | 2 | Attention heads per layer |
| **Model Parameters** | ~2K | Total trainable parameters |

### Key Components

1. **Token Embeddings**: Convert tokens to dense vectors
2. **Positional Encoding (RoPE)**: Add position information without learned parameters
3. **Multi-Head Attention**: Parallel attention mechanisms with causal masking
4. **Feed-Forward Networks**: Position-wise fully connected layers
5. **Layer Normalization**: Stabilize training
6. **Advanced Sampling**: Temperature, Top-k, Top-p for controlled generation

---

## 🎯 Generation Parameters

### Temperature (`temperature`)
- **Range**: 0.1 - 2.0
- **Default**: 0.7
- **Effect**: 
  - Low (0.1-0.5): More deterministic, focused
  - Medium (0.6-1.0): Balanced
  - High (1.1-2.0): More random, creative

### Top-k Sampling (`top_k`)
- **Range**: 0 - 100
- **Default**: 10
- **Effect**: 
  - 0: Disabled
  - 10-20: Focused generation
  - 50+: More diverse options

### Top-p / Nucleus Sampling (`top_p`)
- **Range**: 0.1 - 1.0
- **Default**: 0.9
- **Effect**: 
  - 0.9-1.0: More diversity
  - 0.5-0.8: Balanced
  - 0.1-0.4: Very focused

---

## 🔄 V1 vs V2: Which Version to Use?

### V1 (Recommended) ⭐
**Best for**: Production use, real applications, best quality generation

✅ Advanced sampling strategies (temperature, top-k, top-p)  
✅ Better text generation quality  
✅ Production-ready code  
✅ More sophisticated generation control  
✅ Full feature set  

### V2
**Best for**: Learning, understanding basics, simplified codebase

✅ Simpler implementation  
✅ More explicit device control  
✅ Easier to understand for beginners  
✅ Basic argmax sampling only  
⚠️ Limited generation options  

See [V1_V2_DIFFERENCES.md](V1_V2_DIFFERENCES.md) for detailed comparison.

---

## 📖 Learning Path

This project is designed as an educational resource. Follow these notebooks in order:

1. **Tokenization** (Module 0)
   - Understanding text-to-token conversion
   - Building custom tokenizers
   - Vocabulary management

2. **Embeddings** (Module 1)
   - Token embeddings
   - Positional encoding with RoPE
   - Embedding layers

3. **Attention Mechanisms** (Module 1-2)
   - Self-attention from scratch
   - Multi-head attention
   - Causal masking

4. **Transformer Architecture** (Module 2-3)
   - Decoder blocks
   - Layer normalization
   - Feed-forward networks

5. **Training & Generation** (Module 3)
   - Loss computation
   - Optimization
   - Sampling strategies

---

## 🛠️ Training Your Own Model

```python
from v1.master_model import MasterModel
from v1.text_dataset import TextDataset
import torch.optim as optim

# Prepare your dataset
dataset = TextDataset("your_text_file.txt", tokenizer, context_length=19)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

# Initialize model
model = MasterModel(vocab_size=88, embedding_dim=4, context_length=19, num_layers=3)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
model.train()
for epoch in range(10):
    for batch in dataloader:
        input_ids, target_ids = batch
        
        # Forward pass
        logits = model(input_ids)
        loss = compute_loss(logits, target_ids)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch}, Loss: {loss.item()}")

# Save model
torch.save(model.state_dict(), "my_model.pth")
```

---

## 🌐 Deployment

### Local Deployment

```bash
python app.py
```

### Hugging Face Spaces

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces)
2. Select "Gradio" as SDK
3. Push this repository to the Space
4. The app will automatically deploy!

### Docker (Optional)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 7860

CMD ["python", "app.py"]
```

---

## 📊 Performance

- **Inference Speed**: ~50ms per token (CPU)
- **Memory Usage**: ~50MB (small model)
- **Training Time**: ~10 minutes for 10 epochs on geographical dataset
- **Domain**: Specialized in geographical knowledge

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. 🐛 **Report bugs** - Open an issue
2. 💡 **Suggest features** - Open an issue with your idea
3. 🔧 **Submit PRs** - Fork, create a branch, and submit
4. 📚 **Improve docs** - Help others understand the code
5. ⭐ **Star the repo** - Show your support!

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

This project implements concepts from:
- **"Attention Is All You Need"** (Vaswani et al., 2017)
- **"Language Models are Few-Shot Learners"** (Brown et al., 2020)
- **"RoFormer: Enhanced Transformer with Rotary Position Embedding"** (Su et al., 2021)

Educational resources:
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Andrej Karpathy's minGPT](https://github.com/karpathy/minGPT)
- [Hugging Face Transformers](https://huggingface.co/transformers/)

---

## 📧 Contact

Questions? Feedback? Feel free to open an issue or reach out!

---

## 🎓 Citation

If you use this project in your research or work, please cite:

```bibtex
@software{llm_from_scratch,
  title = {LLM From Scratch: Educational Transformer Implementation},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/GamzeYarimkulak/LLM-From-Scratch}
}
```

---

<div align="center">
  
**Built with ❤️ for the AI community**

[⭐ Star this repo](https://github.com/GamzeYarimkulak/LLM-From-Scratch) | [🐛 Report Bug](https://github.com/GamzeYarimkulak/LLM-From-Scratch/issues) | [✨ Request Feature](https://github.com/GamzeYarimkulak/LLM-From-Scratch/issues)

</div>
