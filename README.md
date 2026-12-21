# GPT: A Minimal Transformer Language Model in PyTorch

A small, from-scratch **GPT-style transformer language model** written in PyTorch and trained on the **WikiText-2** dataset. The project is a learning exercise in how a transformer language model fits together: token embeddings, stacked self-attention layers, a vocabulary projection head, and a training loop with cross-entropy loss.

> **Status:** educational prototype. The model architecture and training loop are in place. Causal masking, positional encodings and text generation are on the roadmap below.

## Architecture

| Component | Details |
|-----------|---------|
| Tokenizer | Pretrained GPT-2 BPE tokenizer (`transformers`), vocabulary of 50,257 tokens |
| Embedding | `nn.Embedding(vocab_size, 128)` |
| Transformer | 4 × `nn.TransformerEncoderLayer`, 4 attention heads, model width 128 |
| Output head | `nn.Linear(128, vocab_size)`, giving a logit for every token in the vocabulary |

```
text ─► GPT-2 tokenizer ─► token embeddings (128-d) ─► 4 × transformer layers ─► linear head ─► vocabulary logits
```

## Training setup

| Setting | Value |
|---------|-------|
| Dataset | WikiText-2 (`wikitext-2-raw-v1`, train split) via Hugging Face `datasets` |
| Sequence length | 128 tokens (truncated / padded) |
| Batch size | 8 |
| Loss | Cross-entropy over the vocabulary |
| Optimiser | Adam, learning rate 1e-4 |
| Epochs | 2 |

The loss is printed after every batch.

## Tech stack

- Python 3
- [PyTorch](https://pytorch.org/): model, training loop
- [Hugging Face Transformers](https://huggingface.co/docs/transformers): GPT-2 tokenizer
- [Hugging Face Datasets](https://huggingface.co/docs/datasets): WikiText-2 loading

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Keshav1908-ai/GPT.git
cd GPT
```

### 2. Install dependencies

```bash
pip install torch transformers datasets
```

### 3. Run

```bash
python gpt.py
```

The script downloads WikiText-2 and the GPT-2 tokenizer on first run, then trains for two epochs and prints the loss per batch.

## Project structure

```
.
├── gpt.py      # data loading, tokenisation, model definition, training loop
└── README.md
```

## Roadmap

- [ ] Set a padding token for the GPT-2 tokenizer and return the dataset as PyTorch tensors
- [ ] Add a **causal (look-ahead) attention mask** so each token only attends to earlier tokens
- [ ] Shift labels by one position so the model learns **next-token prediction**
- [ ] Add learned **positional embeddings**
- [ ] Use `batch_first=True` in the transformer layers and ignore padding tokens in the loss
- [ ] Add a validation loop and report perplexity
- [ ] Save checkpoints and add a `generate()` function for sampling text
- [ ] GPU support

## References

- Vaswani et al. (2017). *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Merity et al. (2016). *Pointer Sentinel Mixture Models* (WikiText). https://arxiv.org/abs/1609.07843

## Author

**Keshav Tripathi**, [GitHub](https://github.com/Keshav1908-ai)
