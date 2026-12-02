---
language: en
license: mit
tags:
- text-generation
- pytorch
- causal-lm
- moe
datasets:
- CShorten/ML-ArXiv-Papers
---

# MoE-LM

A decoder-only Sparse Mixture-of-Experts (MoE) language model trained from scratch on machine learning arXiv paper titles and abstracts (`CShorten/ML-ArXiv-Papers`).

Source code and training scripts: [github.com/deepakj111/moe-lm](https://github.com/deepakj111/moe-lm)

## Architecture

- **Decoder**: 4 Transformer layers, `n_embd=256`, `block_size=256`
- **Total Parameters**: `32,549,120` (`18,393,344` active per token)
- **Attention**: Grouped-Query Attention (`n_head=4`, `n_kv_head=2`) with RoPE and SDPA
- **FFN**: Sparse MoE (`8` SwiGLU experts, top-`2` routing, Switch load-balancing loss `aux_loss_coef=0.01`)
- **Normalization**: Pre-norm RMSNorm, bias-free projections, weight-tied embeddings
- **Tokenizer**: `tiktoken` `gpt2` BPE (`50,257` tokens, padded to `50,304`)

## Training Results

- **Corpus**: `10,000` unique papers from `CShorten/ML-ArXiv-Papers` (`1,954,154` train tokens / `221,823` val tokens)
- **Schedule**: `500` iterations, `batch_size=8`, `gradient_accumulation_steps=4`, cosine LR (`6e-4` -> `6e-5`, `50`-step warmup), `bfloat16`
- **Final Train Loss**: `4.2839`
- **Best Validation Loss**: `3.7427`

## Loss Curve

![Loss Curve](./loss_curve.png)

## Usage

Install `moe-lm` from [github.com/deepakj111/moe-lm](https://github.com/deepakj111/moe-lm), then load the weights with `safetensors`:

```python
import torch
from safetensors.torch import load_model
from moe_lm.model import GPT, GPTConfig
from moe_lm.tokenizer import BPETokenizer

config = GPTConfig()
model = GPT(config)
load_model(model, "model.safetensors")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

tokenizer = BPETokenizer("gpt2")
idx = torch.tensor(tokenizer.encode("Title: "), dtype=torch.long, device=device)[None, ...]
out = model.generate(idx, max_new_tokens=128, temperature=0.8, top_k=50)
print(tokenizer.decode(out[0].tolist()))
```
