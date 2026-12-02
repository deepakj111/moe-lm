# MoE-LM

A decoder-only Sparse Mixture-of-Experts (MoE) language model implemented from scratch in PyTorch and trained on machine learning arXiv paper titles and abstracts (`CShorten/ML-ArXiv-Papers`).

## Architecture Overview

- **Attention**: Grouped-Query Attention (GQA) with Rotary Position Embeddings (RoPE) and `F.scaled_dot_product_attention`
- **Feed-Forward**: Sparse MoE (`8` experts, top-`2` routing per token) with SwiGLU (`8/3` hidden expansion aligned to 256) and Switch-style load-balancing auxiliary loss
- **Normalization & Embeddings**: Pre-norm RMSNorm (FP32 variance), bias-free linear projections, weight-tied token embeddings (`gpt2` BPE vocabulary padded to `50,304`)
- **Inference**: Pre-allocated KV cache shared across batch `generate()` and token-streaming `stream_generate()`
- **Training**: PyTorch DDP (`nccl` with `gloo` fallback), `bfloat16`/`float16` autocast, gradient accumulation with `no_sync()`, cosine LR schedule with warmup, and `safetensors` + RNG state resumability
- **Serving**: FastAPI REST + Server-Sent Events (SSE) endpoint with bounded request concurrency, plus a Streamlit interface and Docker image

## Setup

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Data Pipeline

Download ML arXiv titles and abstracts from Hugging Face (`CShorten/ML-ArXiv-Papers`) into `data/arxiv_abstracts.txt`:

```bash
uv run python scripts/download_dataset.py --max-papers 10000
```

Split along document boundaries (`90/10` train/val by default) and serialize token IDs to memory-mapped binary files (`data/train.bin`, `data/val.bin`):

```bash
uv run python scripts/prepare_data.py
```

## Training

Single-device training:

```bash
uv run train
```

Hyperparameters live in `src/moe_lm/config.py` (`TrainConfig`) and are exposed as CLI flags (for example, `uv run train --max_iters 2000 --batch_size 16 --wandb_log`).

Multi-GPU training with `torchrun`:

```bash
uv run torchrun --standalone --nproc_per_node=gpu scripts/train.py
```

When invoked with more local processes than available GPUs, `setup_ddp()` falls back to the CPU `gloo` backend so distributed code paths can be tested locally:

```bash
uv run torchrun --standalone --nproc_per_node=2 scripts/train.py
```

Checkpoints (`out/model.safetensors`, `out/ckpt_meta.pt`), `out/loss_curve.png`, and `out/training_report.md` are written to `out/`.

## Inference & Serving

### CLI

```bash
uv run generate --prompt "Title: Sparse Mixture of Experts for" --max_new_tokens 150
```

### FastAPI Server (REST + SSE)

```bash
uv run serve
```

Streaming generation:

```bash
curl -X POST http://localhost:8000/generate \
     -H "Content-Type: application/json" \
     -d '{"prompt": "Title: Scaling Laws for", "stream": true, "max_new_tokens": 120}'
```

The web client is served at `http://localhost:8000/`.

### Docker

```bash
docker build -t moe-lm .
docker run -p 8000:8000 moe-lm
```

If `out/model.safetensors` is absent at container startup, `scripts/docker-entrypoint.sh` downloads the dataset, prepares `train.bin`/`val.bin`, runs training, and starts `scripts/serve.py`.

## Project Layout

```text
moe-lm/
├── src/moe_lm/
│   ├── config.py          # TrainConfig dataclass
│   ├── dataset.py         # Memory-mapped token window dataset
│   ├── model.py           # GPT, GQA, RoPE, SparseMoE, KV-cached decoding
│   ├── tokenizer.py       # tiktoken BPE wrapper
│   └── utils.py           # DDP setup, checkpointing, logging, seeding
├── scripts/
│   ├── download_dataset.py
│   ├── prepare_data.py
│   ├── train.py
│   ├── generate.py
│   ├── serve.py
│   └── upload_to_hf.py
├── static/                # Static web UI for FastAPI server
├── tests/                 # Unit tests for model, tokenizer, and dataset
├── streamlit_app.py
└── ARCHITECTURE.md
```

## Checks & Tests

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/ scripts/
uv run pytest
```

## Scope & Limitations

- **Base causal LM only**: Trained solely on next-token prediction over raw arXiv titles and abstracts without SFT or RLHF; prompts are completed as scientific abstracts rather than answered as instructions.
- **Scale**: Designed for single-node / consumer-GPU experimentation. Outputs capture domain phrasing and abstract structure rather than factual accuracy.

Further design rationale is documented in [ARCHITECTURE.md](ARCHITECTURE.md).
