"""Unit tests for MoE-LM architecture components and KV-cached inference."""

from pathlib import Path

import pytest
import safetensors.torch
import torch

from moe_lm.model import (
    GPT,
    Block,
    CausalSelfAttention,
    FeedForward,
    GPTConfig,
    RMSNorm,
    SparseMoE,
    apply_rotary_emb,
    precompute_freqs_cis,
)
from moe_lm.utils import load_checkpoint


def test_gpt_config_validation():
    config = GPTConfig()
    assert config.vocab_size == 50304
    assert config.n_layer == 4
    assert config.bias is False

    with pytest.raises(ValueError, match="divisible by n_head"):
        GPTConfig(n_embd=100, n_head=6)

    with pytest.raises(ValueError, match="num_experts_per_tok"):
        GPTConfig(n_experts=4, num_experts_per_tok=5)

    with pytest.raises(ValueError, match="must be positive"):
        GPTConfig(block_size=0)

    with pytest.raises(ValueError, match="dropout"):
        GPTConfig(dropout=1.0)

    with pytest.raises(ValueError, match="aux_loss_coef"):
        GPTConfig(aux_loss_coef=-0.1)


def test_rmsnorm():
    torch.manual_seed(42)
    norm = RMSNorm(128)
    x = torch.randn(2, 32, 128)
    out = norm(x)

    assert out.shape == x.shape
    rms = torch.sqrt(out.pow(2).mean(-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


def test_feedforward():
    torch.manual_seed(42)
    config = GPTConfig(n_embd=128, dropout=0.0, bias=False)
    ffn = FeedForward(config)
    x = torch.randn(2, 32, config.n_embd)
    assert ffn(x).shape == x.shape


def test_sparse_moe_aux_loss_and_grad():
    torch.manual_seed(42)
    config = GPTConfig(
        n_embd=64, n_head=4, n_kv_head=2, n_experts=4, num_experts_per_tok=2
    )
    moe = SparseMoE(config)
    x = torch.randn(2, 16, config.n_embd, requires_grad=True)
    out, aux_loss = moe(x)

    assert out.shape == x.shape
    assert aux_loss.ndim == 0
    assert aux_loss.item() >= 1.0 - 1e-4

    (out.sum() + aux_loss).backward()
    assert moe.router.gate.weight.grad is not None
    assert x.grad is not None


def test_sparse_moe_unused_experts_receive_zero_grad():
    torch.manual_seed(0)
    config = GPTConfig(
        n_embd=32, n_head=2, n_kv_head=1, n_experts=8, num_experts_per_tok=1
    )
    moe = SparseMoE(config)
    moe.train()
    # Single token selects 1 of 8 experts; the remaining 7 must still get zero grads for DDP.
    x = torch.randn(1, 1, config.n_embd, requires_grad=True)
    out, aux_loss = moe(x)
    (out.sum() + aux_loss).backward()
    for expert in moe.experts:
        for param in expert.parameters():
            assert param.grad is not None


def test_rope():
    dim = 64
    seq_len = 64
    freqs_cis = precompute_freqs_cis(dim, seq_len)
    assert freqs_cis.shape == (seq_len, dim // 2)

    xq = torch.randn(2, seq_len, 4, dim)
    xk = torch.randn(2, seq_len, 2, dim)
    xq_out, xk_out = apply_rotary_emb(xq, xk, freqs_cis)
    assert xq_out.shape == xq.shape
    assert xk_out.shape == xk.shape


def test_causal_self_attention_and_chunked_kv_cache():
    torch.manual_seed(42)
    config = GPTConfig(
        block_size=32, n_embd=64, n_head=4, n_kv_head=2, dropout=0.0, bias=False
    )
    attn = CausalSelfAttention(config)
    attn.eval()

    x = torch.randn(1, 10, config.n_embd)
    freqs_cis = precompute_freqs_cis(config.n_embd // config.n_head, config.block_size)

    full_out, _ = attn(x, freqs_cis[:10])

    # Chunked prefill (6 tokens then 4 tokens) should match uncached full attention.
    cache_k = torch.zeros(1, config.block_size, config.n_kv_head, 16)
    cache_v = torch.zeros_like(cache_k)
    out_p1, cache = attn(
        x[:, :6], freqs_cis[:6], start_pos=0, kv_cache=(cache_k, cache_v)
    )
    out_p2, _ = attn(x[:, 6:], freqs_cis[6:10], start_pos=6, kv_cache=cache)
    chunked_out = torch.cat([out_p1, out_p2], dim=1)

    assert torch.allclose(full_out, chunked_out, atol=1e-5)

    with pytest.raises(ValueError, match="kv_cache must be provided"):
        attn(x[:, :2], freqs_cis[:2], start_pos=2, kv_cache=None)


def test_block():
    torch.manual_seed(42)
    config = GPTConfig(n_embd=64, n_head=4, n_kv_head=2, dropout=0.0, bias=False)
    block = Block(config)
    x = torch.randn(2, 16, config.n_embd)
    freqs_cis = precompute_freqs_cis(config.n_embd // config.n_head, 16)
    out, _, aux_loss = block(x, freqs_cis)
    assert out.shape == x.shape
    assert aux_loss.ndim == 0


def test_gpt_forward_and_param_counts():
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=128,
        block_size=64,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_experts=4,
        num_experts_per_tok=2,
    )
    model = GPT(config)
    assert torch.equal(model.tok_emb.weight, model.lm_head.weight)

    total_params, active_params = model.count_parameters()
    assert total_params > active_params > 0

    idx = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss, _ = model(idx)
    assert logits.shape == (2, 1, config.vocab_size)
    assert loss is None

    targets = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss, _ = model(idx, targets=targets)
    assert logits.shape == (2, 32, config.vocab_size)
    assert loss is not None and loss.item() > 0
    assert model.last_aux_loss is not None and model.last_ce_loss is not None


def test_kv_cache_generation_parity():
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=128,
        block_size=32,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_experts=4,
        num_experts_per_tok=2,
    )
    model = GPT(config)
    model.eval()

    prompt = torch.randint(0, config.vocab_size, (1, 5))
    gen = torch.Generator().manual_seed(123)
    out_batch = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, top_k=10, generator=gen
    )

    gen_stream = torch.Generator().manual_seed(123)
    streamed = list(
        model.stream_generate(
            prompt, max_new_tokens=6, temperature=0.8, top_k=10, generator=gen_stream
        )
    )
    out_stream = torch.cat([prompt, *streamed], dim=1)

    assert out_batch.shape == (1, 11)
    assert torch.equal(out_batch, out_stream)

    # Greedy KV-cached step should match uncached full forward argmax.
    uncached_logits, _, _ = model(out_batch[:, :-1])
    assert torch.equal(
        uncached_logits[:, -1, :].argmax(dim=-1),
        model.generate(out_batch[:, :-1], max_new_tokens=1, temperature=0.0)[:, -1],
    )

    with pytest.raises(ValueError, match="at least one token"):
        model.generate(torch.empty((1, 0), dtype=torch.long), max_new_tokens=1)


def test_checkpoint_roundtrip_preserves_weight_tying(tmp_path: Path):
    config = GPTConfig(
        vocab_size=128,
        block_size=32,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_experts=4,
        num_experts_per_tok=2,
    )
    model = GPT(config)
    safetensors.torch.save_model(model, str(tmp_path / "model.safetensors"))
    torch.save(
        {"config": config, "iter_num": 10, "encoding_name": "gpt2"},
        tmp_path / "ckpt_meta.pt",
    )

    loaded, meta = load_checkpoint("cpu", tmp_path)
    assert loaded.tok_emb.weight is loaded.lm_head.weight
    assert torch.equal(loaded.tok_emb.weight, model.tok_emb.weight)
    assert meta["iter_num"] == 10


def test_configure_optimizers():
    config = GPTConfig(
        vocab_size=128, n_embd=64, n_layer=2, n_head=4, n_kv_head=2, bias=True
    )
    model = GPT(config)
    optimizer = model.configure_optimizers(
        weight_decay=0.1, learning_rate=1e-3, betas=(0.9, 0.95), device_type="cpu"
    )
    assert isinstance(optimizer, torch.optim.AdamW)
    assert len(optimizer.param_groups) == 2
