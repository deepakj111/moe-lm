"""Sparse Mixture-of-Experts causal language model (RoPE, GQA, SwiGLU, KV-cache)."""

from collections.abc import Iterator
from dataclasses import dataclass
import inspect
import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50304  # gpt2 vocab (50257) padded to a multiple of 64
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 256
    dropout: float = 0.0
    bias: bool = False
    n_experts: int = 8
    num_experts_per_tok: int = 2
    aux_loss_coef: float = 0.01

    def __post_init__(self) -> None:
        for name in (
            "block_size",
            "vocab_size",
            "n_layer",
            "n_head",
            "n_kv_head",
            "n_embd",
            "n_experts",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} ({getattr(self, name)}) must be positive")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout ({self.dropout}) must be in [0.0, 1.0)")
        if self.aux_loss_coef < 0.0:
            raise ValueError(
                f"aux_loss_coef ({self.aux_loss_coef}) must be non-negative"
            )
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        head_dim = self.n_embd // self.n_head
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if not (1 <= self.num_experts_per_tok <= self.n_experts):
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.n_experts}]"
            )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute variance in fp32 to prevent underflow under bf16/fp16 autocast.
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class FeedForward(nn.Module):
    """SwiGLU feed-forward block with 8/3 expansion aligned to 256 for tensor cores."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden_dim = int(8 * config.n_embd / 3)
        hidden_dim = 256 * ((hidden_dim + 255) // 256)

        self.w1 = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.w2 = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.w3 = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Router(nn.Module):
    """Top-k token router with Switch-style load-balancing auxiliary loss."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_experts = config.n_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.gate = nn.Linear(config.n_embd, config.n_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.gate(x)
        # Softmax in fp32 keeps routing probabilities and aux loss well-conditioned.
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights, selected_experts = torch.topk(probs, self.num_experts_per_tok, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).type_as(x)

        # Load-balancing loss: n_experts * sum_i (f_i * P_i), minimized at uniform routing (=1.0).
        probs_flat = probs.view(-1, self.n_experts)
        selected_flat = selected_experts.view(-1, self.num_experts_per_tok)
        one_hot = F.one_hot(selected_flat, num_classes=self.n_experts).float()
        expert_fraction = one_hot.mean(dim=(0, 1))
        mean_router_prob = probs_flat.mean(dim=0)
        aux_loss = self.n_experts * torch.sum(expert_fraction * mean_router_prob)

        return weights, selected_experts, aux_loss


class SparseMoE(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.router = Router(config)
        self.experts = nn.ModuleList(
            [FeedForward(config) for _ in range(config.n_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        x_flat = x.view(-1, C)

        weights, selected_experts, aux_loss = self.router(x)
        weights_flat = weights.view(-1, weights.shape[-1])
        selected_experts_flat = selected_experts.view(-1, selected_experts.shape[-1])

        out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            token_idx, top_k_idx = torch.where(selected_experts_flat == i)
            if token_idx.numel() == 0:
                if self.training:
                    # Keep unused expert parameters in the autograd graph for DDP reducer sync.
                    zero_dep = sum(
                        (p.sum() for p in expert.parameters()),
                        torch.zeros((), device=out.device, dtype=torch.float32),
                    )
                    out = out + (0.0 * zero_dep).to(out.dtype)
                continue

            expert_out = expert(x_flat[token_idx])
            expert_weight = weights_flat[token_idx, top_k_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, (expert_out * expert_weight).to(out.dtype))

        return out.view(B, T, C), aux_loss


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class CausalSelfAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE, SDPA, and optional KV caching."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = config.n_embd // config.n_head

        self.wq = nn.Linear(
            config.n_embd, config.n_head * self.head_dim, bias=config.bias
        )
        self.wk = nn.Linear(
            config.n_embd, config.n_kv_head * self.head_dim, bias=config.bias
        )
        self.wv = nn.Linear(
            config.n_embd, config.n_kv_head * self.head_dim, bias=config.bias
        )
        self.wo = nn.Linear(
            config.n_head * self.head_dim, config.n_embd, bias=config.bias
        )

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.max_seq_len = config.block_size

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        if start_pos > 0 and kv_cache is None:
            raise ValueError("kv_cache must be provided when start_pos > 0")

        xq = self.wq(x).view(B, T, self.n_head, self.head_dim)
        xk = self.wk(x).view(B, T, self.n_kv_head, self.head_dim)
        xv = self.wv(x).view(B, T, self.n_kv_head, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        new_kv_cache = None
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            cache_k[:B, start_pos : start_pos + T] = xk
            cache_v[:B, start_pos : start_pos + T] = xv
            xk = cache_k[:B, : start_pos + T]
            xv = cache_v[:B, : start_pos + T]
            new_kv_cache = (cache_k, cache_v)

        if self.n_kv_head < self.n_head:
            xk = xk.repeat_interleave(self.n_rep, dim=2)
            xv = xv.repeat_interleave(self.n_rep, dim=2)

        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # PyTorch SDPA is_causal=True aligns masks to the top-left corner, which is
        # incorrect when T > 1 and keys include prior cached prefix (start_pos > 0).
        attn_mask: torch.Tensor | None = None
        is_causal = T > 1 and start_pos == 0
        if T > 1 and start_pos > 0:
            total_len = xk.size(2)
            q_pos = torch.arange(start_pos, start_pos + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos

        y = F.scaled_dot_product_attention(
            xq,
            xk,
            xv,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=is_causal,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.wo(y)), new_kv_cache


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.n_embd)
        self.mlp = SparseMoE(config)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor]:
        attn_out, new_kv_cache = self.attn(
            self.norm1(x), freqs_cis, start_pos, kv_cache
        )
        x = x + attn_out
        mlp_out, aux_loss = self.mlp(self.norm2(x))
        x = x + mlp_out
        return x, new_kv_cache, aux_loss


class GPT(nn.Module):
    freqs_cis: torch.Tensor

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.last_ce_loss: float | None = None
        self.last_aux_loss: float | None = None

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Tie embedding and output projection weights; safetensors handles shared storage via save_model/load_model.
        self.tok_emb.weight = self.lm_head.weight

        head_dim = config.n_embd // config.n_head
        freqs_cis = precompute_freqs_cis(head_dim, config.block_size)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        self.apply(self._init_weights)

        # Scale residual output projections to keep activation variance constant across depth.
        for pn, p in self.named_parameters():
            if pn.endswith("wo.weight") or pn.endswith("w2.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> tuple[int, int]:
        """Return (total_unique_params, active_params_per_token)."""
        total = sum(p.numel() for p in self.parameters())
        inactive_experts = self.config.n_experts - self.config.num_experts_per_tok
        first_block = cast(Block, self.blocks[0])
        expert_params = sum(p.numel() for p in first_block.mlp.experts[0].parameters())
        active = total - len(self.blocks) * inactive_experts * expert_params
        return total, active

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        start_pos: int = 0,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        list[tuple[torch.Tensor, torch.Tensor]] | None,
    ]:
        _, T = idx.shape
        if start_pos + T > self.config.block_size:
            raise ValueError(
                f"Sequence end ({start_pos + T}) exceeds block_size ({self.config.block_size})"
            )

        x = self.dropout(self.tok_emb(idx))
        freqs_cis = self.freqs_cis[start_pos : start_pos + T]
        new_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = (
            [] if kv_caches is not None else None
        )

        aux_losses: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            block_kv_cache = kv_caches[i] if kv_caches is not None else None
            x, new_block_cache, aux_loss = block(
                x, freqs_cis, start_pos, block_kv_cache
            )
            aux_losses.append(aux_loss)
            if new_kv_caches is not None and new_block_cache is not None:
                new_kv_caches.append(new_block_cache)

        x = self.norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            mean_aux_loss = torch.stack(aux_losses).mean()
            loss = ce_loss + self.config.aux_loss_coef * mean_aux_loss
            self.last_ce_loss = float(ce_loss.detach().item())
            self.last_aux_loss = float(mean_aux_loss.detach().item())
        else:
            # Project only the final token during autoregressive decoding.
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss, new_kv_caches

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}

        # Apply weight decay only to >=2D tensors (matrices/embeddings), excluding 1D norm scales and biases.
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        return torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, fused=use_fused
        )

    def _init_kv_caches(
        self, batch_size: int, device: torch.device
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        head_dim = self.config.n_embd // self.config.n_head
        kv_caches = []
        for _ in self.blocks:
            cache_k = torch.zeros(
                (batch_size, self.config.block_size, self.config.n_kv_head, head_dim),
                dtype=self.tok_emb.weight.dtype,
                device=device,
            )
            cache_v = torch.zeros_like(cache_k)
            kv_caches.append((cache_k, cache_v))
        return kv_caches

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: int | None,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        last_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            return torch.argmax(last_logits, dim=-1, keepdim=True)

        scaled = last_logits / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
            scaled = scaled.masked_fill(scaled < v[:, [-1]], -float("inf"))
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)

    @torch.no_grad()
    def stream_generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """Yield one newly sampled (B, 1) token tensor per step using KV caching."""
        if idx.size(1) == 0:
            raise ValueError("Prompt must contain at least one token.")
        if max_new_tokens <= 0:
            return

        if idx.size(1) > self.config.block_size:
            idx = idx[:, -self.config.block_size :]

        B, T = idx.shape
        kv_caches = self._init_kv_caches(B, idx.device)

        logits, _, kv_caches = self(idx, start_pos=0, kv_caches=kv_caches)
        idx_next = self._sample_next_token(logits, temperature, top_k, generator)
        yield idx_next

        start_pos = T
        for _ in range(1, max_new_tokens):
            if start_pos >= self.config.block_size:
                break
            logits, _, kv_caches = self(
                idx_next, start_pos=start_pos, kv_caches=kv_caches
            )
            idx_next = self._sample_next_token(logits, temperature, top_k, generator)
            yield idx_next
            start_pos += 1

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressively complete idx up to max_new_tokens steps."""
        generated_ids = list(
            self.stream_generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
        )
        if not generated_ids:
            return idx
        return torch.cat([idx, *generated_ids], dim=1)
