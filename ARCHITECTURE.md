# Architecture Notes

`moe-lm` is a decoder-only Transformer configured for small-scale pretraining experiments with Sparse Mixture-of-Experts layers, Grouped-Query Attention, and KV-cached autoregressive inference.

## Model Design

### Tokenization & Vocabulary Padding
`BPETokenizer` wraps `tiktoken`'s `gpt2` BPE encoding (`50,257` tokens) by default. `GPTConfig.vocab_size` pads this to `50,304` (nearest multiple of `64`) to align embedding and `lm_head` matrix dimensions with GPU tensor-core tile sizes. Using a 50k vocabulary instead of a 200k vocabulary keeps embedding parameters proportional to the decoder layers at `n_embd=256`.

### Normalization & Positional Encoding
- **Pre-norm RMSNorm**: Computes inverse root-mean-square scaling in `float32` before casting back to the activation dtype, avoiding variance underflow under `bfloat16`/`float16` autocast. Linear and normalization layers omit additive biases.
- **RoPE**: Applies complex-valued rotary transformations to `Q` and `K` per head, preserving relative token offsets without learned absolute position embeddings.

### Grouped-Query Attention & SDPA
Query heads (`n_head=4`) share fewer key/value heads (`n_kv_head=2`), reducing KV-cache footprint by `2x` during autoregressive decoding. Attention uses `torch.nn.functional.scaled_dot_product_attention`:
- Single-step decoding (`T = 1`) disables causal masking because the query attends to all prior cached keys.
- Initial prefill (`T > 1`, `start_pos = 0`) uses `is_causal=True`.
- Chunked prefill (`T > 1`, `start_pos > 0`) constructs an explicit lower-right causal mask (`k_pos <= q_pos`) because PyTorch's `is_causal=True` aligns masks to the top-left corner when `Q` and `K` lengths differ.

### Sparse Mixture of Experts (SwiGLU + Load Balancing)
Each Transformer block replaces the dense MLP with `SparseMoE` (`8` SwiGLU experts, top-`2` routing):
- **SwiGLU Experts**: Hidden width is `8/3 * n_embd` rounded up to a multiple of `256` (`768` for `n_embd=256`).
- **Router & Auxiliary Loss**: Routing probabilities are computed in `float32`. Alongside the normalized top-`2` gating weights, `Router` computes the Switch-style load-balancing penalty `n_experts * sum_i(f_i * P_i)` (where `f_i` is the fraction of routing assignments to expert `i` and `P_i` is its mean router probability), added to cross-entropy loss with weight `aux_loss_coef` (`0.01`) to prevent expert collapse.

### Initialization & Weight Tying
- Input token embeddings (`tok_emb`) and output logits projection (`lm_head`) share weights.
- Residual output projections (`wo.weight` and expert `w2.weight`) are scaled by `0.02 / sqrt(2 * n_layer)` to stabilize residual stream variance across depth.

## Training & Serving Details

- **Document-Boundary Splitting**: `scripts/prepare_data.py` splits `train.bin` and `val.bin` along `\n\n` paper boundaries rather than raw character offsets so individual abstracts are not truncated across splits.
- **Optimizer**: AdamW (fused on CUDA) with weight decay restricted to `>= 2D` parameter tensors; 1D norm scales are excluded.
- **Gradient Accumulation & DDP**: Micro-batches use `model.no_sync()` on all but the final accumulation step before `clip_grad_norm_` and `optimizer.step()`.
- **Checkpointing**: Model weights are saved with `safetensors` (preserving tied weights), while optimizer state, iteration counter, `best_val_loss`, encoding name, and CPU/CUDA RNG states are saved in `ckpt_meta.pt` for deterministic resumption.
- **Shared Decoding Path**: `GPT.stream_generate()` encapsulates KV-cache allocation and token sampling; `GPT.generate()` and FastAPI's SSE worker both consume this single generator.
