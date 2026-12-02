"""Training and architecture hyperparameter configuration."""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    batch_size: int = 8
    block_size: int = 256
    max_iters: int = 500
    eval_interval: int = 50
    eval_iters: int = 10

    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 50
    grad_clip: float = 1.0
    weight_decay: float = 0.1
    gradient_accumulation_steps: int = 4

    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 256
    dropout: float = 0.0
    n_experts: int = 8
    num_experts_per_tok: int = 2
    aux_loss_coef: float = 0.01

    encoding_name: str = "gpt2"
    wandb_log: bool = False
    wandb_project: str = "moe-lm"
    resume: bool = False

    eval_generate_tokens: int = 64
    eval_generate_prompt: str = "Title: "
