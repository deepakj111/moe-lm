"""DDP-enabled training loop for MoE-LM with mixed precision and checkpoint resumability."""

import argparse
from contextlib import nullcontext
import dataclasses
import math
import time
from typing import Any

import matplotlib.pyplot as plt
import safetensors.torch
import torch
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from moe_lm.config import TrainConfig
from moe_lm.dataset import MemmapTokenDataset
from moe_lm.model import GPT, GPTConfig
from moe_lm.tokenizer import BPETokenizer
from moe_lm.utils import get_project_root, setup_ddp, setup_logging

logger = setup_logging(__name__)


def parse_args_into_config(config: TrainConfig) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train MoE-LM")

    for field in dataclasses.fields(config):
        arg_name = f"--{field.name}"
        if field.type is bool:
            group = parser.add_mutually_exclusive_group()
            group.add_argument(
                arg_name,
                action="store_true",
                default=field.default,
                help=f"Enable {field.name}",
            )
            group.add_argument(
                f"--no-{field.name}",
                dest=field.name,
                action="store_false",
                help=f"Disable {field.name}",
            )
        else:
            parser.add_argument(
                arg_name,
                type=field.type,  # type: ignore[arg-type]
                default=field.default,
                help=f"{field.name} (default: {field.default})",
            )

    args = parser.parse_args()
    for field in dataclasses.fields(config):
        setattr(config, field.name, getattr(args, field.name))

    return config


def get_batch(
    loader_iter: Any,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    ddp: bool,
    sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor, Any, int]:
    try:
        x, y = next(loader_iter)
    except StopIteration:
        epoch += 1
        if ddp and sampler is not None:
            sampler.set_epoch(epoch)
        loader_iter = iter(loader)
        x, y = next(loader_iter)
    return x, y, loader_iter, epoch


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    eval_iters: int,
    device: str,
    ctx: Any,
    ddp: bool,
    train_sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None,
    val_sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()

    for split, loader, sampler in [
        ("train", train_loader, train_sampler),
        ("val", val_loader, val_sampler),
    ]:
        epoch = 0
        loader_iter = iter(loader)
        losses = torch.zeros(eval_iters)
        aux_losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y, loader_iter, epoch = get_batch(
                loader_iter, loader, ddp, sampler, epoch
            )
            x, y = x.to(device), y.to(device)
            with ctx:
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            losses[k] = loss.item()
            aux_losses[k] = model.last_aux_loss or 0.0
        out[split] = losses.mean().item()
        out[f"{split}_aux"] = aux_losses.mean().item()
    model.train()
    return out


def get_lr(it: int, train_config: TrainConfig) -> float:
    if it < train_config.warmup_iters:
        return train_config.learning_rate * it / max(1, train_config.warmup_iters)
    if it > train_config.max_iters:
        return train_config.min_lr
    decay_ratio = (it - train_config.warmup_iters) / max(
        1, train_config.max_iters - train_config.warmup_iters
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return train_config.min_lr + coeff * (
        train_config.learning_rate - train_config.min_lr
    )


def main() -> None:
    train_config = parse_args_into_config(TrainConfig())
    if train_config.max_iters <= 0:
        raise ValueError(f"max_iters ({train_config.max_iters}) must be positive")
    if train_config.eval_interval <= 0:
        raise ValueError(
            f"eval_interval ({train_config.eval_interval}) must be positive"
        )
    if train_config.gradient_accumulation_steps <= 0:
        raise ValueError(
            f"gradient_accumulation_steps ({train_config.gradient_accumulation_steps}) must be positive"
        )

    ddp_info = setup_ddp()
    ddp: bool = ddp_info["ddp"]
    device: str = ddp_info["device"]
    master_process: bool = ddp_info["master_process"]
    ddp_rank: int = ddp_info["ddp_rank"]
    ddp_local_rank: int = ddp_info["ddp_local_rank"]
    ddp_world_size: int = ddp_info["ddp_world_size"]

    torch.set_float32_matmul_precision("high")

    if device.startswith("cuda"):
        dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    else:
        dtype = "float32"

    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype]
    ctx: Any = (
        nullcontext()
        if device == "cpu"
        else torch.autocast(device_type=device.split(":")[0], dtype=ptdtype)
    )

    if master_process:
        logger.info(f"Using device: {device}, dtype: {dtype}, DDP: {ddp}")

    data_dir = get_project_root() / "data"
    train_data_path = data_dir / "train.bin"
    val_data_path = data_dir / "val.bin"

    if not train_data_path.exists() or not val_data_path.exists():
        if master_process:
            logger.error("Data not found. Run scripts/prepare_data.py first.")
        if ddp:
            destroy_process_group()
        return

    wandb_run = None
    if master_process and train_config.wandb_log:
        import wandb

        wandb_run = wandb.init(
            project=train_config.wandb_project, config=train_config.__dict__
        )

    train_dataset = MemmapTokenDataset(str(train_data_path), train_config.block_size)
    val_dataset = MemmapTokenDataset(str(val_data_path), train_config.block_size)
    tokenizer = BPETokenizer(train_config.encoding_name)

    train_sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = None
    val_sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = None
    if ddp:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=ddp_world_size, rank=ddp_rank, shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=ddp_world_size, rank=ddp_rank, shuffle=False
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        sampler=val_sampler,
        pin_memory=False,
    )

    model_config = GPTConfig(
        block_size=train_config.block_size,
        vocab_size=tokenizer.padded_vocab_size(),
        n_layer=train_config.n_layer,
        n_head=train_config.n_head,
        n_kv_head=train_config.n_kv_head,
        n_embd=train_config.n_embd,
        dropout=train_config.dropout,
        n_experts=train_config.n_experts,
        num_experts_per_tok=train_config.num_experts_per_tok,
        aux_loss_coef=train_config.aux_loss_coef,
    )
    model: torch.nn.Module = GPT(model_config).to(device)

    if ddp:
        if device == "cpu":
            model = DDP(model)
        else:
            model = DDP(model, device_ids=[ddp_local_rank % torch.cuda.device_count()])

    raw_model: GPT = model.module if isinstance(model, DDP) else model  # type: ignore[assignment]

    optimizer = raw_model.configure_optimizers(
        weight_decay=train_config.weight_decay,
        learning_rate=train_config.learning_rate,
        betas=(0.9, 0.95),
        device_type=device.split(":")[0],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == "float16"))

    if master_process:
        total_params, active_params = raw_model.count_parameters()
        logger.info(
            f"Parameters: {total_params:,} total, {active_params:,} active per token"
        )
        start_time = time.time()
        history_iters: list[int] = []
        history_train_loss: list[float] = []
        history_val_loss: list[float] = []
        sample_outputs: list[tuple[int, str]] = []

    train_iter = iter(train_loader)
    best_val_loss = float("inf")
    start_step = 0
    epoch = 0
    out_dir = get_project_root() / "out"
    if master_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    model_ckpt_path = out_dir / "model.safetensors"
    meta_ckpt_path = out_dir / "ckpt_meta.pt"

    if train_config.resume and model_ckpt_path.exists() and meta_ckpt_path.exists():
        if master_process:
            logger.info(
                f"Resuming from checkpoint {model_ckpt_path} and {meta_ckpt_path}"
            )
        safetensors.torch.load_model(raw_model, str(model_ckpt_path))
        torch.serialization.add_safe_globals([GPTConfig])
        # Keep metadata (including CPU/CUDA RNG state ByteTensors) on CPU.
        meta = torch.load(meta_ckpt_path, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(meta["optimizer"])
        if "scaler" in meta and scaler.is_enabled():
            scaler.load_state_dict(meta["scaler"])
        start_step = meta["iter_num"] + 1
        best_val_loss = meta.get("best_val_loss", best_val_loss)
        if "rng_state" in meta:
            torch.set_rng_state(meta["rng_state"])
        if "cuda_rng_state" in meta and device.startswith("cuda"):
            torch.cuda.set_rng_state(meta["cuda_rng_state"])
        if master_process:
            logger.info(f"Resumed from step {start_step - 1}")
    elif train_config.resume and master_process:
        logger.warning(
            f"--resume set, but checkpoint files were not found in {out_dir}; starting from scratch."
        )

    for step in range(start_step, train_config.max_iters):
        lr = get_lr(step, train_config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if step % train_config.eval_interval == 0 or step == train_config.max_iters - 1:
            losses = estimate_loss(
                raw_model,
                train_loader,
                val_loader,
                train_config.eval_iters,
                device,
                ctx,
                ddp,
                train_sampler,
                val_sampler,
            )
            if master_process:
                logger.info(
                    f"Step {step}: train {losses['train']:.4f} (aux {losses['train_aux']:.3f}), "
                    f"val {losses['val']:.4f} (aux {losses['val_aux']:.3f}), lr {lr:.4e}"
                )
                history_iters.append(step)
                history_train_loss.append(losses["train"])
                history_val_loss.append(losses["val"])

                raw_model.eval()
                start_ids = tokenizer.encode(train_config.eval_generate_prompt)
                x_gen = torch.tensor(start_ids, dtype=torch.long, device=device)[
                    None, ...
                ]
                with torch.no_grad():
                    with ctx:
                        y_gen = raw_model.generate(
                            x_gen,
                            train_config.eval_generate_tokens,
                            temperature=0.8,
                            top_k=200,
                        )
                sample_text = tokenizer.decode(y_gen[0].tolist())
                logger.info(f"Sample:\n{sample_text}\n{'-' * 40}")
                sample_outputs.append((step, sample_text))
                raw_model.train()

                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "iter": step,
                            "train/loss": losses["train"],
                            "train/aux_loss": losses["train_aux"],
                            "val/loss": losses["val"],
                            "val/aux_loss": losses["val_aux"],
                            "lr": lr,
                        }
                    )

                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    safetensors.torch.save_model(raw_model, str(model_ckpt_path))
                    meta = {
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "config": model_config,
                        "iter_num": step,
                        "best_val_loss": best_val_loss,
                        "encoding_name": train_config.encoding_name,
                        "rng_state": torch.get_rng_state(),
                    }
                    if device.startswith("cuda"):
                        meta["cuda_rng_state"] = torch.cuda.get_rng_state()
                    torch.save(meta, str(meta_ckpt_path))
                    logger.info(
                        f"Saved best checkpoint (val {best_val_loss:.4f}) to {model_ckpt_path}"
                    )

        optimizer.zero_grad(set_to_none=True)

        for micro_step in range(train_config.gradient_accumulation_steps):
            x, y, train_iter, epoch = get_batch(
                train_iter, train_loader, ddp, train_sampler, epoch
            )
            x, y = x.to(device), y.to(device)

            is_last_micro_step = (
                micro_step == train_config.gradient_accumulation_steps - 1
            )
            ctx_sync = (
                model.no_sync()  # type: ignore[operator]
                if isinstance(model, DDP) and not is_last_micro_step
                else nullcontext()
            )

            with ctx_sync:
                with ctx:
                    _, loss, _ = model(x, targets=y)
                    assert loss is not None
                    loss = loss / train_config.gradient_accumulation_steps
                scaler.scale(loss).backward()

        if train_config.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

        scaler.step(optimizer)
        scaler.update()

    if master_process:
        elapsed = time.time() - start_time
        logger.info(f"Training finished in {elapsed:.1f}s.")

        plt.switch_backend("Agg")
        plt.figure(figsize=(10, 6))
        plt.plot(history_iters, history_train_loss, label="Train Loss")
        plt.plot(history_iters, history_val_loss, label="Val Loss")
        plt.xlabel("Iterations")
        plt.ylabel("Loss")
        plt.title("MoE-LM Training and Validation Loss")
        plt.legend()
        plt.grid(True)
        plt.savefig(str(out_dir / "loss_curve.png"))
        plt.close()

        total_params, active_params = raw_model.count_parameters()
        final_train_loss = (
            f"{history_train_loss[-1]:.4f}" if history_train_loss else "N/A"
        )
        final_val_loss = f"{history_val_loss[-1]:.4f}" if history_val_loss else "N/A"

        report_md = f"""# Training Report

## Architecture
- **Block Size:** {model_config.block_size}
- **Vocab Size (padded):** {model_config.vocab_size:,}
- **Layers:** {model_config.n_layer}
- **Query Heads / KV Heads:** {model_config.n_head} / {model_config.n_kv_head}
- **Embedding Dim:** {model_config.n_embd}
- **Experts (Total / Active per Token):** {model_config.n_experts} / {model_config.num_experts_per_tok}
- **Aux Load-Balancing Coef:** {model_config.aux_loss_coef}

## Parameters
- **Total Parameters:** {total_params:,}
- **Active Parameters / Token:** {active_params:,}

## Training Summary
- **Iterations:** {train_config.max_iters}
- **Elapsed Time:** {elapsed:.2f}s ({elapsed / 60:.2f} min)
- **Final Train Loss:** {final_train_loss}
- **Final Val Loss:** {final_val_loss}
- **Best Val Loss:** {best_val_loss:.4f}

## Loss Curve
![Loss Curve](./loss_curve.png)

## Evaluation Samples
"""
        for step_num, text in sample_outputs:
            report_md += f"\n### Step {step_num}\n```text\n{text}\n```\n"

        report_path = out_dir / "training_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        logger.info(f"Saved training report to {report_path}")

        if wandb_run is not None:
            wandb_run.finish()

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
