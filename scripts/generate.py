"""CLI inference script for generating text from a trained MoE-LM checkpoint."""

import argparse
from contextlib import nullcontext

import torch

from moe_lm.tokenizer import BPETokenizer
from moe_lm.utils import get_project_root, load_checkpoint, set_seed, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text using MoE-LM.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Title: Sparse Mixture of Experts for",
        help="Prompt prefix",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256, help="Tokens to generate"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8, help="Sampling temperature"
    )
    parser.add_argument(
        "--top_k", type=int, default=50, help="Top-k sampling cutoff (0 disables)"
    )
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    args = parser.parse_args()

    logger = setup_logging(__name__)
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = get_project_root() / "out"

    try:
        model, meta = load_checkpoint(device, out_dir)
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    model.eval()
    encoding_name = meta.get("encoding_name", "gpt2")
    tokenizer = BPETokenizer(encoding_name)

    prompt = args.prompt if args.prompt else "\n"
    start_ids = tokenizer.encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    ctx = (
        torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        if device == "cuda"
        else nullcontext()
    )

    with torch.no_grad():
        with ctx:
            y = model.generate(
                x,
                args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
            )

    prompt_len = min(x.size(1), model.config.block_size)
    continuation = tokenizer.decode(y[0, prompt_len:].tolist())
    print(f"{prompt}{continuation}")


if __name__ == "__main__":
    main()
