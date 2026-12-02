"""Tokenize the arXiv abstracts corpus into train.bin and val.bin along document boundaries."""

import argparse
from pathlib import Path

import numpy as np

from moe_lm.tokenizer import BPETokenizer
from moe_lm.utils import get_project_root, setup_logging


def split_documents(text: str, val_split: float) -> tuple[str, str]:
    """Split corpus on blank-line document boundaries so abstracts stay intact."""
    docs = [doc.strip() for doc in text.split("\n\n") if doc.strip()]
    if len(docs) < 2:
        split_idx = int(len(text) * (1.0 - val_split))
        return text[:split_idx], text[split_idx:]

    n_val = max(1, int(len(docs) * val_split)) if val_split > 0.0 else 0
    split_idx = len(docs) - n_val
    train_text = "\n\n".join(docs[:split_idx]) + "\n"
    val_text = "\n\n".join(docs[split_idx:]) + "\n" if n_val > 0 else ""
    return train_text, val_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tokenize text corpus into train.bin and val.bin."
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=str(get_project_root() / "data" / "arxiv_abstracts.txt"),
        help="Path to input text corpus",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(get_project_root() / "data"),
        help="Directory to save train.bin and val.bin",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of documents reserved for validation (default: 0.1)",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default="gpt2",
        help="tiktoken encoding name (default: gpt2)",
    )
    args = parser.parse_args()

    logger = setup_logging(__name__)
    input_file = Path(args.input_file)
    output_dir = Path(args.output_dir)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Corpus not found at {input_file}. Run scripts/download_dataset.py first."
        )
    if not (0.0 <= args.val_split < 1.0):
        raise ValueError("--val-split must be in [0.0, 1.0)")

    output_dir.mkdir(parents=True, exist_ok=True)
    text = input_file.read_text(encoding="utf-8")
    train_text, val_text = split_documents(text, args.val_split)

    tokenizer = BPETokenizer(args.encoding)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    logger.info(
        f"Encoded with {args.encoding}: {len(train_ids):,} train tokens, {len(val_ids):,} val tokens"
    )

    train_file = output_dir / "train.bin"
    val_file = output_dir / "val.bin"
    np.array(train_ids, dtype=np.uint32).tofile(train_file)
    np.array(val_ids, dtype=np.uint32).tofile(val_file)
    logger.info(f"Saved {train_file} and {val_file}")


if __name__ == "__main__":
    main()
