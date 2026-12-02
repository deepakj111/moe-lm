"""Fetch ML arXiv paper titles and abstracts from Hugging Face Hub."""

import argparse
import csv
from pathlib import Path
import re
import sys

from huggingface_hub import hf_hub_download

from moe_lm.utils import get_project_root, setup_logging

DEFAULT_DATASET = "CShorten/ML-ArXiv-Papers"
DEFAULT_FILENAME = "ML-Arxiv-Papers.csv"


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download ML arXiv titles and abstracts to a plain-text corpus."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help="Hugging Face dataset repository ID",
    )
    parser.add_argument(
        "--csv-filename",
        type=str,
        default=DEFAULT_FILENAME,
        help="CSV filename inside the Hugging Face dataset repository",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=10000,
        help="Maximum number of unique papers to extract (0 for all; default: 10000)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(get_project_root() / "data"),
        help="Output directory for corpus text file",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default="arxiv_abstracts.txt",
        help="Output corpus filename",
    )
    args = parser.parse_args()

    logger = setup_logging(__name__)
    data_dir = Path(args.output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_file = data_dir / args.filename

    logger.info(
        f"Downloading {args.dataset}/{args.csv_filename} via Hugging Face Hub..."
    )
    csv_path = hf_hub_download(
        repo_id=args.dataset,
        filename=args.csv_filename,
        repo_type="dataset",
    )

    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    seen_titles: set[str] = set()
    documents: list[str] = []

    with open(csv_path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = _clean_text(row.get("title") or "")
            abstract = _clean_text(row.get("abstract") or "")
            if not title or not abstract:
                continue
            key = title.lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            documents.append(f"Title: {title}\nAbstract: {abstract}")
            if args.max_papers > 0 and len(documents) >= args.max_papers:
                break

    if not documents:
        raise RuntimeError(
            f"No valid papers extracted from {args.dataset}/{args.csv_filename}."
        )

    output_file.write_text("\n\n".join(documents) + "\n", encoding="utf-8")
    size_mb = output_file.stat().st_size / (1024 * 1024)
    logger.info(f"Wrote {len(documents):,} papers ({size_mb:.2f} MiB) to {output_file}")


if __name__ == "__main__":
    main()
