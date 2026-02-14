from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multi_model_image_project.indexing import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CLIP embedding index")
    parser.add_argument("--manifest", required=True, help="Path to dataset manifest JSONL")
    parser.add_argument("--output", default="index", help="Output directory for index files")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32", help="HuggingFace model id")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    args = parser.parse_args()

    start = time.time()
    index = build_index(
        manifest_path=args.manifest,
        output_dir=args.output,
        model_name=args.model,
        batch_size=args.batch_size,
    )
    elapsed = time.time() - start

    print(f"Built index in {elapsed:.2f}s")
    print(f"Images indexed: {len(index.image_meta)}")
    print(f"Texts indexed: {len(index.text_meta)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
