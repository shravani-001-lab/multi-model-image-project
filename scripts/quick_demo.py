from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multi_model_image_project.clip_engine import CLIPEmbedder
from multi_model_image_project.indexing import RetrievalIndex
from multi_model_image_project.retrieval import cosine_similarity, top_k_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick visual demo for text-to-image retrieval")
    parser.add_argument("--index", default="index", help="Index directory")
    parser.add_argument("--query", required=True, help="Text query")
    parser.add_argument("--top-k", type=int, default=6, help="Top-k images")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32", help="HuggingFace model id")
    parser.add_argument("--save", default="demo_result.png", help="Output image file")
    args = parser.parse_args()

    index = RetrievalIndex.load(args.index)
    embedder = CLIPEmbedder(model_name=args.model)

    query = embedder.encode_texts([args.query])[0]
    scores = cosine_similarity(query, index.image_embeddings)
    best = top_k_indices(scores, k=args.top_k)

    n = len(best)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()

    for i, idx in enumerate(best):
        item = index.image_meta[int(idx)]
        image_path = Path(item["image_path"])
        img = plt.imread(image_path)
        axes[i].imshow(img)
        axes[i].set_title(f"rank={i+1} score={scores[idx]:.3f}")
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Query: {args.query}")
    fig.tight_layout()
    fig.savefig(args.save, dpi=150)
    print(f"Saved ranked result visualization to: {args.save}")


if __name__ == "__main__":
    main()
