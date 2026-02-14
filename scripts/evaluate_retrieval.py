from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multi_model_image_project.indexing import RetrievalIndex
from multi_model_image_project.retrieval import cosine_similarity


def top_k_accuracy_text_to_image(index: RetrievalIndex, k: int) -> float:
    image_ids = [m["sample_id"] for m in index.image_meta]
    image_id_to_pos = {sid: i for i, sid in enumerate(image_ids)}

    correct = 0
    total = 0
    for text_idx, tmeta in enumerate(index.text_meta):
        query = index.text_embeddings[text_idx]
        scores = cosine_similarity(query, index.image_embeddings)
        top = np.argsort(scores)[::-1][:k]
        gt_pos = image_id_to_pos[tmeta["sample_id"]]
        correct += int(gt_pos in top)
        total += 1
    return correct / total if total else 0.0


def top_k_accuracy_image_to_text(index: RetrievalIndex, k: int) -> float:
    text_positions = defaultdict(list)
    for i, tmeta in enumerate(index.text_meta):
        text_positions[tmeta["sample_id"]].append(i)

    correct = 0
    total = 0
    for img_idx, imeta in enumerate(index.image_meta):
        query = index.image_embeddings[img_idx]
        scores = cosine_similarity(query, index.text_embeddings)
        top = set(np.argsort(scores)[::-1][:k].tolist())
        gt = set(text_positions[imeta["sample_id"]])
        correct += int(bool(top & gt))
        total += 1
    return correct / total if total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CLIP retrieval index")
    parser.add_argument("--index", default="index", help="Index directory")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10], help="Top-k list")
    args = parser.parse_args()

    index = RetrievalIndex.load(args.index)

    print("Top-k accuracy")
    for k in args.k:
        t2i = top_k_accuracy_text_to_image(index, k)
        i2t = top_k_accuracy_image_to_text(index, k)
        print(f"k={k}: text->image={t2i:.4f}, image->text={i2t:.4f}")


if __name__ == "__main__":
    main()
