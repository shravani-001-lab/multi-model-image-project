from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multi_model_image_project.clip_engine import CLIPEmbedder
from multi_model_image_project.indexing import RetrievalIndex
from multi_model_image_project.retrieval import cosine_similarity, top_k_indices


def print_text_to_image(index: RetrievalIndex, embedder: CLIPEmbedder, query: str, top_k: int) -> None:
    q = embedder.encode_texts([query])[0]
    scores = cosine_similarity(q, index.image_embeddings)
    top_idx = top_k_indices(scores, k=top_k)

    print(f"\nText query: {query}")
    for rank, i in enumerate(top_idx, start=1):
        item = index.image_meta[int(i)]
        print(f"{rank}. score={scores[i]:.4f} image={item['image_path']}")


def print_image_to_text(index: RetrievalIndex, embedder: CLIPEmbedder, image_path: str, top_k: int) -> None:
    q = embedder.encode_images([Path(image_path)])[0]
    scores = cosine_similarity(q, index.text_embeddings)
    top_idx = top_k_indices(scores, k=top_k)

    print(f"\nImage query: {image_path}")
    for rank, i in enumerate(top_idx, start=1):
        item = index.text_meta[int(i)]
        print(f"{rank}. score={scores[i]:.4f} text={item['text']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search CLIP retrieval index")
    parser.add_argument("--index", default="index", help="Index directory")
    parser.add_argument("--text-query", help="Run text-to-image query")
    parser.add_argument("--image-query", help="Run image-to-text query")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k results")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32", help="HuggingFace model id")
    args = parser.parse_args()

    if not args.text_query and not args.image_query:
        raise ValueError("Provide at least one of --text-query or --image-query")

    index = RetrievalIndex.load(args.index)
    embedder = CLIPEmbedder(model_name=args.model)

    if args.text_query:
        print_text_to_image(index=index, embedder=embedder, query=args.text_query, top_k=args.top_k)
    if args.image_query:
        print_image_to_text(index=index, embedder=embedder, image_path=args.image_query, top_k=args.top_k)


if __name__ == "__main__":
    main()
