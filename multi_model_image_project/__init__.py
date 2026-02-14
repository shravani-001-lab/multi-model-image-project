"""Core package for CLIP-based multimodal image-text retrieval."""

from .clip_engine import CLIPEmbedder
from .indexing import RetrievalIndex
from .retrieval import cosine_similarity, top_k_indices

__all__ = ["CLIPEmbedder", "RetrievalIndex", "cosine_similarity", "top_k_indices"]
