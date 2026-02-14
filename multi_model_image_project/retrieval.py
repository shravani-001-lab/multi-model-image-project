from __future__ import annotations

import numpy as np


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Assumes query and matrix vectors are already L2 normalized."""
    if query.ndim == 1:
        return matrix @ query
    return query @ matrix.T


def top_k_indices(scores: np.ndarray, k: int = 5) -> np.ndarray:
    k = max(1, min(k, scores.shape[-1]))
    idx = np.argpartition(scores, -k)[-k:]
    ordered = idx[np.argsort(scores[idx])[::-1]]
    return ordered
