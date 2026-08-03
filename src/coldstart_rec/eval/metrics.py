"""Top-K ranking metrics."""

from __future__ import annotations

import numpy as np


def recall_at_k(ranked_items: np.ndarray, relevant: set[int], k: int) -> float:
    """Fraction of a user's relevant items that appear in the top K."""
    if not relevant:
        return float("nan")
    hits = sum(1 for item in ranked_items[:k] if item in relevant)
    return hits / min(len(relevant), k)


def ndcg_at_k(ranked_items: np.ndarray, relevant: set[int], k: int) -> float:
    """Binary-gain NDCG: rewards putting relevant items nearer the top."""
    if not relevant:
        return float("nan")
    gains = np.array([1.0 if item in relevant else 0.0 for item in ranked_items[:k]])
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float(gains @ discounts)
    ideal_hits = min(len(relevant), k)
    idcg = float(discounts[:ideal_hits].sum())
    return dcg / idcg if idcg > 0 else 0.0


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the K highest scores, in descending score order."""
    k = min(k, len(scores))
    partial = np.argpartition(-scores, k - 1)[:k]
    return partial[np.argsort(-scores[partial])]
