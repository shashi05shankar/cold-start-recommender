"""Cohort evaluation: hybrid vs collaborative-only on warm, cold-item and cold-user users."""

from __future__ import annotations

import numpy as np
import pandas as pd

from coldstart_rec.data.splits import Splits, positives_by_user
from coldstart_rec.eval.metrics import ndcg_at_k, recall_at_k
from coldstart_rec.models.hybrid import Mode, Recommender


def evaluate_cohort(
    recommender: Recommender,
    test: pd.DataFrame,
    candidate_item_ids: np.ndarray,
    *,
    mode: Mode,
    k: int = 10,
    exclude_by_user: dict[int, set[int]] | None = None,
) -> dict[str, float]:
    """Mean Recall@K and NDCG@K over users with at least one relevant item."""
    truth = positives_by_user(test)
    recalls: list[float] = []
    ndcgs: list[float] = []

    for user_id, relevant in truth.items():
        exclude = (exclude_by_user or {}).get(user_id)
        ranked, _ = recommender.recommend(
            user_id, candidate_item_ids, k=k, mode=mode, exclude=exclude
        )
        recalls.append(recall_at_k(ranked, relevant, k))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))

    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else float("nan"),
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else float("nan"),
        "n_users_evaluated": len(recalls),
    }


def evaluate_all(recommender: Recommender, splits: Splits, *, k: int = 10) -> dict:
    """Run every cohort under both policies and return a nested metrics dict."""
    seen_in_train = {
        int(uid): set(group.to_numpy())
        for uid, group in splits.train.groupby("user_id")["item_id"]
    }

    cohorts = {
        "warm": (splits.warm_test, splits.warm_item_ids, seen_in_train),
        "cold_item": (splits.cold_item_test, splits.cold_item_ids, None),
        "cold_user": (splits.cold_user_test, splits.warm_item_ids, None),
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, (test, candidates, exclude) in cohorts.items():
        results[name] = {
            mode: evaluate_cohort(
                recommender, test, candidates, mode=mode, k=k, exclude_by_user=exclude
            )
            for mode in ("collaborative", "hybrid")
        }
    return results
