"""Cold-start-aware train/test splits.

Three disjoint evaluation cohorts are carved out of MovieLens 100k:

* **warm**       — users and items both seen in training; a per-user temporal
  holdout (the newest interactions) measures ordinary recommendation quality.
* **cold-item**  — a set of items is removed from training *entirely*, so
  matrix factorisation has no latent vector for them at all.
* **cold-user**  — a set of users is removed from training entirely, so their
  only signal at inference time is demographic metadata.

Interactions where a cold user meets a cold item are discarded: neither side
has a collaborative signal, so they measure nothing about the bridge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

POSITIVE_THRESHOLD = 4


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    warm_test: pd.DataFrame
    cold_item_test: pd.DataFrame
    cold_user_test: pd.DataFrame
    warm_user_ids: np.ndarray
    warm_item_ids: np.ndarray
    cold_user_ids: np.ndarray
    cold_item_ids: np.ndarray

    @property
    def user_index(self) -> dict[int, int]:
        return {uid: i for i, uid in enumerate(self.warm_user_ids)}

    @property
    def item_index(self) -> dict[int, int]:
        return {iid: i for i, iid in enumerate(self.warm_item_ids)}

    def summary(self) -> dict[str, int]:
        return {
            "train_interactions": len(self.train),
            "warm_test_interactions": len(self.warm_test),
            "cold_item_test_interactions": len(self.cold_item_test),
            "cold_user_test_interactions": len(self.cold_user_test),
            "warm_users": len(self.warm_user_ids),
            "warm_items": len(self.warm_item_ids),
            "cold_users": len(self.cold_user_ids),
            "cold_items": len(self.cold_item_ids),
        }


def _eligible(ratings: pd.DataFrame, key: str, min_positives: int) -> np.ndarray:
    """IDs with enough positive ratings to make a holdout cohort measurable."""
    positives = ratings[ratings["rating"] >= POSITIVE_THRESHOLD]
    counts = positives.groupby(key).size()
    return np.sort(counts[counts >= min_positives].index.to_numpy())


def make_splits(
    ratings: pd.DataFrame,
    *,
    cold_item_frac: float = 0.20,
    cold_user_frac: float = 0.10,
    warm_test_frac: float = 0.20,
    min_item_positives: int = 5,
    min_user_positives: int = 10,
    seed: int = 42,
) -> Splits:
    """Partition interactions into train + three evaluation cohorts.

    Cold cohorts are sampled only from entities with at least `min_*_positives`
    positive ratings, otherwise most held-out entities would contribute zero
    relevant items and the metric would be dominated by empty ground truth.
    """
    rng = np.random.default_rng(seed)

    item_pool = _eligible(ratings, "item_id", min_item_positives)
    user_pool = _eligible(ratings, "user_id", min_user_positives)

    n_cold_items = min(round(cold_item_frac * ratings["item_id"].nunique()), len(item_pool))
    n_cold_users = min(round(cold_user_frac * ratings["user_id"].nunique()), len(user_pool))
    cold_items = np.sort(rng.choice(item_pool, size=n_cold_items, replace=False))
    cold_users = np.sort(rng.choice(user_pool, size=n_cold_users, replace=False))

    is_cold_item = ratings["item_id"].isin(cold_items)
    is_cold_user = ratings["user_id"].isin(cold_users)

    cold_item_test = ratings[is_cold_item & ~is_cold_user].copy()
    cold_user_test = ratings[is_cold_user & ~is_cold_item].copy()
    warm = ratings[~is_cold_item & ~is_cold_user].copy()

    train, warm_test = _temporal_holdout(warm, warm_test_frac)

    warm_user_ids = np.sort(train["user_id"].unique())
    warm_item_ids = np.sort(train["item_id"].unique())

    # Keep only entities the trained model actually knows about.
    warm_test = warm_test[
        warm_test["user_id"].isin(warm_user_ids) & warm_test["item_id"].isin(warm_item_ids)
    ]
    cold_item_test = cold_item_test[cold_item_test["user_id"].isin(warm_user_ids)]
    cold_user_test = cold_user_test[cold_user_test["item_id"].isin(warm_item_ids)]

    return Splits(
        train=train.reset_index(drop=True),
        warm_test=warm_test.reset_index(drop=True),
        cold_item_test=cold_item_test.reset_index(drop=True),
        cold_user_test=cold_user_test.reset_index(drop=True),
        warm_user_ids=warm_user_ids,
        warm_item_ids=warm_item_ids,
        cold_user_ids=cold_users,
        cold_item_ids=cold_items,
    )


def _temporal_holdout(warm: pd.DataFrame, test_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per user, the newest `test_frac` of their interactions become the test set."""
    ordered = warm.sort_values(["user_id", "timestamp"], kind="mergesort")
    rank = ordered.groupby("user_id").cumcount()
    size = ordered.groupby("user_id")["item_id"].transform("size")
    n_test = np.maximum(1, np.floor(size * test_frac)).astype(int)
    is_test = rank >= (size - n_test)
    return ordered[~is_test].copy(), ordered[is_test].copy()


def positives_by_user(interactions: pd.DataFrame) -> dict[int, set[int]]:
    """Ground truth: item ids a user rated >= POSITIVE_THRESHOLD."""
    positives = interactions[interactions["rating"] >= POSITIVE_THRESHOLD]
    grouped = positives.groupby("user_id")["item_id"]
    return {int(uid): set(items.to_numpy()) for uid, items in grouped}
