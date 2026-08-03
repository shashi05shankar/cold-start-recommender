"""Collaborative-only baseline: truncated SVD over the implicit feedback matrix.

This is PureSVD — factorise the binary user x item matrix and score a user
against an item with the dot product of their latent vectors. It is the
standard collaborative-filtering baseline, and it is *structurally* unable to
say anything about a user or item absent from the training matrix: there is no
row or column to factorise. That failure is the thing the hybrid model fixes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from coldstart_rec.data.splits import POSITIVE_THRESHOLD


def build_interaction_matrix(
    train: pd.DataFrame,
    user_index: dict[int, int],
    item_index: dict[int, int],
) -> csr_matrix:
    """Binary user x item matrix; 1 where the user rated the item positively."""
    positives = train[train["rating"] >= POSITIVE_THRESHOLD]
    rows = positives["user_id"].map(user_index).to_numpy()
    cols = positives["item_id"].map(item_index).to_numpy()
    data = np.ones(len(positives), dtype=np.float32)
    return csr_matrix(
        (data, (rows, cols)), shape=(len(user_index), len(item_index)), dtype=np.float32
    )


@dataclass
class MatrixFactorization:
    """PureSVD latent factors for the warm users and items."""

    user_factors: np.ndarray  # (n_warm_users, k)
    item_factors: np.ndarray  # (n_warm_items, k)
    item_popularity: np.ndarray  # (n_warm_items,) training positive counts, normalised

    @property
    def n_factors(self) -> int:
        return self.item_factors.shape[1]

    def score(self, user_vector: np.ndarray, item_factors: np.ndarray | None = None) -> np.ndarray:
        """Score one user latent vector against a set of item latent vectors."""
        factors = self.item_factors if item_factors is None else item_factors
        return factors @ user_vector

    def fold_in(self, interaction_row: np.ndarray) -> np.ndarray:
        """Project a raw interaction row into latent space (SVD folding-in)."""
        return interaction_row @ self.item_factors


def fit_mf(matrix: csr_matrix, *, n_factors: int = 64, seed: int = 42) -> MatrixFactorization:
    svd = TruncatedSVD(n_components=n_factors, random_state=seed)
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_.T

    counts = np.asarray(matrix.sum(axis=0)).ravel()
    popularity = counts / counts.max() if counts.max() > 0 else counts

    return MatrixFactorization(
        user_factors=user_factors.astype(np.float32),
        item_factors=item_factors.astype(np.float32),
        item_popularity=popularity.astype(np.float32),
    )
