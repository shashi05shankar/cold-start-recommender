"""The scorer that both models share, differing only in how cold entities are handled."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from coldstart_rec.eval.metrics import top_k_indices
from coldstart_rec.models.mf import MatrixFactorization
from coldstart_rec.models.projector import LatentProjector

Mode = Literal["hybrid", "collaborative"]


@dataclass
class Recommender:
    """Serves top-K recommendations under either the hybrid or baseline policy.

    `hybrid` fills a missing latent vector with the projector's estimate from
    side information. `collaborative` has no such recourse: a cold item gets no
    score at all (its ranking is arbitrary), and a cold user falls back to
    global popularity.
    """

    mf: MatrixFactorization
    item_projector: LatentProjector
    user_projector: LatentProjector
    item_index: dict[int, int]
    user_index: dict[int, int]
    item_content: dict[int, np.ndarray]
    user_demographics: dict[int, np.ndarray]
    seed: int = 42

    def user_latent(self, user_id: int, mode: Mode) -> np.ndarray | None:
        """Latent vector for a user, or None when the policy cannot produce one."""
        row = self.user_index.get(user_id)
        if row is not None:
            return self.mf.user_factors[row]
        if mode == "collaborative":
            return None
        features = self.user_demographics.get(user_id)
        if features is None:
            return None
        return self.user_projector.predict(features.reshape(1, -1))[0]

    def item_latents(self, item_ids: np.ndarray, mode: Mode) -> np.ndarray | None:
        """Latent matrix for a candidate list, or None when none can be produced."""
        rows = np.array([self.item_index.get(int(i), -1) for i in item_ids])
        known = rows >= 0
        if mode == "collaborative" and not known.any():
            return None

        latents = np.zeros((len(item_ids), self.mf.n_factors), dtype=np.float32)
        latents[known] = self.mf.item_factors[rows[known]]

        if mode == "hybrid" and (~known).any():
            missing_ids = item_ids[~known]
            features = np.vstack([self.item_content[int(i)] for i in missing_ids])
            latents[~known] = self.item_projector.predict(features)
        return latents

    def score(
        self,
        user_id: int,
        candidate_item_ids: np.ndarray,
        mode: Mode,
        user_vector: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score every candidate for a user under the given policy.

        `user_vector` serves a caller-supplied latent (e.g. a user who exists
        only for the duration of one request) without touching stored state.

        Returns popularity scores when the policy has no user vector, and an
        arbitrary (seeded random) ordering when it has no item vectors either —
        that is the honest representation of "no signal available".
        """
        if user_vector is None:
            user_vector = self.user_latent(user_id, mode)
        item_matrix = self.item_latents(candidate_item_ids, mode)

        if item_matrix is None:
            rng = np.random.default_rng(self.seed + int(user_id))
            return rng.random(len(candidate_item_ids)).astype(np.float32)

        if user_vector is None:
            rows = np.array([self.item_index.get(int(i), -1) for i in candidate_item_ids])
            scores = np.zeros(len(candidate_item_ids), dtype=np.float32)
            scores[rows >= 0] = self.mf.item_popularity[rows[rows >= 0]]
            return scores

        return (item_matrix @ user_vector).astype(np.float32)

    def recommend(
        self,
        user_id: int,
        candidate_item_ids: np.ndarray,
        *,
        k: int = 10,
        mode: Mode = "hybrid",
        exclude: set[int] | None = None,
        user_vector: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the top-K candidate item ids and their scores."""
        candidates = candidate_item_ids
        if exclude:
            candidates = candidates[~np.isin(candidates, list(exclude))]
        scores = self.score(user_id, candidates, mode, user_vector=user_vector)
        order = top_k_indices(scores, k)
        return candidates[order], scores[order]
