"""Loads the trained artifacts and answers recommendation requests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from coldstart_rec.api.schemas import NewUser, Recommendation
from coldstart_rec.models.hybrid import Mode, Recommender

ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"


class RecommenderService:
    def __init__(self, artifacts_dir: Path = ARTIFACTS) -> None:
        self.recommender: Recommender = joblib.load(artifacts_dir / "recommender.joblib")
        catalog = joblib.load(artifacts_dir / "catalog.joblib")
        self.items: pd.DataFrame = catalog["items"].set_index("item_id")
        self.warm_item_ids: np.ndarray = catalog["warm_item_ids"]
        self.cold_item_ids: np.ndarray = catalog["cold_item_ids"]
        self.warm_user_ids: np.ndarray = catalog["warm_user_ids"]
        self.demo_encoder = catalog["demo_encoder"]
        self.all_item_ids = np.sort(np.concatenate([self.warm_item_ids, self.cold_item_ids]))
        self._cold_items = set(self.cold_item_ids.tolist())

    def candidates(self, catalog: str) -> np.ndarray:
        return {
            "all": self.all_item_ids,
            "warm": self.warm_item_ids,
            "cold": self.cold_item_ids,
        }[catalog]

    def latent_for_new_user(self, new_user: NewUser, mode: Mode) -> np.ndarray | None:
        """Place a never-seen user in latent space from demographics alone.

        Returns None under the collaborative policy, which has no mechanism for
        this and must fall back to popularity.
        """
        if mode == "collaborative":
            return None
        frame = pd.DataFrame(
            [{"age": new_user.age, "gender": new_user.gender, "occupation": new_user.occupation}]
        )
        features = self.demo_encoder.transform(frame)
        return self.recommender.user_projector.predict(features)[0]

    def recommend(
        self,
        user_id: int,
        *,
        k: int,
        mode: Mode,
        catalog: str,
        user_vector: np.ndarray | None = None,
    ) -> list[Recommendation]:
        item_ids, scores = self.recommender.recommend(
            user_id, self.candidates(catalog), k=k, mode=mode, user_vector=user_vector
        )
        results = []
        for item_id, score in zip(item_ids, scores, strict=True):
            row = self.items.loc[int(item_id)]
            results.append(
                Recommendation(
                    item_id=int(item_id),
                    title=str(row["title"]),
                    genres=str(row["genres"]),
                    year=str(row["year"]),
                    score=float(score),
                    is_cold_item=int(item_id) in self._cold_items,
                )
            )
        return results

    def is_warm_user(self, user_id: int) -> bool:
        return user_id in self.recommender.user_index

    @property
    def occupations(self) -> list[str]:
        return self.demo_encoder.occupations
