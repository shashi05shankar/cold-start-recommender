"""Side-information encoders — the part of the model that survives cold start.

Items get a sentence-transformer embedding of their title/year/genre text.
Users get a one-hot + scaled demographic vector. Both are computable for an
entity the model has never seen a single interaction for, which is exactly
what makes the bridge in `projector.py` possible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def embed_item_text(
    items: pd.DataFrame,
    *,
    model_name: str = DEFAULT_TEXT_MODEL,
    cache_path: Path | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Sentence embeddings of `items.content_text`, in the row order given.

    Cached to `cache_path` because encoding is the slowest step in training and
    the item catalogue is static.
    """
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(items):
            return cached

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        items["content_text"].tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
    return embeddings


class UserDemographicEncoder:
    """Age (scaled) + one-hot gender + one-hot occupation."""

    def __init__(self) -> None:
        self._onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self._age_mean = 0.0
        self._age_std = 1.0

    def fit(self, users: pd.DataFrame) -> UserDemographicEncoder:
        self._onehot.fit(users[["gender", "occupation"]])
        self._age_mean = float(users["age"].mean())
        self._age_std = float(users["age"].std()) or 1.0
        return self

    @property
    def occupations(self) -> list[str]:
        return sorted(self._onehot.categories_[1].tolist())

    def transform(self, users: pd.DataFrame) -> np.ndarray:
        categorical = self._onehot.transform(users[["gender", "occupation"]])
        age = ((users["age"].to_numpy(dtype=np.float32) - self._age_mean) / self._age_std).reshape(
            -1, 1
        )
        return np.hstack([age, categorical]).astype(np.float32)

    def fit_transform(self, users: pd.DataFrame) -> np.ndarray:
        return self.fit(users).transform(users)
