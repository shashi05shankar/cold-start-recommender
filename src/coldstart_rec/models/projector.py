"""The bridge: learn a map from side-information space into MF latent space.

Fitted on warm entities only, where both a content vector and a collaborative
latent vector exist. At inference the map is applied to a cold entity, giving
it a *synthetic* latent vector that lives in the same space the MF user
vectors were trained in — so the ordinary dot-product scorer works unchanged.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class LatentProjector:
    """Ridge regression from a side-information vector to an MF latent vector."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self._ridge = Ridge(alpha=alpha)
        self._scale = 1.0

    def fit(self, features: np.ndarray, latents: np.ndarray) -> LatentProjector:
        self._ridge.fit(features, latents)
        # Ridge shrinks predictions toward the mean, so predicted vectors are
        # systematically shorter than real ones. Rescaling keeps cold and warm
        # entities comparable when they share a candidate list.
        predicted_norm = float(np.linalg.norm(self._ridge.predict(features), axis=1).mean())
        target_norm = float(np.linalg.norm(latents, axis=1).mean())
        self._scale = target_norm / predicted_norm if predicted_norm > 0 else 1.0
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self._ridge.predict(features) * self._scale).astype(np.float32)

    def reconstruction_r2(self, features: np.ndarray, latents: np.ndarray) -> float:
        """How much of the latent-space variance the side information explains."""
        return float(self._ridge.score(features, latents))
