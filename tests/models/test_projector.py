from __future__ import annotations

import numpy as np
import pytest

from coldstart_rec.models.projector import LatentProjector


@pytest.fixture
def linear_data():
    """Latents that are an exact linear function of the features."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, 12)).astype(np.float32)
    weights = rng.normal(size=(12, 5)).astype(np.float32)
    return features, features @ weights


@pytest.mark.unit
def test_projector_recovers_a_linear_relationship(linear_data):
    features, latents = linear_data
    projector = LatentProjector(alpha=0.01).fit(features, latents)
    assert projector.reconstruction_r2(features, latents) > 0.99


@pytest.mark.unit
def test_prediction_shape_matches_the_latent_space(linear_data):
    features, latents = linear_data
    projector = LatentProjector().fit(features, latents)
    predicted = projector.predict(features[:7])
    assert predicted.shape == (7, latents.shape[1])


@pytest.mark.unit
def test_rescaling_restores_the_latent_norm(linear_data):
    """Ridge shrinkage is corrected so cold vectors are comparable to warm ones."""
    features, latents = linear_data
    projector = LatentProjector(alpha=50.0).fit(features, latents)
    predicted_norm = np.linalg.norm(projector.predict(features), axis=1).mean()
    target_norm = np.linalg.norm(latents, axis=1).mean()
    assert predicted_norm == pytest.approx(target_norm, rel=1e-4)


@pytest.mark.unit
def test_stronger_regularisation_lowers_training_fit(linear_data):
    features, latents = linear_data
    weak = LatentProjector(alpha=0.01).fit(features, latents)
    strong = LatentProjector(alpha=100.0).fit(features, latents)
    assert strong.reconstruction_r2(features, latents) < weak.reconstruction_r2(features, latents)
