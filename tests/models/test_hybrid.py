"""The behavioural contract that separates the two policies on cold entities."""

from __future__ import annotations

import numpy as np
import pytest

from coldstart_rec.models.hybrid import Recommender
from coldstart_rec.models.mf import MatrixFactorization
from coldstart_rec.models.projector import LatentProjector

N_FACTORS = 4
WARM_ITEMS = [10, 11, 12]
COLD_ITEMS = [90, 91]
WARM_USERS = [1, 2]
COLD_USER = 99


@pytest.fixture
def recommender():
    rng = np.random.default_rng(0)
    mf = MatrixFactorization(
        user_factors=rng.normal(size=(len(WARM_USERS), N_FACTORS)).astype(np.float32),
        item_factors=rng.normal(size=(len(WARM_ITEMS), N_FACTORS)).astype(np.float32),
        item_popularity=np.array([0.2, 1.0, 0.5], dtype=np.float32),
    )
    content = {i: rng.normal(size=8).astype(np.float32) for i in WARM_ITEMS + COLD_ITEMS}
    demographics = {u: rng.normal(size=6).astype(np.float32) for u in [*WARM_USERS, COLD_USER]}

    item_projector = LatentProjector().fit(
        np.vstack([content[i] for i in WARM_ITEMS]), mf.item_factors
    )
    user_projector = LatentProjector().fit(
        np.vstack([demographics[u] for u in WARM_USERS]), mf.user_factors
    )
    return Recommender(
        mf=mf,
        item_projector=item_projector,
        user_projector=user_projector,
        item_index={iid: i for i, iid in enumerate(WARM_ITEMS)},
        user_index={uid: i for i, uid in enumerate(WARM_USERS)},
        item_content=content,
        user_demographics=demographics,
    )


@pytest.mark.unit
def test_collaborative_policy_has_no_vector_for_a_cold_user(recommender):
    assert recommender.user_latent(COLD_USER, "collaborative") is None


@pytest.mark.unit
def test_hybrid_policy_synthesises_a_cold_user_vector(recommender):
    latent = recommender.user_latent(COLD_USER, "hybrid")
    assert latent is not None
    assert latent.shape == (N_FACTORS,)


@pytest.mark.unit
def test_collaborative_policy_has_no_vectors_for_an_all_cold_candidate_list(recommender):
    assert recommender.item_latents(np.array(COLD_ITEMS), "collaborative") is None


@pytest.mark.unit
def test_hybrid_policy_synthesises_cold_item_vectors(recommender):
    latents = recommender.item_latents(np.array(COLD_ITEMS), "hybrid")
    assert latents.shape == (len(COLD_ITEMS), N_FACTORS)
    assert np.isfinite(latents).all()


@pytest.mark.unit
def test_warm_entities_use_real_factors_under_both_policies(recommender):
    for mode in ("hybrid", "collaborative"):
        np.testing.assert_array_equal(
            recommender.item_latents(np.array(WARM_ITEMS), mode), recommender.mf.item_factors
        )
        np.testing.assert_array_equal(
            recommender.user_latent(WARM_USERS[0], mode), recommender.mf.user_factors[0]
        )


@pytest.mark.unit
def test_cold_user_baseline_falls_back_to_popularity(recommender):
    """With no user vector the baseline can only rank by how popular items are."""
    ranked, _ = recommender.recommend(
        COLD_USER, np.array(WARM_ITEMS), k=3, mode="collaborative"
    )
    assert ranked[0] == WARM_ITEMS[1]  # the item with popularity 1.0


@pytest.mark.unit
def test_recommend_respects_the_exclusion_set(recommender):
    ranked, _ = recommender.recommend(
        WARM_USERS[0], np.array(WARM_ITEMS), k=3, mode="hybrid", exclude={WARM_ITEMS[0]}
    )
    assert WARM_ITEMS[0] not in ranked


@pytest.mark.unit
def test_recommend_returns_at_most_k_items(recommender):
    ranked, scores = recommender.recommend(WARM_USERS[0], np.array(WARM_ITEMS), k=2)
    assert len(ranked) == len(scores) == 2


@pytest.mark.unit
def test_scoring_is_deterministic(recommender):
    a = recommender.score(COLD_USER, np.array(COLD_ITEMS), "collaborative")
    b = recommender.score(COLD_USER, np.array(COLD_ITEMS), "collaborative")
    np.testing.assert_array_equal(a, b)
