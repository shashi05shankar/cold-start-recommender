from __future__ import annotations

import numpy as np
import pytest

from coldstart_rec.data.splits import make_splits
from coldstart_rec.models.mf import build_interaction_matrix, fit_mf


@pytest.fixture
def fitted(synthetic_ratings):
    splits = make_splits(synthetic_ratings, min_item_positives=2, min_user_positives=2)
    matrix = build_interaction_matrix(splits.train, splits.user_index, splits.item_index)
    return splits, matrix, fit_mf(matrix, n_factors=8)


@pytest.mark.unit
def test_interaction_matrix_is_binary_and_correctly_shaped(fitted):
    splits, matrix, _ = fitted
    assert matrix.shape == (len(splits.warm_user_ids), len(splits.warm_item_ids))
    assert set(np.unique(matrix.data)) <= {1.0}


@pytest.mark.unit
def test_factor_shapes_line_up(fitted):
    splits, _, mf = fitted
    assert mf.user_factors.shape == (len(splits.warm_user_ids), 8)
    assert mf.item_factors.shape == (len(splits.warm_item_ids), 8)
    assert mf.n_factors == 8


@pytest.mark.unit
def test_popularity_is_normalised(fitted):
    _, _, mf = fitted
    assert mf.item_popularity.min() >= 0.0
    assert mf.item_popularity.max() == pytest.approx(1.0)


@pytest.mark.unit
def test_scoring_returns_one_value_per_item(fitted):
    _, _, mf = fitted
    scores = mf.score(mf.user_factors[0])
    assert scores.shape == (mf.item_factors.shape[0],)
