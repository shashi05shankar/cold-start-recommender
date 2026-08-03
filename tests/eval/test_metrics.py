from __future__ import annotations

import numpy as np
import pytest

from coldstart_rec.eval.metrics import ndcg_at_k, recall_at_k, top_k_indices


@pytest.mark.unit
def test_recall_is_one_when_every_relevant_item_is_retrieved():
    assert recall_at_k(np.array([1, 2, 3, 4]), {1, 2}, k=4) == 1.0


@pytest.mark.unit
def test_recall_is_zero_with_no_hits():
    assert recall_at_k(np.array([1, 2, 3]), {9}, k=3) == 0.0


@pytest.mark.unit
def test_recall_denominator_is_capped_at_k():
    """With more relevant items than slots, a full top-K still scores 1.0."""
    assert recall_at_k(np.array([1, 2]), {1, 2, 3, 4}, k=2) == 1.0


@pytest.mark.unit
def test_ndcg_rewards_higher_ranks():
    top = ndcg_at_k(np.array([1, 5, 6]), {1}, k=3)
    bottom = ndcg_at_k(np.array([5, 6, 1]), {1}, k=3)
    assert top > bottom
    assert top == pytest.approx(1.0)


@pytest.mark.unit
def test_ndcg_is_bounded():
    value = ndcg_at_k(np.array([4, 1, 7, 2]), {1, 2}, k=4)
    assert 0.0 <= value <= 1.0


@pytest.mark.unit
def test_metrics_are_nan_without_ground_truth():
    assert np.isnan(recall_at_k(np.array([1, 2]), set(), k=2))
    assert np.isnan(ndcg_at_k(np.array([1, 2]), set(), k=2))


@pytest.mark.unit
def test_top_k_indices_are_sorted_by_descending_score():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    np.testing.assert_array_equal(top_k_indices(scores, 3), np.array([1, 3, 2]))


@pytest.mark.unit
def test_top_k_handles_k_larger_than_the_candidate_list():
    assert len(top_k_indices(np.array([0.2, 0.4]), 10)) == 2
