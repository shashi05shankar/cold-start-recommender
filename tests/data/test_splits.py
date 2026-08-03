from __future__ import annotations

import numpy as np
import pytest

from coldstart_rec.data.splits import POSITIVE_THRESHOLD, make_splits, positives_by_user


@pytest.fixture
def splits(synthetic_ratings):
    return make_splits(
        synthetic_ratings,
        cold_item_frac=0.2,
        cold_user_frac=0.1,
        min_item_positives=2,
        min_user_positives=2,
    )


@pytest.mark.unit
def test_cold_entities_never_appear_in_training(splits):
    assert not splits.train["item_id"].isin(splits.cold_item_ids).any()
    assert not splits.train["user_id"].isin(splits.cold_user_ids).any()


@pytest.mark.unit
def test_cold_cohorts_do_not_overlap(splits):
    assert not splits.cold_item_test["user_id"].isin(splits.cold_user_ids).any()
    assert not splits.cold_user_test["item_id"].isin(splits.cold_item_ids).any()


@pytest.mark.unit
def test_warm_test_entities_are_all_known_to_the_model(splits):
    assert splits.warm_test["user_id"].isin(splits.warm_user_ids).all()
    assert splits.warm_test["item_id"].isin(splits.warm_item_ids).all()


@pytest.mark.unit
def test_warm_holdout_is_temporal(splits):
    """Every held-out interaction is newer than that user's newest training one."""
    train_max = splits.train.groupby("user_id")["timestamp"].max()
    test_min = splits.warm_test.groupby("user_id")["timestamp"].min()
    shared = train_max.index.intersection(test_min.index)
    assert (test_min[shared] > train_max[shared]).all()


@pytest.mark.unit
def test_no_train_test_leakage(splits):
    train_pairs = set(map(tuple, splits.train[["user_id", "item_id"]].to_numpy()))
    test_pairs = set(map(tuple, splits.warm_test[["user_id", "item_id"]].to_numpy()))
    assert not (train_pairs & test_pairs)


@pytest.mark.unit
def test_splits_are_deterministic(synthetic_ratings):
    a = make_splits(synthetic_ratings, min_item_positives=2, min_user_positives=2, seed=7)
    b = make_splits(synthetic_ratings, min_item_positives=2, min_user_positives=2, seed=7)
    np.testing.assert_array_equal(a.cold_item_ids, b.cold_item_ids)
    np.testing.assert_array_equal(a.cold_user_ids, b.cold_user_ids)


@pytest.mark.unit
def test_positives_by_user_applies_the_threshold(synthetic_ratings):
    truth = positives_by_user(synthetic_ratings)
    for user_id, items in truth.items():
        user_rows = synthetic_ratings[synthetic_ratings["user_id"] == user_id]
        expected = set(user_rows[user_rows["rating"] >= POSITIVE_THRESHOLD]["item_id"])
        assert items == expected
