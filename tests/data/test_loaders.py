from __future__ import annotations

import pytest

from coldstart_rec.data.loaders import load_items, load_ratings, load_users


@pytest.mark.integration
def test_ratings_shape_matches_the_published_dataset(dataset_available):
    ratings = load_ratings()
    assert len(ratings) == 100_000
    assert ratings["rating"].between(1, 5).all()


@pytest.mark.integration
def test_items_carry_content_text_for_every_row(dataset_available):
    items = load_items()
    assert len(items) == 1682
    assert items["content_text"].str.startswith("Title: ").all()
    assert (items["genres"].str.len() > 0).all()


@pytest.mark.integration
def test_users_carry_demographics(dataset_available):
    users = load_users()
    assert len(users) == 943
    assert users["gender"].isin(["M", "F"]).all()
    assert users["age"].between(1, 120).all()
