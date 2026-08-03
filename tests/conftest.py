"""Shared fixtures.

Tests that need a trained model reuse the saved artifact rather than retraining;
they are skipped (not failed) when `python -m coldstart_rec.train` has not run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ml-100k"


@pytest.fixture
def synthetic_ratings() -> pd.DataFrame:
    """40 users x 30 items of deterministic interactions, no dataset needed."""
    rng = np.random.default_rng(0)
    rows = []
    for user_id in range(1, 41):
        for item_id in range(1, 31):
            rows.append(
                {
                    "user_id": user_id,
                    "item_id": item_id,
                    "rating": int(rng.integers(1, 6)),
                    "timestamp": 1000 + user_id * 100 + item_id,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def trained_recommender():
    joblib = pytest.importorskip("joblib")
    path = ARTIFACTS / "recommender.joblib"
    if not path.exists():
        pytest.skip("no trained artifact; run `python -m coldstart_rec.train` first")
    return joblib.load(path)


@pytest.fixture(scope="session")
def catalog():
    joblib = pytest.importorskip("joblib")
    path = ARTIFACTS / "catalog.joblib"
    if not path.exists():
        pytest.skip("no catalog artifact; run `python -m coldstart_rec.train` first")
    return joblib.load(path)


@pytest.fixture(scope="session")
def dataset_available() -> bool:
    if not (DATA_DIR / "u.data").exists():
        pytest.skip("MovieLens 100k not downloaded; run `python scripts/download_data.py`")
    return True
