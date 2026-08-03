from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from coldstart_rec.api.main import app, get_service
from coldstart_rec.api.service import ARTIFACTS


@pytest.fixture(scope="module")
def client():
    if not (ARTIFACTS / "recommender.joblib").exists():
        pytest.skip("no trained artifact; run `python -m coldstart_rec.train` first")
    get_service.cache_clear()
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.integration
def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["warm_items"] > 0
    assert body["cold_items"] > 0


@pytest.mark.integration
def test_warm_user_gets_k_recommendations(client):
    response = client.post("/recommend", json={"user_id": 1, "k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["user_kind"] == "warm_user"
    assert len(body["recommendations"]) == 5


@pytest.mark.integration
def test_cold_catalog_returns_only_held_out_items(client):
    body = client.post("/recommend", json={"user_id": 1, "k": 10, "catalog": "cold"}).json()
    assert all(r["is_cold_item"] for r in body["recommendations"])


@pytest.mark.integration
def test_new_user_is_served_from_demographics_alone(client):
    response = client.post(
        "/recommend",
        json={"new_user": {"age": 22, "gender": "F", "occupation": "student"}, "k": 5},
    )
    assert response.status_code == 200
    assert response.json()["user_kind"] == "cold_user"


@pytest.mark.integration
def test_hybrid_and_baseline_differ_for_a_new_user(client):
    payload = {"new_user": {"age": 22, "gender": "F", "occupation": "student"}, "k": 10}
    hybrid = client.post("/recommend", json={**payload, "mode": "hybrid"}).json()
    baseline = client.post("/recommend", json={**payload, "mode": "collaborative"}).json()
    hybrid_ids = [r["item_id"] for r in hybrid["recommendations"]]
    baseline_ids = [r["item_id"] for r in baseline["recommendations"]]
    assert hybrid_ids != baseline_ids


@pytest.mark.integration
def test_new_user_requests_do_not_leak_into_stored_state(client):
    """Serving an ephemeral user must not grow the model's user tables."""
    service = get_service()
    before = len(service.recommender.user_demographics)
    client.post(
        "/recommend", json={"new_user": {"age": 40, "gender": "M", "occupation": "engineer"}}
    )
    assert len(service.recommender.user_demographics) == before


@pytest.mark.integration
def test_requires_exactly_one_user_identifier(client):
    both = client.post(
        "/recommend",
        json={"user_id": 1, "new_user": {"age": 22, "gender": "F", "occupation": "student"}},
    )
    neither = client.post("/recommend", json={"k": 5})
    assert both.status_code == 422
    assert neither.status_code == 422


@pytest.mark.integration
def test_unknown_user_id_is_rejected(client):
    assert client.post("/recommend", json={"user_id": 999_999}).status_code == 404


@pytest.mark.integration
def test_metrics_endpoint_exposes_both_policies(client):
    metrics = client.get("/metrics").json()["metrics"]
    assert set(metrics) == {"warm", "cold_item", "cold_user"}
    assert set(metrics["cold_item"]) == {"hybrid", "collaborative"}


@pytest.mark.integration
def test_occupations_endpoint_is_non_empty(client):
    occupations = client.get("/occupations").json()
    assert "student" in occupations
