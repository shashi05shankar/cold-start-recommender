"""FastAPI app serving cold-start recommendations.

Run with:  uvicorn coldstart_rec.api.main:app --reload
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException

from coldstart_rec.api.schemas import (
    HealthResponse,
    RecommendRequest,
    RecommendResponse,
)
from coldstart_rec.api.service import ARTIFACTS, RecommenderService


@lru_cache(maxsize=1)
def get_service() -> RecommenderService:
    return RecommenderService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()  # fail fast at boot rather than on the first request
    yield


app = FastAPI(
    title="Cold-Start Recommender",
    description="Hybrid recommender that bridges content embeddings into collaborative "
    "latent space so new users and new items can still be ranked.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_service()
    return HealthResponse(
        status="ok",
        warm_users=len(service.warm_user_ids),
        warm_items=len(service.warm_item_ids),
        cold_items=len(service.cold_item_ids),
        n_factors=service.recommender.mf.n_factors,
    )


@app.get("/occupations", response_model=list[str])
def occupations() -> list[str]:
    """Valid occupation values for a cold-user request."""
    return get_service().occupations


@app.get("/metrics")
def metrics() -> dict:
    """The evaluation report written by the last training run."""
    path = Path(ARTIFACTS) / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No metrics.json; run the training pipeline.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest) -> RecommendResponse:
    service = get_service()

    if (request.user_id is None) == (request.new_user is None):
        raise HTTPException(status_code=422, detail="Provide exactly one of user_id or new_user.")

    if request.new_user is not None:
        user_vector = service.latent_for_new_user(request.new_user, request.mode)
        recommendations = service.recommend(
            -1, k=request.k, mode=request.mode, catalog=request.catalog, user_vector=user_vector
        )
        user_kind = "cold_user"
    else:
        if not service.is_warm_user(request.user_id):
            raise HTTPException(
                status_code=404, detail=f"Unknown user_id {request.user_id}; send new_user instead."
            )
        recommendations = service.recommend(
            request.user_id, k=request.k, mode=request.mode, catalog=request.catalog
        )
        user_kind = "warm_user"

    return RecommendResponse(
        mode=request.mode,
        catalog=request.catalog,
        user_kind=user_kind,
        recommendations=recommendations,
    )
