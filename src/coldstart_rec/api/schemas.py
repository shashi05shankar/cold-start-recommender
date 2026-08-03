from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class NewUser(BaseModel):
    """Demographics for a user with no interaction history at all."""

    age: int = Field(ge=1, le=120)
    gender: Literal["M", "F"]
    occupation: str


class RecommendRequest(BaseModel):
    user_id: int | None = Field(default=None, description="Known user; omit when sending new_user.")
    new_user: NewUser | None = Field(default=None, description="Cold user demographics.")
    k: int = Field(default=10, ge=1, le=100)
    mode: Literal["hybrid", "collaborative"] = "hybrid"
    catalog: Literal["all", "warm", "cold"] = Field(
        default="all",
        description="'cold' restricts candidates to items held out of training entirely.",
    )


class Recommendation(BaseModel):
    item_id: int
    title: str
    genres: str
    year: str
    score: float
    is_cold_item: bool


class RecommendResponse(BaseModel):
    mode: str
    catalog: str
    user_kind: Literal["warm_user", "cold_user"]
    recommendations: list[Recommendation]


class HealthResponse(BaseModel):
    status: str
    warm_users: int
    warm_items: int
    cold_items: int
    n_factors: int
