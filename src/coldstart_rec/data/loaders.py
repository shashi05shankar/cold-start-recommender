"""Readers for the raw MovieLens 100k files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

GENRE_NAMES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "ml-100k"


def load_ratings(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Return the 100,000 (user_id, item_id, rating, timestamp) interactions."""
    path = Path(data_dir) / "u.data"
    return pd.read_csv(
        path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": int, "item_id": int, "rating": int, "timestamp": int},
    )


def load_items(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Return item metadata with a `content_text` column built from title + genres."""
    path = Path(data_dir) / "u.item"
    columns = ["item_id", "title", "release_date", "video_release_date", "imdb_url", *GENRE_NAMES]
    items = pd.read_csv(path, sep="|", names=columns, encoding="latin-1")

    genre_flags = items[GENRE_NAMES].to_numpy(dtype=bool)
    items["genres"] = [
        ", ".join(g for g, on in zip(GENRE_NAMES, row, strict=True) if on) or "unknown"
        for row in genre_flags
    ]
    items["year"] = (
        items["release_date"].str.extract(r"(\d{4})$", expand=False).fillna("unknown")
    )
    items["content_text"] = (
        "Title: " + items["title"] + ". Year: " + items["year"] + ". Genres: " + items["genres"]
    )
    return items[["item_id", "title", "genres", "year", "content_text", *GENRE_NAMES]]


def load_users(data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Return user demographics (age, gender, occupation, zip)."""
    path = Path(data_dir) / "u.user"
    return pd.read_csv(
        path,
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        dtype={"user_id": int, "age": int, "gender": str, "occupation": str, "zip_code": str},
    )
