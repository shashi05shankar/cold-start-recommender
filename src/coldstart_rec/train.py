"""Train both models, evaluate every cohort, and persist artifacts.

Run with:  python -m coldstart_rec.train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from coldstart_rec.data.loaders import DEFAULT_DATA_DIR, load_items, load_ratings, load_users
from coldstart_rec.data.splits import make_splits
from coldstart_rec.eval.evaluate import evaluate_all
from coldstart_rec.models.content import UserDemographicEncoder, embed_item_text
from coldstart_rec.models.hybrid import Recommender
from coldstart_rec.models.mf import build_interaction_matrix, fit_mf
from coldstart_rec.models.projector import LatentProjector

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def train(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS,
    n_factors: int = 32,
    k: int = 10,
    ridge_alpha: float = 10.0,
    seed: int = 42,
) -> dict:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(data_dir)
    items = load_items(data_dir)
    users = load_users(data_dir)
    splits = make_splits(ratings, seed=seed)
    print(json.dumps(splits.summary(), indent=2))

    user_index, item_index = splits.user_index, splits.item_index
    matrix = build_interaction_matrix(splits.train, user_index, item_index)
    mf = fit_mf(matrix, n_factors=n_factors, seed=seed)

    print("Encoding item content ...")
    item_embeddings = embed_item_text(items, cache_path=artifacts_dir / "item_embeddings.npy")
    item_content = {
        int(iid): vec for iid, vec in zip(items["item_id"], item_embeddings, strict=True)
    }

    demo_encoder = UserDemographicEncoder().fit(users)
    user_features = demo_encoder.transform(users)
    user_demographics = {
        int(uid): vec for uid, vec in zip(users["user_id"], user_features, strict=True)
    }

    # Bridges are fitted on warm entities only — the cold ones are held out.
    warm_item_features = np.vstack([item_content[int(i)] for i in splits.warm_item_ids])
    item_projector = LatentProjector(alpha=ridge_alpha).fit(warm_item_features, mf.item_factors)

    warm_user_features = np.vstack([user_demographics[int(u)] for u in splits.warm_user_ids])
    user_projector = LatentProjector(alpha=ridge_alpha).fit(warm_user_features, mf.user_factors)

    recommender = Recommender(
        mf=mf,
        item_projector=item_projector,
        user_projector=user_projector,
        item_index=item_index,
        user_index=user_index,
        item_content=item_content,
        user_demographics=user_demographics,
        seed=seed,
    )

    print("Evaluating cohorts ...")
    cohort_metrics = evaluate_all(recommender, splits, k=k)

    report = {
        "config": {
            "n_factors": n_factors,
            "k": k,
            "ridge_alpha": ridge_alpha,
            "seed": seed,
            "text_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
        "splits": splits.summary(),
        "projector_train_r2": {
            "item_content_to_latent": item_projector.reconstruction_r2(
                warm_item_features, mf.item_factors
            ),
            "user_demographics_to_latent": user_projector.reconstruction_r2(
                warm_user_features, mf.user_factors
            ),
        },
        "metrics": cohort_metrics,
    }

    joblib.dump(recommender, artifacts_dir / "recommender.joblib")
    joblib.dump(
        {
            "items": items[["item_id", "title", "genres", "year"]],
            "cold_item_ids": splits.cold_item_ids,
            "warm_item_ids": splits.warm_item_ids,
            "warm_user_ids": splits.warm_user_ids,
            "demo_encoder": demo_encoder,
        },
        artifacts_dir / "catalog.joblib",
    )
    (artifacts_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifacts to {artifacts_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cold-start recommender.")
    parser.add_argument("--n-factors", type=int, default=32)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train(
        n_factors=args.n_factors, k=args.k, ridge_alpha=args.ridge_alpha, seed=args.seed
    )
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
