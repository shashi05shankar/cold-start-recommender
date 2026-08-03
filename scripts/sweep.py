"""Small grid over MF rank and ridge strength, scored on the cold-item cohort.

Exists so the configuration reported in the README is a measured choice rather
than an arbitrary one. Writes artifacts/sweep.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from coldstart_rec.train import ARTIFACTS, train

N_FACTORS = [32, 64, 128]
RIDGE_ALPHA = [0.1, 1.0, 10.0]


def main() -> None:
    rows = []
    for n_factors in N_FACTORS:
        for alpha in RIDGE_ALPHA:
            report = train(n_factors=n_factors, ridge_alpha=alpha)
            metrics = report["metrics"]
            rows.append(
                {
                    "n_factors": n_factors,
                    "ridge_alpha": alpha,
                    "cold_item_hybrid_recall@10": metrics["cold_item"]["hybrid"]["recall@10"],
                    "cold_item_hybrid_ndcg@10": metrics["cold_item"]["hybrid"]["ndcg@10"],
                    "cold_user_hybrid_recall@10": metrics["cold_user"]["hybrid"]["recall@10"],
                    "warm_recall@10": metrics["warm"]["hybrid"]["recall@10"],
                    "item_projector_r2": report["projector_train_r2"]["item_content_to_latent"],
                }
            )
            print(json.dumps(rows[-1], indent=2))

    rows.sort(key=lambda r: -r["cold_item_hybrid_ndcg@10"])
    Path(ARTIFACTS, "sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nBest: {json.dumps(rows[0], indent=2)}")


if __name__ == "__main__":
    main()
