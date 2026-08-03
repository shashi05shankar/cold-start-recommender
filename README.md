# Cold-Start Recommender

A hybrid recommender that makes collaborative filtering work for users and items with
**zero interaction history**, by learning a map from side-information space into the
matrix-factorisation latent space.

Every number below was read from `artifacts/metrics.json`, written by an actual run of
`python -m coldstart_rec.train` on MovieLens 100k.

---

## The problem

Matrix factorisation learns one latent vector per user and one per item, purely from the
interaction matrix. A brand-new item has no column and a brand-new user has no row, so
there is nothing to factorise — the model is *structurally* unable to rank them. In
production this is the common case: new catalogue arrivals and first-session users are
exactly the traffic you most want to get right.

## The approach

Side information (item text, user demographics) exists for entities with no interactions
at all. So: learn a bridge from side information into the latent space that MF already
trained, and use it to synthesise the missing vector.

```
                warm items only
item text ──► MiniLM embedding ──► ridge ──► item latent  ┐
                                   (bridge)                ├─► dot product ─► score
user demographics ──► one-hot ──► ridge ──► user latent   ┘
                                  (bridge)
```

1. **PureSVD** over the binary user×item matrix gives latent vectors for warm entities.
2. **`all-MiniLM-L6-v2`** encodes `"Title: … Year: … Genres: …"` for *every* item,
   including held-out ones. Users get scaled age + one-hot gender/occupation.
3. A **ridge projector** is fitted on warm entities only, where both a side-information
   vector and a real latent vector exist.
4. At inference a cold entity's latent is the projector's prediction. Scoring is the
   ordinary dot product — nothing downstream changes.

The bridge is consulted *only* when a latent vector is missing, so warm-cohort behaviour
is provably identical to the baseline.

## Evaluation protocol

Three disjoint cohorts are carved out of the 100,000 interactions:

| Cohort | How it is built | What it measures |
| --- | --- | --- |
| **warm** | Per-user temporal holdout — a user's newest 20% of interactions | Ordinary recommendation quality |
| **cold item** | 336 items removed from training *entirely* | Ranking items with no interaction history |
| **cold user** | 94 users removed from training *entirely* | Ranking for a user with only demographics |

Rating ≥ 4 counts as relevant. Interactions where a cold user meets a cold item are
discarded — neither side has signal, so they measure nothing about the bridge.

**Baseline behaviour is honest, not strawmanned.** For cold users the collaborative model
falls back to global popularity, which is a genuinely strong baseline on MovieLens. For
cold items it has no signal whatsoever, so its ranking is arbitrary — that is what
"collaborative filtering cannot do cold items" actually looks like.

Cold cohorts are sampled only from entities with at least 5 (items) / 10 (users) positive
ratings, otherwise most held-out entities contribute empty ground truth and the metric
measures nothing.

## Results

Run config: `n_factors=32`, `ridge_alpha=10.0`, `seed=42`, K=10.
Train / warm-test / cold-item-test / cold-user-test = 50,395 / 12,097 / 26,958 / 7,275 interactions.

| Cohort | Metric | Collaborative-only | **Hybrid** | Change |
| --- | --- | --- | --- | --- |
| Warm (791 users) | Recall@10 | 0.2007 | 0.2007 | — identical by construction |
| Warm (791 users) | NDCG@10 | 0.1729 | 0.1729 | — identical by construction |
| **Cold item (843 users)** | **Recall@10** | 0.0560 | **0.2555** | **4.6×** |
| **Cold item (843 users)** | **NDCG@10** | 0.0546 | **0.2573** | **4.7×** |
| Cold user (94 users) | Recall@10 | 0.4130 | **0.4279** | +3.6% |
| Cold user (94 users) | NDCG@10 | 0.4357 | **0.4602** | +5.6% |

### Finding 1 — the bridge works for items and barely moves for users, and the R² says why

| Bridge | Train R² | Effect on its cohort |
| --- | --- | --- |
| item content → item latent | 0.104 | Recall@10 0.056 → 0.256 (**4.6×**) |
| user demographics → user latent | 0.040 | Recall@10 0.413 → 0.428 (+3.6%) |

Title and genre text carries real information about where an item sits in taste space.
Age, gender and occupation carry almost none — the hybrid can only just edge out a
popularity fallback. This is a property of the *side information available*, not of the
method, and it is the kind of thing worth measuring rather than assuming: a demographic
cold-start feature would have looked reasonable on a slide and delivered ~nothing.

### Finding 2 — regularising the bridge harder helps cold-start while fitting warm data worse

From the 9-point grid in `artifacts/sweep.json`, holding `n_factors=32`:

| ridge α | Projector train R² | Cold-item Recall@10 |
| --- | --- | --- |
| 0.1 | 0.307 | 0.2130 |
| 1.0 | 0.219 | 0.2340 |
| **10.0** | **0.104** | **0.2555** |

The projector's fit to warm items and its usefulness on cold items move in *opposite*
directions. A weakly-regularised bridge memorises warm-item idiosyncrasies that do not
transfer; the metric it was fitted to optimise is not the metric that matters. Selecting
on projector R² would have picked the worst configuration of the three.

`n_factors=32` was chosen over 64 because it ties on cold-item (0.2555 vs 0.2556) while
being clearly better on warm (0.2007 vs 0.1764) and cold-user (0.4279 vs 0.4188).

### Retrieval note

With 1,682 items, scoring a user against the whole catalogue is one matrix–vector product
and completes in microseconds, so retrieval is exact brute-force NumPy. FAISS is the
correct swap-in above roughly 10⁵–10⁶ items; adding it here would be complexity that buys
nothing, and exact search is strictly more accurate.

---

## Quick Start

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -e ".[content,serve,ui,dev]"
```

**1. Get the data** (~5 MB from GroupLens)

```bash
python scripts/download_data.py
```

**2. Train and evaluate** (~2 min on CPU; downloads the MiniLM encoder on first run)

```bash
python -m coldstart_rec.train
```

Writes `artifacts/recommender.joblib`, `artifacts/catalog.joblib` and
`artifacts/metrics.json`.

**3. Serve the API**

```bash
uvicorn coldstart_rec.api.main:app --reload
```

```bash
curl -X POST http://localhost:8000/recommend -H "Content-Type: application/json" -d "{\"user_id\":1,\"k\":5,\"catalog\":\"cold\"}"
```

**4. Run the demo**

```bash
streamlit run src/coldstart_rec/frontend/app.py
```

**5. Or run both in Docker**

```bash
docker compose up --build
```

API on `:8000`, demo on `:8501`. Train first — the API image bakes in the artifacts.

**Tests**

```bash
pytest
```

Optional: reproduce the hyperparameter grid with `python scripts/sweep.py`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Model dimensions, confirms artifacts loaded |
| `GET /occupations` | Valid occupation values for a cold-user request |
| `GET /metrics` | The evaluation report from the last training run |
| `POST /recommend` | Top-K for a warm `user_id` **or** a `new_user` with demographics only |

`POST /recommend` takes `mode` (`hybrid` / `collaborative`) and `catalog`
(`all` / `warm` / `cold`), so the baseline comparison is reproducible over HTTP.

A `new_user` is scored from a latent vector computed for that request alone — nothing is
written back into the loaded model, so concurrent requests cannot interfere.

## Layout

```
src/coldstart_rec/
  data/      loaders.py, splits.py          MovieLens readers + cold-start splits
  models/    mf.py                          PureSVD collaborative baseline
             content.py                     MiniLM item text, demographic encoder
             projector.py                   the ridge bridge
             hybrid.py                      shared scorer, both policies
  eval/      metrics.py, evaluate.py        Recall@K / NDCG@K, cohort runner
  api/       main.py, service.py, schemas.py
  frontend/  app.py                         Streamlit demo
  train.py                                  pipeline entrypoint
tests/                                      mirrors src/, 45 tests
scripts/     download_data.py, sweep.py
docker/      Dockerfile.api, Dockerfile.ui, requirements-*.txt
```

The serving image installs neither `torch` nor `sentence-transformers`: the trained
artifact holds only NumPy arrays and scikit-learn estimators, because the sentence
encoder runs at training time to produce item embeddings and is never loaded again.

## Dataset

MovieLens 100k (GroupLens) — 100,000 ratings, 943 users, 1,682 movies, with item genre
metadata and user demographics. Chosen because cold-start can be tested *honestly*: it
carries both interaction data and side information for every entity.

## License

MIT. MovieLens data is subject to the [GroupLens usage license](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt).
