"""Streamlit demo: hybrid vs collaborative-only, side by side.

Run with:  streamlit run src/coldstart_rec/frontend/app.py
Talks to the FastAPI service at API_URL (default http://localhost:8000).
"""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TIMEOUT = 30

st.set_page_config(page_title="Cold-Start Recommender", layout="wide")


@st.cache_data(ttl=60)
def fetch(path: str) -> dict | list:
    response = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def recommend(payload: dict) -> dict:
    response = requests.post(f"{API_URL}/recommend", json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def as_table(recommendations: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(recommendations)
    if frame.empty:
        return frame
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame[["rank", "title", "genres", "year", "score", "is_cold_item"]]


st.title("Cold-Start Recommender")
st.caption(
    "Content embeddings projected into collaborative latent space, so users and items "
    "with zero interaction history can still be ranked."
)

try:
    health = fetch("/health")
except requests.RequestException as exc:
    st.error(f"Cannot reach the API at {API_URL} — start it first.\n\n{exc}")
    st.stop()

cols = st.columns(4)
cols[0].metric("Warm users", health["warm_users"])
cols[1].metric("Warm items", health["warm_items"])
cols[2].metric("Cold items (held out)", health["cold_items"])
cols[3].metric("Latent factors", health["n_factors"])

with st.sidebar:
    st.header("Who are we recommending for?")
    user_kind = st.radio(
        "User", ["Existing user (warm)", "Brand-new user (cold)"], label_visibility="collapsed"
    )

    if user_kind.startswith("Existing"):
        user_id = st.number_input("User id", min_value=1, max_value=943, value=1, step=1)
        new_user = None
    else:
        user_id = None
        occupations = fetch("/occupations")
        new_user = {
            "age": st.slider("Age", 10, 80, 22),
            "gender": st.selectbox("Gender", ["M", "F"]),
            "occupation": st.selectbox(
                "Occupation", occupations, index=occupations.index("student")
            ),
        }
        st.caption("No ratings at all — only these demographics.")

    st.header("Candidate catalogue")
    catalog = st.selectbox(
        "Catalogue",
        ["cold", "warm", "all"],
        format_func={
            "cold": "Cold items only (never seen in training)",
            "warm": "Warm items only",
            "all": "Everything",
        }.get,
        label_visibility="collapsed",
    )
    k = st.slider("How many recommendations", 5, 20, 10)

payload = {"k": k, "catalog": catalog}
payload |= {"user_id": int(user_id)} if user_id is not None else {"new_user": new_user}

left, right = st.columns(2)
with left:
    st.subheader("Hybrid")
    st.caption("Missing latent vectors are synthesised from side information.")
    st.dataframe(
        as_table(recommend(payload | {"mode": "hybrid"})["recommendations"]), width="stretch"
    )
with right:
    st.subheader("Collaborative-only baseline")
    st.caption("No mechanism for cold entities: popularity fallback, or no signal at all.")
    st.dataframe(
        as_table(recommend(payload | {"mode": "collaborative"})["recommendations"]),
        width="stretch",
    )

st.divider()
st.subheader("Held-out evaluation (from the last training run)")

metrics = fetch("/metrics")
rows = [
    {
        "cohort": cohort,
        "policy": policy,
        "Recall@10": scores["recall@10"],
        "NDCG@10": scores["ndcg@10"],
        "users evaluated": scores["n_users_evaluated"],
    }
    for cohort, policies in metrics["metrics"].items()
    for policy, scores in policies.items()
]
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.caption(
    "Warm numbers are identical by construction — the bridge is only consulted when a "
    "latent vector is missing, so it cannot change warm behaviour."
)
