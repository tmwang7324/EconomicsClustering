"""
api/main.py
───────────
FastAPI server exposing the 5-step ML pipeline to the React frontend.

Endpoints
─────────
GET /api/cluster
    Query params:
      features  – comma-separated indicator names  (default: all 9)
      k         – number of clusters               (default: 4)
      algorithm – "kmeans" | "gmm"                 (default: "kmeans")
    Returns the full cluster result including PCA coordinates, centroids,
    and per-country indicator values.

GET /api/indicator_meta
    Returns the indicator metadata dict (label, short, unit per key).

Run with:
  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.pipeline import run_pipeline, INDICATOR_META, ALL_FEATURES

app = FastAPI(title="EconomicsCluster API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/api/indicator_meta")
def get_indicator_meta():
    return INDICATOR_META


@app.get("/api/cluster")
def get_cluster(
    features: Optional[str] = Query(
        default=None,
        description="Comma-separated feature keys. Defaults to all 9 indicators.",
    ),
    k: int = Query(default=4, ge=2, le=10, description="Number of clusters."),
    algorithm: str = Query(
        default="kmeans",
        description="Clustering algorithm: 'kmeans' or 'gmm'.",
    ),
):
    if algorithm not in ("kmeans", "gmm"):
        raise HTTPException(status_code=422, detail="algorithm must be 'kmeans' or 'gmm'.")

    selected = [f.strip() for f in features.split(",")] if features else ALL_FEATURES
    invalid = [f for f in selected if f not in ALL_FEATURES]
    if invalid:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown feature(s): {invalid}. Valid: {ALL_FEATURES}",
        )
    if len(selected) < 2:
        raise HTTPException(status_code=422, detail="At least 2 features are required.")

    try:
        result = run_pipeline(features=selected, k=k, algorithm=algorithm)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result
