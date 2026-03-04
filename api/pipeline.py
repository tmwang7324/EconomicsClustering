"""
api/pipeline.py
───────────────
5-step scikit-learn preprocessing pipeline for World Bank country
economic indicators, followed by K-Means or GMM clustering.

Step 1  KNNImputer         – fill missing values so no country is dropped
Step 2  Log-transform       – tame heavily right-skewed USD columns
Step 3  StandardScaler      – put all features on the same scale
Step 4  PCA                 – compress to components explaining ≥ 90 % variance
Step 5  K-Means / GMM       – cluster the mathematically clean 2-D+ data
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import wbgapi as wb
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEANED_CSV = ROOT / "data" / "processed" / "worldbank_country_economic_indicators_clean.csv"

INDICATOR_META: dict[str, dict] = {
    "gdp_current_usd":            {"label": "GDP (current USD)",                         "short": "GDP",               "unit": "USD"},
    "gdp_per_capita_current_usd": {"label": "GDP per Capita (current USD)",              "short": "GDP/cap",           "unit": "USD"},
    "gdp_growth_annual_pct":      {"label": "GDP Growth (annual %)",                     "short": "GDP growth",        "unit": "%"},
    "inflation_cpi_annual_pct":   {"label": "Inflation, CPI (annual %)",                 "short": "Inflation",         "unit": "%"},
    "unemployment_total_pct":     {"label": "Unemployment, total (% of labor force)",    "short": "Unemployment",      "unit": "%"},
    "life_expectancy_years":      {"label": "Life Expectancy at Birth (years)",          "short": "Life exp.",         "unit": "years"},
    "access_to_electricity_pct":  {"label": "Access to Electricity (% of population)",  "short": "Electricity access","unit": "%"},
    "trade_balance_usd":          {"label": "Trade Balance (current USD)",               "short": "Trade balance",     "unit": "USD"},
    "fdi_net_inflows_usd":        {"label": "FDI, net inflows (BoP, current USD)",       "short": "FDI inflows",       "unit": "USD"},
}

ALL_FEATURES = list(INDICATOR_META.keys())

# Columns that are heavily right-skewed: apply signed-log transform
# sign(x) * log1p(|x|)  handles both positive and negative USD values
LOG_COLUMNS = {
    "gdp_current_usd",
    "gdp_per_capita_current_usd",
    "trade_balance_usd",
    "fdi_net_inflows_usd",
}


# ── helpers ──────────────────────────────────────────────────────────────────

def _latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """One row per country using the most-recent non-null value per indicator."""
    indicator_cols = [c for c in df.columns if c not in ("country_iso3", "year")]
    records: list[dict] = []
    for iso3, group in df.groupby("country_iso3"):
        group = group.sort_values("year", ascending=False)
        row: dict = {"country_iso3": iso3}
        for col in indicator_cols:
            series = group[col].dropna()
            row[col] = float(series.iloc[0]) if len(series) else np.nan
        records.append(row)
    return pd.DataFrame.from_records(records).reset_index(drop=True)


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _fetch_country_names(iso3_codes: list[str]) -> dict[str, str]:
    names: dict[str, str] = {}
    try:
        for entry in wb.economy.list():
            if entry["id"] in iso3_codes:
                names[entry["id"]] = entry["value"]
    except Exception:
        pass
    return names


# ── public API ───────────────────────────────────────────────────────────────

def run_pipeline(
    features: list[str],
    k: int,
    algorithm: Literal["kmeans", "gmm"],
    variance_threshold: float = 0.90,
) -> dict:
    """
    Execute the full 5-step pipeline and return a dict suitable for JSON
    serialisation by the FastAPI layer.
    """
    if len(features) < 2:
        raise ValueError("At least 2 features are required.")

    # ── Load data ─────────────────────────────────────────────────────────────
    raw_df = pd.read_csv(CLEANED_CSV)
    snapshot = _latest_snapshot(raw_df)
    iso3_list = snapshot["country_iso3"].tolist()

    X_raw = snapshot[features].copy()   # shape [n_countries × n_features]
    n_countries = len(X_raw)

    # ── Step 1: KNN Imputation ───────────────────────────────────────────────
    imputer = KNNImputer(n_neighbors=min(5, n_countries - 1))
    X_imputed = imputer.fit_transform(X_raw.values)     # numpy [n × p]

    # ── Step 2: Log-transform skewed columns ─────────────────────────────────
    X_log = X_imputed.copy()
    for j, feat in enumerate(features):
        if feat in LOG_COLUMNS:
            X_log[:, j] = _signed_log1p(X_log[:, j])

    # ── Step 3: StandardScaler ───────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)              # zero mean, unit var

    # ── Step 4: PCA ───────────────────────────────────────────────────────────
    max_components = min(len(features), n_countries - 1)
    pca_full = PCA(n_components=max_components, random_state=42)
    pca_full.fit(X_scaled)

    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, variance_threshold)) + 1
    n_components = max(2, min(n_components, max_components))   # keep ≥ 2 for scatter

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)                # [n × n_components]

    # ── Step 5: Clustering ───────────────────────────────────────────────────
    safe_k = min(k, n_countries)
    if algorithm == "gmm":
        model = GaussianMixture(
            n_components=safe_k, covariance_type="full",
            random_state=42, n_init=5
        )
        assignments = model.fit_predict(X_pca).tolist()
    else:
        model = KMeans(
            n_clusters=safe_k, init="k-means++",
            n_init=20, max_iter=500, random_state=42
        )
        assignments = model.fit_predict(X_pca).tolist()

    # ── Centroids in standardised (pre-PCA) space ────────────────────────────
    centroid_pca: np.ndarray
    if algorithm == "gmm":
        centroid_pca = model.means_                     # already in PCA space
    else:
        centroid_pca = model.cluster_centers_           # already in PCA space

    # Project centroids back to original (log-standardised) feature space
    centroid_std = pca.inverse_transform(centroid_pca)  # [k × p]

    centroids_out = []
    for ci in range(safe_k):
        row = {"cluster": ci}
        for j, feat in enumerate(features):
            row[feat] = round(float(centroid_std[ci, j]), 4)
        centroids_out.append(row)

    # ── Fetch country names ───────────────────────────────────────────────────
    names = _fetch_country_names(iso3_list)

    # ── Assemble result rows ──────────────────────────────────────────────────
    countries_out = []
    for i, iso3 in enumerate(iso3_list):
        indicators = {}
        for col in ALL_FEATURES:
            val = snapshot.at[i, col] if col in snapshot.columns else None
            indicators[col] = (None if (val is None or (isinstance(val, float) and np.isnan(val)))
                               else round(float(val), 6))

        countries_out.append({
            "iso3": iso3,
            "name": names.get(iso3, iso3),
            "cluster": assignments[i],
            "pca_x": round(float(X_pca[i, 0]), 6),
            "pca_y": round(float(X_pca[i, 1]), 6),
            "indicators": indicators,
        })

    var_ratio = pca.explained_variance_ratio_.tolist()
    return {
        "countries": countries_out,
        "centroids": centroids_out,
        "n_pca_components": n_components,
        "variance_explained": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        "pca_x_variance": round(float(var_ratio[0]), 4),
        "pca_y_variance": round(float(var_ratio[1]), 4),
        "indicator_meta": INDICATOR_META,
        "params": {
            "features": features,
            "k": safe_k,
            "algorithm": algorithm,
        },
    }
