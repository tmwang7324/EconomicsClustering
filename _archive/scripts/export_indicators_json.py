"""
export_indicators_json.py
─────────────────────────
Reads the cleaned World Bank CSV produced by collect_and_clean_worldbank_data.py,
derives a single "representative" row per country (most-recent non-null values
across all indicators), enriches it with country names, and writes a JSON file
consumed by the React frontend for in-browser PCA / K-Means clustering.

Output: frontend/src/data/country_indicators.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import wbgapi as wb


INDICATOR_META: dict[str, dict] = {
    "gdp_current_usd": {
        "label": "GDP (current USD)",
        "short": "GDP",
        "unit": "USD",
    },
    "gdp_per_capita_current_usd": {
        "label": "GDP per Capita (current USD)",
        "short": "GDP/cap",
        "unit": "USD",
    },
    "gdp_growth_annual_pct": {
        "label": "GDP Growth (annual %)",
        "short": "GDP growth",
        "unit": "%",
    },
    "inflation_cpi_annual_pct": {
        "label": "Inflation, CPI (annual %)",
        "short": "Inflation",
        "unit": "%",
    },
    "unemployment_total_pct": {
        "label": "Unemployment, total (% of labor force)",
        "short": "Unemployment",
        "unit": "%",
    },
    "life_expectancy_years": {
        "label": "Life Expectancy at Birth (years)",
        "short": "Life exp.",
        "unit": "years",
    },
    "access_to_electricity_pct": {
        "label": "Access to Electricity (% of population)",
        "short": "Electricity access",
        "unit": "%",
    },
    "trade_balance_usd": {
        "label": "Trade Balance (current USD)",
        "short": "Trade balance",
        "unit": "USD",
    },
    "fdi_net_inflows_usd": {
        "label": "FDI, net inflows (BoP, current USD)",
        "short": "FDI inflows",
        "unit": "USD",
    },
}


def load_cleaned_data() -> pd.DataFrame:
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "processed" / "worldbank_country_economic_indicators_clean.csv"
    df = pd.read_csv(path)
    return df


def latest_per_country(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per country using the most-recent non-null value for each indicator."""
    indicator_cols = [c for c in df.columns if c not in ("country_iso3", "year")]
    records: list[dict] = []

    for iso3, group in df.groupby("country_iso3"):
        group = group.sort_values("year", ascending=False)
        row: dict = {"country_iso3": iso3}
        for col in indicator_cols:
            series = group[col].dropna()
            row[col] = float(series.iloc[0]) if len(series) > 0 else None
        records.append(row)

    return pd.DataFrame.from_records(records)


def fetch_country_names(iso3_codes: list[str]) -> dict[str, str]:
    names: dict[str, str] = {}
    for entry in wb.economy.list():
        if entry["id"] in iso3_codes:
            names[entry["id"]] = entry["value"]
    return names


def build_json(snapshot: pd.DataFrame, names: dict[str, str]) -> dict:
    indicator_cols = [c for c in snapshot.columns if c != "country_iso3"]

    countries: list[dict] = []
    for _, row in snapshot.iterrows():
        iso3 = row["country_iso3"]
        indicators = {
            col: (None if pd.isna(row[col]) else round(row[col], 6))
            for col in indicator_cols
        }
        countries.append(
            {
                "iso3": iso3,
                "name": names.get(iso3, iso3),
                "indicators": indicators,
            }
        )

    return {
        "countries": countries,
        "indicator_meta": INDICATOR_META,
    }


def main() -> None:
    print("Loading cleaned CSV …")
    df = load_cleaned_data()

    print("Deriving latest snapshot per country …")
    snapshot = latest_per_country(df)

    print("Fetching country names from World Bank API …")
    iso3_list = snapshot["country_iso3"].tolist()
    names = fetch_country_names(iso3_list)

    print("Building JSON payload …")
    payload = build_json(snapshot, names)

    out_path = (
        Path(__file__).resolve().parents[1]
        / "frontend"
        / "src"
        / "data"
        / "country_indicators.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Written {len(payload['countries'])} countries → {out_path}")
    print(f"  Indicators: {list(INDICATOR_META.keys())}")


if __name__ == "__main__":
    main()
