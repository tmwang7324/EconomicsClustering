from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import wbgapi as wb

INDICATORS = {
    "gdp_current_usd": "NY.GDP.MKTP.CD",
    "gdp_per_capita_current_usd": "NY.GDP.PCAP.CD",
    "gdp_growth_annual_pct": "NY.GDP.MKTP.KD.ZG",
    "inflation_cpi_annual_pct": "FP.CPI.TOTL.ZG",
    "unemployment_total_pct": "SL.UEM.TOTL.ZS",
    "life_expectancy_years": "SP.DYN.LE00.IN",
    "access_to_electricity_pct": "EG.ELC.ACCS.ZS",
    "trade_balance_usd": "NE.RSB.GNFS.CD",
    "fdi_net_inflows_usd": "BX.KLT.DINV.CD.WD",
}

COUNTRIES = [
    # Major economies
    "USA", "CHN", "JPN", "DEU", "IND", "GBR", "FRA", "ITA", "CAN",
    "RUS", "KOR", "AUS", "ESP", "MEX", "IDN", "NLD", "SAU", "TUR", "CHE",
    "SWE", "POL", "BEL", "IRL", "THA", "NOR", "ARE",
    # Africa
    "NGA", "ZAF", "EGY", "ETH", "KEN", "GHA", "DZA", "MAR", "AGO",
    "CMR", "TZA", "SEN", "UGA", "ZMB", "ZWE", "TUN", "CIV",
    # South America
    "BRA", "ARG", "COL", "CHL", "PER", "VEN", "ECU", "BOL", "URY",
]

START_YEAR = 2000
END_YEAR = 2024


def fetch_data() -> pd.DataFrame:
    records = []

    for indicator_name, indicator_code in INDICATORS.items():
        for row in wb.data.fetch(
            indicator_code,
            economy=COUNTRIES,
            time=range(START_YEAR, END_YEAR + 1),
            skipBlanks=False,
        ):
            records.append(
                {
                    "country_iso3": row.get("economy"),
                    "year": int(str(row.get("time"))[2:]),
                    "indicator": indicator_name,
                    "indicator_code": indicator_code,
                    "value": row.get("value"),
                }
            )

    raw_df = pd.DataFrame.from_records(records)
    raw_df.sort_values(["country_iso3", "year", "indicator"], inplace=True)
    return raw_df


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    wide_df = raw_df.pivot_table(
        index=["country_iso3", "year"],
        columns="indicator",
        values="value",
        aggfunc="first",
    ).reset_index()

    wide_df.columns.name = None
    wide_df = wide_df.sort_values(["country_iso3", "year"]).reset_index(drop=True)

    value_columns = [column for column in wide_df.columns if column not in ["country_iso3", "year"]]

    wide_df[value_columns] = wide_df.groupby("country_iso3")[value_columns].transform(
        lambda series: series.interpolate(limit_direction="both")
    )

    wide_df[value_columns] = wide_df.groupby("country_iso3")[value_columns].transform(
        lambda series: series.ffill().bfill()
    )

    wide_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    wide_df.dropna(subset=value_columns, how="all", inplace=True)

    return wide_df


def save_outputs(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "worldbank_country_economic_indicators_long.csv"
    cleaned_path = processed_dir / "worldbank_country_economic_indicators_clean.csv"

    raw_df.to_csv(raw_path, index=False)
    cleaned_df.to_csv(cleaned_path, index=False)

    print(f"Saved raw dataset to: {raw_path}")
    print(f"Saved cleaned dataset to: {cleaned_path}")


def preview_fetch() -> None:
    """Print a few raw rows from wb.data.fetch() so you can see the live API response shape."""
    print("\n--- wb.data.fetch() sample (NY.GDP.PCAP.CD, USA, 2022-2024) ---")
    for i, row in enumerate(
        wb.data.fetch("NY.GDP.PCAP.CD", economy=["USA"], time=range(2022, 2025))
    ):
        print(row)
        if i >= 2:
            break
    print("---\n")


def main() -> None:
    preview_fetch()
    raw_df = fetch_data()

    cleaned_df = clean_data(raw_df)
    save_outputs(raw_df, cleaned_df)


if __name__ == "__main__":
    main()
