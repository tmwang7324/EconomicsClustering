# Economics Cluster

## Phase 1 setup and data collection

### 1) Python environment
A virtual environment is configured at `.venv`.

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Collect and clean country economic data
Run:
```bash
python scripts/collect_and_clean_worldbank_data.py
```

This script collects data from the World Bank API for key indicators:
- GDP (`NY.GDP.MKTP.CD`)
- GDP per capita (`NY.GDP.PCAP.CD`)
- GDP growth (`NY.GDP.MKTP.KD.ZG`)
- Inflation rate (`FP.CPI.TOTL.ZG`)
- Unemployment rate (`SL.UEM.TOTL.ZS`)
- Life expectancy (`SP.DYN.LE00.IN`)
- Access to electricity (`EG.ELC.ACCS.ZS`)
- Trade balance proxy (`NE.RSB.GNFS.CD`)
- FDI net inflows (`BX.KLT.DINV.CD.WD`)

Outputs:
- `data/raw/worldbank_country_economic_indicators_long.csv`
- `data/processed/worldbank_country_economic_indicators_clean.csv`

### World Bank package used
This project uses `wbgapi` to access the World Bank API directly.

Basic usage example:
```python
import wbgapi as wb

for row in wb.data.fetch(
    "NY.GDP.MKTP.CD",
    economy=["USA", "IND"],
    time=range(2015, 2024)
):
    print(row["economy"], row["time"], row["value"])
```

### Frontend
A React app is scaffolded in `frontend/` and ready for development.
