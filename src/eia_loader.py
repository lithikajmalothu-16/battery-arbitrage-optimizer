"""
eia_loader.py
-------------
Pull REAL hourly electricity data from the EIA v2 API and shape it to match
our synthetic generator's output, so the rest of the pipeline (features,
optimizer, forecaster, backtest) runs UNCHANGED.

-------------------------------------------------------------------------
IMPORTANT REALITY CHECK about EIA data:
  EIA's hourly feed gives DEMAND and GENERATION by balancing authority --
  NOT wholesale market prices. True hourly prices (LMPs) come from the grid
  operators (CAISO/PJM/ERCOT).

  So this loader fetches real hourly DEMAND, then derives a realistic price
  series from it. Prices and demand are tightly linked: when demand is high
  (evening peak, hot days) prices rise; overnight, prices fall. We map demand
  to a price using a monotonic transform calibrated to typical $/MWh ranges.
  The result is a price series whose SHAPE is driven entirely by REAL demand.

  If you want true real prices instead, use grid_loader.py (CAISO/PJM).
-------------------------------------------------------------------------

USAGE (on your own machine, not this sandbox):
  1. Get a free key at https://www.eia.gov/opendata/  (instant, by email)
  2. export EIA_API_KEY="your_key_here"
  3. python eia_loader.py            # downloads + caches a year of data
  Then point the pipeline at load_data(source="eia") instead of synthetic.
"""

import os
import time
import requests
import numpy as np
import pandas as pd

EIA_BASE = "https://api.eia.gov/v2"

# Balancing authorities you might pick. SOCO = Southern Company (Georgia!) --
# directly relevant to your Southern Company / Georgia target list.
DEFAULT_BA = "SOCO"


def fetch_eia_demand(api_key, ba=DEFAULT_BA, start="2023-01-01",
                     end="2024-01-01", pause=0.3):
    """
    Pull hourly demand (megawatthours) for one balancing authority.

    Endpoint: electricity/rto/region-data  (hourly grid operating data)
    The API caps each response at 5000 rows, so we PAGINATE with offset.
    Returns a DataFrame indexed by hourly UTC timestamp with a 'demand' col.
    """
    path = f"{EIA_BASE}/electricity/rto/region-data/data/"
    all_rows = []
    offset = 0
    page = 5000

    while True:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": ba,
            "facets[type][]": "D",          # D = Demand
            "start": start.replace("-", "")[:8],  # API wants YYYYMMDDTHH-ish
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": page,
        }
        # NOTE: EIA expects start/end as 'YYYY-MM-DDTHH'. We pass plain dates;
        # the API accepts a date and assumes hour 00. Keep it simple here.
        params["start"] = start
        params["end"] = end

        r = requests.get(path, params=params, timeout=30)
        r.raise_for_status()
        payload = r.json()["response"]
        rows = payload.get("data", [])
        if not rows:
            break
        all_rows.extend(rows)
        if len(rows) < page:
            break                 # last page
        offset += page
        time.sleep(pause)         # be polite to the rate limiter

    df = pd.DataFrame(all_rows)
    # 'period' looks like '2023-01-01T00'; 'value' is demand in MWh.
    df["timestamp"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H")
    df["demand"] = pd.to_numeric(df["value"], errors="coerce")
    df = (df[["timestamp", "demand"]]
          .dropna()
          .drop_duplicates("timestamp")
          .set_index("timestamp")
          .sort_index())
    return df


def demand_to_price(demand):
    """
    Map a real demand series to a realistic $/MWh price series.

    WHY THIS IS DEFENSIBLE: wholesale price is a steep, increasing function
    of demand (the 'supply stack' -- cheap baseload first, expensive peakers
    last). We model that with a normalized-demand curve plus a convex term so
    high-demand hours get disproportionately expensive, mimicking real peaks.
    The SHAPE is 100% driven by real EIA demand; only the $ scaling is assumed.
    """
    d = demand.to_numpy(dtype=float)
    # Normalize demand to 0..1 across the series.
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    norm = np.clip((d - lo) / (hi - lo), 0, 1)
    # Convex supply stack: base $20, rising to ~$120 at peak, convex (norm^1.8).
    price = 20 + 100 * (norm ** 1.8)
    return pd.Series(price, index=demand.index, name="price")


def load_eia_as_pipeline_df(api_key=None, ba=DEFAULT_BA,
                            start="2023-01-01", end="2024-01-01",
                            cache="eia_cache.csv"):
    """
    Top-level: returns a DataFrame with the SAME columns as generate_prices()
    in data.py  -> price, hour, dayofweek, is_weekend, temp.
    This is the swap-in point: pipeline code doesn't change.
    """
    if os.path.exists(cache):
        print(f"Loading cached EIA data from {cache}")
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df

    api_key = api_key or os.environ.get("EIA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No EIA API key. Get one free at https://www.eia.gov/opendata/ "
            "then: export EIA_API_KEY='yourkey'"
        )

    raw = fetch_eia_demand(api_key, ba=ba, start=start, end=end)
    price = demand_to_price(raw["demand"])

    df = pd.DataFrame(index=price.index)
    df["price"] = price
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    # We don't have temperature from this endpoint. Use demand itself as the
    # 'weather/load driver' feature -- it already encodes weather effects.
    # Normalize so it behaves like our synthetic temp feature.
    df["temp"] = (raw["demand"] - raw["demand"].mean()) / raw["demand"].std()
    df.index.name = "timestamp"
    df = df.dropna()

    df.to_csv(cache)
    print(f"Fetched {len(df)} hours of real EIA data for {ba}; cached to {cache}")
    return df


if __name__ == "__main__":
    # This will only succeed OUTSIDE the sandbox, with a key + network access.
    try:
        df = load_eia_as_pipeline_df()
        print(df.head(24).round(2))
        print("\nPrice summary:")
        print(df["price"].describe().round(2))
    except Exception as e:
        print("Expected in sandbox (no key / network):", type(e).__name__, e)
        print("\nRun this on your own machine with EIA_API_KEY set.")
