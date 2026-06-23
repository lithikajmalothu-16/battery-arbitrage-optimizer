"""
data.py
-------
Generates a realistic synthetic hourly electricity price series.

WHY SYNTHETIC FIRST:
We want to build and test the optimizer + forecaster on data whose
"true" structure we fully understand. That way, when the optimizer
finds profit, we KNOW it's exploiting real structure and not a bug.
Later we swap this out for real EIA hourly data (same DataFrame shape).

REAL-WORLD PROPERTIES WE REPRODUCE:
1. Daily seasonality  -> prices have a morning bump and a big evening peak
2. Weekly seasonality -> weekends are cheaper (less industrial/commercial load)
3. Weather/noise      -> random daily temperature drives extra demand
4. Price spikes       -> occasional rare scarcity events (grid stress)
5. A price floor      -> prices rarely go far negative
"""

import numpy as np
import pandas as pd


def generate_prices(start="2024-01-01", days=365, seed=42):
    """
    Returns a DataFrame indexed by hourly timestamps with columns:
      - price        : the electricity price in $/MWh (what we trade against)
      - hour         : 0-23, useful later as a forecasting feature
      - dayofweek    : 0=Mon ... 6=Sun, useful as a feature
      - is_weekend   : 1 if Sat/Sun else 0
      - temp         : synthetic daily temperature driver (a feature)
    """
    rng = np.random.default_rng(seed)  # reproducible randomness

    # Build the hourly timeline.
    n_hours = days * 24
    index = pd.date_range(start=start, periods=n_hours, freq="h")

    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()          # 0..6
    is_weekend = (dow >= 5).astype(int)       # Sat=5, Sun=6

    # --- 1. DAILY SHAPE -------------------------------------------------
    # Real prices have two humps: a small morning peak (~7-9am) and a
    # large evening peak (~6-8pm). We model this as a base curve over the
    # 24 hours of the day. Values are rough $/MWh offsets.
    daily_shape = np.array([
        -8, -10, -12, -12, -10, -5,   # 0-5  : overnight trough (cheap)
         5,  15,  18,  12,   6,  4,    # 6-11 : morning ramp + bump
         3,   2,   2,   4,  10,  25,   # 12-17: midday dip, evening ramp
        40,  38,  28,  15,   2,  -5    # 18-23: evening PEAK then decline
    ])
    base_daily = daily_shape[hour]

    # --- 2. WEEKLY EFFECT ----------------------------------------------
    # Weekends shave demand -> shift prices down a bit.
    weekend_adj = np.where(is_weekend == 1, -8.0, 0.0)

    # --- 3. WEATHER DRIVER ---------------------------------------------
    # One temperature value per DAY, then broadcast to its 24 hours.
    # Hotter days -> more AC -> higher prices. We center temp at 0 so it
    # adds or subtracts. Scale 0.8 converts "temp units" to $/MWh.
    daily_temp = rng.normal(0, 10, size=days)        # one per day
    temp = np.repeat(daily_temp, 24)                 # broadcast to hours
    temp_effect = 0.8 * temp

    # --- 4. BASELINE + NOISE -------------------------------------------
    baseline = 35.0  # average price level in $/MWh
    noise = rng.normal(0, 4, size=n_hours)  # small hour-to-hour wiggle

    price = baseline + base_daily + weekend_adj + temp_effect + noise

    # --- 5. RARE SPIKES ------------------------------------------------
    # ~0.3% of hours get a scarcity spike (grid stress). These are where
    # a smart battery makes outsized money, so they matter a lot.
    spike_mask = rng.random(n_hours) < 0.003
    price[spike_mask] += rng.uniform(80, 250, size=spike_mask.sum())

    # --- 6. FLOOR ------------------------------------------------------
    # Prices can go slightly negative in reality, but clamp the floor so
    # the synthetic series stays sane for a first build.
    price = np.maximum(price, -10.0)

    df = pd.DataFrame({
        "price": price,
        "hour": hour,
        "dayofweek": dow,
        "is_weekend": is_weekend,
        "temp": temp,
    }, index=index)
    df.index.name = "timestamp"
    return df


if __name__ == "__main__":
    df = generate_prices()
    print("Shape:", df.shape)
    print("\nFirst 24 hours (one day):")
    print(df.head(24).round(2))
    print("\nPrice summary ($/MWh):")
    print(df["price"].describe().round(2))
    print("\nAvg price by hour of day:")
    print(df.groupby("hour")["price"].mean().round(1))
