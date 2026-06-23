"""
features_dayahead.py
--------------------
Day-ahead feature engineering. THE CONSTRAINT: standing on the morning of
day D (before observing ANY of day D's prices), every feature for every hour
of day D must be computable from data available at that moment.

What IS available the morning of day D:
  - calendar facts for each hour of day D (hour, day-of-week, weekend)
  - all actual prices through the end of day D-1
  - a weather forecast for day D (we treat temp as a known forecast)

What is NOT available:
  - any price from day D itself
  - any rolling window that reaches INTO day D

So our lag/rolling features must reach back to day D-1 or earlier only. We
compute "as-of-end-of-yesterday" summaries and broadcast them to all 24
hours of day D, since they are constant from the morning's vantage point.
"""

import numpy as np
import pandas as pd
from load_data import load_data


def build_dayahead_features(df=None, source="synthetic"):
    if df is None:
        df = load_data(source)
    df = df.copy()
    df["date"] = df.index.normalize()  # the calendar day each hour belongs to

    # --- Calendar features (known for any future hour) --------------------
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    # is_weekend, temp already present (temp treated as a day-D forecast)

    # --- Same-hour lags that reach into the past only ---------------------
    # lag_24: same hour yesterday (day D-1). Known the morning of day D. OK.
    df["price_lag_24"] = df["price"].shift(24)
    # lag_48: same hour two days ago. Adds another reference point.
    df["price_lag_48"] = df["price"].shift(48)
    # lag_168: same hour last week. Captures weekly pattern. OK.
    df["price_lag_168"] = df["price"].shift(168)

    # --- "As of end of yesterday" daily summaries -------------------------
    # Compute per-day statistics, then attach EACH day's stats to the NEXT
    # day. This way day D sees only day D-1's completed summary -- constant
    # across all 24 hours of day D, exactly the morning-of vantage point.
    daily = df.groupby("date")["price"].agg(
        prev_day_mean="mean",
        prev_day_max="max",
        prev_day_min="min",
        prev_day_std="std",
    )
    daily = daily.shift(1)  # shift so day D gets day D-1's stats
    df = df.join(daily, on="date")

    # Drop early rows where lags/summaries are undefined.
    df = df.dropna().copy()
    return df


FEATURE_COLS = [
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "is_weekend",
    "price_lag_24", "price_lag_48", "price_lag_168",
    "prev_day_mean", "prev_day_max", "prev_day_min", "prev_day_std",
    "temp",
]
TARGET_COL = "price"


if __name__ == "__main__":
    feats = build_dayahead_features()
    print("Day-ahead feature table shape:", feats.shape)
    cols = FEATURE_COLS + [TARGET_COL]
    print("\nFirst rows:")
    print(feats[cols].head().round(2).to_string())
    print("\nCorrelation with target:")
    print(feats[cols].corr()[TARGET_COL].drop(TARGET_COL).round(3).sort_values())
