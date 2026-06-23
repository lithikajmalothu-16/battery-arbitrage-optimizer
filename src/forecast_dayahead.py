"""
forecast_dayahead.py
--------------------
Train the day-ahead LightGBM forecaster on leakage-free features and score
it honestly. Save test predictions aligned to actuals so the optimizer can
trade on the FORECAST and be scored against the ACTUAL.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from features_dayahead import build_dayahead_features, FEATURE_COLS, TARGET_COL


def train_and_forecast(test_fraction=0.2):
    feats = build_dayahead_features()

    n = len(feats)
    split = int(n * (1 - test_fraction))
    # snap split to a day boundary so test set = whole days (the optimizer
    # runs on whole 24h windows).
    split -= split % 24
    train = feats.iloc[:split]
    test = feats.iloc[split:]
    # also keep test to a whole number of days
    test = test.iloc[:(len(test) // 24) * 24]

    print(f"Train: {len(train)} rows ({train.index[0].date()} -> {train.index[-1].date()})")
    print(f"Test:  {len(test)} rows  ({test.index[0].date()} -> {test.index[-1].date()})  "
          f"= {len(test)//24} days")

    X_train, y_train = train[FEATURE_COLS], train[TARGET_COL]
    X_test, y_test = test[FEATURE_COLS], test[TARGET_COL]

    model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    naive = X_test["price_lag_24"].to_numpy()
    naive_mae = mean_absolute_error(y_test, naive)

    print(f"\n--- Day-ahead forecast accuracy (held-out test) ---")
    print(f"Model MAE:   ${mae:.2f} /MWh")
    print(f"Model RMSE:  ${rmse:.2f} /MWh")
    print(f"Naive MAE:   ${naive_mae:.2f} /MWh  (same hour yesterday)")
    print(f"Improvement over naive: {(1 - mae/naive_mae)*100:.1f}%")

    # Accuracy is the same regardless of hour-of-day here (all features are
    # day-start), but we report by hour to confirm no hidden time bias.
    err = pd.DataFrame({"hour": test["hour"].to_numpy(),
                        "abs_err": np.abs(y_test.to_numpy() - preds)})
    print("\nMAE by hour of day (spot check for bias):")
    print(err.groupby("hour")["abs_err"].mean().round(2).to_string())

    out = test[[TARGET_COL]].copy()
    out.rename(columns={TARGET_COL: "price_actual"}, inplace=True)
    out["price_forecast"] = preds
    out.to_csv("forecast_dayahead_test.csv")
    print(f"\nSaved {len(out)} predictions to forecast_dayahead_test.csv")
    return out


if __name__ == "__main__":
    train_and_forecast()
