"""
run_pipeline.py
---------------
Run the FULL project end-to-end on a chosen data source.

    python run_pipeline.py                # synthetic (works anywhere)
    EIA_API_KEY=xxxx python run_pipeline.py --eia   # real EIA data

Steps: build features -> train day-ahead forecaster -> backtest vs ceiling.
This is the single entry point that ties every module together.
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from features_dayahead import build_dayahead_features, FEATURE_COLS, TARGET_COL
from optimizer import Battery, optimize

START_SOC = 50.0


def main(source):
    print(f"=== Running battery-arbitrage pipeline on source: {source} ===\n")

    # 1. Features
    feats = build_dayahead_features(source=source)
    n = len(feats); split = int(n * 0.8); split -= split % 24
    train, test = feats.iloc[:split], feats.iloc[split:]
    test = test.iloc[:(len(test) // 24) * 24]
    print(f"Train {len(train)} h | Test {len(test)} h ({len(test)//24} days)")

    # 2. Forecaster
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                             num_leaves=31, subsample=0.8,
                             colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(train[FEATURE_COLS], train[TARGET_COL])
    preds = model.predict(test[FEATURE_COLS])
    mae = mean_absolute_error(test[TARGET_COL], preds)
    print(f"Day-ahead forecast MAE: ${mae:.2f}/MWh")

    # 3. Backtest: optimize on forecast, score on actual, vs ceiling
    actual = test[TARGET_COL].to_numpy()
    bat = Battery(initial_soc=START_SOC, degradation_cost=12.5)
    n_days = len(test) // 24
    ceil_tot = real_tot = 0.0
    for d in range(n_days):
        a = actual[d*24:(d+1)*24]
        f = preds[d*24:(d+1)*24]
        ceil = optimize(a, bat, final_soc=START_SOC)
        plan = optimize(f, bat, final_soc=START_SOC)
        c = np.asarray(plan["charge_mw"]); dis = np.asarray(plan["discharge_mw"])
        realized = (a*(dis-c)).sum() - bat.degradation_cost*(c+dis).sum()
        ceil_tot += ceil.attrs["total_profit"]
        real_tot += realized

    print(f"\nCeiling profit:   ${ceil_tot:,.0f}")
    print(f"Realized profit:  ${real_tot:,.0f}")
    print(f"CAPTURE RATIO:    {real_tot/ceil_tot*100:.1f}%")
    print(f"Annualized real:  ${real_tot/n_days*365:,.0f}")


if __name__ == "__main__":
    source = "eia" if "--eia" in sys.argv else "synthetic"
    main(source)
