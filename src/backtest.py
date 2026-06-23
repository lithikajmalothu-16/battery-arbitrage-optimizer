"""
backtest.py
-----------
THE PAYOFF. For each test day:

  (A) CEILING   : optimize on ACTUAL prices  -> best possible profit (oracle)
  (B) FORECAST  : optimize on FORECAST prices -> a schedule an operator could
                  actually commit. Then SCORE that schedule against ACTUAL
                  prices (you get paid real prices, not your predictions).

The headline metric: realized profit (B) / ceiling profit (A) = the fraction
of the theoretical maximum that our forecast-driven strategy captures.

SUBTLE POINT (the heart of an honest backtest):
In (B) we must NOT re-optimize on actual prices. We lock in the schedule the
forecast told us to run, then replay it against reality. The degradation cost
is a real accounting cost, so we subtract it in both cases identically.
"""

import numpy as np
import pandas as pd
from optimizer import Battery, optimize

START_SOC = 50.0


def score_schedule(charge, discharge, actual_prices, c_deg):
    """
    Given a FIXED charge/discharge schedule (decided on forecasts), compute
    the REAL profit it earns at ACTUAL prices, net of degradation.
      cash this hour = actual_price * (discharge - charge)
      wear this hour = c_deg * (charge + discharge)
    """
    charge = np.asarray(charge)
    discharge = np.asarray(discharge)
    actual_prices = np.asarray(actual_prices)
    cash = (actual_prices * (discharge - charge)).sum()
    wear = c_deg * (charge + discharge).sum()
    return cash - wear


def run_backtest():
    fc = pd.read_csv("forecast_dayahead_test.csv",
                     index_col=0, parse_dates=True)
    n_days = len(fc) // 24
    bat = Battery(capacity_mwh=100, power_mw=25, round_trip_eff=0.85,
                  initial_soc=START_SOC, degradation_cost=12.5)
    c_deg = bat.degradation_cost

    ceiling_profits = []
    realized_profits = []

    for d in range(n_days):
        block = fc.iloc[d * 24:(d + 1) * 24]
        actual = block["price_actual"].to_numpy()
        forecast = block["price_forecast"].to_numpy()

        # (A) CEILING: perfect foresight on actual prices.
        ceil = optimize(actual, bat, final_soc=START_SOC)
        ceiling_profits.append(ceil.attrs["total_profit"])

        # (B) FORECAST: decide the schedule using FORECAST prices...
        plan = optimize(forecast, bat, final_soc=START_SOC)
        # ...then SCORE those exact decisions against ACTUAL prices.
        realized = score_schedule(plan["charge_mw"], plan["discharge_mw"],
                                  actual, c_deg)
        realized_profits.append(realized)

    ceiling_profits = np.array(ceiling_profits)
    realized_profits = np.array(realized_profits)

    capture = realized_profits.sum() / ceiling_profits.sum()

    print(f"Test days:                  {n_days}")
    print(f"Ceiling profit (perfect):   ${ceiling_profits.sum():,.0f}")
    print(f"Realized profit (forecast): ${realized_profits.sum():,.0f}")
    print(f"CAPTURE RATIO:              {capture*100:.1f}%  of theoretical max")
    print()
    print(f"Avg ceiling/day:            ${ceiling_profits.mean():,.0f}")
    print(f"Avg realized/day:           ${realized_profits.mean():,.0f}")
    print(f"Days realized < 0:          {(realized_profits < 0).sum()}  "
          f"(forecast errors that caused a loss)")
    print(f"Best realized day:          ${realized_profits.max():,.0f}")
    print(f"Worst realized day:         ${realized_profits.min():,.0f}")

    # Annualized rough figure for context (test is ~72 days).
    annual = realized_profits.mean() * 365
    print(f"\nAnnualized realized (rough): ${annual:,.0f}")

    out = pd.DataFrame({
        "ceiling": ceiling_profits,
        "realized": realized_profits,
    })
    out.to_csv("backtest_daily.csv", index=False)
    print("Saved per-day results to backtest_daily.csv")
    return out


if __name__ == "__main__":
    run_backtest()
