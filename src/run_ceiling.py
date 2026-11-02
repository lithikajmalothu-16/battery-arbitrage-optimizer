"""
run_ceiling.py
--------------
Run the optimizer over the full year, ONE DAY (24h) AT A TIME, using the
TRUE prices. This gives the PROFIT CEILING -- the most money the battery
could ever make if it had a perfect crystal ball.

Why day-by-day? Real day-ahead electricity markets clear once per day:
each morning you learn the next 24 hourly prices and commit a schedule.
We mimic that. We force each day to start and end at the same SoC (50%)
so days are independent and comparable.
"""

import numpy as np
import pandas as pd
from data import generate_prices
from optimizer import Battery, optimize

df = generate_prices()
prices = df["price"].to_numpy()
n_days = len(prices) // 24

START_SOC = 50.0
bat = Battery(capacity_mwh=100, power_mw=25, round_trip_eff=0.85,
              initial_soc=START_SOC)

daily_profits = []
all_schedules = []

for d in range(n_days):
    day_prices = prices[d * 24:(d + 1) * 24]
    # Start and end each day at the same SoC for fair comparison.
    res = optimize(day_prices, bat, final_soc=START_SOC)
    daily_profits.append(res.attrs["total_profit"])
    res["day"] = d
    res["hour"] = range(24)
    all_schedules.append(res)

daily_profits = np.array(daily_profits)
schedule = pd.concat(all_schedules, ignore_index=True)
schedule.to_csv("ceiling_schedule.csv", index=False)

total_discharged = schedule["discharge_mw"].sum()
total_charged = schedule["charge_mw"].sum()

print(f"Days simulated:            {n_days}")
print(f"Total ANNUAL profit (net): ${daily_profits.sum():,.0f}")
print(f"  gross cashflow:          ${schedule['cashflow'].sum():,.0f}")
print(f"  degradation cost:        ${schedule['wear_cost'].sum():,.0f}")
print(f"Average net profit/day:    ${daily_profits.mean():,.0f}")
print(f"Best day:                  ${daily_profits.max():,.0f}")
print(f"Worst day:                 ${daily_profits.min():,.0f}")
print(f"Days with ~zero activity:  {(daily_profits < 1).sum()}")
print()
print(f"Total MWh charged (year):  {total_charged:,.0f}")
print(f"Total MWh discharged:      {total_discharged:,.0f}")
print(f"Implied avg cycles/day:    {total_discharged / bat.capacity / n_days:.2f}"
      "  (full-equivalent: MWh discharged / capacity)")
