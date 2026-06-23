"""
plot_backtest.py -- two visuals that tell the story:
  1) cumulative profit: ceiling vs forecast-driven realized
  2) an example day: actual prices + the charge/discharge the forecast chose
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from optimizer import Battery, optimize

START_SOC = 50.0

# ---- 1. Cumulative profit chart ----
daily = pd.read_csv("backtest_daily.csv")
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(daily["ceiling"].cumsum(), label="Ceiling (perfect foresight)",
        color="#2ca02c", lw=2)
ax.plot(daily["realized"].cumsum(), label="Realized (forecast-driven)",
        color="#1f77b4", lw=2)
ax.fill_between(range(len(daily)), daily["realized"].cumsum(),
                daily["ceiling"].cumsum(), color="gray", alpha=0.15,
                label="Profit lost to forecast error")
ax.set_title("Cumulative Profit: Perfect Foresight vs Forecast-Driven")
ax.set_xlabel("Test day"); ax.set_ylabel("Cumulative profit ($)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("backtest_cumulative.png", dpi=110)
print("Saved backtest_cumulative.png")

# ---- 2. Example day schedule ----
fc = pd.read_csv("forecast_dayahead_test.csv", index_col=0, parse_dates=True)
# pick a representative mid-test day
d = 30
block = fc.iloc[d*24:(d+1)*24]
actual = block["price_actual"].to_numpy()
forecast = block["price_forecast"].to_numpy()
bat = Battery(initial_soc=START_SOC, degradation_cost=12.5)
plan = optimize(forecast, bat, final_soc=START_SOC)

hours = range(24)
fig, ax1 = plt.subplots(figsize=(11, 4.5))
ax1.plot(hours, actual, color="#d62728", lw=2, label="Actual price")
ax1.plot(hours, forecast, color="#ff7f0e", lw=1.6, ls="--", label="Forecast price")
ax1.set_xlabel("Hour of day"); ax1.set_ylabel("Price ($/MWh)")
ax1.legend(loc="upper left"); ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
ax2.bar(hours, plan["charge_mw"], color="#1f77b4", alpha=0.4, label="Charge (buy)")
ax2.bar(hours, -plan["discharge_mw"], color="#2ca02c", alpha=0.5, label="Discharge (sell)")
ax2.set_ylabel("Battery power (MW)  +charge / -discharge")
ax2.legend(loc="upper right")
ax1.set_title(f"Example Day: forecast-driven battery schedule vs actual prices")
fig.tight_layout(); fig.savefig("backtest_exampleday.png", dpi=110)
print("Saved backtest_exampleday.png")
