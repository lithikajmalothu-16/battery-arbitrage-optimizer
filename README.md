# Battery Storage Arbitrage Optimizer

**▶ Live demo:** [LIVE_APP_URL](https://battery-arbitrage-lithika.streamlit.app/) — change the battery spec and re-run the full backtest in your browser.

A grid-scale battery makes money by **buying electricity when it's cheap and
selling it when it's expensive**. This project answers a concrete question:

> Given an imperfect price forecast, how much of the *theoretically maximum*
> arbitrage profit can a battery actually capture — and what does forecast
> accuracy translate to in dollars?

Combines a ML model with a linear programming optimizer

1. **A machine-learning price forecaster** (gradient-boosted trees) that
   predicts the next 24 hours of electricity prices.
2. **A linear-programming optimizer** that turns a price forecast into an
   optimal hour-by-hour charge/discharge schedule, respecting the battery's
   real physical limits (capacity, power rating, round-trip efficiency, and
   battery degradation).

The headline result: **a forecast accurate to ~$5/MWh captures ~66% of the
profit a perfect crystal ball would earn** — because arbitrage rewards getting
the *ordering* of cheap vs. expensive hours right, not predicting exact prices.

---

## Results at a glance

Backtested on a 72-day held-out test set (day-ahead forecasting, no leakage):

| Metric | Value |
|---|---|
| Day-ahead forecast MAE | **$5.01 / MWh** (58% better than a naive baseline) |
| Perfect-foresight profit (ceiling) | $108,183 |
| Forecast-driven realized profit | $71,959 |
| **Capture ratio** | **66.5% of theoretical max** |
| Annualized realized profit (rough) | ~$365,000 |
| Battery cycling | ~0.6 full-equivalent cycles/day (well within li-ion lifespan) |

![Cumulative profit](results/backtest_cumulative.png)

The gray band is profit lost to forecast error — it widens steadily but never
collapses, showing the strategy stays reliably proportional to the oracle.

![Example day](results/backtest_exampleday.png)

A single test day: the battery charges (blue) in cheap overnight hours and
discharges (green) into the evening price peak. It gets the timing right
because the forecast gets the daily *shape* right, even when exact prices miss.

---

## Key findings

1. **Degradation cost cuts naive arbitrage profit ~3x.** Modeling battery wear
   (~$25/MWh cycled, derived from build cost ÷ lifetime throughput) drops
   profit from $1.59M to $529K/year on the full dataset and cuts cycling from
   ~1.7 to ~0.6 full-equivalent cycles/day. Ignoring degradation
   massively overstates returns.

2. **Forecast error does not map one-to-one to profit loss.** A $5/MWh MAE
   forecast still captures 66.5% of the maximum, because the optimizer mainly
   needs the *relative ordering* of hours, not precise levels.

3. **Losses concentrate on price-spike days.** The model can't predict rare
   scarcity spikes, and those are exactly the days where forecast-driven
   trading occasionally loses money. Spike forecasting is the highest-value
   area for improvement.

---

## How it works

### Half 1 — Forecasting (`forecast_dayahead.py`)
A LightGBM regressor predicts hourly price from leakage-safe features
(`features_dayahead.py`): calendar terms (cyclical hour/day-of-week), same-hour
lags (yesterday, two days ago, last week), and "as-of-yesterday" daily price
summaries. Every feature is computable on the *morning* of the target day,
before any of that day's prices are observed — a strict no-leakage discipline.
Train/test split is chronological (never shuffled).

### Half 2 — Optimization (`optimizer.py`)
A linear program (PuLP/CBC) chooses `charge`, `discharge`, and `state-of-charge`
for each hour to maximize profit subject to:
- **Energy balance** with split charge/discharge efficiency (√0.85 each way)
- **Capacity limits** (0 ≤ SoC ≤ capacity)
- **Power limits** (charge/discharge ≤ power rating)
- **Degradation penalty** on every MWh cycled

### Connecting them — the honest backtest (`backtest.py`)
For each test day: optimize on the **forecast** to get a schedule, then score
that fixed schedule against **actual** prices (you get paid real prices, not
your predictions). Compare to the ceiling from optimizing on actual prices.

---

## Quick start

```bash
pip install -r requirements.txt

# Interactive dashboard (same pipeline, in the browser):
streamlit run app.py

# Run the whole pipeline on the built-in synthetic data (works anywhere):
python src/run_pipeline.py

# Run on REAL data from the EIA API (Southern Company / Georgia grid):
#   1. Get a free key:  https://www.eia.gov/opendata/
#   2. export EIA_API_KEY="your_key_here"
#   3.
EIA_API_KEY=$EIA_API_KEY python src/run_pipeline.py --eia
```

Other entry points:
- `python src/run_ceiling.py` — full-year perfect-foresight profit ceiling
- `python src/backtest.py` — the forecast-vs-ceiling backtest (after forecast)
- `python src/plot_backtest.py` — regenerate the figures

---

## Data sources

The pipeline is **source-agnostic** (`load_data.py`): swap synthetic ↔ real
with one argument, and nothing downstream changes.

- **Synthetic** (`data.py`): a realistic hourly price generator with daily
  double-peaks, weekend effects, weather-driven demand, and rare spikes.
  Used for development so the optimizer/forecaster can be validated against
  data with known structure.
- **EIA** (`eia_loader.py`): pulls real hourly **demand** for a balancing
  authority (default `SOCO` = Southern Company) from the EIA v2 API, then
  derives a price series via a convex supply-stack curve.

> **Honest caveat:** EIA's hourly feed provides demand and generation, **not**
> wholesale market prices. The EIA loader therefore derives prices from *real*
> demand — the price *shape* is 100% real data; only the dollar scaling is
> modeled. For true wholesale prices (LMPs), the natural next step is a
> grid-operator loader (CAISO OASIS / PJM Data Miner).

---

## Project structure

```
battery-arbitrage/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py                  # synthetic price generator
│   ├── eia_loader.py            # real EIA v2 API loader (demand -> price)
│   ├── load_data.py             # source-agnostic entry point
│   ├── features_dayahead.py     # leakage-safe day-ahead features
│   ├── optimizer.py             # LP optimizer (efficiency + degradation)
│   ├── forecast_dayahead.py     # LightGBM day-ahead forecaster
│   ├── backtest.py              # forecast-vs-ceiling backtest
│   ├── run_ceiling.py           # full-year perfect-foresight ceiling
│   ├── run_pipeline.py          # one-command end-to-end runner
│   └── plot_backtest.py         # figures
└── results/                     # generated figures
```

---

## Possible extensions

- **Real LMP prices** via CAISO/PJM grid-operator APIs (true wholesale prices).
- **Recursive multi-step forecasting** (feed predictions forward hour by hour).
- **A dedicated spike classifier** — losses concentrate on spike days.
- **A Streamlit dashboard** showing the day's forecast, schedule, and P&L.

---

## License

MIT — see [LICENSE](LICENSE).
