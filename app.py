"""
app.py — interactive dashboard for the Battery Storage Arbitrage Optimizer.

    streamlit run app.py

Trains the day-ahead LightGBM forecaster, then backtests a grid-scale battery
that trades on the forecast and is paid actual prices, against a
perfect-foresight ceiling. The sidebar changes the battery spec and re-runs
the full backtest live.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import lightgbm as lgb  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402

from features_dayahead import FEATURE_COLS, TARGET_COL, build_dayahead_features  # noqa: E402
from optimizer import Battery, optimize  # noqa: E402

START_SOC_FRAC = 0.5
REPO_URL = "https://github.com/lithikajmalothu-16/battery-arbitrage-optimizer"
LINKEDIN_URL = "https://www.linkedin.com/in/lithika-jadav-malothu-a890a1211"
PORTFOLIO_URL = "https://lithikajmalothu-16.github.io"

# --------------------------------------------------------------------------
# Theme: warm paper, burnt-orange accent, Inter + JetBrains Mono (bundled in
# static/fonts so the page never depends on an external font CDN).
# --------------------------------------------------------------------------
T = dict(
    bg="#fbfaf7", surface="#ffffff", raised="#f3f1ec", border="#e6e2da",
    text="#1c1917", muted="#6b6560", faint="#d6d1c8",
    accent="#c2410c", good="#c2410c", charge="#1e3a8a", bad="#b91c1c",
    forecast="#7c3aed", actual="#1c1917", oracle="#a8a29e",
    fill="rgba(194,65,12,0.07)",
    sans="Inter", mono="JetBrains Mono",
)

FONT_FILES = {
    "Inter": ("inter", [400, 500, 600, 700]),
    "JetBrains Mono": ("jetbrains-mono", [400, 500, 600]),
}


def font_faces():
    css = []
    for fam in (T["sans"], T["mono"]):
        slug, weights = FONT_FILES[fam]
        for w in weights:
            css.append(
                f"@font-face{{font-family:'{fam}';font-weight:{w};"
                f"font-style:normal;font-display:swap;"
                f"src:url('app/static/fonts/{slug}-latin-{w}-normal.woff2') "
                f"format('woff2');}}"
            )
    return "\n".join(css)


st.set_page_config(page_title="Battery Arbitrage Optimizer", layout="wide")

st.markdown(
    f"""
<style>
{font_faces()}
:root {{
  --bg:{T['bg']}; --surface:{T['surface']}; --raised:{T['raised']};
  --border:{T['border']}; --text:{T['text']}; --muted:{T['muted']};
  --faint:{T['faint']}; --accent:{T['accent']}; --good:{T['good']};
  --sans:'{T['sans']}', system-ui, sans-serif;
  --mono:'{T['mono']}', ui-monospace, monospace;
}}
html, body, .stApp, p, li, label, input, button, table,
h1, h2, h3, h4, h5, h6, [data-testid="stMarkdownContainer"] {{
  font-family: var(--sans) !important; }}
code, pre, .mono {{ font-family: var(--mono) !important; }}
.stApp {{ background: var(--bg); color: var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: var(--surface);
  border-right: 1px solid var(--border); }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
h1, h2, h3, h4 {{ color: var(--text); letter-spacing: -0.01em; }}

.overline {{ font-family: var(--mono) !important; font-size: .74rem;
  letter-spacing: .14em; text-transform: uppercase; color: var(--accent);
  margin-bottom: .35rem; }}
.title {{ font-size: 2.35rem; font-weight: 700; line-height: 1.15;
  color: var(--text); margin: 0 0 .6rem 0; }}
.lede {{ font-size: 1.04rem; line-height: 1.6; color: var(--muted);
  max-width: 860px; margin-bottom: 1rem; }}
.lede b {{ color: var(--text); font-weight: 600; }}

.chips {{ display: flex; flex-wrap: wrap; gap: .45rem; margin: .2rem 0 1.6rem; }}
.chip {{ font-family: var(--mono) !important; font-size: .76rem;
  color: var(--text); background: var(--raised); border: 1px solid var(--border);
  border-radius: 4px; padding: .28rem .6rem; }}
.chip span {{ color: var(--muted); font-family: var(--mono) !important; }}

.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: .8rem; margin-bottom: .6rem; }}
.kpi {{ background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 1rem 1.1rem; }}
.kpi {{ box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
.kpi.hero {{ border-color: var(--accent);
  box-shadow: inset 0 3px 0 var(--accent), 0 1px 2px rgba(0,0,0,0.04); }}
.kpi .label {{ font-size: .72rem; letter-spacing: .1em; text-transform: uppercase;
  color: var(--muted); margin-bottom: .45rem; }}
.kpi .value {{ font-family: var(--mono) !important; font-size: 2rem;
  font-weight: 600; color: var(--text); line-height: 1.1; }}
.kpi.hero .value {{ color: var(--accent); }}
.kpi .sub {{ font-size: .82rem; color: var(--muted); margin-top: .4rem; }}
.kpi .sub b {{ color: var(--accent); font-weight: 600; }}

.pipe {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  margin: 1.4rem 0 .4rem; border: 1px solid var(--border);
  border-radius: 8px; overflow: hidden; }}
.stage {{ background: var(--surface); padding: .9rem 1rem;
  border-right: 1px solid var(--border); }}
.stage:last-child {{ border-right: none; }}
.stage .n {{ font-family: var(--mono) !important; font-size: .7rem;
  color: var(--accent); letter-spacing: .12em; }}
.stage .h {{ font-weight: 600; color: var(--text); margin: .2rem 0 .35rem;
  font-size: .98rem; }}
.stage .d {{ font-size: .8rem; color: var(--muted); line-height: 1.45; }}
.stage .d code {{ background: none; color: var(--text); padding: 0;
  font-size: .78rem; }}

.section {{ font-size: .74rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted); margin: 1.2rem 0 .3rem; font-weight: 600; }}
.note {{ font-size: .88rem; color: var(--muted); line-height: 1.6; }}
.note b {{ color: var(--text); }}
.callout {{ background: var(--surface); border: 1px solid var(--border);
  border-left: 3px solid var(--accent); border-radius: 6px;
  padding: .85rem 1rem; color: var(--text); font-size: .93rem;
  line-height: 1.55; margin-top: .6rem; }}
.spec {{ width: 100%; border-collapse: collapse; font-size: .88rem;
  border: none !important; }}
.spec tr, .spec td {{ border: none !important; background: transparent !important; }}
.spec td {{ padding: .42rem 0; border-bottom: 1px solid var(--border) !important;
  color: var(--text); }}
.spec td:first-child {{ color: var(--muted); width: 50%; }}
.spec td:last-child {{ font-family: var(--mono) !important; text-align: right; }}
.side-title {{ font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; margin: .2rem 0 .6rem; }}
.foot a, .side-links a {{ color: var(--accent) !important; text-decoration: none; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem;
  border-bottom: 1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ color: var(--muted);
  padding-left: 0; padding-right: 0; }}
.stTabs [data-baseweb="tab"] p {{ font-weight: 600; font-size: .95rem; }}
.stTabs [aria-selected="true"] {{ color: var(--text); }}
[data-testid="stExpander"] details {{ border-color: var(--border); }}

@media (max-width: 900px) {{
  .kpis, .pipe {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .stage:nth-child(2) {{ border-right: none; }}
  .stage:nth-child(-n+2) {{ border-bottom: 1px solid var(--border); }}
  .title {{ font-size: 1.8rem; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Cached computation
# --------------------------------------------------------------------------
def _eia_key():
    try:
        return st.secrets.get("EIA_API_KEY") or os.environ.get("EIA_API_KEY")
    except Exception:
        return os.environ.get("EIA_API_KEY")


@st.cache_data(show_spinner=False)
def train_forecaster(source: str):
    """Chronological 80/20 split, train LightGBM, predict the held-out days."""
    if source == "eia":
        os.environ["EIA_API_KEY"] = _eia_key() or ""
    feats = build_dayahead_features(source=source)
    n = len(feats)
    split = int(n * 0.8)
    split -= split % 24
    train, test = feats.iloc[:split], feats.iloc[split:]
    test = test.iloc[: (len(test) // 24) * 24]

    t0 = time.perf_counter()
    model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    model.fit(train[FEATURE_COLS], train[TARGET_COL])
    train_s = time.perf_counter() - t0
    preds = model.predict(test[FEATURE_COLS])

    out = pd.DataFrame(
        {"actual": test[TARGET_COL].to_numpy(), "forecast": preds},
        index=test.index,
    )
    mae = mean_absolute_error(out["actual"], out["forecast"])
    naive_mae = mean_absolute_error(out["actual"], test["price_lag_24"])
    rmse = float(np.sqrt(((out["actual"] - out["forecast"]) ** 2).mean()))
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    info = dict(n_train=len(train), n_total=n, train_s=train_s, rmse=rmse,
                n_features=len(FEATURE_COLS),
                test_start=test.index[0], test_end=test.index[-1])
    return out, mae, naive_mae, importance, info


def make_battery(capacity, power, rte, deg_cycle):
    return Battery(
        capacity_mwh=capacity, power_mw=power, round_trip_eff=rte,
        initial_soc=capacity * START_SOC_FRAC,
        degradation_cost=deg_cycle / 2.0,  # per direction of throughput
    )


@st.cache_data(show_spinner=False)
def run_backtest(source, capacity, power, rte, deg_cycle):
    """Optimize each day on the forecast, score on actuals, vs. the ceiling."""
    fc, *_ = train_forecaster(source)
    bat = make_battery(capacity, power, rte, deg_cycle)
    start = bat.initial_soc
    rows = []
    t0 = time.perf_counter()
    for d in range(len(fc) // 24):
        block = fc.iloc[d * 24:(d + 1) * 24]
        a, f = block["actual"].to_numpy(), block["forecast"].to_numpy()
        ceil = optimize(a, bat, final_soc=start)
        plan = optimize(f, bat, final_soc=start)
        c, dis = plan["charge_mw"].to_numpy(), plan["discharge_mw"].to_numpy()
        realized = (a * (dis - c)).sum() - bat.degradation_cost * (c + dis).sum()
        rows.append({
            "date": block.index[0].normalize(),
            "ceiling": ceil.attrs["total_profit"],
            "realized": realized,
            "throughput": dis.sum(),
            "day_mae": np.abs(a - f).mean(),
        })
    solve_s = time.perf_counter() - t0
    return pd.DataFrame(rows), solve_s


@st.cache_data(show_spinner=False)
def day_schedules(source, day_idx, capacity, power, rte, deg_cycle):
    fc, *_ = train_forecaster(source)
    bat = make_battery(capacity, power, rte, deg_cycle)
    block = fc.iloc[day_idx * 24:(day_idx + 1) * 24]
    plan = optimize(block["forecast"].to_numpy(), bat, final_soc=bat.initial_soc)
    ceil = optimize(block["actual"].to_numpy(), bat, final_soc=bat.initial_soc)
    plan.index = ceil.index = block.index
    return block, plan, ceil


def money(x):
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e6:
        return f"{sign}${x/1e6:.2f}M"
    if x >= 1e3:
        return f"{sign}${x/1e3:,.0f}K"
    return f"{sign}${x:,.0f}"


def style(fig, height=380):
    mono = f"{T['mono']}, monospace"
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        plot_bgcolor=T["bg"], paper_bgcolor=T["bg"],
        font=dict(family=f"{T['sans']}, sans-serif", color=T["muted"], size=12.5),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(color=T["text"])),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=T["raised"], bordercolor=T["border"],
                        font=dict(family=mono, color=T["text"], size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=T["border"], tickcolor=T["border"],
                     tickfont=dict(family=mono, size=11))
    fig.update_yaxes(gridcolor=T["border"], zeroline=False, linecolor=T["border"],
                     tickfont=dict(family=mono, size=11))
    fig.update_annotations(font=dict(color=T["text"], size=13))
    return fig


def html(s):
    # &#36; keeps Streamlit's markdown from reading "$...$" as LaTeX.
    st.markdown(s.replace("$", "&#36;"), unsafe_allow_html=True)


def section(text):
    html(f'<div class="section">{text}</div>')


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    html('<div class="side-title">Battery parameters</div>')
    capacity = st.slider("Energy capacity (MWh)", 25, 400, 100, step=25)
    power = st.slider("Power rating (MW)", 5, 200, 25, step=5)
    rte = st.slider("Round-trip efficiency", 0.70, 0.95, 0.85, step=0.01)
    deg_cycle = st.slider(
        "Degradation cost ($/MWh cycled)", 0, 60, 25, step=5,
        help="Wear cost per MWh moved through the battery. $25 comes from a "
             "$25M build cost spread over 1,000,000 MWh of lifetime throughput.",
    )
    st.caption("Every change re-solves all 144 daily LPs.")
    sources = {"Synthetic grid prices": "synthetic"}
    if _eia_key():
        sources["EIA demand-driven (Southern Co.)"] = "eia"
    html('<div class="side-title" style="margin-top:1.2rem">Data source</div>')
    source = sources[st.radio("Data source", list(sources),
                              label_visibility="collapsed")]

with st.spinner("Training the forecaster and solving the backtest"):
    fc, mae, naive_mae, importance, info = train_forecaster(source)
    bt, solve_s = run_backtest(source, capacity, power, rte, deg_cycle)

n_days = len(bt)
ceil_tot, real_tot = bt["ceiling"].sum(), bt["realized"].sum()
capture = real_tot / ceil_tot if ceil_tot > 0 else float("nan")
cycles_per_day = bt["throughput"].mean() / capacity
n_lps = 2 * n_days

with st.sidebar:
    html('<div class="side-title" style="margin-top:1.2rem">Run stats</div>')
    html(f"""<table class="spec">
<tr><td>LPs solved</td><td>{n_lps}</td></tr>
<tr><td>Variables per LP</td><td>72</td></tr>
<tr><td>Solve time</td><td>{solve_s:.2f} s</td></tr>
<tr><td>Model fit time</td><td>{info['train_s']:.2f} s</td></tr>
<tr><td>Solver</td><td>CBC</td></tr></table>""")
    html(f'<div class="side-links" style="margin-top:1.4rem;font-size:.88rem">'
         f'<div style="color:{T["text"]};font-weight:600;margin-bottom:.3rem">'
         f'Lithika Jadav Malothu</div>'
         f'<a href="{REPO_URL}">Source code</a> &nbsp;·&nbsp; '
         f'<a href="{LINKEDIN_URL}">LinkedIn</a> &nbsp;·&nbsp; '
         f'<a href="{PORTFOLIO_URL}">Portfolio</a></div>')


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
html(f"""
<div class="overline">Energy storage · Machine learning · Optimization</div>
<div class="title">Battery Storage Arbitrage Optimizer</div>
<div class="lede">A grid-scale battery earns money by charging when power is cheap
and discharging when it is expensive. A <b>LightGBM</b> model forecasts tomorrow's
24 hourly prices, a <b>linear program</b> turns that forecast into a
charge/discharge schedule, and an honest backtest pays the battery
<b>actual</b> prices to measure how much of the perfect-foresight profit a real
forecast captures.</div>
<div class="chips">
  <div class="chip">LightGBM <span>· 500 trees · {info['n_features']} features</span></div>
  <div class="chip">PuLP + CBC <span>· linear program</span></div>
  <div class="chip">{info['n_total']:,} <span>hourly observations</span></div>
  <div class="chip">Chronological split <span>· no leakage</span></div>
  <div class="chip">{n_days} <span>held-out days</span></div>
</div>
""")

annual = real_tot / n_days * 365
html(f"""
<div class="kpis">
  <div class="kpi hero"><div class="label">Capture ratio</div>
    <div class="value">{capture*100:.1f}%</div>
    <div class="sub">of perfect-foresight profit</div></div>
  <div class="kpi"><div class="label">Forecast MAE</div>
    <div class="value">${mae:.2f}</div>
    <div class="sub">per MWh · <b>{(1 - mae/naive_mae)*100:.0f}% better</b> than naive</div></div>
  <div class="kpi"><div class="label">Realized profit</div>
    <div class="value">{money(real_tot)}</div>
    <div class="sub">{n_days} days · ≈ {money(annual)}/yr</div></div>
  <div class="kpi"><div class="label">Cycles per day</div>
    <div class="value">{cycles_per_day:.2f}</div>
    <div class="sub">full-equivalent · {capacity} MWh / {power} MW</div></div>
</div>
""")

html(f"""
<div class="pipe">
  <div class="stage"><div class="n">01 · FEATURES</div><div class="h">Leakage-safe inputs</div>
    <div class="d">Cyclical hour and weekday, same-hour lags at <code>t-24</code>,
    <code>t-48</code>, <code>t-168</code>, yesterday's price summary.</div></div>
  <div class="stage"><div class="n">02 · FORECAST</div><div class="h">LightGBM regressor</div>
    <div class="d">Predicts all 24 hours before the day starts. RMSE
    <code>${info['rmse']:.2f}</code>, naive MAE <code>${naive_mae:.2f}</code>.</div></div>
  <div class="stage"><div class="n">03 · OPTIMIZE</div><div class="h">Linear program</div>
    <div class="d">Maximizes profit net of wear under energy balance, SoC, power
    and efficiency limits (<code>√{rte:.2f}</code> each way).</div></div>
  <div class="stage"><div class="n">04 · BACKTEST</div><div class="h">Commit, then settle</div>
    <div class="d">The schedule is fixed from the forecast, paid actual prices,
    and compared with the oracle.</div></div>
</div>
""")

tab_bt, tab_day, tab_how = st.tabs(["Backtest", "Day explorer", "Model & method"])

# --------------------------------------------------------------------------
# Backtest tab
# --------------------------------------------------------------------------
with tab_bt:
    cum = bt.assign(c_ceiling=bt["ceiling"].cumsum(),
                    c_realized=bt["realized"].cumsum())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cum["date"], y=cum["c_ceiling"], name="Perfect foresight (ceiling)",
        line=dict(color=T["oracle"], width=1.8, dash="dash"),
        hovertemplate="%{y:$,.0f}"))
    fig.add_trace(go.Scatter(
        x=cum["date"], y=cum["c_realized"], name="Trading on forecast",
        line=dict(color=T["good"], width=3), fill="tonexty",
        fillcolor=T["fill"], hovertemplate="%{y:$,.0f}"))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    section("Cumulative profit · held-out test period")
    style(fig, 400)
    st.plotly_chart(fig, width="stretch")
    html('<div class="note">The shaded band is profit lost to forecast error. It '
         'widens steadily but never collapses: the strategy stays proportional '
         'to the oracle.</div>')

    left, right = st.columns(2, gap="large")
    with left:
        section("Daily profit vs. forecast error")
        sc = go.Figure(go.Scatter(
            x=bt["day_mae"], y=bt["realized"], mode="markers",
            marker=dict(color=np.where(bt["realized"] < 0, T["bad"], T["good"]),
                        size=8, opacity=0.85),
            customdata=bt["date"].dt.strftime("%b %d"),
            hovertemplate="%{customdata}<br>MAE $%{x:.1f}<br>Profit %{y:$,.0f}"
                          "<extra></extra>"))
        sc.update_xaxes(title="Day's forecast MAE ($/MWh)")
        sc.update_yaxes(tickprefix="$", tickformat=",.0f")
        style(sc, 320)
        sc.update_layout(hovermode="closest")
        st.plotly_chart(sc, width="stretch")
    with right:
        section("Feature importance (split count)")
        imp = importance.sort_values()
        bar = go.Figure(go.Bar(
            x=imp.values, y=imp.index, orientation="h",
            marker_color=[T["accent"] if v >= imp.max() * 0.6 else T["faint"]
                          for v in imp.values],
            hovertemplate="%{y}: %{x}<extra></extra>"))
        style(bar, 320)
        bar.update_layout(hovermode="closest")
        st.plotly_chart(bar, width="stretch")

    losses = int((bt["realized"] < 0).sum())
    if losses == 0:
        loss_txt = f"No day out of {n_days} lost money."
    elif losses == 1:
        worst = bt.loc[bt["realized"].idxmin()]
        loss_txt = (f"Only 1 of {n_days} days lost money, a day when forecast "
                    f"error ran to ${worst['day_mae']:.0f}/MWh, about "
                    f"{worst['day_mae'] / mae:.1f}× the average.")
    else:
        loss_txt = (f"{losses} of {n_days} days lost money, all on days with "
                    f"above-average forecast error.") if (
            bt.loc[bt["realized"] < 0, "day_mae"] > mae).all() else (
            f"{losses} of {n_days} days lost money.")
    html(f'<div class="callout"><b>Finding.</b> Forecast error does not translate '
         f'one-for-one into lost profit. Arbitrage pays for ranking cheap and '
         f'expensive hours correctly, not for exact prices. {loss_txt}</div>')

# --------------------------------------------------------------------------
# Day explorer tab
# --------------------------------------------------------------------------
with tab_day:
    dates = bt["date"].dt.date.tolist()
    default_day = int(bt["realized"].sub(bt["realized"].median()).abs().idxmin())
    pick = st.select_slider(
        "Test day", options=dates, value=dates[default_day],
        format_func=lambda d: d.strftime("%a %b %d"),
    )
    day_idx = dates.index(pick)
    block, plan, ceil = day_schedules(source, day_idx, capacity, power, rte,
                                      deg_cycle)
    row = bt.iloc[day_idx]
    day_cap = row["realized"] / row["ceiling"] if row["ceiling"] > 0 else 0
    html(f"""
<div class="kpis" style="margin-top:.4rem">
  <div class="kpi hero"><div class="label">Captured this day</div>
    <div class="value">{day_cap*100:.0f}%</div></div>
  <div class="kpi"><div class="label">Profit on forecast</div>
    <div class="value">{money(row['realized'])}</div></div>
  <div class="kpi"><div class="label">Oracle profit</div>
    <div class="value">{money(row['ceiling'])}</div></div>
  <div class="kpi"><div class="label">Forecast MAE</div>
    <div class="value">${row['day_mae']:.2f}</div></div>
</div>""")

    hours = block.index
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        row_heights=[0.44, 0.30, 0.26],
        subplot_titles=("Price  ·  forecast vs. actual ($/MWh)",
                        "Dispatch planned from the forecast (MW)",
                        "State of charge (MWh)"),
    )
    fig.add_trace(go.Scatter(x=hours, y=block["actual"], name="Actual",
                             line=dict(color=T["actual"], width=2.2),
                             hovertemplate="$%{y:.1f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=hours, y=block["forecast"], name="Forecast",
                             line=dict(color=T["forecast"], width=2.2, dash="dot"),
                             hovertemplate="$%{y:.1f}"), row=1, col=1)
    fig.add_trace(go.Bar(x=hours, y=-plan["charge_mw"], name="Charge",
                         marker_color=T["charge"],
                         hovertemplate="%{y:.1f} MW"), row=2, col=1)
    fig.add_trace(go.Bar(x=hours, y=plan["discharge_mw"], name="Discharge",
                         marker_color=T["good"],
                         hovertemplate="%{y:.1f} MW"), row=2, col=1)
    fig.add_trace(go.Scatter(x=hours, y=plan["soc_mwh"], name="SoC (plan)",
                             line=dict(color=T["good"], width=2.2, shape="hv"),
                             hovertemplate="%{y:.0f} MWh"), row=3, col=1)
    fig.add_trace(go.Scatter(x=hours, y=ceil["soc_mwh"], name="SoC (oracle)",
                             line=dict(color=T["oracle"], width=1.5, dash="dash",
                                       shape="hv"),
                             hovertemplate="%{y:.0f} MWh"), row=3, col=1)
    fig.update_yaxes(range=[0, capacity * 1.05], row=3, col=1)
    fig.update_xaxes(tickformat="%H:%M", row=3, col=1)
    style(fig, 680)
    fig.update_layout(barmode="relative", margin=dict(l=8, r=8, t=40, b=8),
                      legend=dict(orientation="h", yanchor="top", y=-0.06, x=0))
    st.plotly_chart(fig, width="stretch")
    html('<div class="note">Below zero is charging, above zero is discharging. '
         'Each day starts and ends half full, so days are comparable and the '
         'optimizer cannot profit by draining itself at midnight.</div>')

    with st.expander("Hourly schedule"):
        table = pd.DataFrame({
            "Actual $/MWh": block["actual"].round(1),
            "Forecast $/MWh": block["forecast"].round(1),
            "Charge MW": plan["charge_mw"].round(1),
            "Discharge MW": plan["discharge_mw"].round(1),
            "SoC MWh": plan["soc_mwh"].round(1),
        })
        table.index = table.index.strftime("%H:%M")
        st.dataframe(table, width="stretch")

# --------------------------------------------------------------------------
# Model & method tab
# --------------------------------------------------------------------------
with tab_how:
    a, b = st.columns(2, gap="large")
    with a:
        section("Optimization model")
        st.markdown(r"""
For each hour $t$ the LP chooses charge $c_t$, discharge $d_t$ and state of
charge $s_t$:

$$\max \sum_{t=1}^{24} p_t\,(d_t - c_t) \;-\; \kappa\,(c_t + d_t)$$

$$s_t = s_{t-1} + \eta\,c_t - \tfrac{1}{\eta}\,d_t, \qquad \eta = \sqrt{\text{RTE}}$$

$$0 \le s_t \le E_{\max}, \quad 0 \le c_t, d_t \le P_{\max}, \quad s_{24} = s_0$$

$\kappa$ is the wear cost per MWh moved in each direction. Without it, the
optimizer trades spreads worth a few dollars and cycles the battery far
harder than is economical.
""")
    with b:
        section("Forecast model")
        html(f"""<table class="spec">
<tr><td>Algorithm</td><td>LightGBM (GBDT)</td></tr>
<tr><td>Trees · leaves · learning rate</td><td>500 · 31 · 0.05</td></tr>
<tr><td>Row / column subsampling</td><td>0.8 / 0.8</td></tr>
<tr><td>Features</td><td>{info['n_features']}</td></tr>
<tr><td>Training hours</td><td>{info['n_train']:,}</td></tr>
<tr><td>Test window</td><td>{info['test_start']:%b %d} – {info['test_end']:%b %d %Y}</td></tr>
<tr><td>MAE / RMSE ($/MWh)</td><td>{mae:.2f} / {info['rmse']:.2f}</td></tr>
<tr><td>Naive baseline MAE (t-24)</td><td>{naive_mae:.2f}</td></tr>
</table>""")

    section("Why the backtest is honest")
    html('<div class="note">For each test day the battery <b>commits</b> to the '
         'schedule planned on the forecast, then is paid the <b>actual</b> prices. '
         'Re-optimizing on actual prices would hide the cost of forecast error, so '
         'the backtest never does it. Features use only data available the morning '
         'before, and the train/test split is chronological, never shuffled.</div>')

    section("Experiments to try in the sidebar")
    html('<div class="note">'
         '<b>Degradation to &#36;0</b> — profit rises but cycling nearly triples, '
         'as the optimizer chases tiny spreads.<br>'
         '<b>Power to 100 MW</b> — profit rises but capture falls toward 50%: a '
         'one-hour battery must hit the exact peak, so it depends far more on '
         'forecast precision.<br>'
         '<b>Efficiency to 0.70</b> — fewer spreads clear the losses, so the '
         'battery trades less often.</div>')

    section("Data and limitations")
    html('<div class="note">Default data is a synthetic hourly price series with '
         'realistic structure: twin daily peaks, weekend dips, weather-driven '
         'demand and rare spikes. The repo also includes an EIA v2 loader for '
         'Southern Company (SOCO) hourly demand. EIA publishes demand rather than '
         'wholesale prices, so that mode derives prices through a supply curve. '
         'Next steps: real LMPs from CAISO or PJM, and a dedicated spike '
         'classifier, since most losses occur on spike days.</div>')
    html(f'<div class="foot" style="margin-top:1rem">'
         f'<a href="{REPO_URL}">View the source on GitHub</a></div>')
