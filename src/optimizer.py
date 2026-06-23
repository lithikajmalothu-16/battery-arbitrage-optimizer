"""
optimizer.py
------------
Battery arbitrage optimizer using Linear Programming (PuLP).

GIVEN: a sequence of known prices (one per hour).
DECIDES: how much to charge / discharge each hour.
GOAL: maximize total profit, while respecting the battery's physics.

This is the "decision engine." Feed it TRUE prices -> you get the
theoretical max profit (the ceiling). Feed it FORECAST prices -> you get
what a real operator could actually achieve. The gap between those two
numbers is the cost of imperfect forecasting.
"""

import pulp
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Battery specification. These are the physical limits of the asset.
# Change these to model a different battery.
# ---------------------------------------------------------------------------
class Battery:
    def __init__(self,
                 capacity_mwh=100.0,     # max energy stored ("tank size")
                 power_mw=25.0,          # max charge/discharge rate per hour
                 round_trip_eff=0.85,    # fraction of energy that survives a full cycle
                 initial_soc=50.0,       # starting energy in the battery
                 degradation_cost=12.5): # $/MWh wear cost PER DIRECTION of throughput
        self.capacity = capacity_mwh
        self.power = power_mw
        # Split the round-trip efficiency into two symmetric one-way effs,
        # so eff_c * eff_d = round_trip_eff. Each ~0.922 for 0.85 round trip.
        self.eff_c = np.sqrt(round_trip_eff)   # charging efficiency
        self.eff_d = np.sqrt(round_trip_eff)   # discharging efficiency
        self.initial_soc = initial_soc
        # Wear cost per MWh moved. Applied to BOTH charge and discharge, so a
        # full cycle (charge 100 + discharge 100) costs ~ 2 * 100 * this value.
        # 12.5 per direction -> ~$25/MWh-cycled total, derived from
        # $25M build cost / 1,000,000 MWh lifetime throughput.
        self.degradation_cost = degradation_cost


def optimize(prices, battery, final_soc=None):
    """
    Solve the arbitrage LP for a window of known prices.

    prices    : 1D array-like of hourly prices ($/MWh), length T
    battery   : a Battery instance
    final_soc : if set, force the battery to END at this charge level.
                (Prevents the optimizer from "cheating" by selling the
                 whole battery empty at the end of the window with no
                 intention of refilling. We'll discuss this below.)

    Returns a DataFrame with the chosen schedule and a profit total.
    """
    prices = np.asarray(prices, dtype=float)
    T = len(prices)

    # --- Create the problem object. We are MAXIMIZING profit. ---
    prob = pulp.LpProblem("battery_arbitrage", pulp.LpMaximize)

    # --- DECISION VARIABLES (one set per hour) ---
    # charge[t]    in [0, power]      MW drawn from grid this hour
    # discharge[t] in [0, power]      MW pushed to grid this hour
    # soc[t]       in [0, capacity]   energy in battery at END of hour t
    charge = pulp.LpVariable.dicts("charge", range(T),
                                   lowBound=0, upBound=battery.power)
    discharge = pulp.LpVariable.dicts("discharge", range(T),
                                      lowBound=0, upBound=battery.power)
    soc = pulp.LpVariable.dicts("soc", range(T),
                                lowBound=0, upBound=battery.capacity)

    # --- OBJECTIVE: sum over hours of (sell revenue - buy cost - wear) ---
    # price[t] is a constant; charge/discharge are variables -> still linear.
    # The degradation term charges c_deg for every MWh moved in EITHER
    # direction, so the LP only trades when the price spread beats the wear.
    c_deg = battery.degradation_cost
    prob += pulp.lpSum([
        prices[t] * discharge[t]
        - prices[t] * charge[t]
        - c_deg * (charge[t] + discharge[t])
        for t in range(T)
    ]), "total_profit"

    # --- CONSTRAINT 1: energy balance, hour by hour ---
    for t in range(T):
        prev = battery.initial_soc if t == 0 else soc[t - 1]
        # New charge = old charge + (what entered) - (what left)
        # Energy entering battery = eff_c * charge   (losses on the way in)
        # Energy leaving battery  = discharge / eff_d (must drain extra to
        #                            deliver 'discharge' to the grid)
        prob += (
            soc[t] == prev
            + battery.eff_c * charge[t]
            - (1.0 / battery.eff_d) * discharge[t]
        ), f"energy_balance_{t}"

    # --- CONSTRAINT 2 (optional): end-of-window charge level ---
    # Without this, the LP empties the battery at the last hour because
    # leftover stored energy is "worth nothing" inside the window. Forcing
    # a final SoC makes day-to-day results comparable and realistic.
    if final_soc is not None:
        prob += soc[T - 1] == final_soc, "final_soc"

    # --- SOLVE ---
    prob.solve(pulp.PULP_CBC_CMD(msg=0))  # CBC is the bundled free solver

    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        raise RuntimeError(f"Solver did not find optimum: {status}")

    # --- Extract the schedule into a tidy DataFrame ---
    # IMPORTANT distinction:
    #   cashflow      = actual money in/out this hour = price*(d - c)
    #   wear_cost     = accounting cost of battery wear this hour
    #   net           = cashflow - wear_cost  (what the LP actually maximizes)
    rows = []
    for t in range(T):
        c = charge[t].value()
        d = discharge[t].value()
        cash = prices[t] * d - prices[t] * c
        wear = c_deg * (c + d)
        rows.append({
            "price": prices[t],
            "charge_mw": c,
            "discharge_mw": d,
            "soc_mwh": soc[t].value(),
            "cashflow": cash,            # gross cash
            "wear_cost": wear,           # degradation accounting cost
            "net": cash - wear,          # profit net of wear
        })
    result = pd.DataFrame(rows)
    # total_profit from the solver already nets out wear (it's the objective).
    result.attrs["total_profit"] = pulp.value(prob.objective)   # net of wear
    result.attrs["gross_cashflow"] = result["cashflow"].sum()   # before wear
    result.attrs["total_wear"] = result["wear_cost"].sum()
    return result


if __name__ == "__main__":
    # Quick sanity test on a tiny hand-made price series so we can verify
    # the optimizer does the obvious thing: buy cheap, sell dear.
    # 6 hours: cheap, cheap, expensive, cheap, expensive, expensive
    test_prices = [10, 10, 90, 10, 90, 90]
    bat = Battery(capacity_mwh=100, power_mw=25, round_trip_eff=0.85,
                  initial_soc=0)
    res = optimize(test_prices, bat, final_soc=0)
    pd.set_option("display.width", 120)
    print(res.round(2))
    print(f"\nTotal profit: ${res.attrs['total_profit']:.2f}")
