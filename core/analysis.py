"""Stage 3 — scenarios, custom simulation and sensitivity analysis (notebook section 3)."""
import numpy as np
import pandas as pd

from .config import ASSUMPTIONS, SCENARIOS, STRATEGIES, copy_assumptions
from .ml import urgency_level
from .optimizer import (evaluate, net60_policy, optimise_dynamic, static_policy, summarise,
                        supplier_response, validate)

STAGE_COLUMNS = ["invoiceNumber", "customerID", "InvoiceDate", "DueDate", "InvoiceAmount", "LatePayment",
                 "DaysLate", "Predicted_Late_Probability", "Urgency_Score", "Urgency_Level"]


def stage_data_from(urgency_results, a=ASSUMPTIONS):
    sd = urgency_results[STAGE_COLUMNS].copy()
    sd["Net60_Due_Date"] = sd["InvoiceDate"] + pd.Timedelta(days=a["standard_terms_days"])
    return sd


def run_one_scenario(stage_data, base_scores, name, budget, shift, a=ASSUMPTIONS):
    """Three strategies for one scenario, with KPIs, constraint checks and solver info."""
    scores = np.minimum(100, base_scores + shift)
    tiers = urgency_level(scores, a["urgency_bands"])
    dyn_dec, info = optimise_dynamic(stage_data, tiers, budget, a)
    frames, kpis, checks = [], [], []
    for strat, dec in [("Standard Net-60", net60_policy(stage_data)),
                       ("Static Discounting", static_policy(stage_data, tiers, budget, a)),
                       ("Dynamic (ML + MILP)", dyn_dec)]:
        f = evaluate(stage_data, dec, tiers, scores, a, scenario=name, strategy=strat)
        frames.append(f)
        kpis.append({"Scenario": name, "Strategy": strat, **summarise(f, budget)})
        checks.append({"Scenario": name, "Strategy": strat, **validate(f, budget, strat, a, n_expected=len(stage_data))})
    return frames, kpis, checks, {"Scenario": name, **info}


def run_scenarios(stage_data, base_scores, scenarios=SCENARIOS, a=ASSUMPTIONS):
    frames, kpis, checks, solver = [], [], [], []
    for name, cfg in scenarios.items():
        f, k, c, s = run_one_scenario(stage_data, base_scores, name, cfg["daily_budget"], cfg["urgency_shift"], a)
        frames += f; kpis += k; checks += c; solver.append(s)
    kpi = pd.DataFrame(kpis).set_index(["Scenario", "Strategy"])
    val = pd.DataFrame(checks).set_index(["Scenario", "Strategy"])
    gap = a["solver_mip_gap"]
    optimality = {s: bool(kpi.loc[(s, "Dynamic (ML + MILP)"), "Buyer_Net_Savings"]
                          >= kpi.loc[(s, "Static Discounting"), "Buyer_Net_Savings"] * (1 - gap) - 1e-6
                          and kpi.loc[(s, "Static Discounting"), "Buyer_Net_Savings"] >= -1e-9)
                  for s in scenarios}
    return {"results": pd.concat(frames, ignore_index=True), "kpi": kpi, "validation": val,
            "solver": pd.DataFrame(solver), "optimality": optimality}


def run_sensitivity(stage_data, base_scores, base_budget, a=ASSUMPTIONS, progress=None):
    def run_point(aa, budget, shift=0):
        scores = np.minimum(100, base_scores + shift)
        tiers = urgency_level(scores, aa["urgency_bands"])
        dec, info = optimise_dynamic(stage_data, tiers, budget, aa)
        fd = evaluate(stage_data, dec, tiers, scores, aa)
        fs = evaluate(stage_data, static_policy(stage_data, tiers, budget, aa), tiers, scores, aa)
        assert all(validate(fd, budget, "Dynamic (ML + MILP)", aa).values())
        kd, ks = summarise(fd, budget), summarise(fs, budget)
        return {"Dynamic_Buyer_Net_Savings": kd["Buyer_Net_Savings"], "Static_Buyer_Net_Savings": ks["Buyer_Net_Savings"],
                "Dynamic_Pct_Paid_Early": kd["Pct_Paid_Early"], "Static_Pct_Paid_Early": ks["Pct_Paid_Early"],
                "Dynamic_Days_Accelerated": kd["Value_Weighted_Days_Accelerated"],
                "Dynamic_Supplier_Net_Benefit": kd["Supplier_Net_Benefit"], "Solver_gap": info["mip_gap"]}

    grid = ([("Buyer cost of capital (APR)", v, copy_assumptions(buyer_cost_of_capital_apr=v), base_budget, 0)
             for v in [0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.24]]
            + [("Daily early-payment budget", b, a, b, 0) for b in [50, 100, 150, 200, 250, 300, 450, 600]]
            + [("Supplier reservation APR multiplier", m,
                copy_assumptions(supplier_reservation_apr={u: r * m for u, r in a["supplier_reservation_apr"].items()}),
                base_budget, 0) for m in [0.75, 1.0, 1.25, 1.5]]
            + [("Urgency score shift (supplier distress)", s, a, base_budget, s) for s in [0, 15, 30, 45]])
    rows = []
    for k, (param, value, aa, budget, shift) in enumerate(grid):
        rows.append({"Parameter": param, "Value": value, **run_point(aa, budget, shift)})
        if progress:
            progress((k + 1) / len(grid), f"{param} = {value}")
    return pd.DataFrame(rows)


__all__ = ["STRATEGIES", "stage_data_from", "run_one_scenario", "run_scenarios", "run_sensitivity"]
