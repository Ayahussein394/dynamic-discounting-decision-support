"""Cached orchestration: data -> ML -> urgency -> optimization -> scenarios -> analyses.

Every page reads from these functions, so all sections share one set of results.
Heavy steps are cached on disk (Streamlit `persist="disk"`), so they run once per machine.
"""
import streamlit as st

from . import analysis, data, ml
import pandas as pd

from .config import ASSUMPTIONS, ROOT, SCENARIOS, STRATEGIES, TIERS, copy_assumptions
from .optimizer import summarise

CACHE = dict(persist="disk", show_spinner=False)


@st.cache_data(**CACHE)
def get_prep():
    return data.prepare()


@st.cache_data(**CACHE)
def get_stage1():
    return ml.run_stage1(get_prep())


@st.cache_data(**CACHE)
def get_stage_inputs():
    s1 = get_stage1()
    stage_data = analysis.stage_data_from(s1["urgency_results"])
    base_scores = stage_data["Urgency_Score"].to_numpy()
    base_tiers = ml.urgency_level(base_scores, ASSUMPTIONS["urgency_bands"])
    return stage_data, base_scores, base_tiers


@st.cache_data(**CACHE)
def get_scenarios():
    stage_data, base_scores, _ = get_stage_inputs()
    return analysis.run_scenarios(stage_data, base_scores, SCENARIOS, ASSUMPTIONS)


@st.cache_data(max_entries=32, **CACHE)
def get_custom_scenario(budget, shift, apr, res_mult, static_rate, static_days):
    a = copy_assumptions(buyer_cost_of_capital_apr=apr, static_discount_rate=static_rate,
                         static_days_early=int(static_days),
                         supplier_reservation_apr={u: r * res_mult for u, r in ASSUMPTIONS["supplier_reservation_apr"].items()})
    stage_data, base_scores, _ = get_stage_inputs()
    frames, kpis, checks, info = analysis.run_one_scenario(stage_data, base_scores, "Custom scenario", budget, shift, a)
    return {"results": pd.concat(frames, ignore_index=True),
            "kpi": pd.DataFrame(kpis).set_index("Strategy").drop(columns="Scenario"),
            "validation": pd.DataFrame(checks).set_index("Strategy").drop(columns="Scenario"),
            "solver": info, "assumptions": a}


@st.cache_data(**CACHE)
def get_sensitivity():
    stage_data, base_scores, _ = get_stage_inputs()
    return analysis.run_sensitivity(stage_data, base_scores, SCENARIOS["Base Case"]["daily_budget"], ASSUMPTIONS)


MARKER_DIR = ROOT / ".dd_cache_markers"


def has_run(name):
    """Heavy, button-triggered analyses (for example the sensitivity analysis) remember that they were run."""
    return (MARKER_DIR / name).exists()


def mark_run(name):
    MARKER_DIR.mkdir(exist_ok=True)
    (MARKER_DIR / name).touch()




# ---------------------------------------------------------------- product layer (thin cached wrappers)
from . import portfolio as PF  # noqa: E402


@st.cache_data(**CACHE)
def get_demo_portfolio():
    return PF.demo_portfolio(get_stage1()["urgency_results"])


@st.cache_data(max_entries=16, show_spinner=False)
def score_upload(clean):
    s1 = get_stage1()
    return PF.score_invoices(clean, get_prep()["df"], s1["final_model"], s1["features"])


@st.cache_data(max_entries=24, show_spinner=False)
def plan_for(portfolio, skey):
    return PF.run_plan(portfolio, dict(skey))


@st.cache_data(max_entries=8, show_spinner=False)
def budget_curve_for(portfolio, skey, budgets):
    return PF.budget_curve(portfolio, dict(skey), list(budgets))
