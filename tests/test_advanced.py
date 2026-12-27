from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine.advanced import run_goal_optimizer, run_walk_forward
from app.engine.optimizer import solve_optimal_weights
from app.engine.tax_yield import compute_asset_location, get_estimated_yield
from app.models.schemas import GoalOptimizeRequest, Holding, WalkForwardRequest


def _make_market(years: int = 12, seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    n = years * 252
    idx = pd.date_range("1990-01-02", periods=n, freq="B")
    spy_r = rng.normal(0.00048, 0.011, n)
    qqq_r = rng.normal(0.00060, 0.015, n)
    ief_r = rng.normal(0.00022, 0.0045, n) - 0.15 * spy_r
    gld_r = rng.normal(0.00026, 0.009, n) - 0.05 * spy_r
    df = pd.DataFrame(
        {
            "SPYSIM": 100.0 * np.cumprod(1.0 + spy_r),
            "QQQSIM": 100.0 * np.cumprod(1.0 + qqq_r),
            "IEFSIM": 100.0 * np.cumprod(1.0 + ief_r),
            "GLDSIM": 100.0 * np.cumprod(1.0 + gld_r),
            "SCHD": 100.0 * np.cumprod(1.0 + spy_r * 0.85 + 0.00005),
        },
        index=idx,
    )
    rf = pd.Series(0.025 / 252.0, index=idx)
    cpi = pd.Series(100.0 * (1.025 ** (np.arange(n) / 252.0)), index=idx)
    return df, rf, cpi


def test_tail_risk_and_yield_objectives() -> None:
    df, rf, _ = _make_market(years=10)
    rets = df[["SPYSIM", "IEFSIM", "GLDSIM", "SCHD"]].pct_change().dropna()
    for obj in ("min_cvar", "max_omega", "max_yield"):
        w, _, _ = solve_optimal_weights(rets, rf, objective=obj, max_single_weight=0.60, n_random_starts=2)
        assert len(w) == 4
        assert np.isclose(np.sum(w), 1.0, atol=0.02)
        assert np.all(w >= -1e-4)

    # Yield floor pushes weight toward higher-yielding ETFs (IEFSIM ~4.05%, SCHD ~3.55%)
    w_y, ok_y, _ = solve_optimal_weights(
        rets, rf, objective="max_sortino", min_yield=0.032, max_single_weight=0.80, n_random_starts=2
    )
    assert ok_y is True or np.sum(w_y) > 0.98
    achieved_y = sum(float(wt) * get_estimated_yield(t) for t, wt in zip(rets.columns, w_y))
    assert achieved_y >= 0.028


def test_asset_location_and_yield_lookup() -> None:
    assert get_estimated_yield("BND") > get_estimated_yield("QQQ")
    assert get_estimated_yield("GLD") == 0.0
    holdings = [
        Holding(ticker="VTI", weight=0.40),
        Holding(ticker="BND", weight=0.30),
        Holding(ticker="QQQ", weight=0.20),
        Holding(ticker="VNQ", weight=0.10),
    ]
    loc = compute_asset_location(holdings, has_tactical=False)
    by_t = {item.ticker: item.recommended_account for item in loc.items}
    assert by_t["VTI"] == "taxable"
    assert by_t["BND"] == "tax_deferred"
    assert by_t["VNQ"] == "tax_deferred"
    assert by_t["QQQ"] == "roth"
    assert loc.est_annual_tax_savings_bps >= 0.0


def test_walk_forward_rolling_oos() -> None:
    df, rf, cpi = _make_market(years=12)
    req = WalkForwardRequest(
        objective="min_cvar",
        universe_mode="extended_sim",
        train_years=4,
        test_months=12,
        max_single_weight=0.50,
    )
    resp = run_walk_forward(req, df[["SPYSIM", "QQQSIM", "IEFSIM", "GLDSIM"]], rf, cpi)
    assert resp.folds_count >= 5
    assert len(resp.dates) == len(resp.wf_growth_10k) == len(resp.eq_growth_10k) == len(resp.bench_60_40_growth_10k)
    assert len(resp.latest_holdings) >= 1


def test_goal_probability_optimizer() -> None:
    from app.models.schemas import PortfolioInput

    df, rf, cpi = _make_market(years=10)
    cur_p = PortfolioInput(id="cur", name="My 50/50", holdings=[Holding(ticker="SPYSIM", weight=0.5), Holding(ticker="IEFSIM", weight=0.5)])
    req = GoalOptimizeRequest(
        initial_amount=50000.0,
        periodic_cashflow=1500.0,
        cashflow_frequency="monthly",
        target_amount=400000.0,
        horizon_years=12,
        target_probability=0.80,
        max_holdings=3,
        current_portfolio=cur_p,
        num_simulations=400,
        inflation_adjusted=True,
        seed=42,
    )
    resp = run_goal_optimizer(req, df[["SPYSIM", "QQQSIM", "IEFSIM", "GLDSIM"]], rf, cpi)
    assert len(resp.candidates) >= 5
    assert sum(1 for c in resp.candidates if c.is_recommended) == 1
    assert all(len(c.holdings) <= 3 for c in resp.candidates)
    assert all(c.est_expense_ratio is not None for c in resp.candidates)
    assert resp.current_candidate is not None
    assert 0.0 <= resp.recommended.hit_probability <= 1.0

    # Stretch target triggers actionable Gap Solver
    stretch = GoalOptimizeRequest(
        initial_amount=10000.0,
        periodic_cashflow=200.0,
        cashflow_frequency="monthly",
        target_amount=2000000.0,
        horizon_years=10,
        target_probability=0.90,
        num_simulations=300,
        inflation_adjusted=True,
        seed=42,
    )
    s_resp = run_goal_optimizer(stretch, df[["SPYSIM", "QQQSIM", "IEFSIM", "GLDSIM"]], rf, cpi)
    assert s_resp.goal_achievable is False
    assert (s_resp.est_required_cashflow is not None) or (s_resp.est_required_horizon_years is not None)
