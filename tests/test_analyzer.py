from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine.analyzer import (
    compute_correlation_and_risk_contrib,
    compute_swr_analysis,
    run_portfolio_wizard,
    scan_best_single_additions,
    simplify_portfolio,
)
from app.engine.metrics import (
    compute_macro_regimes,
    compute_rolling_consistency,
    estimate_after_tax_cagr,
)
from app.engine.optimizer import solve_optimal_weights
from app.models.schemas import Holding, PortfolioInput, WizardRequest


def _make_synthetic_prices(years: int = 12, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    n = years * 252
    idx = pd.date_range("1975-01-02", periods=n, freq="B")
    spy_r = rng.normal(0.00045, 0.011, n)
    bnd_r = rng.normal(0.00018, 0.0035, n)
    gld_r = rng.normal(0.00025, 0.009, n) - 0.15 * spy_r
    tlt_r = rng.normal(0.00022, 0.0075, n) - 0.25 * spy_r
    voo_r = spy_r + rng.normal(0.0, 0.0004, n)
    df = pd.DataFrame(
        {
            "SPY": 100.0 * np.cumprod(1.0 + spy_r),
            "VOO": 100.0 * np.cumprod(1.0 + voo_r),
            "BND": 100.0 * np.cumprod(1.0 + bnd_r),
            "GLD": 100.0 * np.cumprod(1.0 + gld_r),
            "TLT": 100.0 * np.cumprod(1.0 + tlt_r),
        },
        index=idx,
    )
    rf = pd.Series(0.025 / 252.0, index=idx)
    return df, rf


def test_rolling_consistency_and_regimes_and_tax() -> None:
    df, rf = _make_synthetic_prices(years=15)
    r = df["SPY"].pct_change().dropna()
    b = df["BND"].pct_change().dropna()

    rc = compute_rolling_consistency(r, b)
    assert [row.horizon for row in rc] == ["3Y", "5Y", "10Y"]
    assert all(0.0 <= row.positive_rate <= 1.0 for row in rc)
    assert all(row.beat_benchmark_rate is not None for row in rc)

    regs = compute_macro_regimes(r, rf)
    assert len(regs) >= 2
    assert all(reg.days >= 60 for reg in regs)

    at_low, drag_low = estimate_after_tax_cagr(0.10, 0.05)
    at_high, drag_high = estimate_after_tax_cagr(0.10, 1.00)
    assert at_low > at_high
    assert drag_high > drag_low


def test_all_regime_optimizer_objective() -> None:
    df, rf = _make_synthetic_prices(years=15)
    rets = df[["SPY", "BND", "GLD", "TLT"]].pct_change().dropna()
    w, ok, _ = solve_optimal_weights(rets, rf, objective="all_regime", max_single_weight=0.60)
    assert len(w) == 4
    assert np.isclose(np.sum(w), 1.0, atol=0.02)
    assert ok is True


def test_correlation_redundant_and_risk_contrib() -> None:
    df, rf = _make_synthetic_prices(years=10)
    holdings = [
        Holding(ticker="SPY", weight=0.40),
        Holding(ticker="VOO", weight=0.20),
        Holding(ticker="BND", weight=0.40),
    ]
    res = compute_correlation_and_risk_contrib(holdings, df, benchmark_ticker="SPY", rf_daily=rf)
    assert res.tickers == ["SPY", "VOO", "BND"]
    assert len(res.full_matrix) == 3
    assert any({p.ticker_a, p.ticker_b} == {"SPY", "VOO"} for p in res.redundant_pairs)
    assert np.isclose(sum(item.risk_share for item in res.risk_contributions), 1.0, atol=0.02)


def test_best_additions_and_simplifier() -> None:
    df, rf = _make_synthetic_prices(years=10)
    p = PortfolioInput(
        id="p1",
        name="Equity Heavy",
        holdings=[
            Holding(ticker="SPY", weight=0.70),
            Holding(ticker="VOO", weight=0.30),
        ],
    )
    adds = scan_best_single_additions(p, ["BND", "GLD", "TLT"], df, rf, add_weight=0.15, top_n=3)
    assert len(adds) == 3
    assert all(a.add_weight == 0.15 for a in adds)

    simp = simplify_portfolio(p, ["SPY", "BND", "GLD", "TLT"], df, rf)
    assert len(simp) >= 2
    assert all(opt.holding_count <= 4 for opt in simp)


def test_swr_analysis() -> None:
    df, _ = _make_synthetic_prices(years=25)
    r = df["SPY"].pct_change().dropna()
    swr = compute_swr_analysis(r, horizon_years=30, inflation_adjusted=True)
    assert swr.effective_horizon_years == 24 or swr.effective_horizon_years == 25
    assert swr.cohorts_count >= 1
    assert 0.0 <= swr.max_pwr <= swr.max_swr <= swr.swr_95 <= 0.15
    assert len(swr.rates) == 7


def test_wizard_recommendations() -> None:
    df, rf = _make_synthetic_prices(years=15)
    req = WizardRequest(
        horizon_years=20,
        max_crash_loss=0.25,
        goal="balanced",
        simplicity="simple_3",
        investment_amount=100000.0,
    )
    resp = run_portfolio_wizard(req, df, rf)
    assert len(resp.recommendations) == 3
    assert sum(1 for rec in resp.recommendations if rec.is_best_match) == 1
    assert all(len(rec.holdings) <= 3 for rec in resp.recommendations)
    assert all(rec.worst_dollar_loss >= 0.0 for rec in resp.recommendations)
