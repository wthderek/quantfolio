from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.engine.backtester import run_backtest, simulate_portfolio
from app.models.schemas import BacktestRequest, Holding, PortfolioInput


def _make_synthetic_market(n_days: int = 800, seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)

    r_spy = rng.normal(0.0005, 0.011, n_days)
    r_bnd = rng.normal(0.00015, 0.0035, n_days)
    r_gld = rng.normal(0.0003, 0.0085, n_days)

    prices = pd.DataFrame(
        {
            "SPY": 100.0 * np.cumprod(1.0 + r_spy),
            "BND": 100.0 * np.cumprod(1.0 + r_bnd),
            "GLD": 100.0 * np.cumprod(1.0 + r_gld),
        },
        index=dates,
    )
    rf = pd.Series(0.03 / 252.0, index=dates, dtype=float)
    # Smooth ~3% annual inflation
    cpi = pd.Series(100.0 * (1.03 ** (np.arange(n_days) / 252.0)), index=dates, dtype=float)
    return prices, rf, cpi


def test_buy_and_hold_matches_single_asset() -> None:
    prices, rf, _ = _make_synthetic_market(300)
    p = PortfolioInput(
        id="p1",
        name="100% SPY",
        holdings=[Holding(ticker="SPY", weight=1.0)],
        rebalance_frequency="none",
    )
    wealth, twr, contrib = simulate_portfolio(p, prices, rf, initial_amount=10000.0)
    expected_final = 10000.0 * (prices["SPY"].iloc[-1] / prices["SPY"].iloc[0])
    assert abs(wealth.iloc[-1] - expected_final) < 1e-4
    assert abs(contrib - 10000.0) < 1e-6
    assert abs(twr.iloc[0]) < 1e-12


def test_threshold_rebalance_keeps_drift_bounded() -> None:
    dates = pd.bdate_range("2021-01-04", periods=40)
    # Strong divergence: A rallies steadily, B flat
    prices = pd.DataFrame(
        {
            "SPY": 100.0 * (1.02 ** np.arange(40)),
            "BND": np.full(40, 100.0),
        },
        index=dates,
    )
    rf = pd.Series(0.0, index=dates)
    p_none = PortfolioInput(
        id="none", name="No Rebal",
        holdings=[Holding(ticker="SPY", weight=0.5), Holding(ticker="BND", weight=0.5)],
        rebalance_frequency="none",
    )
    p_band = PortfolioInput(
        id="band", name="5% Band",
        holdings=[Holding(ticker="SPY", weight=0.5), Holding(ticker="BND", weight=0.5)],
        rebalance_frequency="threshold", rebalance_band=0.05,
    )
    w_none, _, _ = simulate_portfolio(p_none, prices, rf, initial_amount=10000.0)
    w_band, _, _ = simulate_portfolio(p_band, prices, rf, initial_amount=10000.0)
    assert w_none.iloc[-1] != pytest.approx(w_band.iloc[-1], rel=1e-3)


def test_cashflows_do_not_corrupt_twr_metrics() -> None:
    prices, rf, _ = _make_synthetic_market(500)
    req_lump = BacktestRequest(
        portfolios=[PortfolioInput(id="p", name="60/40", holdings=[Holding(ticker="SPY", weight=0.6), Holding(ticker="BND", weight=0.4)])],
        benchmark="SPY",
        initial_amount=10000.0,
        cashflow_amount=0.0,
        cashflow_frequency="none",
    )
    req_dca = BacktestRequest(
        portfolios=[PortfolioInput(id="p", name="60/40", holdings=[Holding(ticker="SPY", weight=0.6), Holding(ticker="BND", weight=0.4)])],
        benchmark="SPY",
        initial_amount=10000.0,
        cashflow_amount=500.0,
        cashflow_frequency="monthly",
    )
    res_lump = run_backtest(req_lump, prices, rf)
    res_dca = run_backtest(req_dca, prices, rf)

    m_lump = res_lump.results[0].metrics
    m_dca = res_dca.results[0].metrics
    # Final balance must be much larger with DCA, while TWR CAGR/Sharpe stay nearly identical
    assert m_dca.final_balance > m_lump.final_balance
    assert m_dca.total_contributions > m_lump.total_contributions
    assert abs(m_dca.cagr - m_lump.cagr) < 0.005
    assert abs(m_dca.sharpe - m_lump.sharpe) < 0.05


def test_uninvested_cash_earns_rf_and_leverage_pays_spread() -> None:
    dates = pd.bdate_range("2022-01-03", periods=253)
    # Flat asset so cash yield & borrow spread effects are exact
    prices = pd.DataFrame({"SPY": np.full(253, 100.0)}, index=dates)
    rf_annual = 0.04
    rf = pd.Series((1.0 + rf_annual) ** (1.0 / 252.0) - 1.0, index=dates)

    p_cash = PortfolioInput(id="c", name="50% Cash", holdings=[Holding(ticker="SPY", weight=0.5)])
    w_cash, _, _ = simulate_portfolio(p_cash, prices, rf, initial_amount=10000.0, margin_spread=0.02)
    # Half in cash earning ~4% -> ~$10,200 after 252 trading days
    assert 10190.0 < w_cash.iloc[-1] < 10215.0

    p_lev = PortfolioInput(id="l", name="150% Lev", holdings=[Holding(ticker="SPY", weight=1.5)])
    w_lev, _, _ = simulate_portfolio(p_lev, prices, rf, initial_amount=10000.0, margin_spread=0.02)
    # -50% cash paying ~6% -> ~$9,700 after 252 trading days
    assert 9680.0 < w_lev.iloc[-1] < 9720.0


def test_inflation_adjustment_reduces_real_return() -> None:
    prices, rf, cpi = _make_synthetic_market(504)
    req_nom = BacktestRequest(
        portfolios=[PortfolioInput(id="p", name="SPY", holdings=[Holding(ticker="SPY", weight=1.0)])],
        benchmark="SPY",
        inflation_adjusted=False,
    )
    req_real = BacktestRequest(
        portfolios=[PortfolioInput(id="p", name="SPY", holdings=[Holding(ticker="SPY", weight=1.0)])],
        benchmark="SPY",
        inflation_adjusted=True,
    )
    r_nom = run_backtest(req_nom, prices, rf, cpi)
    r_real = run_backtest(req_real, prices, rf, cpi)
    assert r_real.inflation_adjusted is True
    assert r_real.results[0].metrics.cagr < r_nom.results[0].metrics.cagr
    assert r_real.results[0].metrics.final_balance < r_nom.results[0].metrics.final_balance


def test_portfolio_leverage_and_synthetic_ticker_spec() -> None:
    from app.engine.backtester import materialize_synthetic_tickers, parse_ticker_spec

    base, lev, extra_er = parse_ticker_spec("SPY?L=2&E=0.95")
    assert base == "SPY"
    assert lev == 2.0
    assert extra_er == pytest.approx(0.0095)

    dates = pd.bdate_range("2022-01-03", periods=100)
    # Steady +0.2%/day upward trend
    prices = pd.DataFrame({"SPY": 100.0 * (1.002 ** np.arange(100))}, index=dates)
    rf = pd.Series(0.02 / 252.0, index=dates)

    enriched = materialize_synthetic_tickers(["SPY?L=2"], prices, rf, margin_spread=0.015)
    assert "SPY?L=2" in enriched.columns
    assert enriched["SPY?L=2"].iloc[-1] > enriched["SPY"].iloc[-1]

    p_1x = PortfolioInput(id="p1", name="1x", holdings=[Holding(ticker="SPY", weight=1.0)], leverage=1.0)
    p_2x = PortfolioInput(id="p2", name="2x", holdings=[Holding(ticker="SPY", weight=1.0)], leverage=2.0)
    w1, _, _ = simulate_portfolio(p_1x, prices, rf, initial_amount=10000.0)
    w2, _, _ = simulate_portfolio(p_2x, prices, rf, initial_amount=10000.0)
    assert w2.iloc[-1] > w1.iloc[-1]


def test_tactical_sma_reduces_crash_drawdown() -> None:
    from app.engine.backtester import simulate_portfolio_detailed
    from app.models.schemas import TacticalRule

    dates = pd.bdate_range("2020-01-02", periods=320)
    # Flat then steep crash where moving below SMA switches into CASH
    r_spy = np.concatenate([np.full(160, 0.001), np.full(160, -0.008)])
    prices = pd.DataFrame({"SPY": 100.0 * np.cumprod(1.0 + r_spy)}, index=dates)
    rf = pd.Series(0.02 / 252.0, index=dates)

    p_bh = PortfolioInput(id="bh", name="BH", holdings=[Holding(ticker="SPY", weight=1.0)])
    p_tac = PortfolioInput(
        id="tac",
        name="SMA",
        holdings=[Holding(ticker="SPY", weight=1.0)],
        tactical=TacticalRule(mode="sma_price", signal_ticker="SPY", slow_window=50, defensive_ticker="CASH", eval_frequency="daily"),
    )
    w_bh, _, _, _, _, _ = simulate_portfolio_detailed(p_bh, prices, rf, initial_amount=10000.0)
    w_tac, _, _, time_in_mkt, switches, _ = simulate_portfolio_detailed(p_tac, prices, rf, initial_amount=10000.0)
    assert w_tac.iloc[-1] > w_bh.iloc[-1]
    assert time_in_mkt is not None and 0.3 < time_in_mkt < 0.8
    assert switches is not None and switches >= 1


def test_stress_tests_and_top_drawdowns() -> None:
    from app.engine.metrics import compute_stress_tests, compute_top_drawdowns

    dates = pd.bdate_range("2019-06-01", "2023-06-01")
    vals = np.ones(len(dates), dtype=float)
    for i, dt in enumerate(dates):
        if pd.Timestamp("2020-02-19") <= dt <= pd.Timestamp("2020-03-23"):
            vals[i] = vals[i - 1] * 0.985
        elif pd.Timestamp("2022-01-03") <= dt <= pd.Timestamp("2022-10-12"):
            vals[i] = vals[i - 1] * 0.998
        else:
            vals[i] = vals[i - 1] * 1.002 if i > 0 else 1.0

    idx = pd.Series(vals, index=dates)
    st = compute_stress_tests(idx)
    ids = {e.id for e in st}
    assert "covid-2020" in ids
    assert "bear-2022" in ids

    dds = compute_top_drawdowns(idx, top_n=5)
    assert len(dds) >= 2
    assert dds[0].rank == 1
    assert dds[0].depth <= dds[1].depth


def test_monte_carlo_block_bootstrap_monotonic() -> None:
    from app.engine.montecarlo import run_monte_carlo
    from app.models.schemas import MonteCarloRequest

    prices, rf, cpi = _make_synthetic_market(600, seed=42)
    req = MonteCarloRequest(
        portfolio=PortfolioInput(id="mc", name="60/40", holdings=[Holding(ticker="SPY", weight=0.6), Holding(ticker="BND", weight=0.4)]),
        horizon_years=10,
        num_simulations=400,
        block_size_days=21,
        initial_amount=100000.0,
        periodic_cashflow=-4000.0,
        cashflow_frequency="annual",
        inflation_adjusted=True,
        seed=123,
    )
    resp = run_monte_carlo(req, prices, rf, cpi)
    assert len(resp.yearly_percentiles) == 11
    for pt in resp.yearly_percentiles:
        assert pt.p10 <= pt.p25 <= pt.p50 <= pt.p75 <= pt.p90
    assert 0.0 <= resp.success_rate <= 1.0
    assert len(resp.terminal_bins) == 14
