from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine.optimizer import solve_optimal_weights, suggest_portfolios
from app.models.schemas import SuggestRequest


def _make_multi_asset_prices(n_days: int = 800, seed: int = 12) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", periods=n_days)
    r_eq = rng.normal(0.00055, 0.012, n_days)
    r_bnd = rng.normal(0.00018, 0.0038, n_days) - 0.15 * r_eq
    r_gld = rng.normal(0.00028, 0.0085, n_days)
    r_int = 0.65 * r_eq + rng.normal(0.0001, 0.009, n_days)

    prices = pd.DataFrame(
        {
            "VTI": 100.0 * np.cumprod(1.0 + r_eq),
            "EFA": 100.0 * np.cumprod(1.0 + r_int),
            "IEF": 100.0 * np.cumprod(1.0 + r_bnd),
            "GLD": 100.0 * np.cumprod(1.0 + r_gld),
        },
        index=dates,
    )
    rf = pd.Series(0.025 / 252.0, index=dates, dtype=float)
    return prices, rf


def test_long_only_objectives_sum_to_one() -> None:
    prices, rf = _make_multi_asset_prices()
    rets = prices.pct_change().dropna()
    for obj in ("max_sortino", "max_sharpe", "min_volatility", "risk_parity", "hrp"):
        w, feasible, _ = solve_optimal_weights(rets, rf, objective=obj, max_single_weight=0.60)
        assert feasible is True
        assert abs(float(np.sum(w)) - 1.0) < 0.01
        assert np.all(w >= -1e-6)
        assert np.all(w <= 0.60 + 0.01)


def test_suggest_portfolios_returns_optimal_and_alternatives() -> None:
    prices, rf = _make_multi_asset_prices()
    req = SuggestRequest(objective="max_sortino", max_single_weight=0.50)
    resp = suggest_portfolios(req, prices, rf)
    assert resp.feasible is True
    assert len(resp.portfolios) >= 3
    assert resp.portfolios[0].is_optimal is True
    assert len(resp.frontier) > 5


def test_infeasible_target_triggers_nearest_feasible_fallback() -> None:
    prices, rf = _make_multi_asset_prices()
    req = SuggestRequest(
        objective="max_sortino",
        max_volatility=0.01,
        min_cagr=0.50,  # Impossible long-only target
    )
    resp = suggest_portfolios(req, prices, rf)
    assert resp.feasible is False
    assert resp.feasibility_note is not None
    assert len(resp.portfolios) >= 3


def test_universe_has_100_plus_etfs_above_1b_and_sqlite_filters(tmp_path) -> None:
    from app.data.cache import SQLiteMarketCache
    from app.data.universe import CURATED_UNIVERSE

    assert len(CURATED_UNIVERSE) >= 100
    tickers = [a.ticker for a in CURATED_UNIVERSE]
    assert len(tickers) == len(set(tickers))
    assert all(a.aum_billions >= 1.0 for a in CURATED_UNIVERSE)

    cache = SQLiteMarketCache(str(tmp_path / "test_universe.db"))
    cache.seed_etf_universe(CURATED_UNIVERSE)
    all_rows = cache.list_etf_universe(min_aum_billions=1.0)
    big_rows = cache.list_etf_universe(min_aum_billions=10.0)
    assert len(all_rows) == len(CURATED_UNIVERSE)
    assert 0 < len(big_rows) < len(all_rows)
    assert all(a.aum_billions >= 10.0 for a in big_rows)


def test_prescreen_and_suggest_handle_large_universe() -> None:
    from app.engine.optimizer import _prescreen_universe

    rng = np.random.default_rng(77)
    n_days, n_assets = 400, 60
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    data = {}
    for i in range(n_assets):
        rets = rng.normal(0.0001 + 0.00001 * i, 0.005 + 0.00015 * i, n_days)
        data[f"ETF{i:02d}"] = 100.0 * np.cumprod(1.0 + rets)
    prices = pd.DataFrame(data, index=dates)
    rf = pd.Series(0.02 / 252.0, index=dates, dtype=float)

    screened = _prescreen_universe(prices.pct_change().dropna(), rf, "max_sortino", max_assets=24)
    assert screened.shape[1] == 24

    resp = suggest_portfolios(SuggestRequest(objective="max_sortino", max_single_weight=0.40), prices, rf)
    assert resp.evaluated_count == n_assets
    assert len(resp.portfolios) >= 3


def test_blue_chip_stocks_universe_and_guardrails(tmp_path) -> None:
    import sqlite3
    from app.data.cache import SQLiteMarketCache
    from app.data.universe import ALL_UNIVERSE_ASSETS, CURATED_STOCKS, CURATED_UNIVERSE

    assert len(CURATED_STOCKS) >= 80
    etf_tickers = {a.ticker for a in CURATED_UNIVERSE}
    stock_tickers = [a.ticker for a in CURATED_STOCKS]
    assert len(stock_tickers) == len(set(stock_tickers))
    assert len(etf_tickers.intersection(stock_tickers)) == 0
    assert all(a.instrument_type == "stock" for a in CURATED_STOCKS)
    assert all(a.aum_billions >= 50.0 for a in CURATED_STOCKS)
    assert all(a.inception_year <= 2015 for a in CURATED_STOCKS)
    sectors = {a.sector for a in CURATED_STOCKS if a.sector}
    assert len(sectors) == 11

    # Verify auto-migration on legacy 8-column etf_universe table
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE etf_universe (
            ticker TEXT PRIMARY KEY, name TEXT NOT NULL, asset_class TEXT NOT NULL,
            category TEXT NOT NULL, core_default INTEGER NOT NULL, expense_ratio REAL NOT NULL,
            aum_billions REAL NOT NULL, inception_year INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    cache = SQLiteMarketCache(str(db_path))
    cache.seed_etf_universe(ALL_UNIVERSE_ASSETS)
    assert len(cache.list_etf_universe(instrument_type="stock", min_aum_billions=50.0)) == len(CURATED_STOCKS)

    # Verify core_satellite guardrails & disclaimer
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2019-01-02", periods=500)
    prices = pd.DataFrame(
        {
            "SPY": 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.011, 500)),
            "IEF": 100.0 * np.cumprod(1.0 + rng.normal(0.00015, 0.004, 500)),
            "GLD": 100.0 * np.cumprod(1.0 + rng.normal(0.00025, 0.008, 500)),
            "AAPL": 100.0 * np.cumprod(1.0 + rng.normal(0.0012, 0.016, 500)),
            "MSFT": 100.0 * np.cumprod(1.0 + rng.normal(0.0011, 0.015, 500)),
            "NVDA": 100.0 * np.cumprod(1.0 + rng.normal(0.0016, 0.025, 500)),
            "JNJ": 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.009, 500)),
        },
        index=dates,
    )
    rf = pd.Series(0.02 / 252.0, index=dates, dtype=float)
    req = SuggestRequest(
        objective="max_sortino",
        universe_mode="core_satellite",
        max_single_weight=0.45,
        max_single_stock_weight=0.15,
        max_sector_weight=0.30,
        shrink_stock_returns=True,
    )
    resp = suggest_portfolios(req, prices, rf)
    assert resp.stock_disclaimer is not None
    opt_holdings = resp.portfolios[0].holdings
    stock_set = {"AAPL", "MSFT", "NVDA", "JNJ"}
    for h in opt_holdings:
        if h.ticker in stock_set:
            assert h.weight <= 0.17
