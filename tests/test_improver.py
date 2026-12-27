from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine.improver import improve_portfolio
from app.models.schemas import Holding, ImproveRequest, PortfolioInput


def _make_universe_prices(n_days: int = 750, seed: int = 99) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", periods=n_days)
    r_spy = rng.normal(0.0005, 0.013, n_days)
    r_qqq = 1.15 * r_spy + rng.normal(0.0001, 0.008, n_days)
    r_ief = rng.normal(0.00022, 0.004, n_days) - 0.25 * r_spy
    r_gld = rng.normal(0.00032, 0.008, n_days) - 0.05 * r_spy
    r_tlt = rng.normal(0.00025, 0.0075, n_days) - 0.30 * r_spy
    r_efa = 0.70 * r_spy + rng.normal(0.00005, 0.007, n_days)

    prices = pd.DataFrame(
        {
            "SPY": 100.0 * np.cumprod(1.0 + r_spy),
            "QQQ": 100.0 * np.cumprod(1.0 + r_qqq),
            "IEF": 100.0 * np.cumprod(1.0 + r_ief),
            "GLD": 100.0 * np.cumprod(1.0 + r_gld),
            "TLT": 100.0 * np.cumprod(1.0 + r_tlt),
            "EFA": 100.0 * np.cumprod(1.0 + r_efa),
        },
        index=dates,
    )
    rf = pd.Series(0.02 / 252.0, index=dates, dtype=float)
    return prices, rf


def test_improve_returns_four_modes() -> None:
    prices, rf = _make_universe_prices()
    req = ImproveRequest(
        portfolio=PortfolioInput(
            id="orig",
            name="Concentrated Equity",
            holdings=[Holding(ticker="SPY", weight=0.6), Holding(ticker="QQQ", weight=0.4)],
            rebalance_frequency="annual",
        ),
        objective="max_sortino",
        max_single_weight=0.45,
    )
    resp = improve_portfolio(req, prices, rf)
    assert len(resp.options) == 4
    modes = [o.mode for o in resp.options]
    assert modes == ["reweight_only", "diversify_core", "frontier_upgrade", "crisis_hedge"]

    # Diversify core should retain at least ~60% in original tickers (SPY + QQQ)
    div_opt = resp.options[1]
    orig_weight_sum = sum(h.weight for h in div_opt.holdings if h.ticker in {"SPY", "QQQ"})
    assert orig_weight_sum >= 0.58

    # Frontier should include current + upgrades
    kinds = {pt.kind for pt in resp.frontier}
    assert "current" in kinds
    assert "upgrade" in kinds
