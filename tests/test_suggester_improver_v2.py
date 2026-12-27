from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.universe import ALL_UNIVERSE_ASSETS, CURATED_STOCKS, CURATED_UNIVERSE
from app.engine.improver import detect_fee_swaps, improve_portfolio
from app.engine.optimizer import suggest_portfolios
from app.models.schemas import Holding, ImproveRequest, PortfolioInput, SuggestRequest


def test_expanded_universe_unique_and_counts() -> None:
    tickers = [a.ticker for a in ALL_UNIVERSE_ASSETS]
    assert len(tickers) == len(set(tickers)), "Duplicate tickers found in ALL_UNIVERSE_ASSETS!"
    assert len(CURATED_UNIVERSE) == 190
    assert len(CURATED_STOCKS) == 93
    assert len(ALL_UNIVERSE_ASSETS) == 321
    for new_t in ("NTSX", "RSSB", "GDE", "KMLM", "CTA", "BTAL", "COWZ", "MOAT", "IBIT", "TSM", "ASML", "NVO"):
        assert new_t in tickers


def test_suggester_max_holdings_and_er() -> None:
    rng = np.random.default_rng(5)
    idx = pd.date_range("2018-01-02", periods=600, freq="B")
    cols = ["SPY", "QQQ", "VTI", "BND", "TLT", "IEF", "GLD"]
    data = {c: 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, len(idx))) for c in cols}
    prices = pd.DataFrame(data, index=idx)
    rf = pd.Series(0.02 / 252.0, index=idx)
    req = SuggestRequest(objective="max_sortino", max_holdings=3)
    resp = suggest_portfolios(req, prices, rf)
    assert all(len(sp.holdings) <= 3 for sp in resp.portfolios)
    assert all(sp.est_expense_ratio is not None for sp in resp.portfolios)


def test_improver_crisis_hedge_and_fee_swaps() -> None:
    rng = np.random.default_rng(9)
    idx = pd.date_range("2018-01-02", periods=500, freq="B")
    cols = ["SPY", "QQQ", "BND", "TLT", "GLD", "DBMF", "KMLM"]
    data = {c: 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.009, len(idx))) for c in cols}
    prices = pd.DataFrame(data, index=idx)
    rf = pd.Series(0.02 / 252.0, index=idx)
    p = PortfolioInput(id="p1", name="Classic", holdings=[Holding(ticker="SPY", weight=0.6), Holding(ticker="QQQ", weight=0.4)])

    swaps = detect_fee_swaps(p.holdings)
    pairs = {(s.current_ticker, s.cheaper_ticker) for s in swaps}
    assert ("SPY", "SPYM") in pairs
    assert ("QQQ", "QQQM") in pairs

    req = ImproveRequest(portfolio=p, objective="min_cvar")
    resp = improve_portfolio(req, prices, rf)
    assert len(resp.options) == 4
    assert any(o.mode == "crisis_hedge" for o in resp.options)
    assert len(resp.fee_swaps) >= 2
