from __future__ import annotations

import json
from pathlib import Path

from app.data.cache import SQLiteMarketCache
from app.models.schemas import Holding, PortfolioInput


def test_saved_portfolios_crud(tmp_path: Path) -> None:
    db_file = tmp_path / "test_saved.db"
    cache = SQLiteMarketCache(str(db_file))

    p1 = PortfolioInput(id="p1", name="Core 60/40", holdings=[Holding(ticker="VTI", weight=0.6), Holding(ticker="BND", weight=0.4)])
    p2 = PortfolioInput(id="p2", name="All Weather", holdings=[Holding(ticker="SPYSIM", weight=0.4), Holding(ticker="IEFSIM", weight=0.4), Holding(ticker="GLDSIM", weight=0.2)])

    cache.upsert_saved_portfolio(
        rec_id="sp-1",
        name="Core 60/40",
        notes="Low cost baseline",
        source="backtester",
        pinned=False,
        portfolio_json=p1.model_dump_json(),
        metrics_json=None,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    cache.upsert_saved_portfolio(
        rec_id="sp-2",
        name="All Weather",
        notes="Inflation hedge",
        source="wizard",
        pinned=True,
        portfolio_json=p2.model_dump_json(),
        metrics_json=json.dumps(
            {
                "cagr": 0.08,
                "total_return": 1.2,
                "volatility": 0.09,
                "sharpe": 0.7,
                "sortino": 1.1,
                "max_drawdown": -0.18,
                "calmar": 0.44,
                "ulcer_index": 4.2,
                "final_balance": 22000.0,
                "net_profit": 12000.0,
                "total_contributions": 10000.0,
            }
        ),
        created_at="2026-01-02T00:00:00+00:00",
        updated_at="2026-01-02T00:00:00+00:00",
    )

    items = cache.list_saved_portfolios()
    assert len(items) == 2
    # Pinned item must sort first
    assert items[0]["id"] == "sp-2"
    assert items[0]["pinned"] is True

    updated = cache.update_saved_portfolio("sp-1", name="Core 60/40 v2", notes="Renamed", pinned=True)
    assert updated is not None
    assert updated["name"] == "Core 60/40 v2"
    assert updated["pinned"] is True

    assert cache.delete_saved_portfolio("sp-2") is True
    assert cache.delete_saved_portfolio("sp-missing") is False
    remaining = cache.list_saved_portfolios()
    assert len(remaining) == 1
    assert remaining[0]["id"] == "sp-1"
