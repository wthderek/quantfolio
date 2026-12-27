from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine.quant_lab import (
    compute_factor_exposure,
    compute_scenario_stress,
    run_parameter_sweep,
    run_resampled_optimization,
)
from app.models.schemas import ResampledOptimizeRequest, SweepRequest


def _make_factor_market(years: int = 8, seed: int = 11) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    n = years * 252
    idx = pd.date_range("2015-01-02", periods=n, freq="B")
    spy = rng.normal(0.00045, 0.011, n)
    iwm = spy + rng.normal(0.0, 0.005, n)
    vtv = spy + rng.normal(-0.00005, 0.004, n)
    vug = spy + rng.normal(0.00008, 0.004, n)
    mtum = spy + rng.normal(0.00006, 0.004, n)
    qqq = spy * 1.15 + rng.normal(0.00012, 0.005, n)
    tlt = rng.normal(0.00018, 0.007, n) - 0.25 * spy
    shy = rng.normal(0.00008, 0.001, n)
    gld = rng.normal(0.00022, 0.0085, n) - 0.05 * spy
    df = pd.DataFrame(
        {
            "SPY": 100.0 * np.cumprod(1.0 + spy),
            "IWM": 100.0 * np.cumprod(1.0 + iwm),
            "VTV": 100.0 * np.cumprod(1.0 + vtv),
            "VUG": 100.0 * np.cumprod(1.0 + vug),
            "MTUM": 100.0 * np.cumprod(1.0 + mtum),
            "QQQ": 100.0 * np.cumprod(1.0 + qqq),
            "TLT": 100.0 * np.cumprod(1.0 + tlt),
            "SHY": 100.0 * np.cumprod(1.0 + shy),
            "GLD": 100.0 * np.cumprod(1.0 + gld),
        },
        index=idx,
    )
    rf = pd.Series(0.02 / 252.0, index=idx)
    cpi = pd.Series(100.0 * (1.025 ** (np.arange(n) / 252.0)), index=idx)
    return df, rf, cpi


def test_factor_exposure_and_scenarios() -> None:
    df, rf, _ = _make_factor_market(years=6)
    port_r = 0.6 * df["SPY"].pct_change().dropna() + 0.4 * df["TLT"].pct_change().dropna()
    fe = compute_factor_exposure(port_r, df, rf)
    assert fe is not None
    assert fe.r_squared > 0.90
    assert any(f.name == "Market (Equity)" and 0.45 < f.beta < 0.75 for f in fe.factors)

    sc = compute_scenario_stress(port_r, df)
    assert sc is not None
    assert len(sc.presets) == 5
    assert sc.betas.equity_beta > 0.3
    assert sc.betas.bond_beta > 0.2


def test_resampled_optimization() -> None:
    df, rf, cpi = _make_factor_market(years=6)
    req = ResampledOptimizeRequest(
        objective="max_sortino",
        n_resamples=15,
        block_size_days=42,
        max_single_weight=0.55,
        seed=99,
    )
    resp = run_resampled_optimization(req, df[["SPY", "QQQ", "TLT", "GLD"]], rf, cpi)
    assert resp.n_resamples == 15
    assert 0.0 <= resp.stability_score <= 100.0
    assert len(resp.resampled_holdings) >= 1
    assert np.isclose(sum(h.weight for h in resp.resampled_holdings), 1.0, atol=0.02)


def test_sweep_blend_and_tactical_2d() -> None:
    df, rf, cpi = _make_factor_market(years=6)
    req_b = SweepRequest(mode="blend", ticker_a="SPY", ticker_b="TLT", metric="sortino")
    res_b = run_parameter_sweep(req_b, df[["SPY", "TLT"]], rf, cpi)
    assert res_b.mode == "blend"
    assert len(res_b.blend_points) == 21
    assert res_b.best_portfolio.holdings

    req_t = SweepRequest(
        mode="tactical_2d",
        ticker_a="SPY",
        defensive_ticker="SHY",
        tactical_mode="sma_price",
        metric="sortino",
    )
    res_t = run_parameter_sweep(req_t, df[["SPY", "SHY"]], rf, cpi)
    assert res_t.mode == "tactical_2d"
    assert len(res_t.windows) == 5
    assert len(res_t.leverages) == 5
    assert len(res_t.heatmap_cells) == 25
    assert res_t.robustness_score is not None
