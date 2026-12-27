from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.simulator import (
    LIVE_TO_SIM_MAP,
    SIMULATED_SPECS,
    SIMULATED_UNIVERSE_ASSETS,
    build_leveraged_pre_inception,
    build_stacked_pre_inception,
    splice_pre_inception,
    synthesize_bond_total_return_index,
    synthesize_tbill_total_return_index,
)


def test_catalog_integrity() -> None:
    assert len(SIMULATED_SPECS) == 38
    assert len(SIMULATED_UNIVERSE_ASSETS) == 38
    assert all(a.instrument_type == "simulated" for a in SIMULATED_UNIVERSE_ASSETS)
    assert LIVE_TO_SIM_MAP["SPY"] == "SPYSIM"
    assert LIVE_TO_SIM_MAP["TLT"] == "TLTSIM"
    assert LIVE_TO_SIM_MAP["GLD"] == "GLDSIM"
    assert LIVE_TO_SIM_MAP["QQQ"] == "QQQSIM"
    assert LIVE_TO_SIM_MAP["XLK"] == "XLKSIM"
    assert LIVE_TO_SIM_MAP["XLU"] == "XLUSIM"
    assert LIVE_TO_SIM_MAP["SMH"] == "SMHSIM"
    assert LIVE_TO_SIM_MAP["XLRE"] == "XLRESIM"
    assert "CASHX" in SIMULATED_SPECS


def test_synthesize_bond_total_return_flat_and_shock() -> None:
    idx = pd.date_range("1980-01-01", periods=253, freq="B")
    flat_y = pd.Series(5.0, index=idx)
    tr_flat = synthesize_bond_total_return_index(flat_y, maturity_years=10.0, expense_ratio=0.0)
    assert np.isclose(tr_flat.iloc[0], 100.0)
    # ~1 year of constant 5% coupon should end near ~105
    assert 104.0 < tr_flat.iloc[-1] < 106.5

    # Yield jump up -> bond price drops immediately
    shock_y = pd.Series([5.0, 6.0], index=idx[:2])
    tr_shock = synthesize_bond_total_return_index(shock_y, maturity_years=20.0, expense_ratio=0.0)
    assert tr_shock.iloc[1] < tr_shock.iloc[0]

    # Zero yield edge case must stay finite and positive
    zero_y = pd.Series([2.0, 0.0], index=idx[:2])
    tr_zero = synthesize_bond_total_return_index(zero_y, maturity_years=10.0)
    assert np.isfinite(tr_zero.iloc[1]) and tr_zero.iloc[1] > tr_zero.iloc[0]


def test_synthesize_tbill_total_return() -> None:
    idx = pd.date_range("1990-01-01", periods=253, freq="B")
    dtb3 = pd.Series(4.0, index=idx)
    tr = synthesize_tbill_total_return_index(dtb3, expense_ratio=0.0014)
    assert np.isclose(tr.iloc[0], 100.0)
    assert 103.0 < tr.iloc[-1] < 104.5


def test_splice_pre_inception_zero_jump_and_preserves_live() -> None:
    proxy_idx = pd.date_range("2000-01-03", periods=10, freq="B")
    live_idx = proxy_idx[5:]
    proxy_s = pd.Series(np.linspace(100.0, 109.0, 10), index=proxy_idx)
    live_s = pd.Series(np.linspace(50.0, 54.0, 5), index=live_idx)

    spliced, pre_end = splice_pre_inception(live_s, proxy_s, annual_adj=0.0)
    assert pre_end == proxy_idx[4].strftime("%Y-%m-%d")
    assert len(spliced) == 10
    # Live segment must remain byte-for-byte identical
    pd.testing.assert_series_equal(spliced.loc[live_idx], live_s, check_names=False)
    # Pre-inception daily ratio matches proxy ratio at the launch seam
    expected_ratio = float(proxy_s.iloc[5] / proxy_s.iloc[4])
    actual_ratio = float(spliced.iloc[5] / spliced.iloc[4])
    assert np.isclose(actual_ratio, expected_ratio, rtol=1e-6)


def test_build_leveraged_and_stacked_curves() -> None:
    idx = pd.date_range("2010-01-04", periods=50, freq="B")
    base = pd.Series(100.0 * (1.001 ** np.arange(50)), index=idx)
    bonds = pd.Series(100.0 * (1.0002 ** np.arange(50)), index=idx)
    rf = pd.Series(0.02 / 252.0, index=idx)

    lev3 = build_leveraged_pre_inception(base, rf, leverage=3.0, financing_spread=0.005, expense_ratio=0.0091)
    assert np.isclose(lev3.iloc[0], 100.0)
    assert lev3.iloc[-1] > base.iloc[-1]

    stacked = build_stacked_pre_inception(
        {"SPYSIM": base, "IEFSIM": bonds},
        weights=(("SPYSIM", 0.90), ("IEFSIM", 0.60)),
        rf_daily=rf,
        financing_spread=0.003,
        expense_ratio=0.002,
    )
    assert np.isclose(stacked.iloc[0], 100.0)
    assert stacked.iloc[-1] > 100.0
