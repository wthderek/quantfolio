from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from app.models.schemas import AssetClass, UniverseAsset

TRADING_DAYS_PER_YEAR = 252
ProxySource = Literal["yahoo", "fred_bond", "fred_tbill", "gold_monthly"]


@dataclass(frozen=True)
class ProxyLeg:
    source: ProxySource
    symbol: str
    annual_adj: float = 0.0
    maturity_years: float | None = None
    fallback_fred_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SimulatedTickerSpec:
    sim_ticker: str
    live_ticker: str | None
    name: str
    asset_class: AssetClass
    category: str
    inception_year: int
    expense_ratio: float
    methodology: str
    legs: tuple[ProxyLeg, ...] = ()
    derived_kind: Literal["leveraged", "stacked"] | None = None
    base_sim_ticker: str | None = None
    leverage: float = 1.0
    financing_spread: float = 0.0
    stacked_weights: tuple[tuple[str, float], ...] = ()


def synthesize_bond_total_return_index(
    yield_pct_series: pd.Series,
    maturity_years: float,
    expense_ratio: float = 0.0,
) -> pd.Series:
    """
    Convert a FRED constant-maturity par yield series (annualized %, e.g. DGS10)
    into a daily total-return index starting at 100.0 using the exact semi-annual
    par bond pricing formula (carry + capital gain/loss - expense ratio).
    """
    clean = pd.to_numeric(yield_pct_series, errors="coerce").dropna().sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    if clean.empty:
        return pd.Series(dtype=float)

    dates = clean.index
    y = np.maximum(clean.to_numpy(dtype=float) / 100.0, 0.0)
    n = len(y)
    m = float(maturity_years)
    er = float(expense_ratio)

    rets = np.zeros(n, dtype=float)
    if n > 1:
        dt = np.diff(dates.asi8) / (1e9 * 86400.0 * 365.25)
        dt = np.clip(dt, 0.0, 0.25)
        y_prev = y[:-1]
        y_curr = y[1:]

        # Accrued coupon carry over elapsed calendar fraction
        carry = y_prev * dt

        # Exact semi-annual par bond repricing when yield moves from y_prev -> y_curr
        safe_y = np.where(y_curr < 1e-6, 1e-6, y_curr)
        disc = (1.0 + safe_y / 2.0) ** (-2.0 * m)
        price_std = (y_prev / safe_y) * (1.0 - disc) + disc
        price_zero = 1.0 + y_prev * m
        price = np.where(y_curr < 1e-6, price_zero, price_std)

        step_rets = carry + (price - 1.0) - er * dt
        rets[1:] = np.clip(step_rets, -0.99, 1.0)

    idx_vals = 100.0 * np.cumprod(1.0 + rets)
    return pd.Series(idx_vals, index=dates, dtype=float)


def synthesize_tbill_total_return_index(
    dtb3_pct_series: pd.Series,
    expense_ratio: float = 0.0,
) -> pd.Series:
    """
    Convert a FRED 3-month T-Bill annualized yield series (DTB3, %) into a
    daily compounded total-return index starting at 100.0.
    """
    clean = pd.to_numeric(dtb3_pct_series, errors="coerce").dropna().sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    if clean.empty:
        return pd.Series(dtype=float)

    dates = clean.index
    y = np.maximum(clean.to_numpy(dtype=float) / 100.0, 0.0)
    n = len(y)
    er = float(expense_ratio)

    rets = np.zeros(n, dtype=float)
    if n > 1:
        dt = np.diff(dates.asi8) / (1e9 * 86400.0 * 365.25)
        dt = np.clip(dt, 0.0, 0.25)
        y_prev = y[:-1]
        step_rets = ((1.0 + y_prev) ** dt - 1.0) - er * dt
        rets[1:] = np.clip(step_rets, -0.99, 0.5)

    idx_vals = 100.0 * np.cumprod(1.0 + rets)
    return pd.Series(idx_vals, index=dates, dtype=float)


def splice_pre_inception(
    live_series: pd.Series,
    proxy_series: pd.Series,
    annual_adj: float = 0.0,
) -> tuple[pd.Series, str | None]:
    """
    Backward-splice `proxy_series` strictly prior to `live_series.index[0]`.
    Post-inception data from `live_series` is preserved untouched with zero jump at launch.
    Returns (spliced_series, pre_inception_end_date_iso_or_none).
    """
    live = pd.to_numeric(live_series, errors="coerce").dropna().sort_index()
    live = live[~live.index.duplicated(keep="last")]
    proxy = pd.to_numeric(proxy_series, errors="coerce").dropna().sort_index()
    proxy = proxy[~proxy.index.duplicated(keep="last")]
    proxy = proxy[proxy > 0]

    daily_adj_mult = (1.0 + float(annual_adj)) ** (1.0 / TRADING_DAYS_PER_YEAR)

    if live.empty:
        if proxy.empty:
            return pd.Series(dtype=float), None
        if abs(annual_adj) > 1e-12:
            p_rets = proxy.pct_change().fillna(0.0).to_numpy(dtype=float)
            mult = np.maximum((1.0 + p_rets) * daily_adj_mult, 0.01)
            mult[0] = 1.0
            adj_proxy = pd.Series(100.0 * np.cumprod(mult), index=proxy.index, dtype=float)
            return adj_proxy, adj_proxy.index[-1].strftime("%Y-%m-%d")
        return proxy, proxy.index[-1].strftime("%Y-%m-%d")

    if proxy.empty:
        return live, None

    live_start = live.index[0]
    live_first = float(live.iloc[0])
    pre_only = proxy.loc[proxy.index < live_start]
    if pre_only.empty:
        return live, None

    # Use proxy point on live_start as exact transition bridge if available
    ext = proxy.loc[:live_start]
    raw_rets = ext.pct_change().fillna(0.0).to_numpy(dtype=float)
    mult = np.maximum((1.0 + raw_rets) * daily_adj_mult, 0.01)
    mult[0] = 1.0
    cum = np.cumprod(mult)

    if ext.index[-1] == live_start and len(ext) > 1:
        scale = live_first / float(cum[-1])
        pre_vals = cum[:-1] * scale
        pre_idx = ext.index[:-1]
    else:
        scale = live_first / float(cum[-1])
        pre_vals = cum * scale
        pre_idx = ext.index

    pre_s = pd.Series(pre_vals, index=pre_idx, dtype=float)
    combined = pd.concat([pre_s, live]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined, pre_s.index[-1].strftime("%Y-%m-%d")


def build_leveraged_pre_inception(
    base_series: pd.Series,
    rf_daily: pd.Series,
    leverage: float,
    financing_spread: float,
    expense_ratio: float,
) -> pd.Series:
    """
    Build a daily-reset leveraged ETF total-return curve using dynamic 3M T-Bill
    financing cost + spread + fund expense ratio.
    """
    clean = pd.to_numeric(base_series, errors="coerce").dropna().sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    if clean.empty:
        return pd.Series(dtype=float)

    base_rets = clean.pct_change().fillna(0.0).to_numpy(dtype=float)
    rf_arr = rf_daily.reindex(clean.index).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    daily_spread = float(financing_spread) / TRADING_DAYS_PER_YEAR
    daily_er = float(expense_ratio) / TRADING_DAYS_PER_YEAR
    lev = float(leverage)

    if lev >= 0.0:
        lev_rets = lev * base_rets - max(0.0, lev - 1.0) * (rf_arr + daily_spread) - daily_er
    else:
        lev_rets = lev * base_rets + (1.0 - abs(lev)) * rf_arr - abs(lev) * daily_spread - daily_er

    lev_rets[0] = 0.0
    lev_rets = np.clip(lev_rets, -0.9999, 5.0)
    vals = 100.0 * np.cumprod(1.0 + lev_rets)
    return pd.Series(vals, index=clean.index, dtype=float)


def build_stacked_pre_inception(
    component_map: dict[str, pd.Series],
    weights: tuple[tuple[str, float], ...],
    rf_daily: pd.Series,
    financing_spread: float,
    expense_ratio: float,
) -> pd.Series:
    """
    Build a return-stacked portfolio curve (e.g. NTSXSIM = 90% SPYSIM + 60% IEFSIM)
    over the common date intersection of its components.
    """
    if not weights:
        return pd.Series(dtype=float)

    valid_series: dict[str, pd.Series] = {}
    for ticker, _ in weights:
        s = component_map.get(ticker)
        if s is None or s.empty:
            return pd.Series(dtype=float)
        clean = pd.to_numeric(s, errors="coerce").dropna().sort_index()
        clean = clean[~clean.index.duplicated(keep="last")]
        if clean.empty:
            return pd.Series(dtype=float)
        valid_series[ticker] = clean

    df = pd.DataFrame(valid_series).sort_index().ffill().dropna()
    if df.empty:
        return pd.Series(dtype=float)

    rf_arr = rf_daily.reindex(df.index).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    total_w = sum(float(w) for _, w in weights)
    port_rets = np.zeros(len(df), dtype=float)
    for ticker, w in weights:
        port_rets += float(w) * df[ticker].pct_change().fillna(0.0).to_numpy(dtype=float)

    cash_w = 1.0 - total_w
    daily_spread = float(financing_spread) / TRADING_DAYS_PER_YEAR
    daily_er = float(expense_ratio) / TRADING_DAYS_PER_YEAR
    if cash_w >= 0.0:
        port_rets += cash_w * rf_arr
    else:
        port_rets += cash_w * (rf_arr + daily_spread)
    port_rets -= daily_er

    port_rets[0] = 0.0
    port_rets = np.clip(port_rets, -0.9999, 5.0)
    vals = 100.0 * np.cumprod(1.0 + port_rets)
    return pd.Series(vals, index=df.index, dtype=float)


SIMULATED_SPECS: dict[str, SimulatedTickerSpec] = {
    # --- US Equities ---
    "SPYSIM": SimulatedTickerSpec(
        sim_ticker="SPYSIM",
        live_ticker="SPY",
        name="SPY Simulated (S&P 500 Extended)",
        asset_class="us_equity",
        category="Simulated US Large",
        inception_year=1960,
        expense_ratio=0.0009,
        methodology="SPY (1993+) ← VFINX (+0.05%/yr) ← ^GSPC (+3.51%/yr div proxy)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VFINX", annual_adj=0.0005),
            ProxyLeg(source="yahoo", symbol="^GSPC", annual_adj=0.0351),
        ),
    ),
    "VOOSIM": SimulatedTickerSpec(
        sim_ticker="VOOSIM",
        live_ticker="VOO",
        name="VOO Simulated (S&P 500 Extended)",
        asset_class="us_equity",
        category="Simulated US Large",
        inception_year=1960,
        expense_ratio=0.0003,
        methodology="VOO (2010+) ← SPY (+0.06%/yr) ← VFINX (+0.11%/yr) ← ^GSPC (+3.57%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="SPY", annual_adj=0.0006),
            ProxyLeg(source="yahoo", symbol="VFINX", annual_adj=0.0011),
            ProxyLeg(source="yahoo", symbol="^GSPC", annual_adj=0.0357),
        ),
    ),
    "VTISIM": SimulatedTickerSpec(
        sim_ticker="VTISIM",
        live_ticker="VTI",
        name="VTI Simulated (US Total Market Extended)",
        asset_class="us_equity",
        category="Simulated US Total",
        inception_year=1960,
        expense_ratio=0.0003,
        methodology="VTI (2001+) ← VTSMX (+0.11%/yr) ← VFINX (+0.11%/yr) ← ^GSPC (+3.57%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VTSMX", annual_adj=0.0011),
            ProxyLeg(source="yahoo", symbol="VFINX", annual_adj=0.0011),
            ProxyLeg(source="yahoo", symbol="^GSPC", annual_adj=0.0357),
        ),
    ),
    "QQQSIM": SimulatedTickerSpec(
        sim_ticker="QQQSIM",
        live_ticker="QQQ",
        name="QQQ Simulated (Nasdaq-100 Extended)",
        asset_class="us_equity",
        category="Simulated US Growth",
        inception_year=1971,
        expense_ratio=0.0020,
        methodology="QQQ (1999+) ← ^NDX (+0.30%/yr) ← ^IXIC (+0.80%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="^NDX", annual_adj=0.0030),
            ProxyLeg(source="yahoo", symbol="^IXIC", annual_adj=0.0080),
        ),
    ),
    "IWMSIM": SimulatedTickerSpec(
        sim_ticker="IWMSIM",
        live_ticker="IWM",
        name="IWM Simulated (Russell 2000 Extended)",
        asset_class="us_equity",
        category="Simulated US Small",
        inception_year=1980,
        expense_ratio=0.0019,
        methodology="IWM (2000+) ← NAESX (-0.02%/yr) ← ^RUT (+1.21%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="NAESX", annual_adj=-0.0002),
            ProxyLeg(source="yahoo", symbol="^RUT", annual_adj=0.0121),
        ),
    ),
    "DIASIM": SimulatedTickerSpec(
        sim_ticker="DIASIM",
        live_ticker="DIA",
        name="DIA Simulated (Dow Jones Extended)",
        asset_class="us_equity",
        category="Simulated US Value",
        inception_year=1960,
        expense_ratio=0.0016,
        methodology="DIA (1998+) ← ^DJI (+2.24%/yr) ← VFINX ← ^GSPC (+3.44%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="^DJI", annual_adj=0.0224),
            ProxyLeg(source="yahoo", symbol="VFINX", annual_adj=0.0),
            ProxyLeg(source="yahoo", symbol="^GSPC", annual_adj=0.0344),
        ),
    ),
    "SCHDSIM": SimulatedTickerSpec(
        sim_ticker="SCHDSIM",
        live_ticker="SCHD",
        name="SCHD Simulated (US Dividend Extended)",
        asset_class="us_equity",
        category="Simulated US Dividend",
        inception_year=1976,
        expense_ratio=0.0006,
        methodology="SCHD (2011+) ← VYM ← DVY ← VIVAX (+0.12%/yr) ← VFINX",
        legs=(
            ProxyLeg(source="yahoo", symbol="VYM", annual_adj=0.0),
            ProxyLeg(source="yahoo", symbol="DVY", annual_adj=0.0),
            ProxyLeg(source="yahoo", symbol="VIVAX", annual_adj=0.0012),
            ProxyLeg(source="yahoo", symbol="VFINX", annual_adj=0.0),
        ),
    ),
    # --- International Equities ---
    "VXUSSIM": SimulatedTickerSpec(
        sim_ticker="VXUSSIM",
        live_ticker="VXUS",
        name="VXUS Simulated (Total Intl Extended)",
        asset_class="intl_equity",
        category="Simulated Intl",
        inception_year=1981,
        expense_ratio=0.0007,
        methodology="VXUS (2011+) ← VGTSX (+0.10%/yr) ← VWIGX",
        legs=(
            ProxyLeg(source="yahoo", symbol="VGTSX", annual_adj=0.0010),
            ProxyLeg(source="yahoo", symbol="VWIGX", annual_adj=0.0),
        ),
    ),
    "VEASIM": SimulatedTickerSpec(
        sim_ticker="VEASIM",
        live_ticker="VEA",
        name="VEA Simulated (Developed ex-US Extended)",
        asset_class="intl_equity",
        category="Simulated Intl",
        inception_year=1981,
        expense_ratio=0.0006,
        methodology="VEA (2007+) ← EFA (+0.26%/yr) ← VGTSX (+0.11%/yr) ← VWIGX",
        legs=(
            ProxyLeg(source="yahoo", symbol="EFA", annual_adj=0.0026),
            ProxyLeg(source="yahoo", symbol="VGTSX", annual_adj=0.0011),
            ProxyLeg(source="yahoo", symbol="VWIGX", annual_adj=0.0),
        ),
    ),
    "VWOSIM": SimulatedTickerSpec(
        sim_ticker="VWOSIM",
        live_ticker="VWO",
        name="VWO Simulated (Emerging Markets Extended)",
        asset_class="intl_equity",
        category="Simulated EM",
        inception_year=1994,
        expense_ratio=0.0008,
        methodology="VWO (2005+) ← VEIEX (+0.25%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VEIEX", annual_adj=0.0025),
        ),
    ),
    # --- Fixed Income & Cash ---
    "BNDSIM": SimulatedTickerSpec(
        sim_ticker="BNDSIM",
        live_ticker="BND",
        name="BND Simulated (Total Bond Extended)",
        asset_class="fixed_income",
        category="Simulated Bonds",
        inception_year=1962,
        expense_ratio=0.0003,
        methodology="BND (2007+) ← VBMFX (+0.12%/yr) ← FRED DGS10 6.5Y par bond (ER 0.03%)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VBMFX", annual_adj=0.0012),
            ProxyLeg(source="fred_bond", symbol="DGS10", maturity_years=6.5),
        ),
    ),
    "AGGSIM": SimulatedTickerSpec(
        sim_ticker="AGGSIM",
        live_ticker="AGG",
        name="AGG Simulated (US Aggregate Bond Extended)",
        asset_class="fixed_income",
        category="Simulated Bonds",
        inception_year=1962,
        expense_ratio=0.0003,
        methodology="AGG (2003+) ← VBMFX (+0.12%/yr) ← FRED DGS10 6.5Y par bond (ER 0.03%)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VBMFX", annual_adj=0.0012),
            ProxyLeg(source="fred_bond", symbol="DGS10", maturity_years=6.5),
        ),
    ),
    "TLTSIM": SimulatedTickerSpec(
        sim_ticker="TLTSIM",
        live_ticker="TLT",
        name="TLT Simulated (20+Y Treasury Extended)",
        asset_class="fixed_income",
        category="Simulated Long Tsy",
        inception_year=1962,
        expense_ratio=0.0015,
        methodology="TLT (2002+) ← FRED DGS20 (bridge DGS30/DGS10) 20Y par bond (ER 0.15%)",
        legs=(
            ProxyLeg(
                source="fred_bond",
                symbol="DGS20",
                maturity_years=20.0,
                fallback_fred_ids=("DGS30", "DGS10"),
            ),
        ),
    ),
    "IEFSIM": SimulatedTickerSpec(
        sim_ticker="IEFSIM",
        live_ticker="IEF",
        name="IEF Simulated (7-10Y Treasury Extended)",
        asset_class="fixed_income",
        category="Simulated Interm Tsy",
        inception_year=1962,
        expense_ratio=0.0015,
        methodology="IEF (2002+) ← FRED DGS10 8.5Y par bond (ER 0.15%)",
        legs=(
            ProxyLeg(source="fred_bond", symbol="DGS10", maturity_years=8.5),
        ),
    ),
    "SHYSIM": SimulatedTickerSpec(
        sim_ticker="SHYSIM",
        live_ticker="SHY",
        name="SHY Simulated (1-3Y Treasury Extended)",
        asset_class="fixed_income",
        category="Simulated Short Tsy",
        inception_year=1960,
        expense_ratio=0.0015,
        methodology="SHY (2002+) ← FRED DGS2 2Y par bond ← FRED DTB3 (ER 0.15%)",
        legs=(
            ProxyLeg(source="fred_bond", symbol="DGS2", maturity_years=2.0),
            ProxyLeg(source="fred_tbill", symbol="DTB3"),
        ),
    ),
    "BILSIM": SimulatedTickerSpec(
        sim_ticker="BILSIM",
        live_ticker="BIL",
        name="BIL Simulated (1-3M T-Bill Extended)",
        asset_class="fixed_income",
        category="Simulated Cash",
        inception_year=1960,
        expense_ratio=0.0014,
        methodology="BIL (2007+) ← FRED DTB3 3M T-Bill (ER 0.14%)",
        legs=(
            ProxyLeg(source="fred_tbill", symbol="DTB3"),
        ),
    ),
    "CASHX": SimulatedTickerSpec(
        sim_ticker="CASHX",
        live_ticker=None,
        name="Cash / 3M T-Bill Index (Extended)",
        asset_class="fixed_income",
        category="Simulated Cash",
        inception_year=1960,
        expense_ratio=0.0,
        methodology="FRED DTB3 3-Month T-Bill compounded total return (ER 0.00%)",
        legs=(
            ProxyLeg(source="fred_tbill", symbol="DTB3"),
        ),
    ),
    # --- Real Assets ---
    "GLDSIM": SimulatedTickerSpec(
        sim_ticker="GLDSIM",
        live_ticker="GLD",
        name="GLD Simulated (Gold Extended)",
        asset_class="real_assets",
        category="Simulated Gold",
        inception_year=1960,
        expense_ratio=0.0040,
        methodology="GLD (2004+) ← GC=F (-0.40%/yr) ← open monthly gold CSV (-0.40%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="GC=F", annual_adj=-0.0040),
            ProxyLeg(source="gold_monthly", symbol="GOLD_MONTHLY", annual_adj=-0.0040),
        ),
    ),
    "VNQSIM": SimulatedTickerSpec(
        sim_ticker="VNQSIM",
        live_ticker="VNQ",
        name="VNQ Simulated (US REITs Extended)",
        asset_class="real_assets",
        category="Simulated REITs",
        inception_year=1986,
        expense_ratio=0.0012,
        methodology="VNQ (2004+) ← VGSIX (+0.14%/yr) ← FRESX (+0.55%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VGSIX", annual_adj=0.0014),
            ProxyLeg(source="yahoo", symbol="FRESX", annual_adj=0.0055),
        ),
    ),
    # --- Sector Equities (11 GICS SPDR + VGT + SMH) ---
    "XLKSIM": SimulatedTickerSpec(
        sim_ticker="XLKSIM",
        live_ticker="XLK",
        name="XLK Simulated (Technology Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1981,
        expense_ratio=0.0009,
        methodology="XLK (1998+) ← FSPTX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSPTX", annual_adj=0.0055),
        ),
    ),
    "XLUSIM": SimulatedTickerSpec(
        sim_ticker="XLUSIM",
        live_ticker="XLU",
        name="XLU Simulated (Utilities Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1981,
        expense_ratio=0.0009,
        methodology="XLU (1998+) ← FSUTX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSUTX", annual_adj=0.0055),
        ),
    ),
    "XLFSIM": SimulatedTickerSpec(
        sim_ticker="XLFSIM",
        live_ticker="XLF",
        name="XLF Simulated (Financials Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1981,
        expense_ratio=0.0009,
        methodology="XLF (1998+) ← FIDSX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FIDSX", annual_adj=0.0055),
        ),
    ),
    "XLVSIM": SimulatedTickerSpec(
        sim_ticker="XLVSIM",
        live_ticker="XLV",
        name="XLV Simulated (Health Care Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1981,
        expense_ratio=0.0009,
        methodology="XLV (1998+) ← FSPHX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSPHX", annual_adj=0.0055),
        ),
    ),
    "XLESIM": SimulatedTickerSpec(
        sim_ticker="XLESIM",
        live_ticker="XLE",
        name="XLE Simulated (Energy Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1981,
        expense_ratio=0.0009,
        methodology="XLE (1998+) ← FSENX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSENX", annual_adj=0.0055),
        ),
    ),
    "XLPSIM": SimulatedTickerSpec(
        sim_ticker="XLPSIM",
        live_ticker="XLP",
        name="XLP Simulated (Consumer Staples Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1985,
        expense_ratio=0.0009,
        methodology="XLP (1998+) ← FDFAX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FDFAX", annual_adj=0.0055),
        ),
    ),
    "XLBSIM": SimulatedTickerSpec(
        sim_ticker="XLBSIM",
        live_ticker="XLB",
        name="XLB Simulated (Materials Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1986,
        expense_ratio=0.0009,
        methodology="XLB (1998+) ← FSDPX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSDPX", annual_adj=0.0055),
        ),
    ),
    "XLISIM": SimulatedTickerSpec(
        sim_ticker="XLISIM",
        live_ticker="XLI",
        name="XLI Simulated (Industrials Sector Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1986,
        expense_ratio=0.0009,
        methodology="XLI (1998+) ← FSCGX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSCGX", annual_adj=0.0055),
        ),
    ),
    "XLYSIM": SimulatedTickerSpec(
        sim_ticker="XLYSIM",
        live_ticker="XLY",
        name="XLY Simulated (Consumer Discret Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1990,
        expense_ratio=0.0009,
        methodology="XLY (1998+) ← FSCPX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FSCPX", annual_adj=0.0055),
        ),
    ),
    "XLCSIM": SimulatedTickerSpec(
        sim_ticker="XLCSIM",
        live_ticker="XLC",
        name="XLC Simulated (Comm Services Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1986,
        expense_ratio=0.0009,
        methodology="XLC (2018+) ← FBMPX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="FBMPX", annual_adj=0.0055),
        ),
    ),
    "XLRESIM": SimulatedTickerSpec(
        sim_ticker="XLRESIM",
        live_ticker="XLRE",
        name="XLRE Simulated (Real Estate Sector Extended)",
        asset_class="real_assets",
        category="Simulated Sector",
        inception_year=1986,
        expense_ratio=0.0009,
        methodology="XLRE (2015+) ← VNQ ← VGSIX (+0.14%/yr) ← FRESX (+0.55%/yr)",
        legs=(
            ProxyLeg(source="yahoo", symbol="VNQ", annual_adj=0.0),
            ProxyLeg(source="yahoo", symbol="VGSIX", annual_adj=0.0014),
            ProxyLeg(source="yahoo", symbol="FRESX", annual_adj=0.0055),
        ),
    ),
    "VGTSIM": SimulatedTickerSpec(
        sim_ticker="VGTSIM",
        live_ticker="VGT",
        name="VGT Simulated (Vanguard Tech Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1981,
        expense_ratio=0.0009,
        methodology="VGT (2004+) ← XLK ← FSPTX (+0.55%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="XLK", annual_adj=0.0),
            ProxyLeg(source="yahoo", symbol="FSPTX", annual_adj=0.0055),
        ),
    ),
    "SMHSIM": SimulatedTickerSpec(
        sim_ticker="SMHSIM",
        live_ticker="SMH",
        name="SMH Simulated (Semiconductors Extended)",
        asset_class="sector_equity",
        category="Simulated Sector",
        inception_year=1985,
        expense_ratio=0.0035,
        methodology="SMH (2011+) ← SOXX ← FSELX (+0.35%/yr fee adj)",
        legs=(
            ProxyLeg(source="yahoo", symbol="SOXX", annual_adj=0.0),
            ProxyLeg(source="yahoo", symbol="FSELX", annual_adj=0.0035),
        ),
    ),
    # --- Leveraged & Return-Stacked ---
    "UPROSIM": SimulatedTickerSpec(
        sim_ticker="UPROSIM",
        live_ticker="UPRO",
        name="UPRO Simulated (3x S&P 500 Extended)",
        asset_class="us_equity",
        category="Simulated Leveraged",
        inception_year=1960,
        expense_ratio=0.0091,
        methodology="UPRO (2009+) ← 3x daily-reset SPYSIM (T-Bill + 0.50%, ER 0.91%)",
        derived_kind="leveraged",
        base_sim_ticker="SPYSIM",
        leverage=3.0,
        financing_spread=0.0050,
    ),
    "SSOSIM": SimulatedTickerSpec(
        sim_ticker="SSOSIM",
        live_ticker="SSO",
        name="SSO Simulated (2x S&P 500 Extended)",
        asset_class="us_equity",
        category="Simulated Leveraged",
        inception_year=1960,
        expense_ratio=0.0089,
        methodology="SSO (2006+) ← 2x daily-reset SPYSIM (T-Bill + 0.45%, ER 0.89%)",
        derived_kind="leveraged",
        base_sim_ticker="SPYSIM",
        leverage=2.0,
        financing_spread=0.0045,
    ),
    "TQQQSIM": SimulatedTickerSpec(
        sim_ticker="TQQQSIM",
        live_ticker="TQQQ",
        name="TQQQ Simulated (3x Nasdaq-100 Extended)",
        asset_class="us_equity",
        category="Simulated Leveraged",
        inception_year=1971,
        expense_ratio=0.0088,
        methodology="TQQQ (2010+) ← 3x daily-reset QQQSIM (T-Bill + 0.50%, ER 0.88%)",
        derived_kind="leveraged",
        base_sim_ticker="QQQSIM",
        leverage=3.0,
        financing_spread=0.0050,
    ),
    "QLDSIM": SimulatedTickerSpec(
        sim_ticker="QLDSIM",
        live_ticker="QLD",
        name="QLD Simulated (2x Nasdaq-100 Extended)",
        asset_class="us_equity",
        category="Simulated Leveraged",
        inception_year=1971,
        expense_ratio=0.0095,
        methodology="QLD (2006+) ← 2x daily-reset QQQSIM (T-Bill + 0.45%, ER 0.95%)",
        derived_kind="leveraged",
        base_sim_ticker="QQQSIM",
        leverage=2.0,
        financing_spread=0.0045,
    ),
    "TMFSIM": SimulatedTickerSpec(
        sim_ticker="TMFSIM",
        live_ticker="TMF",
        name="TMF Simulated (3x 20+Y Treasury Extended)",
        asset_class="fixed_income",
        category="Simulated Leveraged",
        inception_year=1962,
        expense_ratio=0.0104,
        methodology="TMF (2009+) ← 3x daily-reset TLTSIM (T-Bill + 0.50%, ER 1.04%)",
        derived_kind="leveraged",
        base_sim_ticker="TLTSIM",
        leverage=3.0,
        financing_spread=0.0050,
    ),
    "NTSXSIM": SimulatedTickerSpec(
        sim_ticker="NTSXSIM",
        live_ticker="NTSX",
        name="NTSX Simulated (90/60 Stacked Extended)",
        asset_class="us_equity",
        category="Simulated Stacked",
        inception_year=1962,
        expense_ratio=0.0020,
        methodology="NTSX (2018+) ← 90% SPYSIM + 60% IEFSIM (T-Bill + 0.30%, ER 0.20%)",
        derived_kind="stacked",
        stacked_weights=(("SPYSIM", 0.90), ("IEFSIM", 0.60)),
        financing_spread=0.0030,
    ),
}

SIMULATED_UNIVERSE_ASSETS: list[UniverseAsset] = [
    UniverseAsset(
        ticker=spec.sim_ticker,
        name=spec.name,
        asset_class=spec.asset_class,
        category=spec.category,
        core_default=False,
        expense_ratio=spec.expense_ratio,
        aum_billions=100.0,
        inception_year=spec.inception_year,
        instrument_type="simulated",
    )
    for spec in SIMULATED_SPECS.values()
]

LIVE_TO_SIM_MAP: dict[str, str] = {
    spec.live_ticker: spec.sim_ticker
    for spec in SIMULATED_SPECS.values()
    if spec.live_ticker
}
