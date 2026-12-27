from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import TRADING_DAYS_PER_YEAR
from app.models.schemas import (
    AnnualReturnPoint,
    DrawdownPeriod,
    MacroRegimePerformance,
    PortfolioMetrics,
    RollingConsistencyRow,
    RollingPoint,
    StressTestEvent,
)

MACRO_REGIMES: list[tuple[str, str, str, str]] = [
    ("stagflation-70s", "High Inflation & Rate Surge (1973–1981)", "1973-01-01", "1981-12-31"),
    ("disinfl-bull-80s90s", "Disinflationary Bull (1982–1999)", "1982-01-01", "1999-12-31"),
    ("lost-decade-00s", "Dot-Com & GFC Lost Decade (2000–2009)", "2000-01-01", "2009-12-31"),
    ("qe-bull-10s", "Low-Rate QE Bull (2010–2021)", "2010-01-01", "2021-12-31"),
    ("higher-rates-22", "Inflation & Higher-Rate Era (2022–Now)", "2022-01-01", "2035-12-31"),
]

HISTORICAL_STRESS_EVENTS: list[tuple[str, str, str, str]] = [
    ("oil-1973", "1973–74 Oil Shock & Stagflation", "1973-01-11", "1974-10-03"),
    ("volcker-1980", "1980–82 Volcker Rate-Hike Bear", "1980-11-28", "1982-08-12"),
    ("crash-1987", "1987 Black Monday Crash", "1987-08-25", "1987-12-04"),
    ("dotcom", "Dot-Com Bust", "2000-03-24", "2002-10-09"),
    ("gfc-2008", "2008 Global Financial Crisis", "2007-10-09", "2009-03-09"),
    ("euro-2011", "2011 Euro / Debt Crisis", "2011-04-29", "2011-10-03"),
    ("q4-2018", "2018 Q4 Fed Selloff", "2018-09-20", "2018-12-24"),
    ("covid-2020", "2020 COVID-19 Crash", "2020-02-19", "2020-03-23"),
    ("bear-2022", "2022 Rate-Hike Bear Market", "2022-01-03", "2022-10-12"),
    ("shock-2025", "2025 Volatility Shock", "2025-02-19", "2025-04-08"),
]


def _safe_float(val: float | int | np.floating, default: float = 0.0) -> float:
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return default
    return f


def compute_drawdown_series(wealth_series: pd.Series) -> pd.Series:
    """Return drawdown as negative decimal series (e.g. -0.25 for -25%)."""
    if wealth_series.empty:
        return pd.Series(dtype=float)
    running_max = wealth_series.cummax().replace(0.0, np.nan)
    dd = (wealth_series / running_max) - 1.0
    return dd.fillna(0.0).clip(upper=0.0)


def compute_annual_returns(twr_daily_returns: pd.Series) -> list[AnnualReturnPoint]:
    if twr_daily_returns.empty:
        return []
    grouped = twr_daily_returns.groupby(twr_daily_returns.index.year)
    points: list[AnnualReturnPoint] = []
    for year, grp in grouped:
        if len(grp) == 0:
            continue
        ann_ret = float((1.0 + grp).prod() - 1.0)
        points.append(AnnualReturnPoint(year=int(year), value=_safe_float(ann_ret)))
    return points


def compute_metrics(
    twr_daily_returns: pd.Series,
    rf_daily: pd.Series,
    benchmark_daily_returns: pd.Series | None = None,
    wealth_series: pd.Series | None = None,
    initial_amount: float = 10000.0,
    total_contributions: float | None = None,
) -> PortfolioMetrics:
    """Compute full performance and risk metrics from daily Time-Weighted Returns (TWR)."""
    r = twr_daily_returns.dropna().astype(float)
    if r.empty:
        contrib = total_contributions if total_contributions is not None else initial_amount
        return PortfolioMetrics(
            cagr=0.0,
            total_return=0.0,
            volatility=0.0,
            sharpe=0.0,
            sortino=0.0,
            max_drawdown=0.0,
            calmar=0.0,
            ulcer_index=0.0,
            beta=None,
            alpha=None,
            best_year=None,
            worst_year=None,
            final_balance=_safe_float(initial_amount),
            net_profit=0.0,
            total_contributions=_safe_float(contrib),
        )

    rf = rf_daily.reindex(r.index).ffill().bfill().fillna(0.0).astype(float)
    excess = r - rf

    # Pure TWR cumulative growth index starting at 1.0
    twr_index = (1.0 + r).cumprod()
    total_return = float(twr_index.iloc[-1] - 1.0)

    # Calendar year count for exact CAGR
    days_elapsed = (r.index[-1] - r.index[0]).days
    years = days_elapsed / 365.25 if days_elapsed > 0 else len(r) / TRADING_DAYS_PER_YEAR
    years = max(years, 1.0 / TRADING_DAYS_PER_YEAR)

    end_mult = float(twr_index.iloc[-1])
    cagr = (end_mult ** (1.0 / years) - 1.0) if end_mult > 0 else -1.0

    # Annualized volatility
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 else 0.0

    # Sharpe ratio using daily excess returns over dynamic 3M T-Bill rate
    excess_std = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    sharpe = float((excess.mean() / excess_std) * np.sqrt(TRADING_DAYS_PER_YEAR)) if excess_std > 1e-12 else 0.0

    # Sortino ratio: MAR = dynamic 3M T-Bill daily rate, downside deviation over ALL days
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    ann_excess_mean = float(excess.mean() * TRADING_DAYS_PER_YEAR)
    if downside_dev > 1e-12:
        sortino = ann_excess_mean / downside_dev
    else:
        sortino = 10.0 if ann_excess_mean > 0 else 0.0

    # Drawdown & Ulcer Index computed on TWR wealth curve (so cashflows don't mask drawdowns)
    dd = compute_drawdown_series(twr_index)
    max_drawdown = float(dd.min())  # negative number, e.g. -0.32
    ulcer_index = float(np.sqrt(np.mean((dd.to_numpy() * 100.0) ** 2)))  # in % points

    # Calmar ratio: CAGR / |Max Drawdown|
    calmar = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-6 else 0.0

    # Beta and annualized CAPM Alpha vs benchmark
    beta: float | None = None
    alpha: float | None = None
    if benchmark_daily_returns is not None and len(r) > 2:
        b = benchmark_daily_returns.reindex(r.index).dropna().astype(float)
        common = r.index.intersection(b.index)
        if len(common) > 2:
            r_ex = (r.loc[common] - rf.loc[common]).to_numpy()
            b_ex = (b.loc[common] - rf.loc[common]).to_numpy()
            b_var = float(np.var(b_ex, ddof=1))
            if b_var > 1e-12:
                cov = float(np.cov(r_ex, b_ex, ddof=1)[0, 1])
                beta = _safe_float(cov / b_var)
                alpha_daily = float(np.mean(r_ex) - beta * np.mean(b_ex))
                alpha = _safe_float(alpha_daily * TRADING_DAYS_PER_YEAR)

    # Best / Worst calendar year
    annual_pts = compute_annual_returns(r)
    best_year = max((p.value for p in annual_pts), default=None)
    worst_year = min((p.value for p in annual_pts), default=None)

    # Actual dollar balance (reflects cashflows if present)
    if wealth_series is not None and not wealth_series.empty:
        final_balance = _safe_float(wealth_series.iloc[-1], initial_amount)
    else:
        final_balance = _safe_float(initial_amount * end_mult, initial_amount)

    contrib = total_contributions if total_contributions is not None else initial_amount
    net_profit = final_balance - contrib

    return PortfolioMetrics(
        cagr=_safe_float(cagr),
        total_return=_safe_float(total_return),
        volatility=_safe_float(vol),
        sharpe=_safe_float(sharpe),
        sortino=_safe_float(sortino),
        max_drawdown=_safe_float(max_drawdown),
        calmar=_safe_float(calmar),
        ulcer_index=_safe_float(ulcer_index),
        beta=beta,
        alpha=alpha,
        best_year=_safe_float(best_year) if best_year is not None else None,
        worst_year=_safe_float(worst_year) if worst_year is not None else None,
        final_balance=_safe_float(final_balance),
        net_profit=_safe_float(net_profit),
        total_contributions=_safe_float(contrib),
    )


def compute_rolling_metrics(
    twr_daily_returns: pd.Series,
    rf_daily: pd.Series,
    windows: tuple[int, ...] = (252, 756, 1260),
    max_points: int = 240,
) -> dict[str, list[RollingPoint]]:
    """Compute rolling annualized return, Sharpe, and volatility for 1Y, 3Y, 5Y windows."""
    r = twr_daily_returns.dropna().astype(float)
    rf = rf_daily.reindex(r.index).ffill().bfill().fillna(0.0).astype(float)
    excess = r - rf

    labels = {252: "1Y", 756: "3Y", 1260: "5Y"}
    out: dict[str, list[RollingPoint]] = {}

    for w in windows:
        key = labels.get(w, f"{w}D")
        if len(r) < w:
            out[key] = []
            continue

        # Vectorized rolling log-sum for annualized return
        log_ret = np.log1p(r.clip(lower=-0.999999))
        roll_ret = np.expm1(log_ret.rolling(w).sum() * (TRADING_DAYS_PER_YEAR / w))
        roll_vol = r.rolling(w).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
        roll_ex_mean = excess.rolling(w).mean()
        roll_ex_std = excess.rolling(w).std(ddof=1)
        roll_sharpe = (roll_ex_mean / roll_ex_std.replace(0.0, np.nan)) * np.sqrt(TRADING_DAYS_PER_YEAR)

        valid_idx = roll_ret.dropna().index
        if valid_idx.empty:
            out[key] = []
            continue

        # Downsample evenly for crisp ECharts rendering while always keeping endpoints
        if len(valid_idx) > max_points:
            step_idx = np.linspace(0, len(valid_idx) - 1, max_points, dtype=int)
            valid_idx = valid_idx[step_idx]

        pts: list[RollingPoint] = []
        for dt in valid_idx:
            pts.append(
                RollingPoint(
                    date=dt.strftime("%Y-%m-%d"),
                    return_ann=_safe_float(roll_ret.loc[dt]) if pd.notna(roll_ret.loc[dt]) else None,
                    sharpe=_safe_float(roll_sharpe.loc[dt]) if pd.notna(roll_sharpe.loc[dt]) else None,
                    volatility=_safe_float(roll_vol.loc[dt]) if pd.notna(roll_vol.loc[dt]) else None,
                )
            )
        out[key] = pts

    return out


def compute_stress_tests(twr_index: pd.Series) -> list[StressTestEvent]:
    """Compute portfolio return, max drawdown, and recovery duration across historical crises."""
    if twr_index.empty or len(twr_index) < 2:
        return []
    first_dt = twr_index.index[0]
    last_dt = twr_index.index[-1]
    events: list[StressTestEvent] = []

    for eid, name, s_str, e_str in HISTORICAL_STRESS_EVENTS:
        ev_start = pd.Timestamp(s_str)
        ev_end = pd.Timestamp(e_str)
        # Only include crises covered by the portfolio's backtest history
        if first_dt > ev_start + pd.Timedelta(days=15) or last_dt < ev_end - pd.Timedelta(days=10):
            continue

        window = twr_index.loc[(twr_index.index >= ev_start) & (twr_index.index <= ev_end)]
        if len(window) < 2:
            continue

        # Reference peak just before crisis start (or first value in window)
        pre_slice = twr_index.loc[twr_index.index <= ev_start]
        pre_peak_val = float(pre_slice.iloc[-1]) if not pre_slice.empty else float(window.iloc[0])
        base_val = pre_peak_val if pre_peak_val > 0 else float(window.iloc[0])
        total_ret = float((window.iloc[-1] / base_val) - 1.0) if base_val > 0 else 0.0

        dd_win = compute_drawdown_series(window)
        max_dd = float(dd_win.min())
        trough_dt = window.idxmin()

        # Find first date after trough where wealth regains pre-crisis peak
        recovery_days: int | None = None
        after_trough = twr_index.loc[twr_index.index > trough_dt]
        recovered = after_trough.loc[after_trough >= pre_peak_val]
        if not recovered.empty:
            recovery_days = int((recovered.index[0] - trough_dt).days)
        elif float(window.iloc[-1]) >= pre_peak_val and max_dd > -0.001:
            recovery_days = 0

        events.append(
            StressTestEvent(
                id=eid,
                name=name,
                start_date=window.index[0].strftime("%Y-%m-%d"),
                end_date=window.index[-1].strftime("%Y-%m-%d"),
                total_return=_safe_float(total_ret),
                max_drawdown=_safe_float(max_dd),
                recovery_days=recovery_days,
            )
        )
    return events


def compute_top_drawdowns(twr_index: pd.Series, top_n: int = 5) -> list[DrawdownPeriod]:
    """Identify the deepest distinct peak-to-trough-to-recovery drawdown episodes."""
    if twr_index.empty or len(twr_index) < 2:
        return []

    values = twr_index.to_numpy(dtype=float)
    dates = twr_index.index
    n = len(values)

    episodes: list[tuple[float, int, int, int | None]] = []
    peak_idx = 0
    peak_val = values[0]
    in_dd = False
    trough_idx = 0
    trough_dd = 0.0

    for i in range(1, n):
        v = values[i]
        if v >= peak_val:
            if in_dd:
                if trough_dd < -0.005:
                    episodes.append((trough_dd, peak_idx, trough_idx, i))
                in_dd = False
                trough_dd = 0.0
            peak_val = v
            peak_idx = i
        else:
            dd = (v / peak_val) - 1.0 if peak_val > 0 else 0.0
            if not in_dd:
                in_dd = True
                trough_idx = i
                trough_dd = dd
            elif dd < trough_dd:
                trough_idx = i
                trough_dd = dd

    # Capture ongoing drawdown at end of series
    if in_dd and trough_dd < -0.005:
        episodes.append((trough_dd, peak_idx, trough_idx, None))

    # Sort deepest (most negative) first
    episodes.sort(key=lambda ep: ep[0])
    out: list[DrawdownPeriod] = []
    for rank, (depth, p_i, t_i, r_i) in enumerate(episodes[:top_n], start=1):
        p_dt = dates[p_i]
        t_dt = dates[t_i]
        to_trough = int((t_dt - p_dt).days)
        if r_i is not None:
            r_dt = dates[r_i]
            rec_str: str | None = r_dt.strftime("%Y-%m-%d")
            rec_days: int | None = int((r_dt - t_dt).days)
            total_days = int((r_dt - p_dt).days)
        else:
            rec_str = None
            rec_days = None
            total_days = int((dates[-1] - p_dt).days)

        out.append(
            DrawdownPeriod(
                rank=rank,
                start_date=p_dt.strftime("%Y-%m-%d"),
                trough_date=t_dt.strftime("%Y-%m-%d"),
                recovery_date=rec_str,
                depth=_safe_float(depth),
                to_trough_days=to_trough,
                recovery_days=rec_days,
                total_days=total_days,
            )
        )
    return out


def compute_rolling_consistency(
    twr_daily_returns: pd.Series,
    benchmark_daily_returns: pd.Series | None = None,
    windows: tuple[tuple[str, int], ...] = (("3Y", 756), ("5Y", 1260), ("10Y", 2520)),
) -> list[RollingConsistencyRow]:
    """Compute win-rate, benchmark-beat rate, and worst/median/best annualized rolling returns."""
    r = twr_daily_returns.dropna().astype(float)
    if r.empty:
        return []

    log_r = np.log1p(r.clip(lower=-0.999999))
    b_log: pd.Series | None = None
    if benchmark_daily_returns is not None and not benchmark_daily_returns.empty:
        b = benchmark_daily_returns.reindex(r.index).astype(float)
        if b.notna().sum() >= 20:
            b_log = np.log1p(b.fillna(0.0).clip(lower=-0.999999))

    rows: list[RollingConsistencyRow] = []
    for label, w in windows:
        if len(r) < w:
            continue
        roll_ann = np.expm1(log_r.rolling(w).sum() * (TRADING_DAYS_PER_YEAR / float(w))).dropna()
        if roll_ann.empty:
            continue
        vals = roll_ann.to_numpy(dtype=float)
        pos_rate = float(np.mean(vals > 0.0))

        beat_rate: float | None = None
        if b_log is not None:
            b_roll_ann = np.expm1(b_log.rolling(w).sum() * (TRADING_DAYS_PER_YEAR / float(w))).reindex(roll_ann.index).dropna()
            common = roll_ann.index.intersection(b_roll_ann.index)
            if len(common) >= 10:
                beat_rate = float(np.mean(roll_ann.loc[common].to_numpy() > b_roll_ann.loc[common].to_numpy()))

        rows.append(
            RollingConsistencyRow(
                horizon=label,
                periods_count=int(len(vals)),
                positive_rate=_safe_float(pos_rate),
                beat_benchmark_rate=_safe_float(beat_rate) if beat_rate is not None else None,
                worst_ann=_safe_float(float(np.min(vals))),
                median_ann=_safe_float(float(np.median(vals))),
                best_ann=_safe_float(float(np.max(vals))),
            )
        )
    return rows


def compute_macro_regimes(
    twr_daily_returns: pd.Series,
    rf_daily: pd.Series,
) -> list[MacroRegimePerformance]:
    """Evaluate portfolio performance across distinct macroeconomic regimes with >= 60 trading days."""
    r = twr_daily_returns.dropna().astype(float)
    if r.empty:
        return []
    rf = rf_daily.reindex(r.index).ffill().bfill().fillna(0.0).astype(float)

    out: list[MacroRegimePerformance] = []
    for rid, name, s_str, e_str in MACRO_REGIMES:
        mask = (r.index >= pd.Timestamp(s_str)) & (r.index <= pd.Timestamp(e_str))
        sub_r = r.loc[mask]
        if len(sub_r) < 60:
            continue
        sub_rf = rf.loc[sub_r.index]
        m = compute_metrics(sub_r, sub_rf)
        out.append(
            MacroRegimePerformance(
                id=rid,
                name=name,
                start_date=sub_r.index[0].strftime("%Y-%m-%d"),
                end_date=sub_r.index[-1].strftime("%Y-%m-%d"),
                days=int(len(sub_r)),
                cagr=m.cagr,
                total_return=m.total_return,
                volatility=m.volatility,
                sharpe=m.sharpe,
                sortino=m.sortino,
                max_drawdown=m.max_drawdown,
            )
        )
    return out


def estimate_after_tax_cagr(cagr: float, annual_turnover: float) -> tuple[float, float]:
    """
    Estimate approximate taxable-account after-tax CAGR and annual tax drag.
    Uses a blended 20% realized-gains turnover drag + 0.30% ongoing dividend tax drag
    when CAGR > 0 (capped at 45% of positive CAGR); 0.20% dividend drag otherwise.
    """
    t = max(0.0, float(annual_turnover))
    c = float(cagr)
    if c > 0.0:
        raw_drag = min(t, 2.0) * c * 0.20 + 0.0030
        drag = min(max(raw_drag, 0.0), c * 0.45)
    else:
        drag = 0.0020
    return _safe_float(c - drag), _safe_float(drag)
