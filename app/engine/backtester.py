from __future__ import annotations

import re
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from app.config import TRADING_DAYS_PER_YEAR
from app.engine.metrics import (
    compute_annual_returns,
    compute_drawdown_series,
    compute_macro_regimes,
    compute_metrics,
    compute_rolling_consistency,
    compute_rolling_metrics,
    compute_stress_tests,
    compute_top_drawdowns,
    estimate_after_tax_cagr,
)
from app.models.schemas import (
    BacktestRequest,
    BacktestResponse,
    CashflowFrequency,
    Holding,
    PortfolioBacktestResult,
    PortfolioInput,
    RebalanceFrequency,
    TacticalRule,
)

_MOD_SPLIT_RE = re.compile(r"^([^?]+)(?:\?(.*))?$")


def parse_ticker_spec(symbol: str) -> tuple[str, float, float]:
    """
    Parse optional testfol.io-style ticker modifiers.
    Example: 'SPY?L=2&E=0.95' -> ('SPY', 2.0, 0.0095)
    `E` is annual extra expense drag in percentage points (e.g. 0.95 => 0.95%).
    """
    cleaned = symbol.strip().upper()
    m = _MOD_SPLIT_RE.match(cleaned)
    if not m:
        return cleaned, 1.0, 0.0
    base = m.group(1).strip()
    query = m.group(2)
    if not query:
        return base, 1.0, 0.0
    params = parse_qs(query)
    lev = 1.0
    extra_er = 0.0
    if "L" in params and params["L"]:
        try:
            lev = float(params["L"][0])
        except ValueError:
            lev = 1.0
    if "E" in params and params["E"]:
        try:
            extra_er = float(params["E"][0]) / 100.0
        except ValueError:
            extra_er = 0.0
    lev = max(-4.0, min(4.0, lev))
    extra_er = max(0.0, min(0.15, extra_er))
    return base, lev, extra_er


def materialize_synthetic_tickers(
    symbols: list[str],
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
    margin_spread: float = 0.015,
) -> pd.DataFrame:
    """
    Add daily-reset synthetic leveraged price series for any '?L=' / '?E=' ticker specs
    present in `symbols` into a copy of `prices_df`.
    """
    out = prices_df.copy()
    rf_arr = rf_daily.reindex(out.index).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    daily_spread = float(margin_spread) / TRADING_DAYS_PER_YEAR

    for raw in symbols:
        sym = raw.strip().upper()
        if sym in out.columns:
            continue
        base, lev, extra_er = parse_ticker_spec(sym)
        if base not in out.columns:
            continue
        base_rets = out[base].pct_change().fillna(0.0).to_numpy(dtype=float)
        # Daily-reset leveraged ETF return accounting for borrow cost & extra expense ratio
        daily_er = extra_er / TRADING_DAYS_PER_YEAR
        if lev >= 0.0:
            lev_rets = lev * base_rets - max(0.0, lev - 1.0) * (rf_arr + daily_spread) - daily_er
        else:
            # Inverse / short ETF earns collateral minus borrow fee on notional
            lev_rets = lev * base_rets + (1.0 - abs(lev)) * rf_arr - abs(lev) * daily_spread - daily_er
        lev_rets[0] = 0.0
        lev_rets = np.clip(lev_rets, -0.9999, None)
        out[sym] = 100.0 * np.cumprod(1.0 + lev_rets)

    return out


def _aggregate_holdings(holdings: list[Holding], portfolio_leverage: float = 1.0) -> tuple[list[str], np.ndarray]:
    """Merge duplicate ticker entries, preserve order, and scale by portfolio leverage."""
    agg: dict[str, float] = {}
    for h in holdings:
        t = h.ticker.upper().strip()
        agg[t] = agg.get(t, 0.0) + float(h.weight)
    tickers = list(agg.keys())
    weights = np.array([agg[t] for t in tickers], dtype=float) * float(portfolio_leverage)
    return tickers, weights


def _is_period_rebalance_day(prev_dt: pd.Timestamp, curr_dt: pd.Timestamp, freq: RebalanceFrequency) -> bool:
    if freq == "monthly":
        return (curr_dt.year, curr_dt.month) != (prev_dt.year, prev_dt.month)
    if freq == "quarterly":
        return (curr_dt.year, (curr_dt.month - 1) // 3) != (prev_dt.year, (prev_dt.month - 1) // 3)
    if freq == "semiannual":
        return (curr_dt.year, (curr_dt.month - 1) // 6) != (prev_dt.year, (prev_dt.month - 1) // 6)
    if freq == "annual":
        return curr_dt.year != prev_dt.year
    return False


def _is_cashflow_day(prev_dt: pd.Timestamp, curr_dt: pd.Timestamp, freq: CashflowFrequency) -> bool:
    if freq == "monthly":
        return (curr_dt.year, curr_dt.month) != (prev_dt.year, prev_dt.month)
    if freq == "quarterly":
        return (curr_dt.year, (curr_dt.month - 1) // 3) != (prev_dt.year, (prev_dt.month - 1) // 3)
    if freq == "annual":
        return curr_dt.year != prev_dt.year
    return False


def _compute_tactical_signal(
    rule: TacticalRule,
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
) -> pd.Series:
    """
    Compute boolean Risk-On signal strictly using t-1 closing data (zero lookahead).
    True = hold target portfolio; False = rotate into defensive asset/cash.
    """
    dates = prices_df.index
    n = len(dates)
    if rule.mode == "none" or n == 0:
        return pd.Series(True, index=dates, dtype=bool)

    sig_ticker = rule.signal_ticker.upper().strip()
    if sig_ticker not in prices_df.columns:
        base, _, _ = parse_ticker_spec(sig_ticker)
        sig_ticker = base if base in prices_df.columns else prices_df.columns[0]

    px = prices_df[sig_ticker].astype(float)
    slow = max(2, int(rule.slow_window))
    fast = max(1, int(rule.fast_window))

    if rule.mode == "sma_price":
        sma_slow = px.rolling(slow, min_periods=min(slow, 20)).mean()
        raw_on = (px >= sma_slow).fillna(True)
    elif rule.mode == "sma_crossover":
        f_win = min(fast, max(1, slow - 1))
        sma_fast = px.rolling(f_win, min_periods=min(f_win, 5)).mean()
        sma_slow = px.rolling(slow, min_periods=min(slow, 20)).mean()
        raw_on = (sma_fast >= sma_slow).fillna(True)
    elif rule.mode == "dual_momentum":
        rf_al = rf_daily.reindex(dates).ffill().bfill().fillna(0.0).astype(float)
        rf_idx = (1.0 + rf_al).cumprod()
        asset_ret = px / px.shift(slow) - 1.0
        rf_ret = rf_idx / rf_idx.shift(slow) - 1.0
        raw_on = (asset_ret >= rf_ret).fillna(True)
    else:
        raw_on = pd.Series(True, index=dates, dtype=bool)

    # Shift by 1 day: yesterday's close governs today's allocation (no lookahead!)
    lagged = raw_on.shift(1).fillna(True).to_numpy(dtype=bool)

    if rule.eval_frequency == "monthly":
        out = np.empty(n, dtype=bool)
        curr = bool(lagged[0])
        out[0] = curr
        for i in range(1, n):
            if (dates[i].year, dates[i].month) != (dates[i - 1].year, dates[i - 1].month):
                curr = bool(lagged[i])
            out[i] = curr
        return pd.Series(out, index=dates, dtype=bool)

    return pd.Series(lagged, index=dates, dtype=bool)


def simulate_portfolio_detailed(
    portfolio: PortfolioInput,
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
    initial_amount: float = 10000.0,
    cashflow_amount: float = 0.0,
    cashflow_frequency: CashflowFrequency = "none",
    margin_spread: float = 0.015,
    cpi_series: pd.Series | None = None,
    eval_start_date: str | None = None,
) -> tuple[pd.Series, pd.Series, float, float | None, int | None, float]:
    """
    Simulate daily portfolio value, TWR daily returns, total contributions,
    optional tactical (time_in_market, switches), and annualized one-way turnover.
    """
    tickers, risk_on_w = _aggregate_holdings(portfolio.holdings, portfolio.leverage)
    rule = portfolio.tactical if (portfolio.tactical and portfolio.tactical.mode != "none") else None

    def_ticker = rule.defensive_ticker.upper().strip() if rule else ""
    use_def_asset = bool(rule and def_ticker != "CASH")
    if use_def_asset and def_ticker not in prices_df.columns:
        base_def, _, _ = parse_ticker_spec(def_ticker)
        if base_def in prices_df.columns:
            def_ticker = base_def
        else:
            use_def_asset = False

    sim_tickers = list(tickers)
    def_idx: int | None = None
    if use_def_asset:
        if def_ticker in sim_tickers:
            def_idx = sim_tickers.index(def_ticker)
        else:
            def_idx = len(sim_tickers)
            sim_tickers.append(def_ticker)
            risk_on_w = np.append(risk_on_w, 0.0)

    missing = [t for t in sim_tickers if t not in prices_df.columns]
    if missing:
        raise ValueError(f"Missing price columns for portfolio '{portfolio.name}': {missing}")

    # Compute tactical signal on FULL prices_df (including warmup dates before eval_start_date)
    signal_full = _compute_tactical_signal(rule, prices_df, rf_daily) if rule else None

    # Slice to requested evaluation start date AFTER warming up tactical signal
    if eval_start_date:
        start_ts = pd.to_datetime(eval_start_date)
        eval_prices = prices_df.loc[prices_df.index >= start_ts, sim_tickers]
        if len(eval_prices) >= 2:
            sub_prices = eval_prices
            signal_arr = (
                signal_full.reindex(sub_prices.index).ffill().fillna(True).to_numpy(dtype=bool)
                if signal_full is not None
                else None
            )
        else:
            sub_prices = prices_df[sim_tickers]
            signal_arr = signal_full.to_numpy(dtype=bool) if signal_full is not None else None
    else:
        sub_prices = prices_df[sim_tickers]
        signal_arr = signal_full.to_numpy(dtype=bool) if signal_full is not None else None

    risk_off_w = np.zeros_like(risk_on_w)
    if def_idx is not None:
        risk_off_w[def_idx] = 1.0

    asset_rets = sub_prices.pct_change().fillna(0.0).to_numpy(dtype=float)
    dates = sub_prices.index
    n_days = len(dates)

    rf_arr = rf_daily.reindex(dates).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    daily_spread = float(margin_spread) / TRADING_DAYS_PER_YEAR
    daily_er = float(portfolio.expense_ratio) / TRADING_DAYS_PER_YEAR

    curr_risk_on = bool(signal_arr[0]) if signal_arr is not None else True
    active_w = risk_on_w if curr_risk_on else risk_off_w
    switches = 0
    risk_on_days = 1 if curr_risk_on else 0
    cumulative_turnover = 0.0

    pos = active_w * float(initial_amount)
    cash = float(initial_amount) - float(np.sum(pos))

    wealth = np.zeros(n_days, dtype=float)
    twr_rets = np.zeros(n_days, dtype=float)
    wealth[0] = float(initial_amount)
    total_contributions = float(initial_amount)

    freq = portfolio.rebalance_frequency
    band = float(portfolio.rebalance_band)

    for i in range(1, n_days):
        prev_dt = dates[i - 1]
        curr_dt = dates[i]
        prev_equity = float(np.sum(pos) + cash)

        # Tactical regime flip at market open before day i return
        if signal_arr is not None:
            next_risk_on = bool(signal_arr[i])
            if next_risk_on:
                risk_on_days += 1
            if next_risk_on != curr_risk_on:
                curr_risk_on = next_risk_on
                active_w = risk_on_w if curr_risk_on else risk_off_w
                switches += 1
                if prev_equity > 0:
                    old_pos = pos.copy()
                    pos = active_w * prev_equity
                    cash = prev_equity - float(np.sum(pos))
                    cumulative_turnover += 0.5 * float(np.sum(np.abs(pos - old_pos))) / prev_equity

        # Apply recurring cashflow at start of trading day (before market move)
        flow = 0.0
        if cashflow_amount != 0.0 and _is_cashflow_day(prev_dt, curr_dt, cashflow_frequency):
            flow = float(cashflow_amount)
            if prev_equity + flow <= 0.0:
                flow = -prev_equity * 0.999999 if prev_equity > 0 else 0.0
            if prev_equity > 0:
                pos = pos + active_w * flow
                cash = cash + (1.0 - float(np.sum(active_w))) * flow
                total_contributions += flow

        start_equity = prev_equity + flow

        if start_equity <= 1e-6:
            pos[:] = 0.0
            cash = 0.0
            wealth[i] = 0.0
            twr_rets[i] = 0.0
            continue

        # Daily asset price/dividend moves
        pos = pos * (1.0 + asset_rets[i])

        # Cash yield / margin borrow interest
        rf_t = rf_arr[i]
        if cash >= 0.0:
            cash = cash * (1.0 + rf_t)
        else:
            cash = cash * (1.0 + rf_t + daily_spread)

        # Short borrow fee on any negative positions
        short_notional = float(np.sum(np.abs(np.minimum(pos, 0.0))))
        if short_notional > 0.0:
            cash -= short_notional * daily_spread

        # Portfolio-level expense drag
        end_equity_pre_er = float(np.sum(pos) + cash)
        if daily_er > 0.0 and end_equity_pre_er > 0.0:
            cash -= end_equity_pre_er * daily_er

        end_equity = float(np.sum(pos) + cash)
        if end_equity <= 0.0:
            pos[:] = 0.0
            cash = 0.0
            wealth[i] = 0.0
            twr_rets[i] = -1.0
            continue

        twr_rets[i] = (end_equity / start_equity) - 1.0
        wealth[i] = end_equity

        # Periodic or threshold rebalancing (toward active regime weights)
        do_rebalance = False
        if freq in ("monthly", "quarterly", "semiannual", "annual"):
            do_rebalance = _is_period_rebalance_day(prev_dt, curr_dt, freq)
        elif freq == "threshold":
            curr_w = pos / end_equity
            max_drift = float(np.max(np.abs(curr_w - active_w)))
            do_rebalance = max_drift >= band

        if do_rebalance:
            old_pos = pos.copy()
            pos = active_w * end_equity
            cash = end_equity - float(np.sum(pos))
            if end_equity > 0:
                cumulative_turnover += 0.5 * float(np.sum(np.abs(pos - old_pos))) / end_equity

    wealth_s = pd.Series(wealth, index=dates, dtype=float)
    twr_s = pd.Series(twr_rets, index=dates, dtype=float)

    if cpi_series is not None:
        cpi = cpi_series.reindex(dates).interpolate(method="time").ffill().bfill()
        if not cpi.isna().any() and (cpi > 0).all():
            cpi_base = float(cpi.iloc[0])
            deflator = cpi / cpi_base
            wealth_s = wealth_s / deflator
            cpi_ratio = (cpi / cpi.shift(1)).fillna(1.0)
            twr_s = ((1.0 + twr_s) / cpi_ratio) - 1.0
            twr_s.iloc[0] = 0.0
            if cashflow_amount != 0.0 and cashflow_frequency != "none":
                real_contrib = float(initial_amount)
                for i in range(1, n_days):
                    if _is_cashflow_day(dates[i - 1], dates[i], cashflow_frequency):
                        real_contrib += float(cashflow_amount) / float(deflator.iloc[i])
                total_contributions = real_contrib

    days_elapsed = (dates[-1] - dates[0]).days if n_days > 1 else 0
    years = days_elapsed / 365.25 if days_elapsed > 0 else n_days / TRADING_DAYS_PER_YEAR
    annual_turnover = cumulative_turnover / max(years, 1.0 / TRADING_DAYS_PER_YEAR)
    time_in_market = (risk_on_days / n_days) if (rule is not None and n_days > 0) else None
    tactical_switches = switches if rule is not None else None
    return wealth_s, twr_s, float(total_contributions), time_in_market, tactical_switches, float(annual_turnover)


def simulate_portfolio(
    portfolio: PortfolioInput,
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
    initial_amount: float = 10000.0,
    cashflow_amount: float = 0.0,
    cashflow_frequency: CashflowFrequency = "none",
    margin_spread: float = 0.015,
    cpi_series: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, float]:
    """Backwards-compatible wrapper returning (wealth_series, twr_returns, total_contributions)."""
    w_s, twr_s, contrib, _, _, _ = simulate_portfolio_detailed(
        portfolio=portfolio,
        prices_df=prices_df,
        rf_daily=rf_daily,
        initial_amount=initial_amount,
        cashflow_amount=cashflow_amount,
        cashflow_frequency=cashflow_frequency,
        margin_spread=margin_spread,
        cpi_series=cpi_series,
    )
    return w_s, twr_s, contrib


def _select_chart_indices(index: pd.DatetimeIndex, wealth_curves: list[pd.Series], max_points: int = 1200) -> np.ndarray:
    n = len(index)
    if n <= max_points:
        return np.arange(n, dtype=int)
    base = np.linspace(0, n - 1, max_points, dtype=int)
    keep = set(base.tolist())
    keep.add(0)
    keep.add(n - 1)
    for curve in wealth_curves:
        if curve.empty:
            continue
        arr = curve.to_numpy()
        keep.add(int(np.argmax(arr)))
        keep.add(int(np.argmin(arr)))
    return np.array(sorted(keep), dtype=int)


def run_backtest(
    request: BacktestRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
    eval_start_date: str | None = None,
) -> BacktestResponse:
    """Run full multi-portfolio backtest against benchmark on pre-loaded DataFrames."""
    all_warnings = list(warnings or [])
    full_dates = prices_df.index
    rf_aligned = rf_series.reindex(full_dates).ffill().bfill().fillna(0.0)

    # Materialize any synthetic '?L=' leveraged tickers across full frame
    all_symbols: list[str] = [request.benchmark]
    for p in request.portfolios:
        for h in p.holdings:
            all_symbols.append(h.ticker)
        if p.tactical and p.tactical.mode != "none":
            all_symbols.append(p.tactical.signal_ticker)
            if p.tactical.defensive_ticker.upper() != "CASH":
                all_symbols.append(p.tactical.defensive_ticker)

    enriched_prices = materialize_synthetic_tickers(
        all_symbols, prices_df, rf_aligned, margin_spread=request.margin_spread
    )

    cpi_used = (
        cpi_series.reindex(full_dates).ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )

    bench_portfolio = PortfolioInput(
        id=f"bench-{request.benchmark}",
        name=f"{request.benchmark} (Benchmark)",
        holdings=[Holding(ticker=request.benchmark, weight=1.0)],
        rebalance_frequency="none",
        expense_ratio=0.0,
    )
    bench_wealth, bench_twr, bench_contrib, _, _, bench_turnover = simulate_portfolio_detailed(
        portfolio=bench_portfolio,
        prices_df=enriched_prices,
        rf_daily=rf_aligned,
        initial_amount=request.initial_amount,
        cashflow_amount=request.cashflow_amount,
        cashflow_frequency=request.cashflow_frequency,
        margin_spread=request.margin_spread,
        cpi_series=cpi_used,
        eval_start_date=eval_start_date,
    )

    sim_outputs: list[tuple[PortfolioInput, bool, pd.Series, pd.Series, float, float | None, int | None, float]] = []
    for p in request.portfolios:
        w_s, twr_s, contrib, time_in_mkt, switches, ann_to = simulate_portfolio_detailed(
            portfolio=p,
            prices_df=enriched_prices,
            rf_daily=rf_aligned,
            initial_amount=request.initial_amount,
            cashflow_amount=request.cashflow_amount,
            cashflow_frequency=request.cashflow_frequency,
            margin_spread=request.margin_spread,
            cpi_series=cpi_used,
            eval_start_date=eval_start_date,
        )
        sim_outputs.append((p, False, w_s, twr_s, contrib, time_in_mkt, switches, ann_to))

    has_exact_bench = any(
        len(p.holdings) == 1
        and p.holdings[0].ticker.upper() == request.benchmark.upper()
        and abs(p.holdings[0].weight - 1.0) < 1e-6
        and abs(p.leverage - 1.0) < 1e-6
        and (p.tactical is None or p.tactical.mode == "none")
        for p in request.portfolios
    )
    if not has_exact_bench:
        sim_outputs.append((bench_portfolio, True, bench_wealth, bench_twr, bench_contrib, None, None, bench_turnover))

    eval_dates = bench_wealth.index
    sample_idx = _select_chart_indices(eval_dates, [o[2] for o in sim_outputs], max_points=1200)
    sampled_dates = [eval_dates[i].strftime("%Y-%m-%d") for i in sample_idx]

    rf_eval = rf_aligned.reindex(eval_dates).ffill().bfill().fillna(0.0)
    if cpi_used is not None:
        cpi_al = cpi_used.reindex(eval_dates).interpolate(method="time").ffill().bfill()
        cpi_ratio = (cpi_al / cpi_al.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_eval) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0

    results: list[PortfolioBacktestResult] = []
    for p, is_bench, w_s, twr_s, contrib, time_in_mkt, switches, ann_to in sim_outputs:
        twr_eval = twr_s.iloc[1:] if len(twr_s) > 1 else twr_s
        bench_eval = None if is_bench else (bench_twr.iloc[1:] if len(bench_twr) > 1 else bench_twr)
        metrics = compute_metrics(
            twr_daily_returns=twr_eval,
            rf_daily=rf_eval,
            benchmark_daily_returns=bench_eval,
            wealth_series=w_s,
            initial_amount=request.initial_amount,
            total_contributions=contrib,
        )
        twr_index = (1.0 + twr_s).cumprod()
        growth_10k = twr_index * 10000.0
        dd_s = compute_drawdown_series(twr_index)

        annual_pts = compute_annual_returns(twr_eval)
        rolling = compute_rolling_metrics(twr_eval, rf_eval)
        stress_tests = compute_stress_tests(twr_index)
        top_drawdowns = compute_top_drawdowns(twr_index, top_n=5)
        rolling_consistency = compute_rolling_consistency(twr_eval, bench_eval)
        macro_regimes = compute_macro_regimes(twr_eval, rf_eval)
        after_tax_cagr, est_tax_drag = estimate_after_tax_cagr(metrics.cagr, ann_to)

        results.append(
            PortfolioBacktestResult(
                id=p.id,
                name=p.name,
                is_benchmark=is_bench,
                holdings=p.holdings,
                metrics=metrics,
                balance_series=[round(float(w_s.iloc[i]), 2) for i in sample_idx],
                growth_10k_series=[round(float(growth_10k.iloc[i]), 2) for i in sample_idx],
                drawdown_series=[round(float(dd_s.iloc[i]), 5) for i in sample_idx],
                annual_returns=annual_pts,
                rolling=rolling,
                stress_tests=stress_tests,
                top_drawdowns=top_drawdowns,
                rolling_consistency=rolling_consistency,
                macro_regimes=macro_regimes,
                tactical_time_in_market=round(float(time_in_mkt), 4) if time_in_mkt is not None else None,
                tactical_switches=switches,
                annual_turnover=round(float(ann_to), 4),
                after_tax_cagr=round(float(after_tax_cagr), 5),
                est_tax_drag=round(float(est_tax_drag), 5),
            )
        )

    return BacktestResponse(
        start_date=eval_dates[0].strftime("%Y-%m-%d"),
        end_date=eval_dates[-1].strftime("%Y-%m-%d"),
        dates=sampled_dates,
        inflation_adjusted=bool(cpi_used is not None),
        benchmark=request.benchmark,
        warnings=all_warnings,
        results=results,
    )
