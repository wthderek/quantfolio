from __future__ import annotations

import numpy as np
import pandas as pd

from app.engine.backtester import materialize_synthetic_tickers, simulate_portfolio_detailed
from app.models.schemas import (
    MonteCarloBin,
    MonteCarloRequest,
    MonteCarloResponse,
    MonteCarloYearPoint,
)


def _fmt_bin_label(val: float) -> str:
    if val >= 1_000_000:
        return f"${val / 1_000_000:.1f}M"
    if val >= 1_000:
        return f"${val / 1_000:.0f}k"
    return f"${val:.0f}"


def run_monte_carlo(
    request: MonteCarloRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
    eval_start_date: str | None = None,
) -> MonteCarloResponse:
    """
    Vectorized circular block-bootstrap Monte Carlo simulation preserving
    historical crash clustering and volatility regimes.
    """
    all_warnings = list(warnings or [])
    full_dates = prices_df.index
    rf_aligned = rf_series.reindex(full_dates).ffill().bfill().fillna(0.0)

    symbols = [h.ticker for h in request.portfolio.holdings]
    if request.portfolio.tactical and request.portfolio.tactical.mode != "none":
        symbols.append(request.portfolio.tactical.signal_ticker)
        if request.portfolio.tactical.defensive_ticker.upper() != "CASH":
            symbols.append(request.portfolio.tactical.defensive_ticker)

    enriched_prices = materialize_synthetic_tickers(
        symbols, prices_df, rf_aligned, margin_spread=request.margin_spread
    )

    cpi_used = (
        cpi_series.reindex(full_dates).ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )

    # Pure historical daily TWR returns (no cashflows) as bootstrap pool
    _, twr_s, _, _, _, _ = simulate_portfolio_detailed(
        portfolio=request.portfolio,
        prices_df=enriched_prices,
        rf_daily=rf_aligned,
        initial_amount=10000.0,
        cashflow_amount=0.0,
        cashflow_frequency="none",
        margin_spread=request.margin_spread,
        cpi_series=cpi_used,
        eval_start_date=eval_start_date,
    )

    ret_arr = twr_s.iloc[1:].to_numpy(dtype=float) if len(twr_s) > 1 else twr_s.to_numpy(dtype=float)
    ret_arr = np.nan_to_num(ret_arr, nan=0.0, posinf=0.0, neginf=-0.9999)
    ret_arr = np.clip(ret_arr, -0.9999, 5.0)
    n_hist = len(ret_arr)
    if n_hist < 20:
        raise ValueError("Need at least 20 historical trading days to run Monte Carlo simulation.")

    block_size = min(max(5, int(request.block_size_days)), max(5, n_hist))
    n_sims = int(request.num_simulations)
    horizon_years = int(request.horizon_years)
    n_months = horizon_years * 12

    # Precompute circular block-compounded monthly returns (fast O(n_hist) pool)
    # Using wrapped array so every starting index has a full `block_size` window.
    log_rets = np.log1p(ret_arr)
    wrapped = np.concatenate([log_rets, log_rets[: block_size - 1]])
    # Prefix sum for O(1) block log-return lookup
    csum = np.concatenate([[0.0], np.cumsum(wrapped)])
    block_log_pool = csum[block_size : block_size + n_hist] - csum[:n_hist]
    # Scale block return to 21 trading days (~1 month) if user chose a larger/smaller block
    scale_to_month = 21.0 / float(block_size)
    if block_size == 21:
        monthly_log_pool = block_log_pool
        rng = np.random.default_rng(request.seed)
        starts = rng.integers(0, n_hist, size=(n_sims, n_months))
        sim_monthly_mult = np.exp(monthly_log_pool[starts])
    else:
        # Step in blocks of `block_size`, then interpolate cleanly to monthly steps
        rng = np.random.default_rng(request.seed)
        blocks_per_sim = int(np.ceil(n_months / max(1.0, block_size / 21.0))) + 1
        starts = rng.integers(0, n_hist, size=(n_sims, blocks_per_sim))
        # Also convert block returns cleanly to exact per-month equivalent for smooth charting
        monthly_equiv = np.exp(block_log_pool[starts] * scale_to_month)
        # Expand each block across its ~monthly span
        reps = max(1, int(round(block_size / 21.0)))
        sim_monthly_mult = np.repeat(monthly_equiv, reps, axis=1)[:, :n_months]

    # Run vectorized monthly simulation tracking balances & max drawdown
    balances = np.full(n_sims, float(request.initial_amount), dtype=float)
    peaks = balances.copy()
    max_dds = np.zeros(n_sims, dtype=float)

    yearly_balances = np.zeros((horizon_years + 1, n_sims), dtype=float)
    yearly_balances[0, :] = balances

    flow = float(request.periodic_cashflow)
    is_monthly = request.cashflow_frequency == "monthly"
    is_annual = request.cashflow_frequency == "annual"

    for m in range(1, n_months + 1):
        # Apply cashflow at start of period on active (non-depleted) paths
        alive = balances > 0.0
        if flow != 0.0:
            if is_monthly or (is_annual and (m - 1) % 12 == 0):
                balances = np.where(alive, balances + flow, 0.0)
                balances = np.maximum(balances, 0.0)

        balances = balances * sim_monthly_mult[:, m - 1]
        balances = np.where(balances <= 1e-6, 0.0, balances)

        peaks = np.maximum(peaks, balances)
        dd = np.where(peaks > 0.0, (balances / peaks) - 1.0, -1.0)
        max_dds = np.minimum(max_dds, dd)

        if m % 12 == 0:
            yearly_balances[m // 12, :] = balances

    yearly_percentiles: list[MonteCarloYearPoint] = []
    for y in range(horizon_years + 1):
        col = yearly_balances[y, :]
        p10, p25, p50, p75, p90 = np.percentile(col, [10, 25, 50, 75, 90])
        yearly_percentiles.append(
            MonteCarloYearPoint(
                year=y,
                p10=round(float(p10), 2),
                p25=round(float(p25), 2),
                p50=round(float(p50), 2),
                p75=round(float(p75), 2),
                p90=round(float(p90), 2),
            )
        )

    final_b = yearly_balances[-1, :]
    success_rate = float(np.mean(final_b > 0.0))
    beat_initial_rate = float(np.mean(final_b >= float(request.initial_amount)))

    # Pure portfolio CAGR percentiles (independent of cashflow deposits/withdrawals)
    cum_mult = np.prod(sim_monthly_mult, axis=1)
    cagrs = np.power(np.maximum(cum_mult, 1e-12), 1.0 / float(horizon_years)) - 1.0
    p10_cagr, p50_cagr, p90_cagr = np.percentile(cagrs, [10, 50, 90])
    p10_f, p50_f, p90_f = np.percentile(final_b, [10, 50, 90])
    med_dd = float(np.percentile(max_dds, 50))
    worst10_dd = float(np.percentile(max_dds, 10))  # 10th percentile = worst 10% drawdown

    # Build 14 histogram bins clipped at 98th percentile to prevent one outlier crushing the chart
    upper = max(float(np.percentile(final_b, 98)), 100.0)
    lower = max(0.0, float(np.min(final_b)))
    if upper <= lower:
        upper = lower + 1000.0
    clipped = np.clip(final_b, lower, upper)
    counts, edges = np.histogram(clipped, bins=14, range=(lower, upper))
    bins: list[MonteCarloBin] = []
    for cnt, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bins.append(
            MonteCarloBin(
                label=f"{_fmt_bin_label(float(lo))}",
                min_val=round(float(lo), 2),
                max_val=round(float(hi), 2),
                count=int(cnt),
                pct=round(float(cnt) / float(n_sims), 4),
            )
        )

    eval_dates = twr_s.index
    return MonteCarloResponse(
        start_date=eval_dates[0].strftime("%Y-%m-%d"),
        end_date=eval_dates[-1].strftime("%Y-%m-%d"),
        portfolio_name=request.portfolio.name,
        horizon_years=horizon_years,
        num_simulations=n_sims,
        inflation_adjusted=bool(cpi_used is not None),
        success_rate=round(success_rate, 4),
        beat_initial_rate=round(beat_initial_rate, 4),
        median_final_balance=round(float(p50_f), 2),
        p10_final_balance=round(float(p10_f), 2),
        p90_final_balance=round(float(p90_f), 2),
        median_cagr=round(float(p50_cagr), 5),
        p10_cagr=round(float(p10_cagr), 5),
        p90_cagr=round(float(p90_cagr), 5),
        median_max_drawdown=round(med_dd, 5),
        p90_worst_drawdown=round(worst10_dd, 5),
        yearly_percentiles=yearly_percentiles,
        terminal_bins=bins,
        warnings=all_warnings,
    )
