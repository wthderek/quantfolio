from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import TRADING_DAYS_PER_YEAR
from app.data.universe import STOCK_OPTIMIZATION_DISCLAIMER, UNIVERSE_BY_TICKER
from app.engine.backtester import materialize_synthetic_tickers, simulate_portfolio
from app.engine.metrics import compute_drawdown_series, compute_metrics, compute_top_drawdowns
from app.engine.quant_lab import compute_factor_exposure, compute_scenario_stress
from app.engine.tax_yield import compute_asset_location
from app.engine.optimizer import (
    _apply_stock_return_shrinkage,
    _build_stock_constraints_and_bounds,
    _prune_and_normalize,
    estimate_shrunk_covariance,
    evaluate_holdings_exact,
    solve_optimal_weights,
)
from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CorrelationAnalysis,
    Holding,
    MetricDeltas,
    OptimizationObjective,
    PortfolioInput,
    PortfolioMetrics,
    RedundantPair,
    RiskContributionItem,
    SimplifiedOption,
    SingleAdditionIdea,
    SwrAnalysis,
    SwrRateRow,
    WizardRecommendation,
    WizardRequest,
    WizardResponse,
)


def _calc_deltas(orig: PortfolioMetrics, upd: PortfolioMetrics) -> MetricDeltas:
    return MetricDeltas(
        cagr_delta=round(upd.cagr - orig.cagr, 5),
        volatility_delta=round(upd.volatility - orig.volatility, 5),
        sharpe_delta=round(upd.sharpe - orig.sharpe, 4),
        sortino_delta=round(upd.sortino - orig.sortino, 4),
        max_drawdown_delta=round(upd.max_drawdown - orig.max_drawdown, 5),
    )


def compute_correlation_and_risk_contrib(
    holdings: list[Holding],
    prices_df: pd.DataFrame,
    benchmark_ticker: str = "SPY",
    rf_daily: pd.Series | None = None,
    margin_spread: float = 0.015,
) -> CorrelationAnalysis:
    """Compute full/crisis correlation heatmaps, redundant pairs, and risk contributions."""
    _ = (rf_daily, margin_spread)
    agg: dict[str, float] = {}
    for h in holdings:
        t = h.ticker.upper().strip()
        if t in prices_df.columns:
            agg[t] = agg.get(t, 0.0) + float(h.weight)
    tickers = list(agg.keys())
    if not tickers:
        return CorrelationAnalysis(
            tickers=[],
            full_matrix=[],
            crisis_matrix=[],
            crisis_days=0,
            crisis_note="No valid holding tickers found.",
        )

    w_raw = np.array([agg[t] for t in tickers], dtype=float)
    gross = float(np.sum(np.abs(w_raw)))
    w_norm = w_raw / gross if gross > 1e-8 else np.ones(len(tickers)) / len(tickers)

    rets = prices_df[tickers].pct_change().dropna()
    if len(rets) < 5:
        n = len(tickers)
        eye = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return CorrelationAnalysis(
            tickers=tickers,
            full_matrix=eye,
            crisis_matrix=eye,
            crisis_days=0,
            crisis_note="Insufficient overlapping history for correlation analysis.",
        )

    corr_full_df = rets.corr().fillna(0.0).clip(-1.0, 1.0)
    full_mat = corr_full_df.to_numpy(dtype=float).copy()
    np.fill_diagonal(full_mat, 1.0)

    # Benchmark crisis window: days when benchmark is >= 10% below its running peak
    bench_col = benchmark_ticker.upper().strip()
    if bench_col in prices_df.columns:
        b_px = prices_df[bench_col].reindex(rets.index).ffill().bfill()
        b_dd = compute_drawdown_series(b_px)
        b_ret = b_px.pct_change().fillna(0.0)
        crisis_label = bench_col
    else:
        ew_r = rets.mean(axis=1)
        b_px = (1.0 + ew_r).cumprod()
        b_dd = compute_drawdown_series(b_px)
        b_ret = ew_r
        crisis_label = "Portfolio Proxy"

    crisis_mask = b_dd <= -0.10
    crisis_days = int(crisis_mask.sum())
    if crisis_days >= 25:
        crisis_rets = rets.loc[crisis_mask]
        crisis_note = f"Crisis correlation across {crisis_days} days where {crisis_label} drawdown ≤ −10%."
    else:
        q15 = float(b_ret.quantile(0.15))
        fb_mask = b_ret <= q15
        crisis_days = int(fb_mask.sum())
        crisis_rets = rets.loc[fb_mask]
        crisis_note = f"Fewer than 25 days at ≤ −10% DD; showing worst 15% {crisis_label} return days ({crisis_days} days)."

    if len(crisis_rets) >= 5:
        corr_crisis_df = crisis_rets.corr().fillna(0.0).clip(-1.0, 1.0)
        crisis_mat = corr_crisis_df.to_numpy(dtype=float).copy()
        np.fill_diagonal(crisis_mat, 1.0)
    else:
        crisis_mat = full_mat.copy()

    # Flag redundant holding pairs (|full correlation| >= 0.95)
    redundant: list[RedundantPair] = []
    n = len(tickers)
    for i in range(n):
        for j in range(i + 1, n):
            c_val = float(full_mat[i, j])
            if abs(c_val) >= 0.95:
                redundant.append(
                    RedundantPair(
                        ticker_a=tickers[i],
                        ticker_b=tickers[j],
                        correlation=round(c_val, 3),
                    )
                )

    # Risk contribution (Ledoit-Wolf shrunk covariance)
    cov_ann = estimate_shrunk_covariance(rets)
    port_var = max(float(w_norm @ cov_ann @ w_norm), 1e-12)
    mrc = cov_ann @ w_norm
    rc_shares = (w_norm * mrc) / port_var
    port_r = rets.to_numpy(dtype=float) @ w_norm
    port_r_s = pd.Series(port_r, index=rets.index)

    risk_items: list[RiskContributionItem] = []
    for i, t in enumerate(tickers):
        sv = float(np.sqrt(max(float(cov_ann[i, i]), 0.0)))
        c_port = float(rets[t].corr(port_r_s)) if port_r_s.std() > 1e-12 and rets[t].std() > 1e-12 else 0.0
        if np.isnan(c_port):
            c_port = 0.0
        risk_items.append(
            RiskContributionItem(
                ticker=t,
                weight=round(float(w_raw[i]), 4),
                risk_share=round(float(rc_shares[i]), 4),
                standalone_vol=round(sv, 4),
                corr_to_portfolio=round(c_port, 3),
            )
        )
    risk_items.sort(key=lambda x: abs(x.risk_share), reverse=True)

    return CorrelationAnalysis(
        tickers=tickers,
        full_matrix=[[round(float(v), 3) for v in row] for row in full_mat],
        crisis_matrix=[[round(float(v), 3) for v in row] for row in crisis_mat],
        crisis_days=crisis_days,
        crisis_note=crisis_note,
        redundant_pairs=redundant,
        risk_contributions=risk_items,
    )


def scan_best_single_additions(
    portfolio: PortfolioInput,
    candidate_tickers: list[str],
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    add_weight: float = 0.15,
    cpi_series: pd.Series | None = None,
    margin_spread: float = 0.015,
    top_n: int = 6,
) -> list[SingleAdditionIdea]:
    """Test adding a single slice (`add_weight`) of each candidate ETF/asset one at a time."""
    orig_set = {h.ticker.upper().strip() for h in portfolio.holdings}
    cands = [t.upper().strip() for t in candidate_tickers if t.upper().strip() in prices_df.columns and t.upper().strip() not in orig_set]
    if not cands:
        return []

    rf_al = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    cpi_used = cpi_series.reindex(prices_df.index).ffill().bfill() if cpi_series is not None else None
    orig_w, orig_twr, orig_contrib = simulate_portfolio(
        portfolio=portfolio,
        prices_df=prices_df,
        rf_daily=rf_al,
        initial_amount=10000.0,
        margin_spread=margin_spread,
        cpi_series=cpi_used,
    )
    rf_eval = rf_al
    if cpi_used is not None:
        cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_al) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0
    orig_m = compute_metrics(
        twr_daily_returns=orig_twr.iloc[1:] if len(orig_twr) > 1 else orig_twr,
        rf_daily=rf_eval,
        wealth_series=orig_w,
        initial_amount=10000.0,
        total_contributions=orig_contrib,
    )

    o_r = orig_twr.iloc[1:] if len(orig_twr) > 1 else orig_twr
    keep_scale = max(0.0, 1.0 - float(add_weight))
    scored: list[tuple[float, SingleAdditionIdea]] = []

    for cand in cands:
        cand_r = prices_df[cand].pct_change().reindex(o_r.index).dropna()
        common = o_r.index.intersection(cand_r.index)
        corr = float(o_r.loc[common].corr(cand_r.loc[common])) if len(common) >= 20 and o_r.loc[common].std() > 1e-12 and cand_r.loc[common].std() > 1e-12 else 0.0
        if np.isnan(corr):
            corr = 0.0

        blended = [
            Holding(ticker=h.ticker, weight=round(float(h.weight) * keep_scale, 4))
            for h in portfolio.holdings
        ] + [Holding(ticker=cand, weight=round(float(add_weight), 4))]

        upd_m = evaluate_holdings_exact(
            portfolio_id=f"add-{cand}",
            name=f"+{int(round(add_weight * 100))}% {cand}",
            holdings=blended,
            prices_df=prices_df,
            rf_daily=rf_series,
            rebalance_frequency=portfolio.rebalance_frequency,
            rebalance_band=portfolio.rebalance_band,
            margin_spread=margin_spread,
            cpi_series=cpi_used,
        )
        deltas = _calc_deltas(orig_m, upd_m)
        score = deltas.sortino_delta * 1.0 + deltas.sharpe_delta * 0.7 + deltas.max_drawdown_delta * 2.5
        meta = UNIVERSE_BY_TICKER.get(cand)
        scored.append(
            (
                score,
                SingleAdditionIdea(
                    ticker=cand,
                    name=meta.name if meta else cand,
                    category=meta.category if meta else "Diversifier",
                    add_weight=round(float(add_weight), 4),
                    corr_to_portfolio=round(corr, 3),
                    holdings=blended,
                    metrics=upd_m,
                    deltas=deltas,
                ),
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    return [idea for _, idea in scored[:top_n]]


def compute_swr_analysis(
    twr_daily_returns: pd.Series,
    horizon_years: int = 30,
    inflation_adjusted: bool = True,
) -> SwrAnalysis:
    """
    Compute historical Safe Withdrawal Rate (SWR), 95% survival SWR, and
    Perpetual Withdrawal Rate (PWR) across all rolling monthly retirement cohorts.
    """
    r = twr_daily_returns.dropna().astype(float)
    if r.empty:
        return SwrAnalysis(
            requested_horizon_years=horizon_years,
            effective_horizon_years=0,
            cohorts_count=0,
            inflation_adjusted=inflation_adjusted,
            max_swr=0.0,
            swr_95=0.0,
            max_pwr=0.0,
            note="Not enough return data to compute withdrawal rates.",
            rates=[],
        )

    # Version-proof monthly compounding via (year, month) groupby
    monthly_s = r.groupby([r.index.year, r.index.month]).apply(lambda g: float((1.0 + g).prod() - 1.0))
    m_rets = np.clip(monthly_s.to_numpy(dtype=float), -0.9999, 5.0)
    n_months = len(m_rets)
    if n_months < 24:
        return SwrAnalysis(
            requested_horizon_years=horizon_years,
            effective_horizon_years=0,
            cohorts_count=0,
            inflation_adjusted=inflation_adjusted,
            max_swr=0.0,
            swr_95=0.0,
            max_pwr=0.0,
            note="Need at least 24 months of history to evaluate withdrawal cohorts. Try extended *SIM tickers.",
            rates=[],
        )

    max_years = max(2, n_months // 12)
    eff_years = min(int(horizon_years), max_years)
    note: str | None = None
    if eff_years < int(horizon_years):
        note = (
            f"History spans {n_months // 12} years, shorter than the requested {horizon_years}Y horizon; "
            f"showing rolling {eff_years}Y cohorts. Use *SIM tickers (e.g. SPYSIM, IEFSIM) for 30Y+ tests."
        )

    h_months = eff_years * 12
    cohorts = n_months - h_months + 1
    if cohorts < 1:
        eff_years = max(1, max_years - 1)
        h_months = eff_years * 12
        cohorts = n_months - h_months + 1

    def _eval_rate(annual_wr: float) -> tuple[float, float, float, float]:
        w_m = float(annual_wr) / 12.0
        bal = np.ones(cohorts, dtype=float)
        for k in range(h_months):
            bal = np.where(bal > 0.0, np.maximum(bal - w_m, 0.0) * (1.0 + m_rets[k : k + cohorts]), 0.0)
        surv = float(np.mean(bal > 0.0))
        perp = float(np.mean(bal >= 1.0))
        med = float(np.median(bal))
        worst = float(np.min(bal))
        return surv, perp, med, worst

    def _binary_search_rate(predicate) -> float:
        lo, hi = 0.0, 0.15
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if predicate(mid):
                lo = mid
            else:
                hi = mid
        return round(lo, 4)

    max_swr = _binary_search_rate(lambda wr: _eval_rate(wr)[0] >= 0.9999)
    swr_95 = _binary_search_rate(lambda wr: _eval_rate(wr)[0] >= 0.95)
    max_pwr = _binary_search_rate(lambda wr: _eval_rate(wr)[1] >= 0.9999)

    rate_rows: list[SwrRateRow] = []
    for wr in (0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06):
        surv, perp, med, worst = _eval_rate(wr)
        rate_rows.append(
            SwrRateRow(
                withdrawal_rate=wr,
                survival_rate=round(surv, 4),
                perpetual_rate=round(perp, 4),
                median_end_multiple=round(med, 2),
                worst_end_multiple=round(worst, 2),
            )
        )

    return SwrAnalysis(
        requested_horizon_years=int(horizon_years),
        effective_horizon_years=int(eff_years),
        cohorts_count=int(cohorts),
        inflation_adjusted=bool(inflation_adjusted),
        max_swr=max_swr,
        swr_95=swr_95,
        max_pwr=max_pwr,
        note=note,
        rates=rate_rows,
    )


def simplify_portfolio(
    portfolio: PortfolioInput,
    core_tickers: list[str],
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    margin_spread: float = 0.015,
) -> list[SimplifiedOption]:
    """Find simpler 2-, 3-, and 4-holding equivalents that preserve risk-adjusted performance."""
    rf_al = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    cpi_used = cpi_series.reindex(prices_df.index).ffill().bfill() if cpi_series is not None else None
    orig_w, orig_twr, orig_contrib = simulate_portfolio(
        portfolio=portfolio,
        prices_df=prices_df,
        rf_daily=rf_al,
        initial_amount=10000.0,
        margin_spread=margin_spread,
        cpi_series=cpi_used,
    )
    rf_eval = rf_al
    if cpi_used is not None:
        cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_al) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0
    o_r = orig_twr.iloc[1:] if len(orig_twr) > 1 else orig_twr
    orig_m = compute_metrics(
        twr_daily_returns=o_r,
        rf_daily=rf_eval,
        wealth_series=orig_w,
        initial_amount=10000.0,
        total_contributions=orig_contrib,
    )

    # Build ordered candidate pool: largest original holdings first, then core diversifiers
    orig_sorted = [
        h.ticker.upper().strip()
        for h in sorted(portfolio.holdings, key=lambda x: abs(x.weight), reverse=True)
        if h.ticker.upper().strip() in prices_df.columns
    ]
    pool = list(dict.fromkeys(orig_sorted + [t.upper().strip() for t in core_tickers if t.upper().strip() in prices_df.columns]))
    if len(pool) < 2:
        return []

    vol_cap = max(orig_m.volatility * 1.03, 0.04)
    options: list[SimplifiedOption] = []

    for k in (2, 3, 4):
        if len(pool) < k:
            continue
        subset = pool[:k]
        sub_rets = prices_df[subset].pct_change().dropna()
        if len(sub_rets) < 20:
            continue
        rf_s = rf_series.reindex(sub_rets.index).ffill().bfill().fillna(0.0)
        eff_cap = max(0.65 if k == 2 else 0.55, 1.0 / k + 0.05)
        w, _, _ = solve_optimal_weights(
            daily_returns=sub_rets,
            rf_daily=rf_s,
            objective="max_sortino",
            max_single_weight=min(1.0, eff_cap),
            allow_leverage=False,
            max_volatility=vol_cap,
            margin_spread=margin_spread,
        )
        holdings = _prune_and_normalize(w, subset, allow_leverage=False, min_abs=0.02)
        sim_p = PortfolioInput(
            id=f"simp-{k}",
            name=f"{k}-Fund Simplified",
            holdings=holdings,
            rebalance_frequency=portfolio.rebalance_frequency,
            rebalance_band=portfolio.rebalance_band,
        )
        s_w, s_twr, s_contrib = simulate_portfolio(
            portfolio=sim_p,
            prices_df=prices_df,
            rf_daily=rf_al,
            initial_amount=10000.0,
            margin_spread=margin_spread,
            cpi_series=cpi_used,
        )
        s_r = s_twr.iloc[1:] if len(s_twr) > 1 else s_twr
        upd_m = compute_metrics(
            twr_daily_returns=s_r,
            rf_daily=rf_eval,
            wealth_series=s_w,
            initial_amount=10000.0,
            total_contributions=s_contrib,
        )
        common = o_r.index.intersection(s_r.index)
        corr = float(o_r.loc[common].corr(s_r.loc[common])) if len(common) >= 20 and o_r.loc[common].std() > 1e-12 and s_r.loc[common].std() > 1e-12 else 0.0
        if np.isnan(corr):
            corr = 0.0
        retention = (upd_m.sortino / orig_m.sortino) if orig_m.sortino > 0.05 else 1.0
        options.append(
            SimplifiedOption(
                id=f"simp-{k}",
                name=f"{len(holdings)}-ETF Simplified Version",
                description=f"Minimal {len(holdings)}-fund allocation targeting ≤ original volatility with low maintenance.",
                holding_count=len(holdings),
                corr_to_original=round(corr, 3),
                sortino_retention=round(float(np.clip(retention, -2.0, 3.0)), 3),
                holdings=holdings,
                metrics=upd_m,
                deltas=_calc_deltas(orig_m, upd_m),
            )
        )

    return options


def run_portfolio_analysis(
    request: AnalyzeRequest,
    candidate_tickers: list[str],
    core_tickers: list[str],
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> AnalyzeResponse:
    """Run full Portfolio X-Ray: correlation, risk contribution, additions, SWR, and simplifier."""
    all_warnings = list(warnings or [])
    full_dates = prices_df.index
    rf_aligned = rf_series.reindex(full_dates).ffill().bfill().fillna(0.0)

    symbols = [request.benchmark] + [h.ticker for h in request.portfolio.holdings]
    enriched_prices = materialize_synthetic_tickers(
        symbols, prices_df, rf_aligned, margin_spread=request.margin_spread
    )

    cpi_used = (
        cpi_series.reindex(full_dates).ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )

    orig_w, orig_twr, orig_contrib = simulate_portfolio(
        portfolio=request.portfolio,
        prices_df=enriched_prices,
        rf_daily=rf_aligned,
        initial_amount=10000.0,
        margin_spread=request.margin_spread,
        cpi_series=cpi_used,
    )
    rf_eval = rf_aligned
    if cpi_used is not None:
        cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_aligned) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0
    o_r = orig_twr.iloc[1:] if len(orig_twr) > 1 else orig_twr
    orig_m = compute_metrics(
        twr_daily_returns=o_r,
        rf_daily=rf_eval,
        wealth_series=orig_w,
        initial_amount=10000.0,
        total_contributions=orig_contrib,
    )

    corr_analysis = compute_correlation_and_risk_contrib(
        holdings=request.portfolio.holdings,
        prices_df=enriched_prices,
        benchmark_ticker=request.benchmark,
        rf_daily=rf_aligned,
        margin_spread=request.margin_spread,
    )
    best_additions = scan_best_single_additions(
        portfolio=request.portfolio,
        candidate_tickers=candidate_tickers,
        prices_df=enriched_prices,
        rf_series=rf_series,
        add_weight=request.add_weight,
        cpi_series=cpi_used,
        margin_spread=request.margin_spread,
        top_n=6,
    )
    swr = compute_swr_analysis(
        twr_daily_returns=o_r,
        horizon_years=request.swr_horizon_years,
        inflation_adjusted=bool(cpi_used is not None),
    )
    simplified = simplify_portfolio(
        portfolio=request.portfolio,
        core_tickers=core_tickers,
        prices_df=enriched_prices,
        rf_series=rf_series,
        cpi_series=cpi_used,
        margin_spread=request.margin_spread,
    )

    asset_loc = compute_asset_location(
        request.portfolio.holdings,
        has_tactical=bool(request.portfolio.tactical and request.portfolio.tactical.mode != "none"),
    )
    factor_exp = compute_factor_exposure(o_r, enriched_prices, rf_eval)
    scenario_res = compute_scenario_stress(o_r, enriched_prices)

    return AnalyzeResponse(
        start_date=full_dates[0].strftime("%Y-%m-%d"),
        end_date=full_dates[-1].strftime("%Y-%m-%d"),
        portfolio_name=request.portfolio.name,
        original_metrics=orig_m,
        correlation=corr_analysis,
        best_additions=best_additions,
        swr=swr,
        simplified_options=simplified,
        asset_location=asset_loc,
        factor_exposure=factor_exp,
        scenarios=scenario_res,
        warnings=all_warnings,
    )


def run_portfolio_wizard(
    request: WizardRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> WizardResponse:
    """Map plain-English horizon, crash tolerance, goal, and simplicity into 3 tailored portfolios."""
    all_warnings = list(warnings or [])
    tickers = list(prices_df.columns)
    daily_rets = prices_df.pct_change().dropna()
    rf_aligned = rf_series.reindex(daily_rets.index).ffill().bfill().fillna(0.0)
    cpi_used = (
        cpi_series.reindex(prices_df.index).ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )

    has_stocks = any(
        UNIVERSE_BY_TICKER.get(t) is not None and UNIVERSE_BY_TICKER[t].instrument_type == "stock"
        for t in tickers
    )
    opt_rets = _apply_stock_return_shrinkage(daily_rets, intensity=0.50) if has_stocks else daily_rets

    goal_to_obj: dict[str, OptimizationObjective] = {
        "growth": "max_sharpe" if request.horizon_years < 10 else "max_cagr",
        "balanced": "max_sortino",
        "income": "min_volatility",
        "preservation": "min_drawdown",
        "all_regime": "all_regime",
    }
    mapped_obj: OptimizationObjective = goal_to_obj.get(request.goal, "max_sortino")
    vol_cap = min(0.28, max(0.05, request.max_crash_loss * 0.65))
    if request.horizon_years <= 5:
        vol_cap = min(vol_cap, 0.11)

    max_holdings = 3 if request.simplicity == "simple_3" else (6 if request.simplicity == "diversified_6" else 12)
    max_single_w = 0.55 if max_holdings <= 3 else (0.40 if max_holdings <= 6 else 0.35)

    upper_bounds, stock_cons = _build_stock_constraints_and_bounds(
        tickers=tickers,
        universe_mode="core_satellite" if request.include_stocks else "etfs_only",
        max_single_weight=max_single_w,
        max_single_stock_weight=0.15,
        max_sector_weight=0.30,
        allow_leverage=False,
        max_leverage=1.0,
    )

    tier_specs: list[tuple[str, str, str, OptimizationObjective, float | None, float | None, bool, int]] = [
        (
            "wiz-safety",
            "Safety-First",
            "Defensive Alternative",
            "min_drawdown",
            min(vol_cap * 0.8, 0.12),
            max(0.08, request.max_crash_loss * 0.75),
            False,
            11,
        ),
        (
            "wiz-match",
            "Best Match",
            "Best Personal Match",
            mapped_obj,
            vol_cap,
            request.max_crash_loss,
            True,
            42,
        ),
        (
            "wiz-growth",
            "Growth Tilt",
            "Higher-Growth Option",
            "max_sharpe" if mapped_obj == "max_cagr" else "max_cagr",
            min(0.30, vol_cap * 1.35),
            min(0.65, request.max_crash_loss * 1.35),
            False,
            73,
        ),
    ]

    recs: list[WizardRecommendation] = []
    for rid, tier, title, obj, v_cap, dd_cap, is_best, seed in tier_specs:
        w, _, _ = solve_optimal_weights(
            daily_returns=opt_rets,
            rf_daily=rf_aligned,
            objective=obj,
            max_single_weight=max_single_w,
            allow_leverage=False,
            max_volatility=v_cap,
            max_drawdown=dd_cap,
            extra_constraints=stock_cons if stock_cons else None,
            per_asset_upper_bounds=upper_bounds if has_stocks else None,
            seed=seed,
        )
        holdings = _prune_and_normalize(w, tickers, allow_leverage=False, min_abs=0.02)
        if len(holdings) > max_holdings:
            holdings = holdings[:max_holdings]
            s_w = sum(h.weight for h in holdings)
            if s_w > 1e-8:
                holdings = [Holding(ticker=h.ticker, weight=round(h.weight / s_w, 4)) for h in holdings]

        p_eval = PortfolioInput(id=rid, name=title, holdings=holdings, rebalance_frequency="annual")
        w_s, twr_s, contrib = simulate_portfolio(
            portfolio=p_eval,
            prices_df=prices_df,
            rf_daily=rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0),
            initial_amount=request.investment_amount,
            cpi_series=cpi_used,
        )
        rf_eval = rf_series.reindex(twr_s.index).ffill().bfill().fillna(0.0)
        if cpi_used is not None:
            cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
            rf_eval = ((1.0 + rf_eval) / cpi_ratio) - 1.0
            rf_eval.iloc[0] = 0.0
        m = compute_metrics(
            twr_daily_returns=twr_s.iloc[1:] if len(twr_s) > 1 else twr_s,
            rf_daily=rf_eval,
            wealth_series=w_s,
            initial_amount=request.investment_amount,
            total_contributions=contrib,
        )
        twr_index = (1.0 + twr_s).cumprod()
        top_dds = compute_top_drawdowns(twr_index, top_n=1)
        worst_dd = abs(m.max_drawdown)
        worst_loss = float(request.investment_amount) * worst_dd
        worst_trough = float(request.investment_amount) - worst_loss
        worst_label = f"{top_dds[0].start_date} → {top_dds[0].trough_date}" if top_dds else None

        reason = (
            f"Targets {obj.replace('_', ' ')} with max {max_holdings} holding(s) "
            f"for a {request.horizon_years}Y horizon and ~{round(dd_cap * 100)}% crash cap."
        )
        recs.append(
            WizardRecommendation(
                id=rid,
                tier=tier,
                name=title,
                fit_reason=reason,
                holdings=holdings,
                metrics=m,
                worst_dollar_loss=round(worst_loss, 2),
                worst_dollar_trough=round(worst_trough, 2),
                worst_period_label=worst_label,
                is_best_match=is_best,
            )
        )

    mapped_summary = (
        f"Mapped {request.horizon_years}Y horizon + {int(round(request.max_crash_loss * 100))}% crash limit "
        f"+ {request.goal.replace('_', ' ')} goal → {mapped_obj.replace('_', ' ').title()} "
        f"(vol cap ~{int(round(vol_cap * 100))}%, up to {max_holdings} holdings)."
    )
    disclaimer = STOCK_OPTIMIZATION_DISCLAIMER if (request.include_stocks or has_stocks) else None

    return WizardResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        investment_amount=float(request.investment_amount),
        mapped_objective=mapped_obj,
        mapped_summary=mapped_summary,
        stock_disclaimer=disclaimer,
        recommendations=recs,
        warnings=all_warnings,
    )
