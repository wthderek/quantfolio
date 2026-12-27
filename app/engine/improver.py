from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.universe import STOCK_OPTIMIZATION_DISCLAIMER, UNIVERSE_BY_TICKER
from app.engine.backtester import simulate_portfolio
from app.engine.metrics import compute_annual_returns, compute_metrics, compute_rolling_metrics
from app.engine.optimizer import (
    _apply_stock_return_shrinkage,
    _build_stock_constraints_and_bounds,
    _prune_and_normalize,
    compute_efficient_frontier,
    evaluate_holdings_exact,
    solve_optimal_weights,
)
from app.models.schemas import (
    FeeSwapSuggestion,
    FrontierPoint,
    Holding,
    ImprovedPortfolioOption,
    ImproveRequest,
    ImproveResponse,
    MetricDeltas,
    PortfolioBacktestResult,
    PortfolioMetrics,
)

FEE_SWAP_MAP: dict[str, str] = {
    "SPY": "SPYM",
    "QQQ": "QQQM",
    "EEM": "VWO",
    "EFA": "VEA",
    "GLD": "GLDM",
    "IWM": "SCHA",
    "IYR": "SCHH",
    "HYG": "USHY",
    "MDY": "IJH",
    "DBC": "PDBC",
    "ACWI": "VT",
    "IWD": "VTV",
    "IWF": "VUG",
    "TLT": "VGLT",
    "IEF": "VGIT",
    "SHY": "VGSH",
    "BIL": "SGOV",
}

_CRISIS_HEDGE_CANDIDATES: tuple[str, ...] = (
    "DBMF", "KMLM", "CTA", "BTAL", "TAIL",
    "GLDSIM", "GLD", "TLTSIM", "TLT", "SHYSIM", "SHY", "XLUSIM", "XLU",
)


def detect_fee_swaps(holdings: list[Holding]) -> list[FeeSwapSuggestion]:
    swaps: list[FeeSwapSuggestion] = []
    seen: set[str] = set()
    for h in holdings:
        t = h.ticker.upper().strip().split("?")[0]
        if t in seen or t not in FEE_SWAP_MAP:
            continue
        cheaper = FEE_SWAP_MAP[t]
        m_cur = UNIVERSE_BY_TICKER.get(t)
        m_new = UNIVERSE_BY_TICKER.get(cheaper)
        if not m_cur or not m_new or m_new.expense_ratio >= m_cur.expense_ratio:
            continue
        seen.add(t)
        bps = (m_cur.expense_ratio - m_new.expense_ratio) * 10000.0
        swaps.append(
            FeeSwapSuggestion(
                current_ticker=t,
                cheaper_ticker=cheaper,
                current_er=m_cur.expense_ratio,
                cheaper_er=m_new.expense_ratio,
                annual_savings_bps=round(bps, 1),
                note=f"Swap {t} ({m_cur.expense_ratio*100:.2f}%) → {cheaper} ({m_new.expense_ratio*100:.2f}%) to save ~{bps:.0f} bps/yr.",
            )
        )
    return swaps


def _calc_deltas(orig: PortfolioMetrics, upd: PortfolioMetrics) -> MetricDeltas:
    return MetricDeltas(
        cagr_delta=round(upd.cagr - orig.cagr, 5),
        volatility_delta=round(upd.volatility - orig.volatility, 5),
        sharpe_delta=round(upd.sharpe - orig.sharpe, 4),
        sortino_delta=round(upd.sortino - orig.sortino, 4),
        # Positive max_drawdown_delta means shallower drawdown (e.g. -0.20 - (-0.30) = +0.10 improvement)
        max_drawdown_delta=round(upd.max_drawdown - orig.max_drawdown, 5),
    )


def _select_diversifiers(
    orig_twr: pd.Series,
    candidate_prices: pd.DataFrame,
    existing_tickers: set[str],
    rf_daily: pd.Series,
    max_picks: int = 3,
) -> list[str]:
    """Rank curated ETFs not in portfolio by low correlation and standalone risk-adjusted strength."""
    cand_cols = [c for c in candidate_prices.columns if c not in existing_tickers]
    if not cand_cols:
        return []

    cand_rets = candidate_prices[cand_cols].pct_change().dropna()
    common_idx = cand_rets.index.intersection(orig_twr.index)
    if len(common_idx) < 20:
        return cand_cols[:max_picks]

    o_r = orig_twr.loc[common_idx]
    rf_r = rf_daily.reindex(common_idx).ffill().bfill().fillna(0.0)

    scored: list[tuple[float, str, str]] = []
    for t in cand_cols:
        r = cand_rets.loc[common_idx, t]
        corr = float(r.corr(o_r))
        if np.isnan(corr):
            corr = 0.5
        excess = r - rf_r
        downside = np.minimum(excess.to_numpy(), 0.0)
        down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
        sortino = float(excess.mean() * 252.0) / max(down_dev, 1e-6)
        # Favor low/negative correlation + decent Sortino (avoid dead-weight assets)
        score = (1.0 - corr) * 0.65 + np.clip(sortino, -0.5, 2.5) * 0.35
        asset_meta = UNIVERSE_BY_TICKER.get(t)
        asset_class = asset_meta.asset_class if asset_meta else f"other-{t}"
        scored.append((score, t, asset_class))

    scored.sort(key=lambda x: x[0], reverse=True)

    # First pass: pick highest-scoring from distinct asset classes
    picked: list[str] = []
    used_classes: set[str] = set()
    for _, t, ac in scored:
        if ac not in used_classes:
            picked.append(t)
            used_classes.add(ac)
        if len(picked) >= max_picks:
            break

    # Second pass: fill remaining slots if needed
    if len(picked) < max_picks:
        for _, t, _ in scored:
            if t not in picked:
                picked.append(t)
            if len(picked) >= max_picks:
                break

    return picked


def _build_option(
    option_id: str,
    mode: str,
    name: str,
    summary: str,
    holdings: list[Holding],
    added_tickers: list[str],
    request: ImproveRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_used: pd.Series | None,
    orig_metrics: PortfolioMetrics,
) -> ImprovedPortfolioOption:
    upd_metrics = evaluate_holdings_exact(
        option_id,
        name,
        holdings,
        prices_df,
        rf_series,
        rebalance_frequency=request.portfolio.rebalance_frequency,
        rebalance_band=request.portfolio.rebalance_band,
        margin_spread=request.margin_spread,
        cpi_series=cpi_used,
    )
    deltas = _calc_deltas(orig_metrics, upd_metrics)

    return ImprovedPortfolioOption(
        id=option_id,
        mode=mode,  # type: ignore[arg-type]
        name=name,
        summary=summary,
        added_tickers=added_tickers,
        holdings=holdings,
        metrics=upd_metrics,
        deltas=deltas,
        validation=None,
    )


def improve_portfolio(
    request: ImproveRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> ImproveResponse:
    """
    Generate 4 side-by-side portfolio upgrades:
      1. Re-weight Only (same exact holdings, regularized optimization)
      2. Diversify Core (keep >=60% in original tickers + up to 3 low-corr ETFs)
      3. Frontier Upgrade (full curated universe at <= original volatility)
      4. Crisis-Hedge Overlay (keep >=75% core + tail-risk hedge via Min CVaR)
    """
    all_warnings = list(warnings or [])
    orig_tickers = list(dict.fromkeys([h.ticker.upper() for h in request.portfolio.holdings]))
    orig_set = set(orig_tickers)
    cpi_used = cpi_series.reindex(prices_df.index).ffill().bfill() if (request.inflation_adjusted and cpi_series is not None) else None
    rf_aligned = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)

    # Evaluate original portfolio on full period
    orig_w_s, orig_twr_s, orig_contrib = simulate_portfolio(
        portfolio=request.portfolio,
        prices_df=prices_df,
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

    orig_metrics = compute_metrics(
        twr_daily_returns=orig_twr_s.iloc[1:] if len(orig_twr_s) > 1 else orig_twr_s,
        rf_daily=rf_eval,
        wealth_series=orig_w_s,
        initial_amount=10000.0,
        total_contributions=orig_contrib,
    )
    orig_result = PortfolioBacktestResult(
        id=request.portfolio.id,
        name=request.portfolio.name,
        is_benchmark=False,
        holdings=request.portfolio.holdings,
        metrics=orig_metrics,
        balance_series=[],
        growth_10k_series=[],
        drawdown_series=[],
        annual_returns=compute_annual_returns(orig_twr_s.iloc[1:] if len(orig_twr_s) > 1 else orig_twr_s),
        rolling=compute_rolling_metrics(orig_twr_s.iloc[1:] if len(orig_twr_s) > 1 else orig_twr_s, rf_eval),
    )

    vol_cap = None if request.objective == "max_cagr" else max(orig_metrics.volatility * 1.02, 0.04)

    # --- Option 1: Re-weight Only ---
    def _solve_reweight(df_slice: pd.DataFrame) -> list[Holding]:
        sub = df_slice[orig_tickers]
        rets = sub.pct_change().dropna()
        rf_s = rf_series.reindex(rets.index).ffill().bfill().fillna(0.0)
        eff_cap = max(request.max_single_weight, 1.0 / len(orig_tickers) + 0.05) if len(orig_tickers) <= 2 else request.max_single_weight
        w, _, _ = solve_optimal_weights(
            rets,
            rf_s,
            objective=request.objective,
            max_single_weight=min(1.0, eff_cap),
            allow_leverage=request.allow_leverage,
            max_leverage=request.max_leverage,
            max_volatility=vol_cap,
            margin_spread=request.margin_spread,
        )
        return _prune_and_normalize(w, orig_tickers, request.allow_leverage, min_abs=0.005)

    h_reweight = _solve_reweight(prices_df)
    opt_reweight = _build_option(
        option_id=f"{request.portfolio.id}-reweight",
        mode="reweight_only",
        name="1. Re-weight Only",
        summary=(
            f"Optimizes weights across your exact {len(orig_tickers)} ticker(s) "
            f"for {request.objective.replace('_', ' ')} with Ledoit-Wolf shrinkage."
        ),
        holdings=h_reweight,
        added_tickers=[],
        request=request,
        prices_df=prices_df,
        rf_series=rf_series,
        cpi_used=cpi_used,
        orig_metrics=orig_metrics,
    )

    # --- Option 2: Keep Core (>=60%) + Add 1-3 Low-Correlation Diversifiers ---
    full_diversifiers = _select_diversifiers(orig_twr_s, prices_df, orig_set, rf_aligned, max_picks=3)

    def _solve_diversify(df_slice: pd.DataFrame) -> tuple[list[Holding], list[str]]:
        if not full_diversifiers:
            return _solve_reweight(df_slice), []
        divs = full_diversifiers
        comb = orig_tickers + [d for d in divs if d not in orig_set]
        sub = df_slice[comb]
        rets = sub.pct_change().dropna()
        if request.include_stocks:
            rets = _apply_stock_return_shrinkage(rets, intensity=0.50)
        rf_s = rf_series.reindex(rets.index).ffill().bfill().fillna(0.0)
        n_orig = len(orig_tickers)
        core_constraint = [{"type": "ineq", "fun": lambda w, k=n_orig: float(np.sum(w[:k])) - 0.60}]
        ub_d, s_cons_d = _build_stock_constraints_and_bounds(
            tickers=comb,
            universe_mode="core_satellite" if request.include_stocks else "etfs_only",
            max_single_weight=request.max_single_weight,
            max_single_stock_weight=request.max_single_stock_weight,
            max_sector_weight=0.30,
            allow_leverage=request.allow_leverage,
            max_leverage=request.max_leverage,
        )
        has_stock_d = any(UNIVERSE_BY_TICKER.get(t) and UNIVERSE_BY_TICKER[t].instrument_type == "stock" for t in comb)
        w, _, _ = solve_optimal_weights(
            rets,
            rf_s,
            objective=request.objective,
            max_single_weight=request.max_single_weight,
            allow_leverage=request.allow_leverage,
            max_leverage=request.max_leverage,
            max_volatility=vol_cap,
            margin_spread=request.margin_spread,
            extra_constraints=core_constraint + (s_cons_d if has_stock_d else []),
            per_asset_upper_bounds=ub_d if (request.include_stocks and has_stock_d) else None,
        )
        holdings = _prune_and_normalize(w, comb, request.allow_leverage, min_abs=0.01)
        actually_added = [h.ticker for h in holdings if h.ticker not in orig_set]
        return holdings, actually_added

    h_div, added_div = _solve_diversify(prices_df)
    opt_div = _build_option(
        option_id=f"{request.portfolio.id}-diversify",
        mode="diversify_core",
        name="2. Keep Core + Diversify",
        summary=(
            f"Retains ≥60% in your current holdings and adds low-correlation ETF(s): "
            f"{', '.join(added_div) if added_div else 'none needed'}."
        ),
        holdings=h_div,
        added_tickers=added_div,
        request=request,
        prices_df=prices_df,
        rf_series=rf_series,
        cpi_used=cpi_used,
        orig_metrics=orig_metrics,
    )

    # --- Option 3: Full Frontier Upgrade at Same or Lower Volatility ---
    all_universe = list(prices_df.columns)

    def _solve_frontier(df_slice: pd.DataFrame) -> list[Holding]:
        rets = df_slice[all_universe].pct_change().dropna()
        if request.include_stocks:
            rets = _apply_stock_return_shrinkage(rets, intensity=0.50)
        rf_s = rf_series.reindex(rets.index).ffill().bfill().fillna(0.0)
        ub_f, s_cons_f = _build_stock_constraints_and_bounds(
            tickers=all_universe,
            universe_mode="core_satellite" if request.include_stocks else "etfs_only",
            max_single_weight=request.max_single_weight,
            max_single_stock_weight=request.max_single_stock_weight,
            max_sector_weight=0.30,
            allow_leverage=request.allow_leverage,
            max_leverage=request.max_leverage,
        )
        has_stock_f = any(UNIVERSE_BY_TICKER.get(t) and UNIVERSE_BY_TICKER[t].instrument_type == "stock" for t in all_universe)
        w, _, _ = solve_optimal_weights(
            rets,
            rf_s,
            objective=request.objective,
            max_single_weight=request.max_single_weight,
            allow_leverage=request.allow_leverage,
            max_leverage=request.max_leverage,
            max_volatility=vol_cap,
            margin_spread=request.margin_spread,
            extra_constraints=s_cons_f if (request.include_stocks and s_cons_f) else None,
            per_asset_upper_bounds=ub_f if (request.include_stocks and has_stock_f) else None,
        )
        return _prune_and_normalize(w, all_universe, request.allow_leverage, min_abs=0.01)

    h_frontier = _solve_frontier(prices_df)
    added_front = [h.ticker for h in h_frontier if h.ticker not in orig_set]
    opt_frontier = _build_option(
        option_id=f"{request.portfolio.id}-frontier",
        mode="frontier_upgrade",
        name="3. Full Frontier Upgrade",
        summary=(
            f"Unconstrained selection across the curated core ETF universe targeting "
            f"{request.objective.replace('_', ' ')} at ≤ your current volatility."
        ),
        holdings=h_frontier,
        added_tickers=added_front,
        request=request,
        prices_df=prices_df,
        rf_series=rf_series,
        cpi_used=cpi_used,
        orig_metrics=orig_metrics,
    )

    # --- Option 4: Crisis-Hedge Overlay (keep >=75% core + 10-25% tail-risk hedges via Min CVaR) ---
    hedge_pool = [t for t in _CRISIS_HEDGE_CANDIDATES if t in prices_df.columns and t not in orig_set][:6]

    def _solve_crisis_hedge(df_slice: pd.DataFrame) -> tuple[list[Holding], list[str]]:
        if not hedge_pool:
            return _solve_diversify(df_slice)
        comb = orig_tickers + hedge_pool
        rets = df_slice[comb].pct_change().dropna()
        rf_s = rf_series.reindex(rets.index).ffill().bfill().fillna(0.0)
        n_orig = len(orig_tickers)
        cons = [
            {"type": "ineq", "fun": lambda w, k=n_orig: float(np.sum(w[:k])) - 0.75},
            {"type": "ineq", "fun": lambda w, k=n_orig: 0.25 - float(np.sum(w[k:]))},
        ]
        w, _, _ = solve_optimal_weights(
            rets,
            rf_s,
            objective="min_cvar",
            max_single_weight=max(request.max_single_weight, 0.35),
            allow_leverage=False,
            margin_spread=request.margin_spread,
            extra_constraints=cons,
            n_random_starts=2,
        )
        holdings = _prune_and_normalize(w, comb, False, min_abs=0.015)
        added = [h.ticker for h in holdings if h.ticker not in orig_set]
        return holdings, added

    h_crisis, added_crisis = _solve_crisis_hedge(prices_df)
    opt_crisis = _build_option(
        option_id=f"{request.portfolio.id}-crisis",
        mode="crisis_hedge",
        name="4. Crisis-Hedge Overlay",
        summary=(
            f"Retains ≥75% core and adds tail-risk hedge(s) via Min CVaR: "
            f"{', '.join(added_crisis) if added_crisis else 'defensive tilt'}."
        ),
        holdings=h_crisis,
        added_tickers=added_crisis,
        request=request,
        prices_df=prices_df,
        rf_series=rf_series,
        cpi_used=cpi_used,
        orig_metrics=orig_metrics,
    )

    # Efficient Frontier plot data showing Current vs 4 Upgrades
    all_rets = prices_df[all_universe].pct_change().dropna()
    frontier = compute_efficient_frontier(
        daily_returns=all_rets,
        rf_daily=rf_series.reindex(all_rets.index).ffill().bfill().fillna(0.0),
        max_single_weight=request.max_single_weight,
        margin_spread=request.margin_spread,
        n_points=18,
    )
    frontier.append(
        FrontierPoint(
            volatility=round(orig_metrics.volatility, 5),
            cagr=round(orig_metrics.cagr, 5),
            sharpe=round(orig_metrics.sharpe, 4),
            sortino=round(orig_metrics.sortino, 4),
            label=f"Current: {request.portfolio.name}",
            kind="current",
        )
    )
    for opt in (opt_reweight, opt_div, opt_frontier, opt_crisis):
        frontier.append(
            FrontierPoint(
                volatility=round(opt.metrics.volatility, 5),
                cagr=round(opt.metrics.cagr, 5),
                sharpe=round(opt.metrics.sharpe, 4),
                sortino=round(opt.metrics.sortino, 4),
                label=opt.name,
                kind="upgrade",
            )
        )

    return ImproveResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        original=orig_result,
        options=[opt_reweight, opt_div, opt_frontier, opt_crisis],
        frontier=frontier,
        fee_swaps=detect_fee_swaps(request.portfolio.holdings),
        stock_disclaimer=STOCK_OPTIMIZATION_DISCLAIMER if request.include_stocks else None,
        warnings=all_warnings,
    )
