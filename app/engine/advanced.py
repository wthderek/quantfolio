from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import TRADING_DAYS_PER_YEAR
from app.data.universe import STOCK_OPTIMIZATION_DISCLAIMER, UNIVERSE_BY_TICKER
from app.engine.backtester import materialize_synthetic_tickers, simulate_portfolio
from app.engine.metrics import compute_metrics
from app.engine.optimizer import (
    OBJECTIVE_LABELS,
    _apply_stock_return_shrinkage,
    _build_stock_constraints_and_bounds,
    _enforce_max_holdings,
    _estimate_expense_ratio,
    _prescreen_universe,
    _prune_and_normalize,
    solve_optimal_weights,
)
from app.engine.tax_yield import estimate_portfolio_yield
from app.models.schemas import (
    GoalCandidate,
    GoalOptimizeRequest,
    GoalOptimizeResponse,
    Holding,
    OptimizationObjective,
    PortfolioInput,
    WalkForwardFold,
    WalkForwardRequest,
    WalkForwardResponse,
)


def _simulate_drifted_slice(rets_arr: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Simulate daily portfolio returns with drifting buy-and-hold weights within one OOS fold."""
    w = np.maximum(weights, 0.0)
    s = float(np.sum(w))
    if s <= 1e-8:
        w = np.ones(rets_arr.shape[1], dtype=float) / rets_arr.shape[1]
    else:
        w = w / s
    pos = w.copy()
    out = np.zeros(rets_arr.shape[0], dtype=float)
    for i in range(rets_arr.shape[0]):
        prev = float(np.sum(pos))
        if prev <= 1e-12:
            out[i] = 0.0
            continue
        pos = pos * (1.0 + rets_arr[i])
        curr = float(np.sum(pos))
        out[i] = (curr / prev) - 1.0
    return out


def _sample_indices(n: int, max_points: int = 800) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    keep = sorted(set(idx.tolist()) | {0, n - 1})
    return np.array(keep, dtype=int)


def run_walk_forward(
    request: WalkForwardRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> WalkForwardResponse:
    """
    Rolling walk-forward out-of-sample validator: repeatedly fits `request.objective`
    on a trailing training window, holds strictly out-of-sample for the next step,
    and stitches all OOS windows together against Equal-Weight and 60/40 baselines.
    """
    all_warnings = list(warnings or [])
    rets_df = prices_df.pct_change().dropna()
    tickers = list(rets_df.columns)
    n_days = len(rets_df)
    if n_days < 320 or len(tickers) < 2:
        raise ValueError("Need at least ~1.5 years of overlapping history and 2+ assets for walk-forward validation.")

    rf_aligned = rf_series.reindex(rets_df.index).ffill().bfill().fillna(0.0)
    cpi_used = (
        cpi_series.reindex(rets_df.index).interpolate(method="time").ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )

    step_days = max(42, int(round(request.test_months * 21)))
    train_days = int(request.train_years * TRADING_DAYS_PER_YEAR)
    if train_days + step_days > n_days:
        adj_train = max(252, n_days - step_days - 20)
        all_warnings.append(
            f"History ({n_days}d) shorter than {request.train_years}Y train + {request.test_months}M test; "
            f"auto-adjusted training window to {adj_train / TRADING_DAYS_PER_YEAR:.1f}Y."
        )
        train_days = adj_train

    eq_w = np.ones(len(tickers), dtype=float) / len(tickers)

    # Identify 60/40 benchmark tickers inside universe
    eq_pick = next((t for t in ("SPYSIM", "VTI", "SPY", "VTISIM") if t in tickers), tickers[0])
    bd_pick = next((t for t in ("IEFSIM", "BNDSIM", "IEF", "BND", "TLTSIM", "TLT") if t in tickers and t != eq_pick), tickers[min(1, len(tickers) - 1)])
    b6040_w = np.zeros(len(tickers), dtype=float)
    b6040_w[tickers.index(eq_pick)] = 0.60
    b6040_w[tickers.index(bd_pick)] += 0.40

    rets_np = rets_df.to_numpy(dtype=float)
    dates = rets_df.index

    wf_r_parts: list[np.ndarray] = []
    eq_r_parts: list[np.ndarray] = []
    b60_r_parts: list[np.ndarray] = []
    oos_dates_parts: list[pd.DatetimeIndex] = []
    folds: list[WalkForwardFold] = []
    latest_holdings: list[Holding] = []

    fold_num = 0
    cursor = train_days
    while cursor < n_days:
        test_end = min(n_days, cursor + step_days)
        if test_end - cursor < 10:
            break
        fold_num += 1
        train_start_idx = max(0, cursor - train_days)
        train_rets = rets_df.iloc[train_start_idx:cursor]
        train_rf = rf_aligned.iloc[train_start_idx:cursor]

        w_opt, _, _ = solve_optimal_weights(
            daily_returns=train_rets,
            rf_daily=train_rf,
            objective=request.objective,
            max_single_weight=request.max_single_weight,
            allow_leverage=False,
            margin_spread=request.margin_spread,
            seed=42 + fold_num,
            n_random_starts=1,
        )
        fold_holdings = _prune_and_normalize(w_opt, tickers, allow_leverage=False, min_abs=0.01)
        latest_holdings = fold_holdings

        test_slice_np = rets_np[cursor:test_end]
        wf_slice = _simulate_drifted_slice(test_slice_np, w_opt)
        eq_slice = _simulate_drifted_slice(test_slice_np, eq_w)
        b60_slice = _simulate_drifted_slice(test_slice_np, b6040_w)

        wf_r_parts.append(wf_slice)
        eq_r_parts.append(eq_slice)
        b60_r_parts.append(b60_slice)
        oos_dates_parts.append(dates[cursor:test_end])

        folds.append(
            WalkForwardFold(
                fold=fold_num,
                train_start=dates[train_start_idx].strftime("%Y-%m-%d"),
                train_end=dates[cursor - 1].strftime("%Y-%m-%d"),
                test_start=dates[cursor].strftime("%Y-%m-%d"),
                test_end=dates[test_end - 1].strftime("%Y-%m-%d"),
                wf_return=round(float(np.prod(1.0 + wf_slice) - 1.0), 5),
                eq_return=round(float(np.prod(1.0 + eq_slice) - 1.0), 5),
                top_holdings=fold_holdings[:4],
            )
        )
        cursor = test_end

    if not oos_dates_parts:
        raise ValueError("Not enough history to build out-of-sample walk-forward folds.")

    oos_idx = oos_dates_parts[0]
    for part in oos_dates_parts[1:]:
        oos_idx = oos_idx.append(part)

    wf_r_s = pd.Series(np.concatenate(wf_r_parts), index=oos_idx, dtype=float)
    eq_r_s = pd.Series(np.concatenate(eq_r_parts), index=oos_idx, dtype=float)
    b60_r_s = pd.Series(np.concatenate(b60_r_parts), index=oos_idx, dtype=float)
    rf_oos = rf_aligned.reindex(oos_idx).ffill().bfill().fillna(0.0)

    if cpi_used is not None:
        cpi_al = cpi_used.reindex(oos_idx).ffill().bfill()
        cpi_ratio = (cpi_al / cpi_al.shift(1)).fillna(1.0)
        wf_r_s = ((1.0 + wf_r_s) / cpi_ratio) - 1.0
        eq_r_s = ((1.0 + eq_r_s) / cpi_ratio) - 1.0
        b60_r_s = ((1.0 + b60_r_s) / cpi_ratio) - 1.0
        rf_oos = ((1.0 + rf_oos) / cpi_ratio) - 1.0

    wf_curve = 10000.0 * (1.0 + wf_r_s).cumprod()
    eq_curve = 10000.0 * (1.0 + eq_r_s).cumprod()
    b60_curve = 10000.0 * (1.0 + b60_r_s).cumprod()

    wf_m = compute_metrics(wf_r_s, rf_oos, benchmark_daily_returns=b60_r_s, wealth_series=wf_curve, initial_amount=10000.0)
    eq_m = compute_metrics(eq_r_s, rf_oos, benchmark_daily_returns=b60_r_s, wealth_series=eq_curve, initial_amount=10000.0)
    b60_m = compute_metrics(b60_r_s, rf_oos, wealth_series=b60_curve, initial_amount=10000.0)

    s_idx = _sample_indices(len(oos_idx), max_points=800)
    return WalkForwardResponse(
        start_date=oos_idx[0].strftime("%Y-%m-%d"),
        end_date=oos_idx[-1].strftime("%Y-%m-%d"),
        objective_label=OBJECTIVE_LABELS.get(request.objective, request.objective),
        folds_count=len(folds),
        dates=[oos_idx[i].strftime("%Y-%m-%d") for i in s_idx],
        wf_growth_10k=[round(float(wf_curve.iloc[i]), 2) for i in s_idx],
        eq_growth_10k=[round(float(eq_curve.iloc[i]), 2) for i in s_idx],
        bench_60_40_growth_10k=[round(float(b60_curve.iloc[i]), 2) for i in s_idx],
        wf_metrics=wf_m,
        eq_metrics=eq_m,
        bench_60_40_metrics=b60_m,
        latest_holdings=latest_holdings,
        folds=folds,
        warnings=all_warnings,
    )


def _mc_terminal_stats(
    twr_daily: pd.Series,
    initial_amount: float,
    periodic_cashflow: float,
    cashflow_frequency: str,
    horizon_years: int,
    target_amount: float,
    num_simulations: int,
    seed: int,
) -> tuple[float, float, float, float, float]:
    """Fast circular block-bootstrap Monte Carlo returning (hit_prob, surv_prob, p10, p50, p90)."""
    ret_arr = np.clip(np.nan_to_num(twr_daily.to_numpy(dtype=float), nan=0.0), -0.9999, 5.0)
    n_hist = len(ret_arr)
    block_size = min(21, max(5, n_hist))
    n_months = int(horizon_years) * 12

    log_rets = np.log1p(ret_arr)
    wrapped = np.concatenate([log_rets, log_rets[: block_size - 1]])
    csum = np.concatenate([[0.0], np.cumsum(wrapped)])
    block_log_pool = csum[block_size : block_size + n_hist] - csum[:n_hist]
    scale = 21.0 / float(block_size)

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_hist, size=(num_simulations, n_months))
    sim_mult = np.exp(block_log_pool[starts] * scale)

    balances = np.full(num_simulations, float(initial_amount), dtype=float)
    flow = float(periodic_cashflow)
    is_monthly = cashflow_frequency == "monthly"
    is_annual = cashflow_frequency == "annual"

    for m in range(1, n_months + 1):
        if flow != 0.0 and (is_monthly or (is_annual and (m - 1) % 12 == 0)):
            alive = balances > 0.0
            balances = np.where(alive, np.maximum(balances + flow, 0.0), 0.0)
        balances = balances * sim_mult[:, m - 1]
        balances = np.where(balances <= 1e-6, 0.0, balances)

    hit_prob = float(np.mean(balances >= float(target_amount)))
    surv_prob = float(np.mean(balances > 0.0))
    p10, p50, p90 = np.percentile(balances, [10, 50, 90])
    return hit_prob, surv_prob, float(p10), float(p50), float(p90)


def run_goal_optimizer(
    request: GoalOptimizeRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
    universe_tickers: list[str] | None = None,
) -> GoalOptimizeResponse:
    """
    Scan the Efficient Frontier with circular block-bootstrap Monte Carlo to pick
    the lowest-volatility portfolio that meets the user's wealth target probability.
    Supports universe/stock guardrails, max holdings, leverage, current portfolio
    comparison, and actionable Gap Solver when the target is a stretch.
    """
    all_warnings = list(warnings or [])
    full_dates = prices_df.index
    rf_full = rf_series.reindex(full_dates).ffill().bfill().fillna(0.0)

    # Materialize any synthetic '?L=' tickers present in current_portfolio
    synth_syms: list[str] = []
    if request.current_portfolio:
        synth_syms.extend(h.ticker for h in request.current_portfolio.holdings)
    enriched_prices = (
        materialize_synthetic_tickers(synth_syms, prices_df, rf_full)
        if synth_syms
        else prices_df
    )

    if universe_tickers:
        opt_cols = [t for t in dict.fromkeys(universe_tickers) if t in enriched_prices.columns]
    else:
        opt_cols = list(prices_df.columns)
    if len(opt_cols) < 2:
        raise ValueError("Need at least 2 eligible assets for goal optimization.")

    full_opt_rets = enriched_prices[opt_cols].pct_change().dropna()
    if len(full_opt_rets) < 60:
        raise ValueError("Need at least 60 overlapping trading days for goal optimization.")

    rf_aligned = rf_series.reindex(full_opt_rets.index).ffill().bfill().fillna(0.0)
    daily_rets = _prescreen_universe(full_opt_rets, rf_aligned, "max_sortino", max_assets=18)
    tickers = list(daily_rets.columns)

    has_stocks = any(
        UNIVERSE_BY_TICKER.get(t) is not None and UNIVERSE_BY_TICKER[t].instrument_type == "stock"
        for t in tickers
    )
    opt_rets = _apply_stock_return_shrinkage(daily_rets, intensity=0.50) if has_stocks else daily_rets
    ub_opt, stock_cons = _build_stock_constraints_and_bounds(
        tickers=tickers,
        universe_mode="core_satellite" if (request.universe_mode == "core_satellite") else ("stocks_only" if request.universe_mode == "stocks_only" else "etfs_only"),
        max_single_weight=request.max_single_weight,
        max_single_stock_weight=0.15,
        max_sector_weight=0.30,
        allow_leverage=request.allow_leverage,
        max_leverage=request.max_leverage,
    )

    cpi_used = (
        cpi_series.reindex(full_dates).interpolate(method="time").ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )
    rf_eval = rf_full.copy()
    if cpi_used is not None:
        cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_eval) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0

    specs: list[tuple[str, str, OptimizationObjective, float | None]] = [
        ("goal-min-vol", "Min Volatility", "min_volatility", None),
        ("goal-min-cvar", "Min CVaR (5% Tail)", "min_cvar", None),
        ("goal-v8", "Defensive (8% Vol)", "max_sortino", 0.08),
        ("goal-v11", "Moderate (11% Vol)", "max_sortino", 0.11),
        ("goal-rp", "Risk Parity (ERC)", "risk_parity", None),
        ("goal-hrp", "HRP Resilient", "hrp", None),
        ("goal-v14", "Balanced (14% Vol)", "max_sortino", 0.14),
        ("goal-sharpe", "Max Sharpe", "max_sharpe", None),
        ("goal-v18", "Growth (18% Vol)", "max_cagr", 0.18),
        ("goal-cagr", "Max Growth", "max_cagr", None),
    ]

    candidates: list[GoalCandidate] = []
    twr_by_id: dict[str, pd.Series] = {}
    seen_sigs: set[tuple[float, float]] = set()
    base_seed = int(request.seed) if request.seed is not None else 42

    for idx, (cid, name, obj, vol_cap) in enumerate(specs):
        use_lev = False if obj in ("hrp", "risk_parity") else request.allow_leverage
        w, _, _ = solve_optimal_weights(
            daily_returns=opt_rets,
            rf_daily=rf_aligned,
            objective=obj,
            max_single_weight=request.max_single_weight,
            allow_leverage=use_lev,
            max_leverage=request.max_leverage,
            max_volatility=vol_cap,
            max_drawdown=request.max_drawdown,
            min_yield=request.min_yield,
            extra_constraints=stock_cons if (has_stocks and obj not in ("hrp", "risk_parity")) else None,
            per_asset_upper_bounds=ub_opt if (has_stocks and obj not in ("hrp", "risk_parity")) else None,
            seed=base_seed + idx,
            n_random_starts=2,
        )
        holdings = _enforce_max_holdings(
            _prune_and_normalize(w, tickers, allow_leverage=use_lev, min_abs=0.015),
            request.max_holdings,
            allow_leverage=use_lev,
        )
        p_eval = PortfolioInput(id=cid, name=name, holdings=holdings, rebalance_frequency="annual")
        w_s, twr_s, contrib = simulate_portfolio(
            portfolio=p_eval,
            prices_df=enriched_prices,
            rf_daily=rf_full,
            initial_amount=10000.0,
            cpi_series=cpi_used,
        )
        twr_eval = twr_s.iloc[1:] if len(twr_s) > 1 else twr_s
        m = compute_metrics(twr_eval, rf_eval, wealth_series=w_s, initial_amount=10000.0, total_contributions=contrib)

        sig = (round(m.volatility, 3), round(m.cagr, 3))
        if sig in seen_sigs and len(candidates) >= 5:
            continue
        seen_sigs.add(sig)

        hit_p, surv_p, p10, p50, p90 = _mc_terminal_stats(
            twr_daily=twr_eval,
            initial_amount=request.initial_amount,
            periodic_cashflow=request.periodic_cashflow,
            cashflow_frequency=request.cashflow_frequency,
            horizon_years=request.horizon_years,
            target_amount=request.target_amount,
            num_simulations=request.num_simulations,
            seed=base_seed + idx * 17,
        )
        twr_by_id[cid] = twr_eval
        candidates.append(
            GoalCandidate(
                id=cid,
                name=name,
                label=name,
                holdings=holdings,
                metrics=m,
                est_yield=round(estimate_portfolio_yield(holdings), 4),
                est_expense_ratio=round(_estimate_expense_ratio(holdings), 5),
                hit_probability=round(hit_p, 4),
                survival_probability=round(surv_p, 4),
                median_final_balance=round(p50, 2),
                p10_final_balance=round(p10, 2),
                p90_final_balance=round(p90, 2),
                meets_target=hit_p >= request.target_probability,
                is_recommended=False,
            )
        )

    # Optional Current Portfolio Comparison on exact same Monte Carlo settings
    current_candidate: GoalCandidate | None = None
    if request.current_portfolio is not None:
        cp = request.current_portfolio
        c_valid = all(h.ticker.upper().strip() in enriched_prices.columns for h in cp.holdings)
        if c_valid:
            cw_s, ctwr_s, c_contrib = simulate_portfolio(
                portfolio=cp,
                prices_df=enriched_prices,
                rf_daily=rf_full,
                initial_amount=10000.0,
                cpi_series=cpi_used,
            )
            ctwr_eval = ctwr_s.iloc[1:] if len(ctwr_s) > 1 else ctwr_s
            cm = compute_metrics(ctwr_eval, rf_eval, wealth_series=cw_s, initial_amount=10000.0, total_contributions=c_contrib)
            ch, cs, cp10, cp50, cp90 = _mc_terminal_stats(
                twr_daily=ctwr_eval,
                initial_amount=request.initial_amount,
                periodic_cashflow=request.periodic_cashflow,
                cashflow_frequency=request.cashflow_frequency,
                horizon_years=request.horizon_years,
                target_amount=request.target_amount,
                num_simulations=request.num_simulations,
                seed=base_seed + 999,
            )
            current_candidate = GoalCandidate(
                id="goal-current",
                name=f"Current: {cp.name}",
                label=f"Current: {cp.name}",
                holdings=cp.holdings,
                metrics=cm,
                est_yield=round(estimate_portfolio_yield(cp.holdings), 4),
                est_expense_ratio=round(_estimate_expense_ratio(cp.holdings), 5),
                hit_probability=round(ch, 4),
                survival_probability=round(cs, 4),
                median_final_balance=round(cp50, 2),
                p10_final_balance=round(cp10, 2),
                p90_final_balance=round(cp90, 2),
                meets_target=ch >= request.target_probability,
                is_recommended=False,
            )

    candidates.sort(key=lambda c: c.metrics.volatility)
    qualifying = [c for c in candidates if c.meets_target]
    est_req_cf: float | None = None
    est_req_yrs: int | None = None

    if qualifying:
        best = min(qualifying, key=lambda c: (c.metrics.volatility, -c.hit_probability))
        achievable = True
        note = (
            f"Found a low-risk match! '{best.name}' ({best.metrics.volatility*100:.1f}% vol, "
            f"{best.metrics.max_drawdown*100:.1f}% max DD) reaches ${request.target_amount:,.0f} in "
            f"{best.hit_probability*100:.1f}% of simulated {request.horizon_years}Y paths "
            f"(target ≥ {request.target_probability*100:.0f}%)."
        )
    else:
        best = max(candidates, key=lambda c: c.hit_probability)
        achievable = False
        best_twr = twr_by_id.get(best.id)
        if best_twr is not None:
            # Gap Solver 1: Required periodic contribution at current horizon
            base_cf = max(0.0, float(request.periodic_cashflow))
            per_yr = 12.0 if request.cashflow_frequency == "monthly" else 1.0
            lo_cf = base_cf
            hi_cf = max(base_cf * 5.0 + 1000.0, (request.target_amount / max(1.0, request.horizon_years * per_yr)) * 2.0)
            hi_hit, *_ = _mc_terminal_stats(best_twr, request.initial_amount, hi_cf, request.cashflow_frequency, request.horizon_years, request.target_amount, min(600, request.num_simulations), base_seed + 501)
            if hi_hit >= request.target_probability:
                for _ in range(10):
                    mid_cf = 0.5 * (lo_cf + hi_cf)
                    mh, *_ = _mc_terminal_stats(best_twr, request.initial_amount, mid_cf, request.cashflow_frequency, request.horizon_years, request.target_amount, min(600, request.num_simulations), base_seed + 501)
                    if mh >= request.target_probability:
                        hi_cf = mid_cf
                    else:
                        lo_cf = mid_cf
                est_req_cf = round(hi_cf, 0)

            # Gap Solver 2: Required horizon years at current contribution
            for extra_y in range(1, min(51 - request.horizon_years, 26)):
                try_y = request.horizon_years + extra_y
                yh, *_ = _mc_terminal_stats(best_twr, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, try_y, request.target_amount, min(600, request.num_simulations), base_seed + 502)
                if yh >= request.target_probability:
                    est_req_yrs = try_y
                    break

        gap_parts: list[str] = []
        if est_req_cf is not None:
            gap_parts.append(f"~${est_req_cf:,.0f}/{request.cashflow_frequency}")
        if est_req_yrs is not None:
            gap_parts.append(f"~{est_req_yrs} years")
        gap_txt = f" To hit ≥ {request.target_probability*100:.0f}%, try {' OR '.join(gap_parts)}." if gap_parts else " Try raising contributions or extending the horizon."
        note = (
            f"No tested portfolio hit ≥ {request.target_probability*100:.0f}% probability within "
            f"{request.horizon_years}Y. Highest probability is '{best.name}' at "
            f"{best.hit_probability*100:.1f}% (median ${best.median_final_balance:,.0f}).{gap_txt}"
        )

    updated_candidates: list[GoalCandidate] = []
    recommended: GoalCandidate | None = None
    for c in candidates:
        if c.id == best.id:
            rec_c = c.model_copy(update={"is_recommended": True})
            updated_candidates.append(rec_c)
            recommended = rec_c
        else:
            updated_candidates.append(c)

    disclaimer = STOCK_OPTIMIZATION_DISCLAIMER if (request.universe_mode in ("core_satellite", "stocks_only") or has_stocks) else None

    return GoalOptimizeResponse(
        start_date=full_dates[0].strftime("%Y-%m-%d"),
        end_date=full_dates[-1].strftime("%Y-%m-%d"),
        target_amount=float(request.target_amount),
        horizon_years=int(request.horizon_years),
        target_probability=float(request.target_probability),
        inflation_adjusted=bool(cpi_used is not None),
        goal_achievable=achievable,
        summary_note=note,
        recommended=recommended or updated_candidates[0],
        current_candidate=current_candidate,
        est_required_cashflow=est_req_cf,
        est_required_horizon_years=est_req_yrs,
        stock_disclaimer=disclaimer,
        candidates=updated_candidates,
        warnings=all_warnings,
    )
