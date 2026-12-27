from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import TRADING_DAYS_PER_YEAR
from app.engine.backtester import materialize_synthetic_tickers, simulate_portfolio, simulate_portfolio_detailed
from app.engine.metrics import compute_metrics
from app.engine.optimizer import OBJECTIVE_LABELS, _prune_and_normalize, solve_optimal_weights
from app.models.schemas import (
    BlendPoint,
    FactorExposureAnalysis,
    FactorLoading,
    HeatmapCell,
    Holding,
    PortfolioInput,
    ResampledOptimizeRequest,
    ResampledOptimizeResponse,
    ScenarioBetas,
    ScenarioResult,
    ScenarioStressAnalysis,
    SweepRequest,
    SweepResponse,
    TacticalRule,
    WeightStabilityItem,
)


def _pick_col(cols: set[str], *candidates: str) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def compute_factor_exposure(
    portfolio_twr: pd.Series,
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
) -> FactorExposureAnalysis | None:
    """
    Multivariate OLS regression of daily excess portfolio returns on free liquid
    ETF factor proxies (Market, Size, Value vs Growth, Momentum, Duration, Gold).
    """
    y_raw = portfolio_twr.dropna().astype(float)
    if len(y_raw) < 60:
        return None

    cols = set(prices_df.columns)
    rets_df = prices_df.pct_change().dropna()
    common = y_raw.index.intersection(rets_df.index)
    if len(common) < 60:
        return None

    rf_al = rf_daily.reindex(common).ffill().bfill().fillna(0.0).astype(float)
    y_ex = (y_raw.loc[common] - rf_al).to_numpy(dtype=float)

    mkt_c = _pick_col(cols, "SPY", "SPYSIM", "VTI", "VTISIM")
    iwm_c = _pick_col(cols, "IWM", "IWMSIM")
    vtv_c = _pick_col(cols, "VTV")
    vug_c = _pick_col(cols, "VUG")
    mtum_c = _pick_col(cols, "MTUM")
    tlt_c = _pick_col(cols, "TLT", "TLTSIM")
    shy_c = _pick_col(cols, "SHY", "SHYSIM", "BIL", "BILSIM")
    gld_c = _pick_col(cols, "GLD", "GLDSIM")

    factor_specs: list[tuple[str, str, np.ndarray]] = []
    if mkt_c:
        factor_specs.append(("Market (Equity)", mkt_c, (rets_df.loc[common, mkt_c] - rf_al).to_numpy(dtype=float)))
    if iwm_c and mkt_c:
        factor_specs.append(("Size (Small − Large)", f"{iwm_c}−{mkt_c}", (rets_df.loc[common, iwm_c] - rets_df.loc[common, mkt_c]).to_numpy(dtype=float)))
    if vtv_c and vug_c:
        factor_specs.append(("Value vs. Growth", f"{vtv_c}−{vug_c}", (rets_df.loc[common, vtv_c] - rets_df.loc[common, vug_c]).to_numpy(dtype=float)))
    if mtum_c and mkt_c:
        factor_specs.append(("Momentum", f"{mtum_c}−{mkt_c}", (rets_df.loc[common, mtum_c] - rets_df.loc[common, mkt_c]).to_numpy(dtype=float)))
    if tlt_c and shy_c:
        factor_specs.append(("Duration (Rates)", f"{tlt_c}−{shy_c}", (rets_df.loc[common, tlt_c] - rets_df.loc[common, shy_c]).to_numpy(dtype=float)))
    if gld_c:
        factor_specs.append(("Gold / Real Hedge", gld_c, (rets_df.loc[common, gld_c] - rf_al).to_numpy(dtype=float)))

    if not factor_specs:
        return None

    n = len(y_ex)
    k = len(factor_specs)
    x_mat = np.column_stack([np.ones(n, dtype=float)] + [arr for _, _, arr in factor_specs])

    coeffs, _, _, _ = np.linalg.lstsq(x_mat, y_ex, rcond=None)
    y_hat = x_mat @ coeffs
    resid = y_ex - y_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_ex - np.mean(y_ex)) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - (ss_res / ss_tot))) if ss_tot > 1e-12 else 0.0

    dof = max(1, n - k - 1)
    sigma2 = ss_res / dof
    try:
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 1e-18))
        t_stats = coeffs / se
    except Exception:
        t_stats = np.zeros_like(coeffs)

    alpha_ann = float(coeffs[0] * TRADING_DAYS_PER_YEAR)
    factors: list[FactorLoading] = []
    diagnoses: list[str] = []

    for idx, (fname, proxy, _) in enumerate(factor_specs, start=1):
        b = float(coeffs[idx])
        ts = float(np.clip(t_stats[idx], -99.0, 99.0))
        if abs(b) < 0.08 or abs(ts) < 2.0:
            interp = "Neutral / noise"
        elif fname == "Value vs. Growth":
            interp = "Value tilt" if b > 0 else "Growth tilt"
        elif fname == "Duration (Rates)":
            interp = "Long duration (benefits from rate cuts)" if b > 0 else "Short / rate-hike resilient"
        elif fname == "Size (Small − Large)":
            interp = "Small-cap tilt" if b > 0 else "Large/mega-cap tilt"
        elif fname == "Market (Equity)":
            interp = "Aggressive equity beta" if b > 1.05 else ("Core equity beta" if b > 0.6 else "Defensive / low beta")
        else:
            interp = "Positive exposure" if b > 0 else "Inverse / hedged"
        factors.append(
            FactorLoading(
                name=fname,
                proxy=proxy,
                beta=round(b, 3),
                t_stat=round(ts, 2),
                interpretation=interp,
            )
        )
        if abs(ts) >= 2.0 and abs(b) >= 0.15 and fname != "Market (Equity)":
            diagnoses.append(f"{fname}: {b:+.2f} ({interp})")

    if abs(alpha_ann) >= 0.005:
        diagnoses.insert(0, f"Estimated True Alpha: {alpha_ann * 100:+.2f}%/yr (R² = {r2 * 100:.0f}%)")
    elif not diagnoses:
        diagnoses.append(f"Returns closely explained by broad market beta (R² = {r2 * 100:.0f}%).")

    return FactorExposureAnalysis(
        annualized_alpha=round(alpha_ann, 5),
        r_squared=round(r2, 4),
        sample_days=int(n),
        factors=factors,
        diagnoses=diagnoses[:5],
    )


def compute_scenario_stress(
    portfolio_twr: pd.Series,
    prices_df: pd.DataFrame,
) -> ScenarioStressAnalysis | None:
    """
    Estimate portfolio sensitivities to 4 macro drivers (Equity, Long Bonds, Gold,
    Tech Spread = QQQ − SPY) and project hypothetical forward shock scenarios.
    """
    y_raw = portfolio_twr.dropna().astype(float)
    if len(y_raw) < 60:
        return None
    cols = set(prices_df.columns)
    rets_df = prices_df.pct_change().dropna()
    common = y_raw.index.intersection(rets_df.index)
    if len(common) < 60:
        return None

    eq_c = _pick_col(cols, "SPY", "SPYSIM", "VTI", "VTISIM")
    bd_c = _pick_col(cols, "TLT", "TLTSIM", "IEF", "IEFSIM", "BND", "BNDSIM")
    gl_c = _pick_col(cols, "GLD", "GLDSIM")
    qq_c = _pick_col(cols, "QQQ", "QQQSIM")

    y_vec = y_raw.loc[common].to_numpy(dtype=float)
    drivers: list[tuple[str, np.ndarray]] = []
    if eq_c:
        drivers.append(("eq", rets_df.loc[common, eq_c].to_numpy(dtype=float)))
    if bd_c:
        drivers.append(("bd", rets_df.loc[common, bd_c].to_numpy(dtype=float)))
    if gl_c:
        drivers.append(("gl", rets_df.loc[common, gl_c].to_numpy(dtype=float)))
    if qq_c and eq_c and qq_c != eq_c:
        drivers.append(("tech", (rets_df.loc[common, qq_c] - rets_df.loc[common, eq_c]).to_numpy(dtype=float)))

    if not drivers:
        return None

    x_mat = np.column_stack([np.ones(len(common))] + [arr for _, arr in drivers])
    coeffs, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    beta_map = {k: float(coeffs[i + 1]) for i, (k, _) in enumerate(drivers)}

    eq_b = round(beta_map.get("eq", 0.0), 3)
    bd_b = round(beta_map.get("bd", 0.0), 3)
    gl_b = round(beta_map.get("gl", 0.0), 3)
    te_b = round(beta_map.get("tech", 0.0), 3)

    preset_defs = [
        ("stagflation", "Stagflation Shock", "High inflation + sticky rates (like 1973–74 / 2022)", -0.22, -0.18, 0.18, -0.12),
        ("rate-spike", "Rates +200 bps Spike", "Rapid bond repricing while equities dip modestly", -0.12, -0.24, 0.04, -0.08),
        ("deflation-crash", "Deflationary Recession", "Flight-to-safety crash (like 2008 / 2020)", -0.35, 0.20, 0.08, -0.05),
        ("tech-burst", "Tech / AI Bubble Burst", "Mega-cap growth unwind with stable bonds", -0.20, 0.10, 0.05, -0.30),
        ("infl-boom", "Inflationary Growth Boom", "Strong risk-on rally + rising gold, soft bonds", 0.20, -0.08, 0.15, 0.06),
    ]
    presets: list[ScenarioResult] = []
    for sid, name, desc, s_eq, s_bd, s_gl, s_te in preset_defs:
        est_r = max(-0.95, eq_b * s_eq + bd_b * s_bd + gl_b * s_gl + te_b * s_te)
        presets.append(
            ScenarioResult(
                id=sid,
                name=name,
                description=desc,
                eq_shock=s_eq,
                bond_shock=s_bd,
                gold_shock=s_gl,
                tech_shock=s_te,
                est_portfolio_return=round(est_r, 4),
                est_dollar_impact_100k=round(est_r * 100000.0, 2),
            )
        )

    return ScenarioStressAnalysis(
        betas=ScenarioBetas(equity_beta=eq_b, bond_beta=bd_b, gold_beta=gl_b, tech_beta=te_b),
        presets=presets,
        disclaimer=(
            "Linear factor-beta shock estimate based on historical sensitivities. Real crises can exhibit "
            "non-linear jumps, volatility spikes, and correlation breakdowns."
        ),
    )


def run_resampled_optimization(
    request: ResampledOptimizeRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> ResampledOptimizeResponse:
    """
    Michaud Resampled Optimization: averages optimal weights across N block-bootstrapped
    return histories to tame estimation error and quantify weight stability bands.
    """
    all_warnings = list(warnings or [])
    daily_rets = prices_df.pct_change().dropna()
    tickers = list(daily_rets.columns)
    n_days = len(daily_rets)
    if n_days < 80 or len(tickers) < 2:
        raise ValueError("Need at least 80 overlapping trading days and 2+ assets for resampled optimization.")

    rf_aligned = rf_series.reindex(daily_rets.index).ffill().bfill().fillna(0.0)
    cpi_used = (
        cpi_series.reindex(prices_df.index).interpolate(method="time").ffill().bfill()
        if (request.inflation_adjusted and cpi_series is not None)
        else None
    )

    # 1. Classical single-sample optimum
    w_class, _, _ = solve_optimal_weights(
        daily_returns=daily_rets,
        rf_daily=rf_aligned,
        objective=request.objective,
        max_single_weight=request.max_single_weight,
        allow_leverage=False,
        seed=int(request.seed or 42),
        n_random_starts=3,
    )
    h_class = _prune_and_normalize(w_class, tickers, allow_leverage=False, min_abs=0.01)

    # 2. Block-bootstrap resamples
    block = min(max(21, int(request.block_size_days)), max(21, n_days // 2))
    n_blocks = int(np.ceil(n_days / block))
    rets_np = daily_rets.to_numpy(dtype=float)
    rf_np = rf_aligned.to_numpy(dtype=float)
    rng = np.random.default_rng(request.seed if request.seed is not None else 42)
    n_res = int(request.n_resamples)
    weight_mat = np.zeros((n_res, len(tickers)), dtype=float)

    for r_i in range(n_res):
        starts = rng.integers(0, max(1, n_days - block + 1), size=n_blocks)
        idx_arr = np.concatenate([np.arange(s, min(s + block, n_days)) for s in starts])[:n_days]
        sample_df = pd.DataFrame(rets_np[idx_arr], index=daily_rets.index, columns=tickers)
        sample_rf = pd.Series(rf_np[idx_arr], index=daily_rets.index, dtype=float)
        w_r, _, _ = solve_optimal_weights(
            daily_returns=sample_df,
            rf_daily=sample_rf,
            objective=request.objective,
            max_single_weight=request.max_single_weight,
            allow_leverage=False,
            seed=(request.seed or 42) + r_i + 1,
            n_random_starts=0,
        )
        w_clean = np.maximum(w_r, 0.0)
        s = float(np.sum(w_clean))
        weight_mat[r_i] = (w_clean / s) if s > 1e-8 else (np.ones(len(tickers)) / len(tickers))

    mean_w = np.mean(weight_mat, axis=0)
    mean_w = mean_w / max(float(np.sum(mean_w)), 1e-8)
    std_w = np.std(weight_mat, axis=0, ddof=1) if n_res > 1 else np.zeros(len(tickers))
    p10_w = np.percentile(weight_mat, 10, axis=0)
    p90_w = np.percentile(weight_mat, 90, axis=0)
    incl = np.mean(weight_mat >= 0.02, axis=0)

    h_resamp = _prune_and_normalize(mean_w, tickers, allow_leverage=False, min_abs=0.015)

    # Evaluate both through exact simulator
    rf_eval = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    if cpi_used is not None:
        cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_eval) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0

    def _eval(pid: str, pname: str, h_list: list[Holding]):
        p = PortfolioInput(id=pid, name=pname, holdings=h_list, rebalance_frequency="annual")
        ws, twr, c = simulate_portfolio(p, prices_df, rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0), 10000.0, cpi_series=cpi_used)
        return compute_metrics(twr.iloc[1:] if len(twr) > 1 else twr, rf_eval, wealth_series=ws, initial_amount=10000.0, total_contributions=c)

    m_resamp = _eval("resamp", "Resampled Optimal", h_resamp)
    m_class = _eval("class", "Classical Optimal", h_class)

    # Stability score: 100 = rock-solid weights across resamples
    avg_spread = float(np.sum(std_w * mean_w))
    stability_score = max(0.0, min(100.0, 100.0 * (1.0 - avg_spread * 4.5)))

    bands: list[WeightStabilityItem] = []
    for i, t in enumerate(tickers):
        if mean_w[i] >= 0.01 or w_class[i] >= 0.01:
            bands.append(
                WeightStabilityItem(
                    ticker=t,
                    mean_weight=round(float(mean_w[i]), 4),
                    std_weight=round(float(std_w[i]), 4),
                    p10_weight=round(float(p10_w[i]), 4),
                    p90_weight=round(float(p90_w[i]), 4),
                    classical_weight=round(float(w_class[i]), 4),
                    inclusion_rate=round(float(incl[i]), 3),
                )
            )
    bands.sort(key=lambda x: x.mean_weight, reverse=True)

    return ResampledOptimizeResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        objective_label=OBJECTIVE_LABELS.get(request.objective, request.objective),
        n_resamples=n_res,
        block_size_days=block,
        stability_score=round(stability_score, 1),
        resampled_holdings=h_resamp,
        classical_holdings=h_class,
        resampled_metrics=m_resamp,
        classical_metrics=m_class,
        stability_bands=bands,
        warnings=all_warnings,
    )


def run_parameter_sweep(
    request: SweepRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
    eval_start_date: str | None = None,
) -> SweepResponse:
    """
    Either:
      - mode='blend': A/B Portfolio Mix Curve from 0% to 100% in 5% steps
      - mode='tactical_2d': 5x5 SMA/Momentum Window x Leverage overfitting heatmap
    """
    all_warnings = list(warnings or [])
    full_dates = prices_df.index
    rf_al = rf_series.reindex(full_dates).ffill().bfill().fillna(0.0)
    syms = [request.ticker_a, request.ticker_b]
    if request.defensive_ticker.upper() != "CASH":
        syms.append(request.defensive_ticker)
    enriched = materialize_synthetic_tickers(syms, prices_df, rf_al, margin_spread=request.margin_spread)
    cpi_used = cpi_series.reindex(full_dates).ffill().bfill() if (request.inflation_adjusted and cpi_series is not None) else None

    def _score_metric(m) -> float:
        if request.metric == "sharpe":
            return m.sharpe
        if request.metric == "cagr":
            return m.cagr
        if request.metric == "calmar":
            return m.calmar
        if request.metric == "max_drawdown":
            return m.max_drawdown  # less negative is higher/better
        return m.sortino

    def _prep_rf_eval(dates_idx: pd.DatetimeIndex) -> pd.Series:
        rf_e = rf_al.reindex(dates_idx).ffill().bfill().fillna(0.0)
        if cpi_used is not None:
            ca = cpi_used.reindex(dates_idx).interpolate(method="time").ffill().bfill()
            cr = (ca / ca.shift(1)).fillna(1.0)
            rf_e = ((1.0 + rf_e) / cr) - 1.0
            rf_e.iloc[0] = 0.0
        return rf_e

    if request.mode == "blend":
        points: list[BlendPoint] = []
        best_val = -1e18
        best_p: PortfolioInput | None = None
        best_m = None
        best_lbl = ""
        eff_start = ""
        eff_end = ""

        for pct in range(0, 101, 5):
            wa = round(pct / 100.0, 2)
            wb = round(1.0 - wa, 2)
            h_list: list[Holding] = []
            if wa > 0:
                h_list.append(Holding(ticker=request.ticker_a, weight=wa))
            if wb > 0:
                h_list.append(Holding(ticker=request.ticker_b, weight=wb))
            p = PortfolioInput(
                id=f"blend-{pct}",
                name=f"{pct}/{100-pct} {request.ticker_a}/{request.ticker_b}",
                holdings=h_list,
                rebalance_frequency=request.rebalance_frequency,
            )
            ws, twr, c, _, _, _ = simulate_portfolio_detailed(
                p, enriched, rf_al, 10000.0, margin_spread=request.margin_spread, cpi_series=cpi_used, eval_start_date=eval_start_date
            )
            eff_start = ws.index[0].strftime("%Y-%m-%d")
            eff_end = ws.index[-1].strftime("%Y-%m-%d")
            m = compute_metrics(twr.iloc[1:] if len(twr) > 1 else twr, _prep_rf_eval(twr.index), wealth_series=ws, initial_amount=10000.0, total_contributions=c)
            points.append(
                BlendPoint(
                    weight_a=wa, weight_b=wb,
                    cagr=round(m.cagr, 5), volatility=round(m.volatility, 5),
                    sharpe=round(m.sharpe, 4), sortino=round(m.sortino, 4),
                    max_drawdown=round(m.max_drawdown, 5), calmar=round(m.calmar, 4),
                )
            )
            val = _score_metric(m)
            if val > best_val:
                best_val = val
                best_p = p
                best_m = m
                best_lbl = f"{pct}% {request.ticker_a} / {100-pct}% {request.ticker_b}"

        return SweepResponse(
            mode="blend",
            start_date=eff_start,
            end_date=eff_end,
            ticker_a=request.ticker_a,
            ticker_b=request.ticker_b,
            metric=request.metric,
            best_label=best_lbl,
            best_portfolio=best_p,  # type: ignore[arg-type]
            best_metrics=best_m,  # type: ignore[arg-type]
            blend_points=points,
            warnings=all_warnings,
        )

    # mode == "tactical_2d"
    windows = [50, 100, 150, 200, 250]
    leverages = [1.0, 1.25, 1.5, 2.0, 2.5]
    tac_mode = request.tactical_mode if request.tactical_mode != "none" else "sma_price"
    cells: list[HeatmapCell] = []
    grid_vals = np.zeros((len(windows), len(leverages)), dtype=float)
    best_val = -1e18
    best_ij = (0, 0)
    best_p = None
    best_m = None
    best_lbl = ""
    eff_start = ""
    eff_end = ""

    for wi, win in enumerate(windows):
        for li, lev in enumerate(leverages):
            rule = TacticalRule(
                mode=tac_mode,
                signal_ticker=request.ticker_a,
                fast_window=min(50, max(10, win // 4)),
                slow_window=win,
                defensive_ticker=request.defensive_ticker,
                eval_frequency=request.eval_frequency,
            )
            p = PortfolioInput(
                id=f"tac-{win}-{lev}",
                name=f"{request.ticker_a} {lev}x ({tac_mode} {win}d)",
                holdings=[Holding(ticker=request.ticker_a, weight=1.0)],
                rebalance_frequency="monthly",
                leverage=lev,
                tactical=rule,
            )
            ws, twr, c, tim, _, _ = simulate_portfolio_detailed(
                p, enriched, rf_al, 10000.0, margin_spread=request.margin_spread, cpi_series=cpi_used, eval_start_date=eval_start_date
            )
            eff_start = ws.index[0].strftime("%Y-%m-%d")
            eff_end = ws.index[-1].strftime("%Y-%m-%d")
            m = compute_metrics(twr.iloc[1:] if len(twr) > 1 else twr, _prep_rf_eval(twr.index), wealth_series=ws, initial_amount=10000.0, total_contributions=c)
            val = _score_metric(m)
            grid_vals[wi, li] = val
            cells.append(
                HeatmapCell(
                    window=win, leverage=lev, metric_value=round(val, 4),
                    cagr=round(m.cagr, 5), volatility=round(m.volatility, 5),
                    sortino=round(m.sortino, 4), max_drawdown=round(m.max_drawdown, 5),
                    time_in_market=round(float(tim), 4) if tim is not None else None,
                )
            )
            if val > best_val:
                best_val = val
                best_ij = (wi, li)
                best_p = p
                best_m = m
                best_lbl = f"{win}d Window × {lev}x Leverage"

    # Plateau robustness score: ratio of neighbor average to peak value
    bi, bj = best_ij
    neighbors = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            ni, nj = bi + di, bj + dj
            if 0 <= ni < len(windows) and 0 <= nj < len(leverages):
                neighbors.append(grid_vals[ni, nj])
    nb_avg = float(np.mean(neighbors)) if neighbors else best_val
    if request.metric == "max_drawdown":
        # Closer to 0 is better -> compare ratio of |peak|/|neighbor|
        rob = min(100.0, max(0.0, 100.0 * (abs(best_val) / max(abs(nb_avg), 1e-4))))
    else:
        rob = min(100.0, max(0.0, 100.0 * (nb_avg / max(best_val, 1e-4)))) if best_val > 0 else 50.0
    rob_note = (
        f"Strong plateau ({rob:.0f}/100) — neighboring settings perform nearly as well as the peak."
        if rob >= 80.0
        else f"Moderate/sensitive peak ({rob:.0f}/100) — verify nearby settings before trusting the optimum."
    )

    return SweepResponse(
        mode="tactical_2d",
        start_date=eff_start,
        end_date=eff_end,
        ticker_a=request.ticker_a,
        ticker_b=request.defensive_ticker,
        metric=request.metric,
        best_label=best_lbl,
        robustness_score=round(rob, 1),
        robustness_note=rob_note,
        best_portfolio=best_p,  # type: ignore[arg-type]
        best_metrics=best_m,  # type: ignore[arg-type]
        windows=windows,
        leverages=leverages,
        heatmap_cells=cells,
        warnings=all_warnings,
    )
