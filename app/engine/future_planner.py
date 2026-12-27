from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from app.config import TRADING_DAYS_PER_YEAR
from app.data.universe import UNIVERSE_BY_TICKER
from app.engine.analyzer import compute_swr_analysis
from app.engine.backtester import materialize_synthetic_tickers, simulate_portfolio
from app.engine.metrics import compute_metrics, compute_top_drawdowns
from app.engine.optimizer import (
    _estimate_expense_ratio,
    _prescreen_universe,
    _prune_and_normalize,
    estimate_shrunk_covariance,
    solve_optimal_weights,
)
from app.engine.tax_yield import estimate_portfolio_yield
from app.models.schemas import (
    BlueprintMatchItem,
    BlueprintsMatchRequest,
    BlueprintsMatchResponse,
    BucketAllocation,
    GlideYearPoint,
    Holding,
    IncomeDesignerRequest,
    IncomeDesignerResponse,
    IncomeGapAdvice,
    IncomeOption,
    LifeMilestone,
    MacroAssetAssumption,
    MacroOutlookResponse,
    MacroOutlookRequest,
    MacroPortfolioOption,
    MilestoneFundingStat,
    MilestonePlanRequest,
    MilestonePlanResponse,
    MilestoneStrategySummary,
    PortfolioInput,
    PortfolioMetrics,
    QuadrantScore,
    RegimeFixOption,
    RegimeReadinessRequest,
    RegimeReadinessResponse,
    RiskQuizPortfolio,
    RiskQuizRequest,
    RiskQuizResponse,
    SequenceCandidate,
    SequenceOptimizeRequest,
    SequenceOptimizeResponse,
    TradeoffCandidate,
    TradeoffCandidatesRequest,
    TradeoffCandidatesResponse,
)

# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

ASSET_CLASS_LABELS: dict[str, str] = {
    "us_equity": "US Equities",
    "intl_equity": "International Equities",
    "fixed_income": "Bonds & T-Bills",
    "real_assets": "Gold / REITs / Alts",
    "sector_equity": "US Sectors",
}

MACRO_OUTLOOK_PRESETS: dict[str, dict[str, object]] = {
    "consensus_cma": {
        "label": "Consensus Valuation-Adjusted CMA",
        "thesis": (
            "Moderates US mega-cap expectations after elevated valuations, keeps healthy yields on "
            "bonds/T-bills, and favors broader international & real-asset balance."
        ),
        "returns": {
            "us_equity": 0.068,
            "intl_equity": 0.082,
            "fixed_income": 0.046,
            "real_assets": 0.055,
            "sector_equity": 0.072,
        },
    },
    "higher_inflation": {
        "label": "Higher-for-Longer Inflation",
        "thesis": (
            "Assumes sticky 3.5–4.5% inflation and elevated rates that pressure long-duration bonds "
            "while favoring gold, real assets, T-bills, and pricing-power equities."
        ),
        "returns": {
            "us_equity": 0.065,
            "intl_equity": 0.075,
            "fixed_income": 0.032,
            "real_assets": 0.085,
            "sector_equity": 0.078,
        },
    },
    "us_mean_reversion": {
        "label": "US Valuation Mean-Reversion (Lost Decade)",
        "thesis": (
            "Models a 2000–2009 style valuation compression in US equities while international equities, "
            "real assets, and quality bonds carry portfolio compounding."
        ),
        "returns": {
            "us_equity": 0.030,
            "intl_equity": 0.085,
            "fixed_income": 0.048,
            "real_assets": 0.072,
            "sector_equity": 0.045,
        },
    },
    "ai_boom": {
        "label": "AI Productivity Boom",
        "thesis": (
            "Models sustained productivity gains lifting US equities and tech/growth sectors, with "
            "moderate real yields and lower need for defensive gold hedges."
        ),
        "returns": {
            "us_equity": 0.112,
            "intl_equity": 0.075,
            "fixed_income": 0.040,
            "real_assets": 0.042,
            "sector_equity": 0.130,
        },
    },
    "stagflation": {
        "label": "Stagflation Shock (1970s-Style)",
        "thesis": (
            "Models weak growth paired with persistent inflation: real assets and gold lead while "
            "equities and nominal long bonds struggle in real terms."
        ),
        "returns": {
            "us_equity": 0.025,
            "intl_equity": 0.032,
            "fixed_income": 0.020,
            "real_assets": 0.095,
            "sector_equity": 0.050,
        },
    },
    "custom": {
        "label": "Custom User Views",
        "thesis": "Optimizes using your custom forward annual return assumptions blended with historical correlations.",
        "returns": {
            "us_equity": 0.070,
            "intl_equity": 0.075,
            "fixed_income": 0.045,
            "real_assets": 0.055,
            "sector_equity": 0.075,
        },
    },
}

_CASH_LIKE_TICKERS = {"BIL", "BILSIM", "SHY", "SHYSIM", "SGOV", "USFR", "TFLO", "CASHX"}
_LONG_BOND_TICKERS = {"TLT", "TLTSIM", "VGLT", "EDV", "TLH", "TMF", "TMFSIM"}

ECONOMIC_QUADRANTS: list[tuple[str, str, str, list[tuple[str, str]]]] = [
    (
        "goldilocks",
        "Growth ↑ / Inflation ↓",
        "Disinflationary expansions (Goldilocks): stocks & growth lead.",
        [("1982-08-13", "1999-12-31"), ("2010-01-01", "2019-12-31"), ("2023-01-01", "2024-12-31")],
    ),
    (
        "reflation",
        "Growth ↑ / Inflation ↑",
        "Strong nominal demand & rising prices: equities, commodities & value rally.",
        [("2003-03-12", "2007-10-08"), ("2020-03-24", "2021-12-31"), ("2025-01-01", "2035-12-31")],
    ),
    (
        "deflation_crash",
        "Growth ↓ / Inflation ↓",
        "Recessions & credit crises: long Treasuries, T-bills & hedges cushion drops.",
        [("1987-08-25", "1987-12-04"), ("2000-03-24", "2002-10-09"), ("2007-10-09", "2009-03-09"), ("2020-02-19", "2020-03-23")],
    ),
    (
        "stagflation",
        "Growth ↓ / Inflation ↑",
        "Inflation & rate-hike shocks: gold, managed futures, TIPS & T-bills defend.",
        [("1973-01-01", "1981-12-31"), ("2022-01-01", "2022-12-31")],
    ),
]


def _score_to_grade(score: float) -> str:
    if score >= 88:
        return "A+"
    if score >= 82:
        return "A"
    if score >= 75:
        return "A-"
    if score >= 68:
        return "B+"
    if score >= 62:
        return "B"
    if score >= 55:
        return "B-"
    if score >= 48:
        return "C+"
    if score >= 42:
        return "C"
    if score >= 35:
        return "C-"
    if score >= 26:
        return "D"
    return "F"


def _compute_real_rf_and_cpi(
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None,
    inflation_adjusted: bool,
) -> tuple[pd.Series, pd.Series, pd.Series | None]:
    rf_full = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0).astype(float)
    cpi_used = (
        cpi_series.reindex(prices_df.index).interpolate(method="time").ffill().bfill()
        if (inflation_adjusted and cpi_series is not None)
        else None
    )
    rf_eval = rf_full.copy()
    if cpi_used is not None:
        cpi_ratio = (cpi_used / cpi_used.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_eval) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0
    return rf_full, rf_eval, cpi_used


def _eval_portfolio_exact(
    pid: str,
    name: str,
    holdings: list[Holding],
    prices_df: pd.DataFrame,
    rf_full: pd.Series,
    rf_eval: pd.Series,
    cpi_used: pd.Series | None,
    margin_spread: float = 0.015,
    rebalance_frequency: str = "annual",
) -> tuple[pd.Series, PortfolioMetrics]:
    p = PortfolioInput(
        id=pid,
        name=name,
        holdings=holdings,
        rebalance_frequency=rebalance_frequency,  # type: ignore[arg-type]
    )
    w_s, twr_s, contrib = simulate_portfolio(
        portfolio=p,
        prices_df=prices_df,
        rf_daily=rf_full,
        initial_amount=10000.0,
        margin_spread=margin_spread,
        cpi_series=cpi_used,
    )
    twr_eval = twr_s.iloc[1:] if len(twr_s) > 1 else twr_s
    m = compute_metrics(
        twr_daily_returns=twr_eval,
        rf_daily=rf_eval,
        wealth_series=w_s,
        initial_amount=10000.0,
        total_contributions=contrib,
    )
    return twr_eval, m


def _build_monthly_block_pool(twr_daily: pd.Series, block_size: int = 21) -> np.ndarray:
    """Return 1D array of multiplicative monthly return factors using circular log-return blocks."""
    arr = np.clip(np.nan_to_num(twr_daily.to_numpy(dtype=float), nan=0.0), -0.9999, 5.0)
    n_hist = len(arr)
    eff_b = min(block_size, max(5, n_hist))
    log_rets = np.log1p(arr)
    wrapped = np.concatenate([log_rets, log_rets[: eff_b - 1]])
    csum = np.concatenate([[0.0], np.cumsum(wrapped)])
    pool = csum[eff_b : eff_b + n_hist] - csum[:n_hist]
    scale = 21.0 / float(eff_b)
    return np.exp(pool * scale)


def _mc_fast_summary(
    twr_daily: pd.Series,
    initial_amount: float,
    periodic_cashflow: float,
    cashflow_frequency: str,
    horizon_years: int,
    num_simulations: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Return (survival_prob, p10_final, p50_final, p90_final)."""
    mult_pool = _build_monthly_block_pool(twr_daily)
    n_hist = len(mult_pool)
    n_months = max(1, int(horizon_years) * 12)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_hist, size=(num_simulations, n_months))
    sim_mult = mult_pool[starts]

    balances = np.full(num_simulations, float(initial_amount), dtype=float)
    flow = float(periodic_cashflow)
    is_monthly = cashflow_frequency == "monthly"
    is_annual = cashflow_frequency == "annual"

    for m in range(1, n_months + 1):
        if flow != 0.0 and (is_monthly or (is_annual and (m - 1) % 12 == 0)):
            balances = np.where(balances > 0.0, np.maximum(balances + flow, 0.0), 0.0)
        balances = balances * sim_mult[:, m - 1]
        balances = np.where(balances <= 1e-6, 0.0, balances)

    surv = float(np.mean(balances > 0.0))
    p10, p50, p90 = np.percentile(balances, [10, 50, 90])
    return surv, float(p10), float(p50), float(p90)


def _pick_first(cols: set[str], candidates: list[str]) -> str | None:
    for t in candidates:
        if t in cols:
            return t
    return None


def _asset_class_of(ticker: str) -> str:
    base = ticker.upper().strip().split("?")[0]
    meta = UNIVERSE_BY_TICKER.get(base)
    if meta is not None:
        return meta.asset_class
    if base in _CASH_LIKE_TICKERS or "BND" in base or "TLT" in base or "IEF" in base or "SHY" in base:
        return "fixed_income"
    if "GLD" in base or "VNQ" in base or "DBC" in base:
        return "real_assets"
    if "VXUS" in base or "VEA" in base or "VWO" in base or "EFA" in base:
        return "intl_equity"
    return "us_equity"


# ---------------------------------------------------------------------------
# #1 Forward-Looking Macro Outlook Optimizer (Black-Litterman Lite)
# ---------------------------------------------------------------------------

def _solve_forward_weights(
    mu_vec: np.ndarray,
    cov_ann: np.ndarray,
    rf_ann: float,
    objective: str,
    max_single_weight: float,
    vol_cap: float | None = None,
) -> np.ndarray:
    n = len(mu_vec)
    if n == 1:
        return np.array([1.0], dtype=float)
    eff_cap = max(float(max_single_weight), 1.0 / n + 0.01)
    bounds = [(0.0, min(1.0, eff_cap)) for _ in range(n)]
    cons: list[dict] = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    if vol_cap is not None:
        cons.append(
            {
                "type": "ineq",
                "fun": lambda w, vc=vol_cap: vc - float(np.sqrt(max(float(w @ cov_ann @ w), 1e-12))),
            }
        )

    def _obj(w: np.ndarray) -> float:
        exp_r = float(w @ mu_vec)
        var = max(float(w @ cov_ann @ w), 1e-12)
        vol = float(np.sqrt(var))
        if objective == "min_volatility":
            return vol
        if objective == "max_return_vol_cap":
            return -exp_r
        if objective == "risk_parity":
            rc = (w * (cov_ann @ w)) / var
            return float(np.sum((rc - 1.0 / n) ** 2))
        return -(exp_r - rf_ann) / max(vol, 1e-6)

    eq = np.ones(n, dtype=float) / n
    inv_v = 1.0 / np.sqrt(np.maximum(np.diag(cov_ann), 1e-10))
    iv = inv_v / np.sum(inv_v)
    best_w = iv
    best_f = float("inf")
    rng = np.random.default_rng(42)
    starts = [eq, iv] + [np.clip(rng.dirichlet(np.ones(n)), 0.0, eff_cap) for _ in range(4)]
    for x0 in starts:
        x0 = x0 / max(float(np.sum(x0)), 1e-8)
        res = minimize(_obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250, "ftol": 1e-8})
        if not np.any(np.isnan(res.x)) and not np.any(np.isinf(res.x)):
            if abs(float(np.sum(res.x)) - 1.0) < 0.02 and float(res.fun) < best_f:
                best_f = float(res.fun)
                best_w = res.x
    best_w = np.clip(best_w, 0.0, 1.0)
    return best_w / max(float(np.sum(best_w)), 1e-8)


def run_macro_outlook_optimizer(
    request: MacroOutlookRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> MacroOutlookResponse:
    all_warnings = list(warnings or [])
    preset_info = MACRO_OUTLOOK_PRESETS.get(request.preset, MACRO_OUTLOOK_PRESETS["consensus_cma"])
    preset_label = str(preset_info["label"])
    preset_thesis = str(preset_info["thesis"])
    base_views: dict[str, float] = dict(preset_info["returns"])  # type: ignore[arg-type]
    if request.preset == "custom" and request.custom_returns:
        for k, v in request.custom_returns.items():
            if k in base_views:
                base_views[k] = float(np.clip(v, -0.10, 0.25))

    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(prices_df, rf_series, cpi_series, request.inflation_adjusted)
    rets_df = prices_df.pct_change().dropna()
    if len(rets_df) < 60:
        raise ValueError("Need at least 60 trading days for forward macro optimization.")

    tickers = list(rets_df.columns)
    cov_ann = estimate_shrunk_covariance(rets_df)
    rf_ann = float(np.clip(rf_eval.iloc[-252:].mean() * TRADING_DAYS_PER_YEAR, 0.005, 0.065))

    hist_mu = np.array(
        [float(np.clip(rets_df[t].mean() * TRADING_DAYS_PER_YEAR, -0.05, 0.22)) for t in tickers],
        dtype=float,
    )
    fwd_mu_list: list[float] = []
    for t in tickers:
        ac = _asset_class_of(t)
        base_r = float(base_views.get(ac, 0.06))
        if t in _CASH_LIKE_TICKERS:
            base_r = max(rf_ann, 0.032) if request.preset != "custom" else min(base_r, 0.055)
        elif t in _LONG_BOND_TICKERS and request.preset in ("higher_inflation", "stagflation"):
            base_r = base_r - 0.014
        elif t in ("GLD", "GLDSIM") and request.preset in ("higher_inflation", "stagflation"):
            base_r = max(base_r, 0.075)
        elif t in ("QQQ", "QQQSIM", "XLK", "XLKSIM") and request.preset == "ai_boom":
            base_r = max(base_r, 0.125)
        elif t in ("QQQ", "QQQSIM", "XLK", "XLKSIM") and request.preset == "us_mean_reversion":
            base_r = min(base_r, 0.020)
        fwd_mu_list.append(base_r)

    fwd_mu = np.array(fwd_mu_list, dtype=float)
    conf = float(request.view_confidence)
    blended_mu = (1.0 - conf) * hist_mu + conf * fwd_mu

    # Build asset-class summary table
    assumptions: list[MacroAssetAssumption] = []
    for ac_id in ("us_equity", "intl_equity", "fixed_income", "real_assets", "sector_equity"):
        idxs = [i for i, t in enumerate(tickers) if _asset_class_of(t) == ac_id]
        if not idxs:
            continue
        assumptions.append(
            MacroAssetAssumption(
                asset_class=ac_id,
                label=ASSET_CLASS_LABELS[ac_id],
                forward_return=round(float(np.mean(fwd_mu[idxs])), 4),
                historical_return=round(float(np.mean(hist_mu[idxs])), 4),
                blended_return=round(float(np.mean(blended_mu[idxs])), 4),
            )
        )

    def _make_option(
        oid: str,
        name: str,
        desc: str,
        w_vec: np.ndarray,
        mu_ref: np.ndarray,
        is_rec: bool = False,
    ) -> MacroPortfolioOption:
        holdings = _prune_and_normalize(w_vec, tickers, allow_leverage=False, min_abs=0.015)
        w_clean = np.zeros(len(tickers), dtype=float)
        t_map = {t: i for i, t in enumerate(tickers)}
        for h in holdings:
            if h.ticker in t_map:
                w_clean[t_map[h.ticker]] = h.weight
        w_sum = float(np.sum(w_clean))
        if w_sum > 1e-8:
            w_clean /= w_sum
        exp_r = float(w_clean @ mu_ref)
        exp_v = float(np.sqrt(max(float(w_clean @ cov_ann @ w_clean), 1e-12)))
        exp_sh = (exp_r - rf_ann) / max(exp_v, 1e-6)
        _, hm = _eval_portfolio_exact(oid, name, holdings, prices_df, rf_full, rf_eval, cpi_used)
        return MacroPortfolioOption(
            id=oid,
            name=name,
            description=desc,
            holdings=holdings,
            expected_return=round(exp_r, 4),
            expected_volatility=round(exp_v, 4),
            expected_sharpe=round(exp_sh, 3),
            est_yield=round(estimate_portfolio_yield(holdings), 4),
            est_expense_ratio=round(_estimate_expense_ratio(holdings), 5),
            historical_metrics=hm,
            is_recommended=is_rec,
        )

    w_rec = _solve_forward_weights(
        blended_mu, cov_ann, rf_ann, request.objective, request.max_single_weight, vol_cap=request.max_volatility
    )
    w_def = _solve_forward_weights(blended_mu, cov_ann, rf_ann, "max_sharpe", request.max_single_weight, vol_cap=0.09)
    w_gro = _solve_forward_weights(blended_mu, cov_ann, rf_ann, "max_return_vol_cap", request.max_single_weight, vol_cap=0.16)
    w_hist = _solve_forward_weights(hist_mu, cov_ann, rf_ann, "max_sharpe", request.max_single_weight, vol_cap=request.max_volatility)

    options = [
        _make_option(
            "macro-rec",
            f"Forward Optimal ({preset_label.split(' ')[0]})",
            f"Blends {int(round(conf * 100))}% forward macro view with historical Ledoit-Wolf correlations.",
            w_rec,
            blended_mu,
            is_rec=True,
        ),
        _make_option(
            "macro-def",
            "Forward Defensive (≤9% Vol)",
            "Capital-preserving allocation positioned for your selected macro view at low volatility.",
            w_def,
            blended_mu,
        ),
        _make_option(
            "macro-gro",
            "Forward Growth (≤16% Vol)",
            "Tilts toward the highest expected-return asset classes under this macro thesis.",
            w_gro,
            blended_mu,
        ),
    ]
    hist_base = _make_option(
        "macro-hist",
        "Historical-Only Baseline (0% View)",
        "Standard backward-looking Max Sharpe portfolio (shown for contrast against forward views).",
        w_hist,
        blended_mu,
    )

    disclaimer = (
        "Forward-looking capital market assumptions (CMAs) are hypothetical scenario inputs, not predictions "
        "or guarantees of future returns. Educational & research use only — not financial advice."
    )
    return MacroOutlookResponse(
        preset=request.preset,
        preset_label=preset_label,
        preset_thesis=preset_thesis,
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        view_confidence=conf,
        assumptions=assumptions,
        options=options,
        historical_baseline=hist_base,
        disclaimer=disclaimer,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #3 Future Regime Readiness Grade & Blind-Spot Fixer
# ---------------------------------------------------------------------------

def _score_quadrants(
    twr_daily: pd.Series,
    rf_eval: pd.Series,
) -> tuple[list[QuadrantScore], float, str]:
    quads: list[QuadrantScore] = []
    for qid, qname, qdesc, ranges in ECONOMIC_QUADRANTS:
        parts = []
        for s_str, e_str in ranges:
            sl = twr_daily.loc[(twr_daily.index >= pd.Timestamp(s_str)) & (twr_daily.index <= pd.Timestamp(e_str))]
            if len(sl) >= 20:
                parts.append(sl)
        if not parts:
            continue
        q_r = pd.concat(parts).sort_index()
        q_r = q_r[~q_r.index.duplicated(keep="first")]
        rf_q = rf_eval.reindex(q_r.index).ffill().bfill().fillna(0.0)
        q_idx = (1.0 + q_r).cumprod()
        years = max(len(q_r) / TRADING_DAYS_PER_YEAR, 0.25)
        cagr = float(q_idx.iloc[-1] ** (1.0 / years) - 1.0) if q_idx.iloc[-1] > 0 else -1.0
        peak = q_idx.cummax().replace(0.0, np.nan)
        max_dd = float(((q_idx / peak) - 1.0).fillna(0.0).min())
        excess = q_r - rf_q
        down = np.minimum(excess.to_numpy(dtype=float), 0.0)
        ddev = float(np.sqrt(np.mean(down ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
        sortino = float((excess.mean() * TRADING_DAYS_PER_YEAR) / max(ddev, 1e-8))
        sortino = float(np.clip(sortino, -4.0, 5.0))
        score = float(np.clip(54.0 + cagr * 155.0 + sortino * 8.0 + max_dd * 90.0, 0.0, 100.0))
        quads.append(
            QuadrantScore(
                id=qid,
                name=qname,
                description=qdesc,
                cagr=round(cagr, 4),
                max_drawdown=round(max_dd, 4),
                sortino=round(sortino, 2),
                score=round(score, 1),
                grade=_score_to_grade(score),
                sample_days=int(len(q_r)),
            )
        )

    if not quads:
        return [], 50.0, "C"
    scores = [q.score for q in quads]
    overall = 0.60 * float(np.mean(scores)) + 0.40 * float(np.min(scores))
    return quads, round(overall, 1), _score_to_grade(overall)


def run_regime_readiness(
    request: RegimeReadinessRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> RegimeReadinessResponse:
    all_warnings = list(warnings or [])
    orig_syms = [h.ticker for h in request.portfolio.holdings]
    rf_full_raw = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    enriched = materialize_synthetic_tickers(orig_syms, prices_df, rf_full_raw, margin_spread=request.margin_spread)
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(enriched, rf_series, cpi_series, request.inflation_adjusted)

    orig_twr, orig_m = _eval_portfolio_exact(
        request.portfolio.id,
        request.portfolio.name,
        request.portfolio.holdings,
        enriched,
        rf_full,
        rf_eval,
        cpi_used,
        margin_spread=request.margin_spread,
        rebalance_frequency=request.portfolio.rebalance_frequency,
    )
    quads, overall_score, overall_grade = _score_quadrants(orig_twr, rf_eval)
    if not quads:
        raise ValueError("Not enough historical overlap to grade economic quadrants.")

    weakest = min(quads, key=lambda q: q.score)
    orig_set = {h.ticker.upper().strip() for h in request.portfolio.holdings}

    # Build plain-English diagnosis
    diag_map = {
        "stagflation": (
            "Your portfolio is most vulnerable to an inflation & rate-hike shock (1970s / 2022 style). "
            "Adding Gold, T-Bills, Managed Futures, or Defensive Utilities typically patches this blind spot."
        ),
        "deflation_crash": (
            "Your portfolio takes heavy damage during deflationary recessions (2000–02 / 2008 / 2020). "
            "Adding Intermediate/Long Treasuries or T-Bills helps offset equity drawdowns."
        ),
        "reflation": (
            "Your portfolio lags during reflationary growth booms with rising inflation. "
            "Adding Real Assets, Commodities, or Broad Equities improves upside participation."
        ),
        "goldilocks": (
            "Your portfolio is overly defensive and trails during disinflationary equity expansions. "
            "A modest sleeve of Broad US or International Equities restores long-term compounding."
        ),
    }
    diagnosis = diag_map.get(weakest.id, "Your weakest quadrant drags down your all-weather resilience grade.")

    # Candidate diversifiers not already in portfolio
    hedge_candidates = [
        t for t in enriched.columns
        if t.upper() not in orig_set and t.upper() in {
            "GLD", "GLDSIM", "TLT", "TLTSIM", "IEF", "IEFSIM", "SHY", "SHYSIM",
            "BIL", "BILSIM", "TIP", "DBMF", "KMLM", "VXUS", "VXUSSIM", "XLU", "XLUSIM",
            "DBC", "VTI", "VTISIM", "SPY", "SPYSIM",
        }
    ]

    # Fix 1: Targeted Blind-Spot Patch (retain 78-85% of user holdings + best single/pair hedge)
    scored_hedges: list[tuple[float, str]] = []
    for h_t in hedge_candidates:
        h_r = enriched[h_t].pct_change().dropna()
        hq, _, _ = _score_quadrants(h_r, rf_eval)
        match = next((x.score for x in hq if x.id == weakest.id), 50.0)
        scored_hedges.append((match, h_t))
    scored_hedges.sort(key=lambda x: x[0], reverse=True)

    fixes: list[RegimeFixOption] = []
    if scored_hedges:
        top_hedge = scored_hedges[0][1]
        best_patch: RegimeFixOption | None = None
        for add_w in (0.15, 0.22):
            keep_scale = 1.0 - add_w
            blended_h = [
                Holding(ticker=h.ticker, weight=round(h.weight * keep_scale, 4))
                for h in request.portfolio.holdings
            ] + [Holding(ticker=top_hedge, weight=round(add_w, 4))]
            p_twr, p_m = _eval_portfolio_exact(
                "reg-patch", f"Patch +{int(round(add_w*100))}% {top_hedge}", blended_h, enriched, rf_full, rf_eval, cpi_used, request.margin_spread
            )
            pq, p_score, p_grade = _score_quadrants(p_twr, rf_eval)
            w_after = next((x.score for x in pq if x.id == weakest.id), weakest.score)
            cand = RegimeFixOption(
                id="fix-patch",
                name=f"Targeted Fix: +{int(round(add_w*100))}% {top_hedge}",
                description=(
                    f"Keeps {int(round(keep_scale*100))}% of your exact portfolio and adds "
                    f"{int(round(add_w*100))}% {top_hedge} to lift your weakest quadrant ({weakest.name})."
                ),
                added_tickers=[top_hedge],
                holdings=blended_h,
                overall_score=p_score,
                overall_grade=p_grade,
                weakest_quadrant_before=weakest.score,
                weakest_quadrant_after=w_after,
                quadrants=pq,
                metrics=p_m,
            )
            if best_patch is None or (cand.overall_score > best_patch.overall_score):
                best_patch = cand
        if best_patch is not None:
            fixes.append(best_patch)

    # Fix 2: All-Quadrant Minimax Upgrade across user holdings + top 5 hedges
    top_pool = list(dict.fromkeys([h.ticker.upper() for h in request.portfolio.holdings] + [t for _, t in scored_hedges[:5]]))
    top_pool = [t for t in top_pool if t in enriched.columns]
    if len(top_pool) >= 2:
        rets_pool = enriched[top_pool].pct_change().dropna()
        rf_p = rf_eval.reindex(rets_pool.index).ffill().bfill().fillna(0.0)
        w_mm, _, _ = solve_optimal_weights(
            daily_returns=rets_pool,
            rf_daily=rf_p,
            objective="all_regime",
            max_single_weight=0.40,
            allow_leverage=False,
            n_random_starts=3,
        )
        h_mm = _prune_and_normalize(w_mm, top_pool, allow_leverage=False, min_abs=0.02)
        mm_twr, mm_m = _eval_portfolio_exact("reg-mm", "All-Quadrant Balanced", h_mm, enriched, rf_full, rf_eval, cpi_used, request.margin_spread)
        mm_q, mm_score, mm_grade = _score_quadrants(mm_twr, rf_eval)
        mm_after = next((x.score for x in mm_q if x.id == weakest.id), weakest.score)
        added_mm = [h.ticker for h in h_mm if h.ticker.upper() not in orig_set]
        fixes.append(
            RegimeFixOption(
                id="fix-all-quad",
                name="All-Quadrant Minimax Upgrade",
                description="Re-balances your holdings with top regime diversifiers to raise the floor across all 4 economic quadrants.",
                added_tickers=added_mm,
                holdings=h_mm,
                overall_score=mm_score,
                overall_grade=mm_grade,
                weakest_quadrant_before=weakest.score,
                weakest_quadrant_after=mm_after,
                quadrants=mm_q,
                metrics=mm_m,
            )
        )

    return RegimeReadinessResponse(
        start_date=enriched.index[0].strftime("%Y-%m-%d"),
        end_date=enriched.index[-1].strftime("%Y-%m-%d"),
        portfolio_name=request.portfolio.name,
        overall_score=overall_score,
        overall_grade=overall_grade,
        weakest_quadrant_id=weakest.id,
        weakest_quadrant_name=weakest.name,
        blind_spot_diagnosis=diagnosis,
        quadrants=quads,
        original_metrics=orig_m,
        fixes=fixes,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #4 Life-Milestone & Glide-Path Planner
# ---------------------------------------------------------------------------

def _expand_milestones(milestones: list[LifeMilestone], horizon_years: int) -> dict[int, list[tuple[str, float]]]:
    by_year: dict[int, list[tuple[str, float]]] = {}
    for ms in milestones:
        for k in range(ms.recurring_years):
            y = ms.year + k
            if 1 <= y <= horizon_years:
                by_year.setdefault(y, []).append((ms.label, float(ms.amount)))
    return by_year


def _simulate_glide_mc(
    safety_mult: np.ndarray,
    bal_mult: np.ndarray,
    growth_mult: np.ndarray,
    schedule: list[tuple[float, float, float]],  # per year (g_w, b_w, s_w)
    initial_amount: float,
    periodic_cashflow: float,
    cashflow_frequency: str,
    horizon_years: int,
    milestones: list[LifeMilestone],
) -> tuple[float, float, list[GlideYearPoint], list[MilestoneFundingStat]]:
    n_sim, n_months = safety_mult.shape
    balances = np.full(n_sim, float(initial_amount), dtype=float)
    flow = float(periodic_cashflow)
    is_m = cashflow_frequency == "monthly"
    is_a = cashflow_frequency == "annual"
    ms_by_year = _expand_milestones(milestones, horizon_years)
    ms_alive_track: dict[str, np.ndarray] = {ms.label: np.ones(n_sim, dtype=bool) for ms in milestones if ms.amount < 0}
    any_neg_ok = np.ones(n_sim, dtype=bool)
    glide_points: list[GlideYearPoint] = []

    for y in range(1, horizon_years + 1):
        gw, bw, sw = schedule[y - 1]
        for mo in range(1, 13):
            idx = (y - 1) * 12 + (mo - 1)
            if idx >= n_months:
                break
            if flow != 0.0 and (is_m or (is_a and mo == 1)):
                balances = np.where(balances > 0.0, np.maximum(balances + flow, 0.0), 0.0)
            step_mult = gw * growth_mult[:, idx] + bw * bal_mult[:, idx] + sw * safety_mult[:, idx]
            balances = balances * step_mult
            balances = np.where(balances <= 1e-6, 0.0, balances)

        # Apply milestones at end of year y
        for lbl, amt in ms_by_year.get(y, []):
            if amt < 0:
                covered = balances >= abs(amt)
                if lbl in ms_alive_track:
                    ms_alive_track[lbl] = ms_alive_track[lbl] & covered
                any_neg_ok = any_neg_ok & covered
                balances = np.maximum(balances + amt, 0.0)
            else:
                balances = balances + amt

        p10, p50, p90 = np.percentile(balances, [10, 50, 90])
        glide_points.append(
            GlideYearPoint(
                year=y,
                growth_pct=round(gw * 100.0, 1),
                balanced_pct=round(bw * 100.0, 1),
                safety_pct=round(sw * 100.0, 1),
                p10=round(float(p10), 2),
                p50=round(float(p50), 2),
                p90=round(float(p90), 2),
            )
        )

    surv = float(np.mean(balances > 0.0))
    all_funded = float(np.mean(any_neg_ok)) if ms_alive_track else surv
    stats: list[MilestoneFundingStat] = []
    for ms in milestones:
        if ms.year > horizon_years:
            continue
        total_amt = float(ms.amount) * min(ms.recurring_years, max(1, horizon_years - ms.year + 1))
        prob = float(np.mean(ms_alive_track[ms.label])) if ms.label in ms_alive_track else 1.0
        stats.append(
            MilestoneFundingStat(
                label=ms.label,
                year=ms.year,
                total_amount=round(total_amt, 2),
                funded_probability=round(prob, 4),
            )
        )
    return all_funded, surv, glide_points, stats


def run_milestone_planner(
    request: MilestonePlanRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> MilestonePlanResponse:
    all_warnings = list(warnings or [])
    rf_full_raw = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    cp_syms = [h.ticker for h in request.current_portfolio.holdings] if request.current_portfolio else []
    enriched = materialize_synthetic_tickers(cp_syms, prices_df, rf_full_raw) if cp_syms else prices_df
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(enriched, rf_series, cpi_series, request.inflation_adjusted)

    cols = set(enriched.columns)
    t_eq = _pick_first(cols, ["SPYSIM", "VTISIM", "SPY", "VTI"]) or list(cols)[0]
    t_intl = _pick_first(cols, ["VXUSSIM", "VEASIM", "VXUS", "EFA"]) or t_eq
    t_bnd = _pick_first(cols, ["IEFSIM", "BNDSIM", "IEF", "BND"]) or t_eq
    t_cash = _pick_first(cols, ["BILSIM", "SHYSIM", "BIL", "SHY"]) or t_bnd
    t_gld = _pick_first(cols, ["GLDSIM", "GLD"]) or t_bnd

    def _dedup_holdings(pairs: list[tuple[str, float]]) -> list[Holding]:
        acc: dict[str, float] = {}
        for t, w in pairs:
            acc[t] = acc.get(t, 0.0) + w
        tot = sum(acc.values()) or 1.0
        return [Holding(ticker=t, weight=round(w / tot, 4)) for t, w in sorted(acc.items(), key=lambda kv: kv[1], reverse=True) if w > 1e-4]

    h_safety = _dedup_holdings([(t_cash, 0.70), (t_bnd, 0.30)])
    h_bal = _dedup_holdings([(t_eq, 0.30), (t_intl, 0.10), (t_bnd, 0.45), (t_gld, 0.15)])
    h_growth = _dedup_holdings([(t_eq, 0.55), (t_intl, 0.20), (t_bnd, 0.15), (t_gld, 0.10)])

    twr_s, _ = _eval_portfolio_exact("ms-safe", "Safety Bucket", h_safety, enriched, rf_full, rf_eval, cpi_used)
    twr_b, _ = _eval_portfolio_exact("ms-bal", "Balanced Bucket", h_bal, enriched, rf_full, rf_eval, cpi_used)
    twr_g, _ = _eval_portfolio_exact("ms-grow", "Growth Bucket", h_growth, enriched, rf_full, rf_eval, cpi_used)

    # Align indices for common-shock bootstrapping
    common_idx = twr_s.index.intersection(twr_b.index).intersection(twr_g.index)
    pool_s = _build_monthly_block_pool(twr_s.loc[common_idx])
    pool_b = _build_monthly_block_pool(twr_b.loc[common_idx])
    pool_g = _build_monthly_block_pool(twr_g.loc[common_idx])
    n_hist = min(len(pool_s), len(pool_b), len(pool_g))
    n_months = request.horizon_years * 12
    rng = np.random.default_rng(request.seed if request.seed is not None else 42)
    starts = rng.integers(0, n_hist, size=(request.num_simulations, n_months))
    sm = pool_s[starts]
    bm = pool_b[starts]
    gm = pool_g[starts]

    # Bucket sizing based on milestone years
    ms_by_y = _expand_milestones(request.milestones, request.horizon_years)
    near_out = sum(abs(a) for y in range(1, 4) for _, a in ms_by_y.get(y, []) if a < 0)
    mid_out = sum(abs(a) for y in range(4, 10) for _, a in ms_by_y.get(y, []) if a < 0)
    base_cap = float(request.initial_amount)
    w_s0 = float(np.clip(near_out / max(base_cap, 1.0), 0.10, 0.55)) if near_out > 0 else 0.10
    w_b0 = float(np.clip(mid_out / max(base_cap, 1.0), 0.15, max(0.15, 0.80 - w_s0))) if mid_out > 0 else 0.25
    w_g0 = max(0.0, 1.0 - w_s0 - w_b0)
    tot0 = w_g0 + w_b0 + w_s0
    w_g0, w_b0, w_s0 = w_g0 / tot0, w_b0 / tot0, w_s0 / tot0

    def _combine_sleeves(gw: float, bw: float, sw: float) -> list[Holding]:
        acc: dict[str, float] = {}
        for sleeve_w, hlist in ((gw, h_growth), (bw, h_bal), (sw, h_safety)):
            for h in hlist:
                acc[h.ticker] = acc.get(h.ticker, 0.0) + sleeve_w * h.weight
        tot = sum(acc.values()) or 1.0
        return [Holding(ticker=t, weight=round(w / tot, 4)) for t, w in sorted(acc.items(), key=lambda kv: kv[1], reverse=True) if w >= 0.01]

    # Dynamic 3-bucket schedule (shifts slightly toward safety as horizon ends)
    bucket_sched: list[tuple[float, float, float]] = []
    glide_sched: list[tuple[float, float, float]] = []
    for y in range(1, request.horizon_years + 1):
        rem = request.horizon_years - y
        # Bucket dynamic
        y_near = sum(abs(a) for yy in range(y, min(request.horizon_years + 1, y + 3)) for _, a in ms_by_y.get(yy, []) if a < 0)
        y_s = float(np.clip(0.10 + (0.20 if y_near > 0 else 0.0) + (0.25 if rem <= 2 else 0.0), 0.10, 0.60))
        y_b = float(np.clip(w_b0 + (0.10 if rem <= 6 else 0.0), 0.15, max(0.15, 0.90 - y_s)))
        y_g = max(0.0, 1.0 - y_s - y_b)
        bucket_sched.append((y_g, y_b, y_s))

        # Smooth Target-Date Glide Path with pre-milestone de-risking
        g_base = float(np.clip((rem / max(request.horizon_years, 1)) * 0.85, 0.15, 0.85))
        s_base = float(np.clip(0.10 + (1.0 - rem / max(request.horizon_years, 1)) * 0.45, 0.10, 0.55))
        # Dip defensively 1-2 years before major outlays (>= 15% of start)
        big_soon = any(abs(a) >= 0.15 * base_cap for yy in (y, y + 1) for _, a in ms_by_y.get(yy, []) if a < 0)
        if big_soon:
            g_base = max(0.10, g_base - 0.25)
            s_base = min(0.65, s_base + 0.25)
        b_base = max(0.10, 1.0 - g_base - s_base)
        gt = g_base + b_base + s_base
        glide_sched.append((g_base / gt, b_base / gt, s_base / gt))

    b_funded, b_surv, b_pts, b_ms_stats = _simulate_glide_mc(
        sm, bm, gm, bucket_sched, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, request.horizon_years, request.milestones
    )
    g_funded, g_surv, g_pts, g_ms_stats = _simulate_glide_mc(
        sm, bm, gm, glide_sched, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, request.horizon_years, request.milestones
    )

    h_bucket_y1 = _combine_sleeves(w_g0, w_b0, w_s0)
    h_glide_y1 = _combine_sleeves(*glide_sched[0])
    _, m_bucket = _eval_portfolio_exact("ms-bucket", "3-Bucket Milestone Plan", h_bucket_y1, enriched, rf_full, rf_eval, cpi_used)
    _, m_glide = _eval_portfolio_exact("ms-glide", "Target-Date Glide Path", h_glide_y1, enriched, rf_full, rf_eval, cpi_used)

    # Static baseline: user's current portfolio or classic 60/40
    if request.current_portfolio and all(h.ticker.upper().strip() in enriched.columns for h in request.current_portfolio.holdings):
        h_static = request.current_portfolio.holdings
        static_name = f"Static: {request.current_portfolio.name}"
    else:
        h_static = _dedup_holdings([(t_eq, 0.60), (t_bnd, 0.40)])
        static_name = "Static 60/40 Baseline"

    twr_st, m_static = _eval_portfolio_exact("ms-static", static_name, h_static, enriched, rf_full, rf_eval, cpi_used)
    pool_st = _build_monthly_block_pool(twr_st.loc[twr_st.index.intersection(common_idx)])
    st_m = pool_st[np.clip(starts, 0, len(pool_st) - 1)]
    st_sched = [(1.0, 0.0, 0.0)] * request.horizon_years
    st_funded, st_surv, st_pts, _ = _simulate_glide_mc(
        st_m, st_m, st_m, st_sched, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, request.horizon_years, request.milestones
    )

    strategies = [
        MilestoneStrategySummary(
            id="ms-bucket",
            name="3-Bucket Milestone Strategy",
            description="Segments near-term cash needs into Safety, mid-term into Balanced, and long-term into Growth.",
            all_milestones_funded_prob=round(b_funded, 4),
            survival_probability=round(b_surv, 4),
            p10_final=b_pts[-1].p10,
            p50_final=b_pts[-1].p50,
            p90_final=b_pts[-1].p90,
            holdings=h_bucket_y1,
            metrics=m_bucket,
        ),
        MilestoneStrategySummary(
            id="ms-glide",
            name="Target-Date Glide Path",
            description="Automatically de-risks as your horizon shrinks and ahead of major cash-out milestones.",
            all_milestones_funded_prob=round(g_funded, 4),
            survival_probability=round(g_surv, 4),
            p10_final=g_pts[-1].p10,
            p50_final=g_pts[-1].p50,
            p90_final=g_pts[-1].p90,
            holdings=h_glide_y1,
            metrics=m_glide,
        ),
        MilestoneStrategySummary(
            id="ms-static",
            name=static_name,
            description="Holds fixed weights throughout the entire horizon with no milestone de-risking.",
            all_milestones_funded_prob=round(st_funded, 4),
            survival_probability=round(st_surv, 4),
            p10_final=st_pts[-1].p10,
            p50_final=st_pts[-1].p50,
            p90_final=st_pts[-1].p90,
            holdings=h_static,
            metrics=m_static,
        ),
    ]
    winner = max(strategies, key=lambda s: (s.all_milestones_funded_prob, s.p10_final, s.p50_final))
    for s in strategies:
        s.is_recommended = s.id == winner.id

    buckets = [
        BucketAllocation(
            name="Bucket 1: Safety",
            horizon_label="Years 1–3 Outlays",
            target_dollars=round(base_cap * w_s0, 2),
            weight_pct=round(w_s0 * 100.0, 1),
            holdings=h_safety,
        ),
        BucketAllocation(
            name="Bucket 2: Balanced",
            horizon_label="Years 4–9 Outlays",
            target_dollars=round(base_cap * w_b0, 2),
            weight_pct=round(w_b0 * 100.0, 1),
            holdings=h_bal,
        ),
        BucketAllocation(
            name="Bucket 3: Growth",
            horizon_label="Years 10+ Compounding",
            target_dollars=round(base_cap * w_g0, 2),
            weight_pct=round(w_g0 * 100.0, 1),
            holdings=h_growth,
        ),
    ]
    rec_pts = g_pts if winner.id == "ms-glide" else (b_pts if winner.id == "ms-bucket" else g_pts)
    rec_ms_stats = g_ms_stats if winner.id == "ms-glide" else b_ms_stats
    note = (
        f"{winner.name} achieved the highest milestone-funding reliability "
        f"({winner.all_milestones_funded_prob * 100:.1f}%) with median ending wealth of ${winner.p50_final:,.0f}."
    )
    return MilestonePlanResponse(
        start_date=enriched.index[0].strftime("%Y-%m-%d"),
        end_date=enriched.index[-1].strftime("%Y-%m-%d"),
        horizon_years=request.horizon_years,
        recommended_id=winner.id,
        recommendation_note=note,
        strategies=strategies,
        buckets=buckets,
        glide_schedule=rec_pts,
        milestone_stats=rec_ms_stats,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #5 Blind A/B Trade-Off Picker (Revealed Preference Finder)
# ---------------------------------------------------------------------------

def run_tradeoff_candidates(
    request: TradeoffCandidatesRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> TradeoffCandidatesResponse:
    all_warnings = list(warnings or [])
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(prices_df, rf_series, cpi_series, request.inflation_adjusted)
    rets_full = prices_df.pct_change().dropna()
    if len(rets_full) < 60:
        raise ValueError("Need at least 60 trading days to build blind trade-off candidates.")
    rf_al = rf_eval.reindex(rets_full.index).ffill().bfill().fillna(0.0)
    rets_scr = _prescreen_universe(rets_full, rf_al, "max_sortino", max_assets=16)
    tickers = list(rets_scr.columns)

    archetypes = [
        ("ab-shield", "Ultra-Defensive Shield", "Capital Preservation", "Prioritizes sleeping soundly at night with shallowest crashes and fast recoveries.", "min_drawdown", 0.45),
        ("ab-cvar", "Tail-Risk Buffer", "Defensive Balanced", "Minimizes the worst 5% crash days while still steadily outpacing inflation.", "min_cvar", 0.40),
        ("ab-income", "Steady Paycheck", "Income-Focused", "Tilts toward dividend and bond cashflow for tangible yearly income.", "max_yield", 0.40),
        ("ab-allweather", "All-Regime Resilient", "All-Weather", "Built to avoid big blind spots across inflation, deflation, and growth regimes.", "all_regime", 0.40),
        ("ab-efficiency", "Risk-Adjusted Sweet Spot", "Balanced Optimizer", "Maximizes return per unit of downside volatility for smooth compounding.", "max_sortino", 0.45),
        ("ab-growth", "Long-Term Compounder", "Aggressive Growth", "Chases maximum long-term wealth in exchange for deeper temporary crashes.", "max_cagr", 0.55),
    ]
    candidates: list[TradeoffCandidate] = []
    base_seed = int(request.seed) if request.seed is not None else 42
    for idx, (cid, name, tag, desc, obj, max_w) in enumerate(archetypes):
        w, _, _ = solve_optimal_weights(
            daily_returns=rets_scr,
            rf_daily=rf_al,
            objective=obj,  # type: ignore[arg-type]
            max_single_weight=max_w,
            allow_leverage=False,
            seed=base_seed + idx,
            n_random_starts=3,
        )
        holdings = _prune_and_normalize(w, tickers, allow_leverage=False, min_abs=0.02)
        twr_e, m = _eval_portfolio_exact(cid, name, holdings, prices_df, rf_full, rf_eval, cpi_used)
        twr_idx = (1.0 + twr_e).cumprod()
        dds = compute_top_drawdowns(twr_idx, top_n=1)
        rec_months = round((dds[0].total_days / 30.4375), 1) if dds else 0.0
        _, p10, p50, p90 = _mc_fast_summary(
            twr_e, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, request.horizon_years, num_simulations=900, seed=base_seed + idx * 13
        )
        est_y = estimate_portfolio_yield(holdings)
        candidates.append(
            TradeoffCandidate(
                id=cid,
                name=name,
                profile_tag=tag,
                profile_description=desc,
                holdings=holdings,
                metrics=m,
                median_final_balance=round(p50, 2),
                p10_final_balance=round(p10, 2),
                p90_final_balance=round(p90, 2),
                worst_dollar_crash=round(abs(m.max_drawdown) * float(request.initial_amount), 2),
                max_recovery_months=rec_months,
                est_yield=round(est_y, 4),
                est_annual_income_yr1=round(est_y * float(request.initial_amount), 2),
                est_expense_ratio=round(_estimate_expense_ratio(holdings), 5),
            )
        )

    return TradeoffCandidatesResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        initial_amount=float(request.initial_amount),
        horizon_years=request.horizon_years,
        candidates=candidates,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #6 Future Passive Income & Retirement Paycheck Designer
# ---------------------------------------------------------------------------

def _sim_two_phase_paycheck(
    twr_daily: pd.Series,
    initial_amount: float,
    monthly_contribution: float,
    years_to_income: int,
    payout_years: int,
    target_monthly_income: float,
    num_simulations: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Return (success_prob, retirement_p50, retirement_p10, ending_p50)."""
    pool = _build_monthly_block_pool(twr_daily)
    n_hist = len(pool)
    acc_m = max(0, int(years_to_income) * 12)
    pay_m = max(12, int(payout_years) * 12)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_hist, size=(num_simulations, acc_m + pay_m))
    mults = pool[starts]

    bal = np.full(num_simulations, float(initial_amount), dtype=float)
    contrib = float(monthly_contribution)
    for m in range(acc_m):
        bal = (bal + contrib) * mults[:, m]

    ret_p10, ret_p50 = np.percentile(bal, [10, 50])
    wd = float(target_monthly_income)
    for m in range(acc_m, acc_m + pay_m):
        bal = np.where(bal > 0.0, np.maximum(bal - wd, 0.0) * mults[:, m], 0.0)
        bal = np.where(bal <= 1e-6, 0.0, bal)

    success = float(np.mean(bal > 0.0))
    end_p50 = float(np.percentile(bal, 50))
    return success, float(ret_p50), float(ret_p10), end_p50


def run_income_designer(
    request: IncomeDesignerRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> IncomeDesignerResponse:
    all_warnings = list(warnings or [])
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(prices_df, rf_series, cpi_series, request.inflation_adjusted)
    rets_df = prices_df.pct_change().dropna()
    if len(rets_df) < 60:
        raise ValueError("Need at least 60 trading days for income design.")
    rf_al = rf_eval.reindex(rets_df.index).ffill().bfill().fillna(0.0)
    tickers = list(rets_df.columns)

    specs = [
        ("inc-div", "dividend_growth", "Dividend Growth Core", "Quality dividend growers paired with core bonds for growing real income.", "max_sortino", 0.024, 0.35),
        ("inc-hy", "high_yield", "High-Yield Paycheck Blend", "Maximizes current cash yield while controlling downside volatility.", "max_yield", 0.032, 0.35),
        ("inc-swr", "balanced_swr", "Total-Return SWR Optimal", "Balances equities, bonds & gold to maximize safe sustainable withdrawals.", "all_regime", None, 0.40),
    ]

    options: list[IncomeOption] = []
    twr_map: dict[str, pd.Series] = {}
    base_seed = int(request.seed) if request.seed is not None else 42

    for idx, (oid, style_key, name, desc, obj, min_y, max_w) in enumerate(specs):
        w, _, _ = solve_optimal_weights(
            daily_returns=rets_df,
            rf_daily=rf_al,
            objective=obj,  # type: ignore[arg-type]
            max_single_weight=max_w,
            min_yield=min_y,
            allow_leverage=False,
            seed=base_seed + idx,
            n_random_starts=3,
        )
        holdings = _prune_and_normalize(w, tickers, allow_leverage=False, min_abs=0.02)
        twr_e, m = _eval_portfolio_exact(oid, name, holdings, prices_df, rf_full, rf_eval, cpi_used)
        twr_map[oid] = twr_e
        swr_res = compute_swr_analysis(twr_e, horizon_years=request.payout_years, inflation_adjusted=bool(cpi_used is not None))
        succ, ret_p50, ret_p10, end_p50 = _sim_two_phase_paycheck(
            twr_e,
            request.initial_amount,
            request.monthly_contribution,
            request.years_to_income,
            request.payout_years,
            request.target_monthly_income,
            request.num_simulations,
            base_seed + idx * 19,
        )
        est_y = estimate_portfolio_yield(holdings)
        est_div_mo = (ret_p50 * est_y) / 12.0
        safe_pay_p50 = (ret_p50 * max(swr_res.swr_95, 0.025)) / 12.0
        options.append(
            IncomeOption(
                id=oid,
                name=name,
                description=desc,
                holdings=holdings,
                metrics=m,
                est_yield=round(est_y, 4),
                est_expense_ratio=round(_estimate_expense_ratio(holdings), 5),
                swr_95=round(swr_res.swr_95, 4),
                paycheck_success_prob=round(succ, 4),
                retirement_p50=round(ret_p50, 2),
                retirement_p10=round(ret_p10, 2),
                ending_p50=round(end_p50, 2),
                est_monthly_dividends_at_start=round(est_div_mo, 2),
                safe_monthly_paycheck_p50=round(safe_pay_p50, 2),
            )
        )

    style_to_id = {"dividend_growth": "inc-div", "high_yield": "inc-hy", "balanced_swr": "inc-swr"}
    pref_id = style_to_id.get(request.income_style, "inc-swr")
    winner = max(
        options,
        key=lambda o: o.paycheck_success_prob + (0.02 if o.id == pref_id else 0.0),
    )
    for o in options:
        o.is_recommended = o.id == winner.id

    # Binary-search Gap Solver on recommended option
    w_twr = twr_map[winner.id]
    lo_p, hi_p = 0.0, max(request.target_monthly_income * 3.0, 2000.0)
    for _ in range(14):
        mid = 0.5 * (lo_p + hi_p)
        p_ok, _, _, _ = _sim_two_phase_paycheck(
            w_twr, request.initial_amount, request.monthly_contribution, request.years_to_income, request.payout_years, mid, 600, base_seed + 101
        )
        if p_ok >= 0.85:
            lo_p = mid
        else:
            hi_p = mid
    sust_85 = round(lo_p, 2)

    extra_mo: float | None = None
    extra_yrs: int | None = None
    meets_85 = winner.paycheck_success_prob >= 0.85
    if not meets_85:
        lo_s, hi_s = 0.0, max(request.monthly_contribution * 4.0, 10000.0)
        if _sim_two_phase_paycheck(
            w_twr, request.initial_amount, request.monthly_contribution + hi_s, request.years_to_income, request.payout_years, request.target_monthly_income, 600, base_seed + 202
        )[0] >= 0.85:
            for _ in range(14):
                mid = 0.5 * (lo_s + hi_s)
                if _sim_two_phase_paycheck(
                    w_twr, request.initial_amount, request.monthly_contribution + mid, request.years_to_income, request.payout_years, request.target_monthly_income, 600, base_seed + 202
                )[0] >= 0.85:
                    hi_s = mid
                else:
                    lo_s = mid
            extra_mo = round(hi_s, 0)
        for dy in range(1, 16):
            if _sim_two_phase_paycheck(
                w_twr, request.initial_amount, request.monthly_contribution, request.years_to_income + dy, request.payout_years, request.target_monthly_income, 500, base_seed + 303
            )[0] >= 0.85:
                extra_yrs = dy
                break
        parts = [f"Current plan hits {winner.paycheck_success_prob * 100:.0f}% survival (below 85%)."]
        if extra_mo is not None:
            parts.append(f"Add ~${extra_mo:,.0f}/mo savings")
        if extra_yrs is not None:
            parts.append(f"OR delay payout by {extra_yrs} yr(s)")
        parts.append(f"OR target ~${sust_85:,.0f}/mo for 85% confidence.")
        summary = " ".join(parts)
    else:
        summary = (
            f"On track! {winner.name} sustains ${request.target_monthly_income:,.0f}/mo with "
            f"{winner.paycheck_success_prob * 100:.1f}% probability (85%-confidence max: ${sust_85:,.0f}/mo)."
        )

    return IncomeDesignerResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        target_monthly_income=float(request.target_monthly_income),
        years_to_income=request.years_to_income,
        payout_years=request.payout_years,
        required_nest_egg_4pct=round((float(request.target_monthly_income) * 12.0) / 0.04, 2),
        recommended_id=winner.id,
        options=options,
        gap_advice=IncomeGapAdvice(
            meets_85_confidence=meets_85,
            summary=summary,
            extra_monthly_savings_needed=extra_mo,
            extra_years_to_delay=extra_yrs,
            sustainable_monthly_paycheck_85=sust_85,
        ),
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #8 Sequence-of-Returns "Bad Timing" Optimizer
# ---------------------------------------------------------------------------

def _eval_sequence_metrics(
    twr_daily: pd.Series,
    initial_amount: float,
    periodic_cashflow: float,
    cashflow_frequency: str,
    horizon_years: int,
    shock_mode: str,
    num_simulations: int,
    seed: int,
) -> tuple[float, float, float, float, float, float]:
    """Return (surv, early_crash_surv, p10_final, p50_final, early_crash_p50, seq_score)."""
    pool = _build_monthly_block_pool(twr_daily, block_size=21)
    n_hist = len(pool)
    n_months = max(12, int(horizon_years) * 12)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_hist, size=(num_simulations, n_months))
    sim_mult = pool[starts]

    flow = float(periodic_cashflow)
    is_m = cashflow_frequency == "monthly"
    is_a = cashflow_frequency == "annual"

    def _run_paths(mults: np.ndarray) -> np.ndarray:
        bal = np.full(mults.shape[0], float(initial_amount), dtype=float)
        for m in range(1, n_months + 1):
            if flow != 0.0 and (is_m or (is_a and (m - 1) % 12 == 0)):
                bal = np.where(bal > 0.0, np.maximum(bal + flow, 0.0), 0.0)
            bal = bal * mults[:, m - 1]
            bal = np.where(bal <= 1e-6, 0.0, bal)
        return bal

    base_bal = _run_paths(sim_mult)
    surv = float(np.mean(base_bal > 0.0))
    p10, p50 = np.percentile(base_bal, [10, 50])

    if shock_mode == "forced_year1_crash":
        # Find worst historical 12-month (~252 trading day) rolling factor
        arr = np.clip(np.nan_to_num(twr_daily.to_numpy(dtype=float), nan=0.0), -0.9999, 5.0)
        win_days = min(252, max(21, len(arr) // 2))
        log_r = np.log1p(arr)
        cs = np.concatenate([[0.0], np.cumsum(log_r)])
        win_sum = cs[win_days:] - cs[:-win_days]
        worst_start = int(np.argmin(win_sum))
        worst_yr_log = float(win_sum[worst_start])
        worst_mo_mult = float(np.exp(worst_yr_log / 12.0))
        shocked = sim_mult.copy()
        shocked[:, :12] = worst_mo_mult
        shock_bal = _run_paths(shocked)
        early_surv = float(np.mean(shock_bal > 0.0))
        early_p50 = float(np.percentile(shock_bal, 50))
    else:
        # Worst 10% of natural paths ranked by Years 1-3 (first 36 months)
        early_len = min(36, n_months)
        early_cum = np.prod(sim_mult[:, :early_len], axis=1)
        cutoff = float(np.percentile(early_cum, 10))
        mask = early_cum <= cutoff
        if not np.any(mask):
            mask = np.ones(num_simulations, dtype=bool)
        bad_bal = base_bal[mask]
        early_surv = float(np.mean(bad_bal > 0.0))
        early_p50 = float(np.percentile(bad_bal, 50))

    p10_ratio = float(np.clip(p10 / max(float(initial_amount), 1.0), 0.0, 2.5)) / 2.5
    seq_score = round(100.0 * (0.60 * early_surv + 0.25 * surv + 0.15 * p10_ratio), 1)
    return surv, early_surv, float(p10), float(p50), early_p50, seq_score


def run_sequence_optimizer(
    request: SequenceOptimizeRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
    universe_tickers: list[str] | None = None,
) -> SequenceOptimizeResponse:
    all_warnings = list(warnings or [])
    rf_full_raw = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    cp_syms = [h.ticker for h in request.current_portfolio.holdings] if request.current_portfolio else []
    enriched = materialize_synthetic_tickers(cp_syms, prices_df, rf_full_raw) if cp_syms else prices_df
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(enriched, rf_series, cpi_series, request.inflation_adjusted)

    opt_cols = [t for t in (universe_tickers or list(prices_df.columns)) if t in enriched.columns]
    rets_opt = enriched[opt_cols].pct_change().dropna()
    if len(rets_opt) < 60:
        raise ValueError("Need at least 60 trading days for sequence-of-returns analysis.")
    rf_al = rf_eval.reindex(rets_opt.index).ffill().bfill().fillna(0.0)
    rets_scr = _prescreen_universe(rets_opt, rf_al, "max_sortino", max_assets=16)
    tickers = list(rets_scr.columns)

    specs = [
        ("seq-mindd", "Min Drawdown Shield", "min_drawdown", None),
        ("seq-mincvar", "Min CVaR (5% Tail)", "min_cvar", None),
        ("seq-minvol", "Min Volatility", "min_volatility", None),
        ("seq-def8", "Defensive (8% Vol)", "max_sortino", 0.08),
        ("seq-rp", "Risk Parity (ERC)", "risk_parity", None),
        ("seq-allreg", "All-Regime Minimax", "all_regime", None),
        ("seq-sortino", "Max Sortino", "max_sortino", None),
        ("seq-cagr", "Max Growth", "max_cagr", None),
    ]
    base_seed = int(request.seed) if request.seed is not None else 42
    candidates: list[SequenceCandidate] = []
    for idx, (cid, name, obj, vcap) in enumerate(specs):
        w, _, _ = solve_optimal_weights(
            daily_returns=rets_scr,
            rf_daily=rf_al,
            objective=obj,  # type: ignore[arg-type]
            max_single_weight=0.45,
            max_volatility=vcap,
            allow_leverage=False,
            seed=base_seed + idx,
            n_random_starts=2,
        )
        holdings = _prune_and_normalize(w, tickers, allow_leverage=False, min_abs=0.02)
        twr_e, m = _eval_portfolio_exact(cid, name, holdings, enriched, rf_full, rf_eval, cpi_used)
        surv, e_surv, p10, p50, e_p50, s_score = _eval_sequence_metrics(
            twr_e, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, request.horizon_years, request.shock_mode, request.num_simulations, base_seed + idx * 17
        )
        candidates.append(
            SequenceCandidate(
                id=cid,
                name=name,
                holdings=holdings,
                metrics=m,
                survival_probability=round(surv, 4),
                early_crash_survival=round(e_surv, 4),
                p10_final_balance=round(p10, 2),
                median_final_balance=round(p50, 2),
                early_crash_p50=round(e_p50, 2),
                sequence_risk_score=s_score,
            )
        )

    candidates.sort(key=lambda c: (c.sequence_risk_score, c.early_crash_survival, c.p10_final_balance), reverse=True)
    winner = candidates[0]
    winner.is_recommended = True

    curr_cand: SequenceCandidate | None = None
    if request.current_portfolio and all(h.ticker.upper().strip() in enriched.columns for h in request.current_portfolio.holdings):
        cp = request.current_portfolio
        ctwr, cm = _eval_portfolio_exact("seq-curr", f"Current: {cp.name}", cp.holdings, enriched, rf_full, rf_eval, cpi_used)
        cs, ces, cp10, cp50, cep50, csc = _eval_sequence_metrics(
            ctwr, request.initial_amount, request.periodic_cashflow, request.cashflow_frequency, request.horizon_years, request.shock_mode, request.num_simulations, base_seed + 999
        )
        curr_cand = SequenceCandidate(
            id="seq-curr",
            name=f"Current: {cp.name}",
            holdings=cp.holdings,
            metrics=cm,
            survival_probability=round(cs, 4),
            early_crash_survival=round(ces, 4),
            p10_final_balance=round(cp10, 2),
            median_final_balance=round(cp50, 2),
            early_crash_p50=round(cep50, 2),
            sequence_risk_score=csc,
        )

    shock_lbl = "a worst-historical Year-1 crash" if request.shock_mode == "forced_year1_crash" else "the unluckiest 10% first-3-years sequences"
    note = (
        f"{winner.name} ranks #1 against {shock_lbl}: "
        f"{winner.early_crash_survival * 100:.1f}% early-crash survival & ${winner.p10_final_balance:,.0f} P10 ending wealth."
    )
    return SequenceOptimizeResponse(
        start_date=enriched.index[0].strftime("%Y-%m-%d"),
        end_date=enriched.index[-1].strftime("%Y-%m-%d"),
        horizon_years=request.horizon_years,
        shock_mode=request.shock_mode,
        recommended_id=winner.id,
        recommendation_note=note,
        candidates=candidates,
        current_portfolio=curr_cand,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #3 Famous Portfolios Blueprint Matcher
# ---------------------------------------------------------------------------

FAMOUS_BLUEPRINTS: list[dict[str, object]] = [
    {
        "id": "bp-bogle3",
        "name": "Bogleheads 3-Fund",
        "creator": "Jack Bogle / Community",
        "philosophy": "Ultra-simple, ultra-low-fee total market ownership across US, Intl & Bonds.",
        "sim_holdings": [("SPYSIM", 0.42), ("VXUSSIM", 0.18), ("BNDSIM", 0.40)],
        "etf_holdings": [("VTI", 0.42), ("VXUS", 0.18), ("BND", 0.40)],
    },
    {
        "id": "bp-6040",
        "name": "Classic 60/40 Balanced",
        "creator": "Traditional Institutional",
        "philosophy": "Time-tested US equity growth cushioned by investment-grade core bonds.",
        "sim_holdings": [("SPYSIM", 0.60), ("BNDSIM", 0.40)],
        "etf_holdings": [("VTI", 0.60), ("BND", 0.40)],
    },
    {
        "id": "bp-allweather",
        "name": "Ray Dalio All-Weather",
        "creator": "Bridgewater Associates",
        "philosophy": "Risk-balanced across growth, recession, inflation, and disinflation regimes.",
        "sim_holdings": [("SPYSIM", 0.30), ("TLTSIM", 0.40), ("IEFSIM", 0.15), ("GLDSIM", 0.15)],
        "etf_holdings": [("VTI", 0.30), ("TLT", 0.40), ("IEF", 0.15), ("GLD", 0.075), ("DBC", 0.075)],
    },
    {
        "id": "bp-butterfly",
        "name": "Golden Butterfly",
        "creator": "Tyler (Portfolio Charts)",
        "philosophy": "Equal 20% slices for remarkable stability and strong safe withdrawal rates.",
        "sim_holdings": [("SPYSIM", 0.20), ("IWMSIM", 0.20), ("TLTSIM", 0.20), ("SHYSIM", 0.20), ("GLDSIM", 0.20)],
        "etf_holdings": [("VTI", 0.20), ("VBR", 0.20), ("TLT", 0.20), ("SHY", 0.20), ("GLD", 0.20)],
    },
    {
        "id": "bp-permanent",
        "name": "Harry Browne Permanent",
        "creator": "Harry Browne",
        "philosophy": "Four equal 25% pillars engineered to weather any economic shock calmly.",
        "sim_holdings": [("SPYSIM", 0.25), ("TLTSIM", 0.25), ("BILSIM", 0.25), ("GLDSIM", 0.25)],
        "etf_holdings": [("VTI", 0.25), ("TLT", 0.25), ("BIL", 0.25), ("GLD", 0.25)],
    },
    {
        "id": "bp-buffett",
        "name": "Warren Buffett 90/10",
        "creator": "Warren Buffett",
        "philosophy": "Maximum simplicity: 90% S&P 500 compounding plus a 10% T-Bill buffer.",
        "sim_holdings": [("SPYSIM", 0.90), ("BILSIM", 0.10)],
        "etf_holdings": [("VOO", 0.90), ("BIL", 0.10)],
    },
    {
        "id": "bp-swensen",
        "name": "Swensen Yale Endowment",
        "creator": "David Swensen",
        "philosophy": "Equity-tilted endowment model diversifying across US, Intl, REITs & Treasuries.",
        "sim_holdings": [("SPYSIM", 0.30), ("VXUSSIM", 0.20), ("VNQSIM", 0.20), ("IEFSIM", 0.15), ("SHYSIM", 0.15)],
        "etf_holdings": [("VTI", 0.30), ("VXUS", 0.15), ("VWO", 0.05), ("VNQ", 0.20), ("IEF", 0.15), ("TIP", 0.15)],
    },
    {
        "id": "bp-larry",
        "name": "Larry Portfolio",
        "creator": "Larry Swedroe",
        "philosophy": "Pairs high-return small-cap equities with a large safe Treasury stabilizer.",
        "sim_holdings": [("IWMSIM", 0.20), ("VXUSSIM", 0.10), ("IEFSIM", 0.35), ("SHYSIM", 0.35)],
        "etf_holdings": [("VBR", 0.20), ("VXUS", 0.10), ("IEF", 0.35), ("SHY", 0.35)],
    },
    {
        "id": "bp-ivy5",
        "name": "Ivy 5 Equal-Weight",
        "creator": "Meb Faber",
        "philosophy": "Five equal 20% global asset classes capturing broad macro diversification.",
        "sim_holdings": [("SPYSIM", 0.20), ("VXUSSIM", 0.20), ("IEFSIM", 0.20), ("VNQSIM", 0.20), ("GLDSIM", 0.20)],
        "etf_holdings": [("VTI", 0.20), ("VXUS", 0.20), ("IEF", 0.20), ("VNQ", 0.20), ("DBC", 0.20)],
    },
    {
        "id": "bp-pinwheel",
        "name": "Pinwheel Portfolio",
        "creator": "Tyler (Portfolio Charts)",
        "philosophy": "All-weather growth tilt balancing stocks, international, REITs, bonds & gold.",
        "sim_holdings": [("SPYSIM", 0.15), ("IWMSIM", 0.15), ("VXUSSIM", 0.15), ("VNQSIM", 0.15), ("IEFSIM", 0.15), ("BILSIM", 0.15), ("GLDSIM", 0.10)],
        "etf_holdings": [("VTI", 0.15), ("VBR", 0.15), ("VXUS", 0.15), ("VNQ", 0.15), ("IEF", 0.15), ("BIL", 0.15), ("GLD", 0.10)],
    },
    {
        "id": "bp-divfortress",
        "name": "Dividend Growth Fortress",
        "creator": "Income / Quality School",
        "philosophy": "Durable dividend growers paired with Treasuries & gold for steady cashflow.",
        "sim_holdings": [("SCHDSIM", 0.45), ("VXUSSIM", 0.15), ("IEFSIM", 0.25), ("GLDSIM", 0.15)],
        "etf_holdings": [("SCHD", 0.45), ("VXUS", 0.15), ("IEF", 0.25), ("GLD", 0.15)],
    },
    {
        "id": "bp-global8020",
        "name": "Global Growth 80/20",
        "creator": "Modern Lifecycle",
        "philosophy": "Long-horizon global equity wealth engine with a 20% bond ballast.",
        "sim_holdings": [("SPYSIM", 0.50), ("VXUSSIM", 0.30), ("BNDSIM", 0.20)],
        "etf_holdings": [("VTI", 0.50), ("VXUS", 0.30), ("BND", 0.20)],
    },
]

_AC_VEC_ORDER = ("us_equity", "intl_equity", "fixed_income", "real_assets", "sector_equity")


def _asset_class_vector(holdings: list[Holding]) -> np.ndarray:
    vec = np.zeros(len(_AC_VEC_ORDER), dtype=float)
    ac_idx = {k: i for i, k in enumerate(_AC_VEC_ORDER)}
    for h in holdings:
        ac = _asset_class_of(h.ticker)
        vec[ac_idx.get(ac, 0)] += max(0.0, float(h.weight))
    tot = float(np.sum(vec))
    return vec / tot if tot > 1e-8 else vec


def run_blueprints_matcher(
    request: BlueprintsMatchRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> BlueprintsMatchResponse:
    all_warnings = list(warnings or [])
    rf_full_raw = rf_series.reindex(prices_df.index).ffill().bfill().fillna(0.0)
    cp_syms = [h.ticker for h in request.current_portfolio.holdings] if request.current_portfolio else []
    enriched = materialize_synthetic_tickers(cp_syms, prices_df, rf_full_raw) if cp_syms else prices_df
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(enriched, rf_series, cpi_series, request.inflation_adjusted)

    cols = set(enriched.columns)
    curr_twr: pd.Series | None = None
    curr_m: PortfolioMetrics | None = None
    curr_ac_vec: np.ndarray | None = None
    curr_name: str | None = None
    if request.current_portfolio and all(h.ticker.upper().strip() in cols for h in request.current_portfolio.holdings):
        cp = request.current_portfolio
        curr_name = cp.name
        curr_twr, curr_m = _eval_portfolio_exact("bp-curr", cp.name, cp.holdings, enriched, rf_full, rf_eval, cpi_used)
        curr_ac_vec = _asset_class_vector(cp.holdings)

    base_seed = int(request.seed) if request.seed is not None else 42
    items: list[BlueprintMatchItem] = []

    for idx, bp in enumerate(FAMOUS_BLUEPRINTS):
        raw_pairs: list[tuple[str, float]] = bp["sim_holdings"] if request.use_extended_sim else bp["etf_holdings"]  # type: ignore[assignment]
        kept = [(t, w) for t, w in raw_pairs if t in cols]
        if not kept:
            alt_pairs: list[tuple[str, float]] = bp["etf_holdings"] if request.use_extended_sim else bp["sim_holdings"]  # type: ignore[assignment]
            kept = [(t, w) for t, w in alt_pairs if t in cols]
        if not kept:
            continue
        w_tot = sum(w for _, w in kept) or 1.0
        holdings = [Holding(ticker=t, weight=round(w / w_tot, 4)) for t, w in kept]
        twr_e, m = _eval_portfolio_exact(str(bp["id"]), str(bp["name"]), holdings, enriched, rf_full, rf_eval, cpi_used)
        swr_res = compute_swr_analysis(twr_e, horizon_years=30, inflation_adjusted=bool(cpi_used is not None))
        _, p10, p50, _ = _mc_fast_summary(
            twr_e, request.initial_amount, 0.0, "annual", request.horizon_years, num_simulations=request.num_simulations, seed=base_seed + idx * 11
        )
        est_y = estimate_portfolio_yield(holdings)
        est_er = _estimate_expense_ratio(holdings)

        # Goal-tailored Fit Score (0..100)
        dd_excess = max(0.0, abs(m.max_drawdown) - float(request.max_drawdown_comfort))
        dd_pen = dd_excess * 140.0
        if request.goal == "capital_preservation":
            raw_fit = 82.0 + m.sortino * 16.0 - abs(m.max_drawdown) * 115.0 + m.cagr * 120.0
        elif request.goal == "retirement_swr":
            raw_fit = 40.0 + swr_res.swr_95 * 950.0 + m.sortino * 12.0 - abs(m.max_drawdown) * 55.0
        elif request.goal == "income":
            raw_fit = 42.0 + est_y * 1050.0 + m.sortino * 14.0 - abs(m.max_drawdown) * 45.0
        elif request.goal == "growth":
            raw_fit = 36.0 + m.cagr * 480.0 + m.sortino * 10.0 - dd_excess * 85.0
        else:  # balanced
            raw_fit = 46.0 + m.sortino * 22.0 + m.sharpe * 14.0 + m.cagr * 150.0 - abs(m.max_drawdown) * 42.0
        fit_score = round(float(np.clip(raw_fit - (0.0 if request.goal == "growth" else dd_pen), 5.0, 99.0)), 1)

        dna_sim: float | None = None
        if curr_twr is not None and curr_ac_vec is not None:
            common = curr_twr.index.intersection(twr_e.index)
            corr = 0.0
            if len(common) >= 30:
                c_val = float(curr_twr.loc[common].corr(twr_e.loc[common]))
                if not np.isnan(c_val):
                    corr = max(0.0, c_val)
            bp_vec = _asset_class_vector(holdings)
            denom = float(np.linalg.norm(curr_ac_vec) * np.linalg.norm(bp_vec))
            cos_s = float(np.dot(curr_ac_vec, bp_vec) / denom) if denom > 1e-8 else 0.0
            dna_sim = round(float(np.clip((0.60 * corr + 0.40 * cos_s) * 100.0, 0.0, 100.0)), 1)

        items.append(
            BlueprintMatchItem(
                id=str(bp["id"]),
                name=str(bp["name"]),
                creator=str(bp["creator"]),
                philosophy=str(bp["philosophy"]),
                holdings=holdings,
                metrics=m,
                est_yield=round(est_y, 4),
                est_expense_ratio=round(est_er, 5),
                swr_95=round(swr_res.swr_95, 4),
                p10_final=round(p10, 2),
                p50_final=round(p50, 2),
                goal_fit_score=fit_score,
                dna_similarity=dna_sim,
            )
        )

    if not items:
        raise ValueError("Not enough asset data available to benchmark the famous blueprints.")

    items.sort(key=lambda x: x.goal_fit_score, reverse=True)
    items[0].is_top_match = True
    top_id = items[0].id

    dna_twin_id: str | None = None
    if curr_twr is not None:
        twin = max(items, key=lambda x: x.dna_similarity if x.dna_similarity is not None else -1.0)
        twin.is_dna_twin = True
        dna_twin_id = twin.id
        summary = (
            f"Top match for {request.goal.replace('_', ' ')}: {items[0].name} (Fit {items[0].goal_fit_score:.0f}/100). "
            f"Your current portfolio's closest DNA twin is {twin.name} ({twin.dna_similarity:.0f}% match)."
        )
    else:
        summary = (
            f"Top match for {request.goal.replace('_', ' ')} (≤{int(round(request.max_drawdown_comfort * 100))}% DD comfort): "
            f"{items[0].name} (Fit {items[0].goal_fit_score:.0f}/100, Sortino {items[0].metrics.sortino:.2f})."
        )

    return BlueprintsMatchResponse(
        start_date=enriched.index[0].strftime("%Y-%m-%d"),
        end_date=enriched.index[-1].strftime("%Y-%m-%d"),
        horizon_years=request.horizon_years,
        top_match_id=top_id,
        dna_twin_id=dna_twin_id,
        summary_note=summary,
        current_metrics=curr_m,
        current_name=curr_name,
        blueprints=items,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# #2 Behavioral "Sleep-at-Night" Risk Quiz & Dollar-Pain Calibrator
# ---------------------------------------------------------------------------

def run_risk_quiz(
    request: RiskQuizRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> RiskQuizResponse:
    all_warnings = list(warnings or [])
    rf_full, rf_eval, cpi_used = _compute_real_rf_and_cpi(prices_df, rf_series, cpi_series, request.inflation_adjusted)
    rets_full = prices_df.pct_change().dropna()
    if len(rets_full) < 60:
        raise ValueError("Need at least 60 trading days to calibrate risk quiz portfolios.")
    rf_al = rf_eval.reindex(rets_full.index).ffill().bfill().fillna(0.0)
    rets_scr = _prescreen_universe(rets_full, rf_al, "max_sortino", max_assets=16)
    tickers = list(rets_scr.columns)

    # 1. Objective Risk Capacity (0..100): horizon + emergency fund + income stability
    h_pts = min(45.0, (float(request.horizon_years) / 20.0) * 45.0)
    ef_pts = min(30.0, (float(request.emergency_fund_months) / 12.0) * 30.0)
    inc_map = {"retired": 8.0, "variable": 10.0, "moderate": 18.0, "very_stable": 25.0}
    cap_score = round(float(np.clip(h_pts + ef_pts + inc_map.get(request.income_stability, 18.0), 5.0, 100.0)), 1)

    # 2. Emotional Risk Tolerance (0..100): crash reaction + dollar pain limit + experience
    rx_map = {"sell_all": 10.0, "sell_some": 28.0, "hold_nervous": 52.0, "hold_calm": 76.0, "buy_more": 96.0}
    exp_map = {"beginner": 35.0, "intermediate": 65.0, "experienced": 90.0}
    pain_pts = float(np.clip(((request.max_dollar_pain_pct - 0.05) / 0.50) * 90.0 + 10.0, 10.0, 100.0))
    tol_score = round(
        float(np.clip(0.50 * rx_map.get(request.crash_reaction, 52.0) + 0.35 * pain_pts + 0.15 * exp_map.get(request.investing_experience, 65.0), 5.0, 100.0)),
        1,
    )

    # Conservative blend leaning toward the lower of capacity and tolerance
    budget = round(float(0.55 * min(cap_score, tol_score) + 0.45 * 0.5 * (cap_score + tol_score)), 1)

    mismatch_warning: str | None = None
    if tol_score > cap_score + 20.0:
        mismatch_warning = (
            f"Safety-First Heads-Up: Your emotional risk appetite ({tol_score:.0f}/100) is higher than your "
            f"financial capacity ({cap_score:.0f}/100) based on horizon/emergency fund/income stability. "
            f"We anchored your target risk budget down to {budget:.0f}/100 to prevent forced selling."
        )
    elif cap_score > tol_score + 20.0:
        mismatch_warning = (
            f"Comfort-First Heads-Up: Your finances could support higher risk ({cap_score:.0f}/100), but your "
            f"sleep-at-night comfort is lower ({tol_score:.0f}/100). Staying near {budget:.0f}/100 helps you avoid "
            f"panic-selling during bear markets."
        )

    if budget < 28:
        persona_title = "Capital Protector"
        persona_summary = "Prioritizes sleeping soundly and protecting principal over chasing top bull-market returns."
    elif budget < 46:
        persona_title = "Steady Guardian"
        persona_summary = "Balances modest inflation-beating growth with strong drawdown defense and fast recoveries."
    elif budget < 64:
        persona_title = "Balanced All-Weather Builder"
        persona_summary = "Seeks smooth multi-decade compounding while capping painful crash depth to stay invested."
    elif budget < 80:
        persona_title = "Disciplined Compounder"
        persona_summary = "Accepts meaningful bear-market swings in exchange for strong long-term real wealth growth."
    else:
        persona_title = "Resilient Growth Seeker"
        persona_summary = "High capacity and emotional composure to ride out deep drawdowns for maximum wealth."

    cal_dd = float(np.clip(min(request.max_dollar_pain_pct, 0.10 + (budget / 100.0) * 0.34), 0.10, 0.48))
    cal_vol = float(np.clip(0.055 + (budget / 100.0) * 0.125, 0.055, 0.185))

    specs = [
        ("rq-calm", "Sleep Cushion", "Extra-Calm Alternative", "Lower drawdown and faster recovery if you want zero stress in crashes.", "min_drawdown", max(0.08, cal_dd * 0.75), max(0.05, cal_vol * 0.78), False),
        ("rq-match", "Calibrated Match", "Your Sleep-at-Night Sweet Spot", "Tuned directly to your risk capacity, crash composure, and dollar pain ceiling.", "max_sortino", cal_dd, cal_vol, True),
        ("rq-stretch", "Growth Stretch", "Higher-Growth Stretch", "Extra upside potential — check the worst dollar crash below to be sure you wouldn't sell.", "max_cagr" if budget >= 45 else "max_sharpe", min(0.55, cal_dd * 1.28), min(0.24, cal_vol * 1.28), False),
    ]

    amt = float(request.investment_amount)
    base_seed = int(request.seed) if request.seed is not None else 42
    portfolios: list[RiskQuizPortfolio] = []

    for idx, (pid, tier, name, desc, obj, dd_cap, vol_cap, is_rec) in enumerate(specs):
        w, _, _ = solve_optimal_weights(
            daily_returns=rets_scr,
            rf_daily=rf_al,
            objective=obj,  # type: ignore[arg-type]
            max_single_weight=0.45,
            max_volatility=vol_cap,
            max_drawdown=dd_cap,
            allow_leverage=False,
            seed=base_seed + idx,
            n_random_starts=3,
        )
        holdings = _prune_and_normalize(w, tickers, allow_leverage=False, min_abs=0.02)
        twr_e, m = _eval_portfolio_exact(pid, name, holdings, prices_df, rf_full, rf_eval, cpi_used)
        twr_idx = (1.0 + twr_e).cumprod()
        dds = compute_top_drawdowns(twr_idx, top_n=1)
        worst_loss = abs(m.max_drawdown) * amt
        trough = max(0.0, amt - worst_loss)
        worst_lbl = f"{dds[0].start_date} → {dds[0].trough_date}" if dds else None
        rec_mo = round(dds[0].total_days / 30.4375, 1) if dds else 0.0
        bad_yr_loss = abs(min(0.0, m.worst_year if m.worst_year is not None else -m.volatility)) * amt
        good_yr_gain = max(0.0, m.best_year if m.best_year is not None else m.cagr + m.volatility) * amt
        _, p10, p50, _ = _mc_fast_summary(
            twr_e, amt, 0.0, "annual", request.horizon_years, num_simulations=900, seed=base_seed + idx * 17
        )
        portfolios.append(
            RiskQuizPortfolio(
                id=pid,
                tier=tier,
                name=name,
                description=desc,
                holdings=holdings,
                metrics=m,
                worst_dollar_loss=round(worst_loss, 2),
                trough_balance=round(trough, 2),
                worst_period_label=worst_lbl,
                max_recovery_months=rec_mo,
                bad_year_dollar_loss=round(bad_yr_loss, 2),
                good_year_dollar_gain=round(good_yr_gain, 2),
                median_horizon_wealth=round(p50, 2),
                p10_horizon_wealth=round(p10, 2),
                est_yield=round(estimate_portfolio_yield(holdings), 4),
                is_recommended=is_rec,
            )
        )

    return RiskQuizResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        investment_amount=amt,
        horizon_years=request.horizon_years,
        persona_title=persona_title,
        persona_summary=persona_summary,
        risk_capacity_score=cap_score,
        risk_tolerance_score=tol_score,
        overall_risk_budget=budget,
        mismatch_warning=mismatch_warning,
        calibrated_max_drawdown=round(cal_dd, 4),
        calibrated_target_vol=round(cal_vol, 4),
        portfolios=portfolios,
        warnings=all_warnings,
    )
