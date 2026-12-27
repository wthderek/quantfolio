from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from app.config import TRADING_DAYS_PER_YEAR
from app.data.universe import STOCK_OPTIMIZATION_DISCLAIMER, UNIVERSE_BY_TICKER
from app.engine.backtester import simulate_portfolio
from app.engine.metrics import MACRO_REGIMES, compute_metrics
from app.engine.tax_yield import estimate_portfolio_yield, get_estimated_yield
from app.models.schemas import (
    FrontierPoint,
    Holding,
    OptimizationObjective,
    PortfolioInput,
    PortfolioMetrics,
    RebalanceFrequency,
    SuggestedPortfolio,
    SuggestRequest,
    SuggestResponse,
)

OBJECTIVE_LABELS: dict[OptimizationObjective, str] = {
    "max_sortino": "Max Sortino",
    "max_sharpe": "Max Sharpe",
    "min_volatility": "Min Volatility",
    "min_drawdown": "Min Drawdown",
    "max_cagr": "Max CAGR",
    "risk_parity": "Risk Parity (ERC)",
    "hrp": "Hierarchical Risk Parity",
    "all_regime": "All-Regime Resilient",
    "min_cvar": "Min CVaR (5% Tail)",
    "max_omega": "Max Omega Ratio",
    "max_yield": "Risk-Adjusted Income",
}


def estimate_shrunk_covariance(daily_returns: pd.DataFrame) -> np.ndarray:
    """Annualized covariance matrix regularized with exact analytical Ledoit-Wolf shrinkage (pure NumPy)."""
    x = daily_returns.to_numpy(dtype=float)
    t_obs, p = x.shape
    if p == 1:
        var = float(np.var(x[:, 0], ddof=1)) if t_obs > 1 else 0.0
        return np.array([[max(var * TRADING_DAYS_PER_YEAR, 1e-8)]], dtype=float)
    if t_obs < 2:
        return np.eye(p, dtype=float) * 1e-4
    try:
        xc = x - np.mean(x, axis=0, keepdims=True)
        emp_cov = (xc.T @ xc) / float(t_obs)
        mu = float(np.trace(emp_cov)) / float(p)
        delta_sq = float(np.sum((emp_cov - mu * np.eye(p)) ** 2))
        x2 = xc * xc
        beta_num = float(np.sum((x2.T @ x2) / float(t_obs) - emp_cov * emp_cov))
        beta_sq = beta_num / float(t_obs)
        shrinkage = float(np.clip(beta_sq / max(delta_sq, 1e-18), 0.0, 1.0)) if delta_sq > 1e-18 else 1.0
        cov = ((1.0 - shrinkage) * emp_cov + shrinkage * mu * np.eye(p)) * TRADING_DAYS_PER_YEAR
    except Exception:
        cov = np.cov(x, rowvar=False, ddof=1) * TRADING_DAYS_PER_YEAR
    # Ensure symmetry & positive definiteness
    cov = 0.5 * (cov + cov.T)
    diag_floor = np.eye(cov.shape[0]) * 1e-8
    return cov + diag_floor


def _portfolio_stats_fast(
    w: np.ndarray,
    rets_np: np.ndarray,
    rf_np: np.ndarray,
    cov_ann: np.ndarray,
    daily_spread: float,
) -> tuple[float, float, float, float, float]:
    """
    Fast annualized (cagr, vol, sharpe, sortino, max_drawdown) approximation for SLSQP.
    Matches daily cash yield / margin borrow spread semantics.
    """
    port_r = rets_np @ w
    sum_w = float(np.sum(w))
    cash_w = 1.0 - sum_w
    if cash_w >= 0.0:
        port_r = port_r + cash_w * rf_np
    else:
        port_r = port_r + cash_w * (rf_np + daily_spread)
    short_w = float(np.sum(np.abs(np.minimum(w, 0.0))))
    if short_w > 0.0:
        port_r = port_r - short_w * daily_spread

    # Annualized log CAGR
    clipped = np.clip(port_r, -0.999999, None)
    ann_log = float(np.mean(np.log1p(clipped)) * TRADING_DAYS_PER_YEAR)
    cagr = float(np.expm1(ann_log))

    # Regularized annualized volatility from Ledoit-Wolf covariance
    vol = float(np.sqrt(max(float(w @ cov_ann @ w), 1e-12)))

    # Excess return stats
    excess = port_r - rf_np
    ann_ex = float(np.mean(excess) * TRADING_DAYS_PER_YEAR)
    ex_std = float(np.std(excess, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(excess) > 1 else 0.0
    sharpe = ann_ex / max(ex_std, 1e-8)

    downside = np.minimum(excess, 0.0)
    down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = ann_ex / max(down_dev, 1e-8)

    # Max drawdown from cumulative wealth curve
    wealth = np.cumprod(1.0 + clipped)
    peak = np.maximum.accumulate(wealth)
    dd = (wealth / np.maximum(peak, 1e-12)) - 1.0
    max_dd = float(np.min(dd))  # negative

    return cagr, vol, sharpe, sortino, max_dd


def _compute_hrp_weights(daily_returns: pd.DataFrame) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado, 2016)."""
    n = daily_returns.shape[1]
    if n == 1:
        return np.array([1.0], dtype=float)
    cov = estimate_shrunk_covariance(daily_returns)
    corr = daily_returns.corr().fillna(0.0).to_numpy(dtype=float)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    sort_ix = list(leaves_list(link))

    def _cluster_var(indices: list[int]) -> float:
        sub_cov = cov[np.ix_(indices, indices)]
        diag = np.maximum(np.diag(sub_cov), 1e-10)
        ivp = (1.0 / diag)
        ivp = ivp / np.sum(ivp)
        return float(ivp @ sub_cov @ ivp)

    weights = np.ones(n, dtype=float)
    clusters: list[list[int]] = [sort_ix]
    while clusters:
        next_clusters: list[list[int]] = []
        for c in clusters:
            if len(c) <= 1:
                continue
            mid = len(c) // 2
            left = c[:mid]
            right = c[mid:]
            var_l = _cluster_var(left)
            var_r = _cluster_var(right)
            alpha = 1.0 - var_l / max(var_l + var_r, 1e-12)
            weights[left] *= alpha
            weights[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    s = float(np.sum(weights))
    return weights / s if s > 0 else np.ones(n) / n


def _compute_risk_parity_weights(
    cov_ann: np.ndarray,
    max_single_weight: float,
) -> np.ndarray:
    """Equal Risk Contribution solver with upper weight cap."""
    n = cov_ann.shape[0]
    if n == 1:
        return np.array([1.0], dtype=float)

    eff_cap = max(max_single_weight, 1.0 / n + 1e-4)
    bounds = [(0.0, min(1.0, eff_cap)) for _ in range(n)]
    target_share = 1.0 / n

    def _obj(w: np.ndarray) -> float:
        port_var = max(float(w @ cov_ann @ w), 1e-12)
        mrc = cov_ann @ w
        rc = (w * mrc) / port_var
        return float(np.sum((rc - target_share) ** 2))

    inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov_ann), 1e-10))
    x0 = np.clip(inv_vol / np.sum(inv_vol), 0.0, eff_cap)
    x0 = x0 / np.sum(x0)

    res = minimize(
        _obj,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 300, "ftol": 1e-10},
    )
    w = np.clip(res.x if res.success else x0, 0.0, eff_cap)
    s = float(np.sum(w))
    return w / s if s > 0 else np.ones(n) / n


def _prune_and_normalize(
    weights: np.ndarray,
    tickers: list[str],
    allow_leverage: bool,
    min_abs: float = 0.01,
    target_sum: float | None = None,
) -> list[Holding]:
    """Drop tiny dust allocations (<1%), preserve target exposure/leverage, and sort descending."""
    w = np.array(weights, dtype=float)
    orig_sum = float(np.sum(w))
    if target_sum is None:
        target_sum = orig_sum if allow_leverage else 1.0

    # Keep weights >= min_abs; fallback to largest weight if all pruned
    keep = np.abs(w) >= min_abs
    if not np.any(keep):
        keep[int(np.argmax(np.abs(w)))] = True
    w = np.where(keep, w, 0.0)

    cur_sum = float(np.sum(w))
    if abs(cur_sum) > 1e-8:
        w = w * (target_sum / cur_sum)
    else:
        w[int(np.argmax(keep))] = target_sum

    holdings = [
        Holding(ticker=t, weight=round(float(val), 4))
        for t, val in zip(tickers, w)
        if abs(val) >= 0.0005
    ]
    holdings.sort(key=lambda h: abs(h.weight), reverse=True)
    return holdings


def _enforce_max_holdings(
    holdings: list[Holding],
    max_holdings: int | None,
    allow_leverage: bool = False,
) -> list[Holding]:
    if not max_holdings or len(holdings) <= max_holdings:
        return holdings
    orig_sum = sum(h.weight for h in holdings)
    target_sum = orig_sum if allow_leverage else 1.0
    kept = sorted(holdings, key=lambda h: abs(h.weight), reverse=True)[:max_holdings]
    cur_sum = sum(h.weight for h in kept)
    if abs(cur_sum) <= 1e-8:
        return kept
    return [Holding(ticker=h.ticker, weight=round(h.weight * (target_sum / cur_sum), 4)) for h in kept]


def _estimate_expense_ratio(holdings: list[Holding]) -> float:
    total_abs = sum(abs(h.weight) for h in holdings)
    if total_abs <= 1e-8:
        return 0.0
    return sum(
        abs(h.weight) * (UNIVERSE_BY_TICKER[h.ticker].expense_ratio if h.ticker in UNIVERSE_BY_TICKER else 0.0)
        for h in holdings
    )


def _apply_stock_return_shrinkage(
    daily_returns: pd.DataFrame,
    intensity: float = 0.50,
) -> pd.DataFrame:
    """
    Shrink individual stock mean returns toward the cross-sectional stock mean
    (James-Stein-inspired) to reduce hindsight domination by extreme past winners.
    Volatility and correlations are preserved exactly.
    """
    stock_cols = [
        c for c in daily_returns.columns
        if (UNIVERSE_BY_TICKER.get(c) is not None and UNIVERSE_BY_TICKER[c].instrument_type == "stock")
    ]
    if len(stock_cols) < 2:
        return daily_returns
    out = daily_returns.copy()
    sub = out[stock_cols]
    col_means = sub.mean(axis=0)
    grand_mean = float(col_means.mean())
    for c in stock_cols:
        shift = intensity * (grand_mean - float(col_means[c]))
        out[c] = out[c] + shift
    return out


def _build_stock_constraints_and_bounds(
    tickers: list[str],
    universe_mode: str,
    max_single_weight: float,
    max_single_stock_weight: float,
    max_sector_weight: float,
    allow_leverage: bool,
    max_leverage: float,
) -> tuple[list[float], list[dict]]:
    """Build per-asset upper bounds and GICS sector caps."""
    n = len(tickers)
    stock_indices = [
        i for i, t in enumerate(tickers)
        if UNIVERSE_BY_TICKER.get(t) is not None and UNIVERSE_BY_TICKER[t].instrument_type == "stock"
    ]
    has_stocks = len(stock_indices) > 0
    has_etfs = len(stock_indices) < n

    stock_cap = min(max_single_weight, max_single_stock_weight)
    if not has_etfs and has_stocks and not allow_leverage:
        stock_cap = max(stock_cap, 1.0 / max(1, len(stock_indices)) + 0.01)

    upper_bounds = []
    for i, t in enumerate(tickers):
        meta = UNIVERSE_BY_TICKER.get(t)
        if meta is not None and meta.instrument_type == "stock":
            upper_bounds.append(min(max_leverage if allow_leverage else 1.0, stock_cap))
        else:
            upper_bounds.append(min(max_leverage if allow_leverage else 1.0, max_single_weight))

    extra_cons: list[dict] = []

    # Sector caps for individual stocks when >= 2 stocks share a sector
    if has_stocks:
        by_sector: dict[str, list[int]] = {}
        for i in stock_indices:
            meta = UNIVERSE_BY_TICKER.get(tickers[i])
            sec = (meta.sector or meta.category) if meta else None
            if sec:
                by_sector.setdefault(sec, []).append(i)
        # Ensure feasibility in stocks_only when few sectors exist
        n_sectors = max(1, len(by_sector))
        eff_sector_cap = max(max_sector_weight, (1.0 / n_sectors + 0.02) if not has_etfs else max_sector_weight)
        for idxs in by_sector.values():
            if len(idxs) >= 2:
                idx_copy = list(idxs)
                extra_cons.append({
                    "type": "ineq",
                    "fun": lambda w, s=idx_copy, cap=eff_sector_cap: float(cap - np.sum(w[s])),
                })

    return upper_bounds, extra_cons


def solve_optimal_weights(
    daily_returns: pd.DataFrame,
    rf_daily: pd.Series,
    objective: OptimizationObjective = "max_sortino",
    max_single_weight: float = 0.45,
    allow_leverage: bool = False,
    max_leverage: float = 1.5,
    max_volatility: float | None = None,
    max_drawdown: float | None = None,
    min_cagr: float | None = None,
    min_sharpe: float | None = None,
    min_sortino: float | None = None,
    min_yield: float | None = None,
    margin_spread: float = 0.015,
    extra_constraints: list[dict] | None = None,
    per_asset_upper_bounds: list[float] | None = None,
    seed: int = 42,
    n_random_starts: int = 5,
) -> tuple[np.ndarray, bool, str | None]:
    """
    Solve constrained portfolio optimization with multi-start SLSQP and
    nearest-feasible penalty fallback when strict targets cannot be satisfied.
    """
    tickers = list(daily_returns.columns)
    n = len(tickers)
    if n == 0:
        raise ValueError("Cannot optimize empty asset universe.")
    if n == 1:
        w = np.array([min(1.0, max_single_weight) if not allow_leverage else 1.0], dtype=float)
        return w / max(np.sum(w), 1e-8), True, None

    rets_np = daily_returns.to_numpy(dtype=float)
    rf_np = rf_daily.reindex(daily_returns.index).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    cov_ann = estimate_shrunk_covariance(daily_returns)
    daily_spread = float(margin_spread) / TRADING_DAYS_PER_YEAR

    mu_ann = np.mean(rets_np, axis=0) * TRADING_DAYS_PER_YEAR
    ex_rets_np = rets_np - rf_np[:, None]
    mu_ex_ann = np.mean(ex_rets_np, axis=0) * TRADING_DAYS_PER_YEAR

    # Fast weekly-compounded proxy arrays for path-dependent SLSQP loops on very long histories
    if len(rets_np) > 1500 and (
        objective in ("max_sortino", "min_drawdown", "min_cvar", "max_omega", "all_regime", "max_yield")
        or max_drawdown is not None
    ):
        step = 5
        n_full = (len(rets_np) // step) * step
        opt_rets_np = np.expm1(
            np.log1p(np.clip(rets_np[:n_full], -0.9999, None)).reshape(-1, step, n).sum(axis=1)
        )
        opt_rf_np = np.expm1(
            np.log1p(np.clip(rf_np[:n_full], -0.9999, None)).reshape(-1, step).sum(axis=1)
        )
        periods_per_year = float(TRADING_DAYS_PER_YEAR) / step
        opt_ex_np = opt_rets_np - opt_rf_np[:, None]
    else:
        opt_rets_np = rets_np
        opt_rf_np = rf_np
        opt_ex_np = ex_rets_np
        periods_per_year = float(TRADING_DAYS_PER_YEAR)

    # Special closed-form / dedicated solvers when no tight target constraints are active
    has_metric_constraints = any(
        v is not None for v in (max_volatility, max_drawdown, min_cagr, min_sharpe, min_sortino, min_yield)
    )
    yield_vec = np.array([get_estimated_yield(t) for t in tickers], dtype=float)
    if objective == "hrp" and not allow_leverage and not has_metric_constraints and not extra_constraints:
        w_hrp = _compute_hrp_weights(daily_returns)
        if np.max(w_hrp) <= max_single_weight + 1e-6:
            return w_hrp, True, None
        # Apply iterative cap and re-normalize
        w_cap = np.minimum(w_hrp, max_single_weight)
        rem = 1.0 - float(np.sum(w_cap))
        free = w_cap < max_single_weight - 1e-6
        if rem > 1e-6 and np.any(free):
            for _ in range(10):
                free = w_cap < max_single_weight - 1e-6
                if rem <= 1e-6 or not np.any(free):
                    break
                add = rem * (w_cap[free] / max(float(np.sum(w_cap[free])), 1e-12))
                new_vals = np.minimum(w_cap[free] + add, max_single_weight)
                rem -= float(np.sum(new_vals - w_cap[free]))
                w_cap[free] = new_vals
        return w_cap / max(float(np.sum(w_cap)), 1e-8), True, None

    if objective == "risk_parity" and not allow_leverage and not has_metric_constraints and not extra_constraints:
        return _compute_risk_parity_weights(cov_ann, max_single_weight), True, None

    # Bounds
    if per_asset_upper_bounds is not None and len(per_asset_upper_bounds) == n:
        low_b = -0.25 if allow_leverage else 0.0
        eff_max_w = float(max(per_asset_upper_bounds))
        bounds = [(low_b, float(ub)) for ub in per_asset_upper_bounds]
    elif allow_leverage:
        eff_max_w = max(max_single_weight, max_leverage / n)
        bounds = [(-0.25, min(max_leverage, eff_max_w)) for _ in range(n)]
    else:
        eff_max_w = max(max_single_weight, 1.0 / n + 1e-4)
        bounds = [(0.0, min(1.0, eff_max_w)) for _ in range(n)]

    # Base exposure constraints
    constraints: list[dict] = []
    if allow_leverage:
        constraints.append({"type": "ineq", "fun": lambda w: max_leverage - float(np.sum(np.abs(w)))})
        constraints.append({"type": "ineq", "fun": lambda w: float(np.sum(w)) - 0.1})
    else:
        constraints.append({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)})

    if extra_constraints:
        constraints.extend(extra_constraints)

    # Metric inequality constraints (>= 0 means satisfied)
    def _penalty(w: np.ndarray) -> float:
        cagr, vol, sharpe, sortino, max_dd = _portfolio_stats_fast(w, rets_np, rf_np, cov_ann, daily_spread)
        pen = 0.0
        if max_volatility is not None and vol > max_volatility:
            pen += ((vol - max_volatility) / max(max_volatility, 0.01)) ** 2
        if max_drawdown is not None and abs(max_dd) > max_drawdown:
            pen += ((abs(max_dd) - max_drawdown) / max(max_drawdown, 0.01)) ** 2
        if min_cagr is not None and cagr < min_cagr:
            pen += ((min_cagr - cagr) / max(abs(min_cagr), 0.02)) ** 2
        if min_sharpe is not None and sharpe < min_sharpe:
            pen += ((min_sharpe - sharpe) / max(abs(min_sharpe), 0.25)) ** 2
        if min_sortino is not None and sortino < min_sortino:
            pen += ((min_sortino - sortino) / max(abs(min_sortino), 0.35)) ** 2
        if min_yield is not None:
            py = float(np.maximum(w, 0.0) @ yield_vec)
            if py < min_yield:
                pen += ((min_yield - py) / max(min_yield, 0.005)) ** 2
        return pen

    if max_volatility is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: max_volatility - float(np.sqrt(max(float(w @ cov_ann @ w), 1e-12))),
            }
        )
    if max_drawdown is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: max_drawdown - abs(_portfolio_stats_fast(w, rets_np, rf_np, cov_ann, daily_spread)[4]),
            }
        )
    if min_cagr is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: _portfolio_stats_fast(w, rets_np, rf_np, cov_ann, daily_spread)[0] - min_cagr,
            }
        )
    if min_sharpe is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: _portfolio_stats_fast(w, rets_np, rf_np, cov_ann, daily_spread)[2] - min_sharpe,
            }
        )
    if min_sortino is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: _portfolio_stats_fast(w, rets_np, rf_np, cov_ann, daily_spread)[3] - min_sortino,
            }
        )
    if min_yield is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: float(np.maximum(w, 0.0) @ yield_vec) - min_yield,
            }
        )

    regime_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if objective == "all_regime":
        idx_dates = daily_returns.index
        for _, _, s_str, e_str in MACRO_REGIMES:
            mask = (idx_dates >= pd.Timestamp(s_str)) & (idx_dates <= pd.Timestamp(e_str))
            if int(np.sum(mask)) >= 60:
                regime_slices.append((rets_np[mask], rf_np[mask], cov_ann))
        if len(regime_slices) < 2 and len(rets_np) >= 120:
            k = len(rets_np) // 3
            regime_slices = [
                (rets_np[:k], rf_np[:k], cov_ann),
                (rets_np[k : 2 * k], rf_np[k : 2 * k], cov_ann),
                (rets_np[2 * k :], rf_np[2 * k :], cov_ann),
            ]

    def _objective_fn(w: np.ndarray) -> float:
        # Fast analytical / matrix-only objectives (zero full-history cumprod overhead)
        if objective == "min_volatility":
            return float(w @ cov_ann @ w)
        if objective == "risk_parity":
            port_var = max(float(w @ cov_ann @ w), 1e-12)
            rc = (w * (cov_ann @ w)) / port_var
            return float(np.sum((rc - 1.0 / n) ** 2))
        if not allow_leverage:
            if objective == "max_sharpe" or objective == "hrp":
                vol = float(np.sqrt(max(float(w @ cov_ann @ w), 1e-12)))
                return -float(w @ mu_ex_ann) / max(vol, 1e-6)
            if objective == "max_cagr":
                return -(float(w @ mu_ann) - 0.5 * float(w @ cov_ann @ w))
            if objective == "max_sortino":
                port_ex = opt_ex_np @ w
                down = np.minimum(port_ex, 0.0)
                down_dev = float(np.sqrt(np.mean(down * down) * periods_per_year))
                return -(float(np.mean(port_ex)) * periods_per_year) / max(down_dev, 1e-8)
            if objective == "min_cvar":
                port_r = opt_rets_np @ w
                q05 = float(np.percentile(port_r, 5))
                tail = port_r[port_r <= q05]
                vol = float(np.sqrt(max(float(w @ cov_ann @ w), 1e-12)))
                cvar_loss = -float(np.mean(tail)) * np.sqrt(periods_per_year) if len(tail) > 0 else 0.0
                return cvar_loss + 0.02 * vol
            if objective == "max_omega":
                excess = opt_ex_np @ w
                gains = float(np.sum(np.maximum(excess, 0.0)))
                losses = float(np.sum(np.maximum(-excess, 0.0)))
                return -min(gains / max(losses, 1e-8), 20.0)

        # Path-based or leveraged objectives
        cagr, vol, sharpe, sortino, max_dd = _portfolio_stats_fast(w, rets_np, rf_np, cov_ann, daily_spread)
        if objective == "max_sortino":
            return -sortino
        if objective == "max_sharpe" or objective == "hrp":
            return -sharpe
        if objective == "min_drawdown":
            return abs(max_dd) + 0.05 * vol
        if objective == "max_cagr":
            return -cagr
        if objective == "all_regime":
            if not regime_slices:
                return -sortino
            scores = [
                _portfolio_stats_fast(w, sr, srf, scov, daily_spread)[3]
                for sr, srf, scov in regime_slices
            ]
            return -(float(np.min(scores)) + 0.25 * float(np.mean(scores)))
        if objective == "min_cvar":
            port_r = rets_np @ w
            cash_w = 1.0 - float(np.sum(w))
            port_r = port_r + (cash_w * rf_np if cash_w >= 0.0 else cash_w * (rf_np + daily_spread))
            q05 = float(np.percentile(port_r, 5))
            tail = port_r[port_r <= q05]
            cvar_loss = -float(np.mean(tail)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(tail) > 0 else 0.0
            return cvar_loss + 0.02 * vol
        if objective == "max_omega":
            port_r = rets_np @ w
            cash_w = 1.0 - float(np.sum(w))
            port_r = port_r + (cash_w * rf_np if cash_w >= 0.0 else cash_w * (rf_np + daily_spread))
            excess = port_r - rf_np
            gains = float(np.sum(np.maximum(excess, 0.0)))
            losses = float(np.sum(np.maximum(-excess, 0.0)))
            omega = min(gains / max(losses, 1e-8), 20.0)
            return -omega
        if objective == "max_yield":
            py = float(np.maximum(w, 0.0) @ yield_vec)
            return -(py * 15.0 + float(np.clip(sortino, -1.0, 3.0)) * 0.8 - 2.0 * vol)
        return -sortino

    # Multi-start initial guesses
    rng = np.random.default_rng(seed)
    eq = np.ones(n, dtype=float) / n
    inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov_ann), 1e-10))
    iv = inv_vol / np.sum(inv_vol)

    starts: list[np.ndarray] = [eq, iv]
    if allow_leverage:
        starts.append(iv * min(max_leverage, 1.25))
    for _ in range(max(0, int(n_random_starts))):
        rand_w = rng.dirichlet(np.ones(n))
        starts.append(np.clip(rand_w, 0.0, eff_max_w))

    best_w: np.ndarray | None = None
    best_val = float("inf")
    tol_pen = 1e-3

    for x0 in starts:
        x0_norm = x0 / max(float(np.sum(x0)), 1e-8) if not allow_leverage else x0
        res = minimize(
            _objective_fn,
            x0_norm,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 120, "ftol": 1e-6},
        )
        cand = res.x
        if np.any(np.isnan(cand)) or np.any(np.isinf(cand)):
            continue
        if _penalty(cand) <= tol_pen and res.fun < best_val:
            # Verify base exposure constraints roughly hold
            sum_ok = abs(np.sum(cand) - 1.0) < 0.02 if not allow_leverage else np.sum(np.abs(cand)) <= max_leverage + 0.02
            if sum_ok:
                best_val = float(res.fun)
                best_w = cand

    if best_w is not None:
        return best_w, True, None

    # Nearest-feasible fallback: minimize weighted constraint violation + small objective tie-break
    base_constraints: list[dict] = []
    if allow_leverage:
        base_constraints.append({"type": "ineq", "fun": lambda w: max_leverage - float(np.sum(np.abs(w)))})
        base_constraints.append({"type": "ineq", "fun": lambda w: float(np.sum(w)) - 0.1})
    else:
        base_constraints.append({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)})
    if extra_constraints:
        base_constraints.extend(extra_constraints)

    def _fallback_obj(w: np.ndarray) -> float:
        return 100.0 * _penalty(w) + 0.1 * _objective_fn(w)

    fb_best_w = eq
    fb_best_val = float("inf")
    for x0 in starts[:4]:
        res = minimize(
            _fallback_obj,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=base_constraints,
            options={"maxiter": 120, "ftol": 1e-6},
        )
        if np.any(np.isnan(res.x)) or np.any(np.isinf(res.x)):
            continue
        if res.fun < fb_best_val:
            fb_best_val = float(res.fun)
            fb_best_w = res.x

    # Check if fallback actually satisfied everything
    if _penalty(fb_best_w) <= tol_pen:
        return fb_best_w, True, None

    cagr, vol, sharpe, sortino, max_dd = _portfolio_stats_fast(fb_best_w, rets_np, rf_np, cov_ann, daily_spread)
    note = (
        f"Exact constraints could not be met simultaneously over this history. "
        f"Showing the closest feasible portfolio (CAGR {cagr*100:.1f}%, Vol {vol*100:.1f}%, "
        f"Max DD {max_dd*100:.1f}%, Sharpe {sharpe:.2f}, Sortino {sortino:.2f})."
    )
    return fb_best_w, False, note


def compute_efficient_frontier(
    daily_returns: pd.DataFrame,
    rf_daily: pd.Series,
    max_single_weight: float = 0.45,
    margin_spread: float = 0.015,
    n_points: int = 20,
) -> list[FrontierPoint]:
    """Trace the long-only constrained Efficient Frontier curve using analytical gradients."""
    n = daily_returns.shape[1]
    if n < 2:
        return []
    rets_np = daily_returns.to_numpy(dtype=float)
    rf_np = rf_daily.reindex(daily_returns.index).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    cov_ann = estimate_shrunk_covariance(daily_returns)
    mu_ann = np.mean(rets_np, axis=0) * TRADING_DAYS_PER_YEAR
    daily_spread = float(margin_spread) / TRADING_DAYS_PER_YEAR
    eff_cap = max(max_single_weight, 1.0 / n + 1e-4)
    bounds = [(0.0, min(1.0, eff_cap)) for _ in range(n)]
    eq_w = np.ones(n, dtype=float) / n
    eq_con = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    # Fast analytical-gradient anchors for min-variance and max-return
    res_min = minimize(
        lambda w: float(w @ cov_ann @ w),
        eq_w,
        jac=lambda w: 2.0 * (cov_ann @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=eq_con,
        options={"maxiter": 100, "ftol": 1e-7},
    )
    w_min = res_min.x if (res_min.success and not np.any(np.isnan(res_min.x))) else eq_w

    res_max = minimize(
        lambda w: -float(w @ mu_ann),
        eq_w,
        jac=lambda w: -mu_ann,
        method="SLSQP",
        bounds=bounds,
        constraints=eq_con,
        options={"maxiter": 100, "ftol": 1e-7},
    )
    w_max = res_max.x if (res_max.success and not np.any(np.isnan(res_max.x))) else eq_w

    low_vol = float(np.sqrt(max(float(w_min @ cov_ann @ w_min), 1e-12)))
    high_vol = max(float(np.sqrt(max(float(w_max @ cov_ann @ w_max), 1e-12))), low_vol + 0.01)
    vol_grid = np.linspace(low_vol, high_vol, n_points)

    frontier: list[FrontierPoint] = []
    last_w = w_min
    for target_vol in vol_grid:
        cons = [
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            {"type": "ineq", "fun": lambda w, tv=target_vol: tv - float(np.sqrt(max(float(w @ cov_ann @ w), 1e-12)))},
        ]
        res = minimize(
            lambda w: -float(w @ mu_ann),
            last_w,
            jac=lambda w: -mu_ann,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 80, "ftol": 1e-6},
        )
        cand = res.x if (res.success and not np.any(np.isnan(res.x))) else last_w
        last_w = cand
        cagr, vol, sharpe, sortino, _ = _portfolio_stats_fast(cand, rets_np, rf_np, cov_ann, daily_spread)
        frontier.append(
            FrontierPoint(
                volatility=round(float(vol), 5),
                cagr=round(float(cagr), 5),
                sharpe=round(float(sharpe), 4),
                sortino=round(float(sortino), 4),
                kind="frontier",
            )
        )

    # Deduplicate near-identical points and sort by volatility
    frontier.sort(key=lambda pt: pt.volatility)
    dedup: list[FrontierPoint] = []
    for pt in frontier:
        if not dedup or abs(pt.volatility - dedup[-1].volatility) > 0.0015 or abs(pt.cagr - dedup[-1].cagr) > 0.0015:
            dedup.append(pt)
    return dedup


def evaluate_holdings_exact(
    portfolio_id: str,
    name: str,
    holdings: list[Holding],
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
    rebalance_frequency: RebalanceFrequency = "annual",
    rebalance_band: float = 0.05,
    margin_spread: float = 0.015,
    cpi_series: pd.Series | None = None,
) -> PortfolioMetrics:
    """Evaluate a candidate portfolio through the exact Backtester simulation engine."""
    p = PortfolioInput(
        id=portfolio_id,
        name=name,
        holdings=holdings,
        rebalance_frequency=rebalance_frequency,
        rebalance_band=rebalance_band,
    )
    w_s, twr_s, contrib = simulate_portfolio(
        portfolio=p,
        prices_df=prices_df,
        rf_daily=rf_daily,
        initial_amount=10000.0,
        margin_spread=margin_spread,
        cpi_series=cpi_series,
    )
    rf_eval = rf_daily.reindex(twr_s.index).ffill().bfill().fillna(0.0)
    if cpi_series is not None:
        cpi_al = cpi_series.reindex(twr_s.index).interpolate(method="time").ffill().bfill()
        cpi_ratio = (cpi_al / cpi_al.shift(1)).fillna(1.0)
        rf_eval = ((1.0 + rf_eval) / cpi_ratio) - 1.0
        rf_eval.iloc[0] = 0.0
    return compute_metrics(
        twr_daily_returns=twr_s.iloc[1:] if len(twr_s) > 1 else twr_s,
        rf_daily=rf_eval,
        wealth_series=w_s,
        initial_amount=10000.0,
        total_contributions=contrib,
    )


def _prescreen_universe(
    daily_returns: pd.DataFrame,
    rf_daily: pd.Series,
    objective: OptimizationObjective,
    max_assets: int = 32,
) -> pd.DataFrame:
    """
    Fast objective-aware & diversity-aware pre-screening when evaluating 35-160+ ETFs.
    Keeps top performers for the objective, leaders per asset class, lowest-volatility assets,
    and lowest-correlation diversifiers so SLSQP stays crisp (~2-4s) and well-conditioned.
    """
    if daily_returns.shape[1] <= max_assets:
        return daily_returns

    rf_np = rf_daily.reindex(daily_returns.index).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    ew_ret = daily_returns.mean(axis=1).to_numpy(dtype=float)

    stats: dict[str, dict[str, float]] = {}
    for col in daily_returns.columns:
        r = daily_returns[col].to_numpy(dtype=float)
        clipped = np.clip(r, -0.999999, None)
        cagr = float(np.expm1(np.mean(np.log1p(clipped)) * TRADING_DAYS_PER_YEAR))
        vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 else 0.0
        excess = r - rf_np
        ann_ex = float(np.mean(excess) * TRADING_DAYS_PER_YEAR)
        ex_std = float(np.std(excess, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(excess) > 1 else 0.0
        sharpe = ann_ex / max(ex_std, 1e-8)
        downside = np.minimum(excess, 0.0)
        down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
        sortino = ann_ex / max(down_dev, 1e-8)
        wealth = np.cumprod(1.0 + clipped)
        peak = np.maximum.accumulate(wealth)
        max_dd = float(np.min((wealth / np.maximum(peak, 1e-12)) - 1.0))
        corr = float(np.corrcoef(r, ew_ret)[0, 1]) if np.std(r) > 1e-12 and np.std(ew_ret) > 1e-12 else 0.5
        if np.isnan(corr):
            corr = 0.5
        stats[col] = {
            "cagr": cagr,
            "vol": vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "abs_dd": abs(max_dd),
            "corr": corr,
        }

    def _obj_score(t: str) -> float:
        s = stats[t]
        if objective == "max_sortino":
            return s["sortino"]
        if objective == "max_sharpe":
            return s["sharpe"]
        if objective == "min_volatility":
            return -s["vol"]
        if objective == "min_drawdown":
            return -s["abs_dd"]
        if objective == "max_cagr":
            return s["cagr"]
        if objective in ("risk_parity", "hrp"):
            return (1.0 - s["corr"]) * 0.5 + np.clip(s["sharpe"], -1.0, 3.0) * 0.5
        if objective == "all_regime":
            return (1.0 - s["corr"]) * 0.45 + np.clip(min(s["sharpe"], s["sortino"]), -1.0, 3.0) * 0.55
        if objective == "min_cvar":
            return -s["abs_dd"] * 0.6 - s["vol"] * 0.4
        if objective == "max_omega":
            return s["sortino"] * 0.6 + s["sharpe"] * 0.4
        if objective == "max_yield":
            return get_estimated_yield(t) * 30.0 + float(np.clip(s["sortino"], -1.0, 3.0)) * 0.5
        return s["sortino"]

    selected: list[str] = []
    seen: set[str] = set()

    def _add(ticker: str) -> None:
        if ticker not in seen and len(selected) < max_assets:
            selected.append(ticker)
            seen.add(ticker)

    # 1. Best leaders per asset class (for ETFs) or GICS sector (for stocks) for diversity
    by_group: dict[str, list[str]] = {}
    for col in daily_returns.columns:
        meta = UNIVERSE_BY_TICKER.get(col)
        if meta is not None and meta.instrument_type == "stock":
            grp = f"stock:{meta.sector or meta.category}"
        else:
            grp = f"etf:{meta.asset_class if meta else 'other'}"
        by_group.setdefault(grp, []).append(col)
    for grp_key, grp_tickers in by_group.items():
        grp_sorted = sorted(grp_tickers, key=_obj_score, reverse=True)
        keep_n = 2 if grp_key.startswith("stock:") else 3
        for t in grp_sorted[:keep_n]:
            _add(t)

    # 2. Lowest-correlation diversifiers (gold, Treasuries, managed futures, cash)
    for t in sorted(daily_returns.columns, key=lambda c: stats[c]["corr"])[:6]:
        _add(t)

    # 3. Lowest-volatility anchors
    for t in sorted(daily_returns.columns, key=lambda c: stats[c]["vol"])[:5]:
        _add(t)

    # 4. Fill remaining slots with top objective scorers
    for t in sorted(daily_returns.columns, key=_obj_score, reverse=True):
        _add(t)
        if len(selected) >= max_assets:
            break

    return daily_returns[selected]


def suggest_portfolios(
    request: SuggestRequest,
    prices_df: pd.DataFrame,
    rf_series: pd.Series,
    cpi_series: pd.Series | None = None,
    warnings: list[str] | None = None,
) -> SuggestResponse:
    """Generate optimal portfolio + 2-3 frontier alternatives + Efficient Frontier plot."""
    all_warnings = list(warnings or [])
    evaluated_count = int(prices_df.shape[1])
    full_daily_rets = prices_df.pct_change().dropna()
    rf_aligned = rf_series.reindex(full_daily_rets.index).ffill().bfill().fillna(0.0)
    daily_rets = _prescreen_universe(full_daily_rets, rf_aligned, request.objective, max_assets=20)
    tickers = list(daily_rets.columns)
    if evaluated_count > len(tickers):
        all_warnings.append(
            f"Pre-screened {evaluated_count} eligible assets down to the top {len(tickers)} diverse candidates for fast optimization."
        )

    has_stocks = any(
        UNIVERSE_BY_TICKER.get(t) is not None and UNIVERSE_BY_TICKER[t].instrument_type == "stock"
        for t in tickers
    )
    opt_daily_rets = (
        _apply_stock_return_shrinkage(daily_rets, intensity=0.50)
        if (has_stocks and request.shrink_stock_returns)
        else daily_rets
    )
    upper_bounds, stock_constraints = _build_stock_constraints_and_bounds(
        tickers=tickers,
        universe_mode=request.universe_mode,
        max_single_weight=request.max_single_weight,
        max_single_stock_weight=request.max_single_stock_weight,
        max_sector_weight=request.max_sector_weight,
        allow_leverage=request.allow_leverage,
        max_leverage=request.max_leverage,
    )
    disclaimer = STOCK_OPTIMIZATION_DISCLAIMER if (request.universe_mode != "etfs_only" or has_stocks) else None
    cpi_used = cpi_series.reindex(prices_df.index).ffill().bfill() if (request.inflation_adjusted and cpi_series is not None) else None

    # Primary optimal portfolio
    w_opt, feasible, note = solve_optimal_weights(
        daily_returns=opt_daily_rets,
        rf_daily=rf_aligned,
        objective=request.objective,
        max_single_weight=request.max_single_weight,
        allow_leverage=request.allow_leverage,
        max_leverage=request.max_leverage,
        max_volatility=request.max_volatility,
        max_drawdown=request.max_drawdown,
        min_cagr=request.min_cagr,
        min_sharpe=request.min_sharpe,
        min_sortino=request.min_sortino,
        min_yield=request.min_yield,
        margin_spread=request.margin_spread,
        extra_constraints=stock_constraints if stock_constraints else None,
        per_asset_upper_bounds=upper_bounds if has_stocks else None,
        n_random_starts=2,
    )
    h_opt = _enforce_max_holdings(
        _prune_and_normalize(w_opt, tickers, request.allow_leverage),
        request.max_holdings,
        request.allow_leverage,
    )
    m_opt = evaluate_holdings_exact(
        "sug-optimal",
        f"Optimal ({OBJECTIVE_LABELS[request.objective]})",
        h_opt,
        prices_df,
        rf_series,
        rebalance_frequency=request.rebalance_frequency,
        rebalance_band=request.rebalance_band,
        margin_spread=request.margin_spread,
        cpi_series=cpi_used,
    )

    suggestions: list[SuggestedPortfolio] = [
        SuggestedPortfolio(
            id="sug-optimal",
            name=f"Optimal ({OBJECTIVE_LABELS[request.objective]})",
            description=(
                "Best match for your selected objective with Ledoit-Wolf shrinkage"
                + (" and stock/sector/return-shrinkage guardrails." if has_stocks else ".")
            ),
            objective_label=OBJECTIVE_LABELS[request.objective],
            holdings=h_opt,
            metrics=m_opt,
            est_yield=round(estimate_portfolio_yield(h_opt), 4),
            est_expense_ratio=round(_estimate_expense_ratio(h_opt), 5),
            is_optimal=True,
        )
    ]

    # Build 2-3 diverse frontier alternatives
    alt_specs: list[tuple[str, OptimizationObjective, str, str]] = [
        ("sug-min-vol", "min_volatility", "Conservative (Min Vol)", "Lowest historical portfolio volatility with single-asset caps."),
        ("sug-max-sharpe", "max_sharpe", "Balanced (Max Sharpe)", "Highest risk-adjusted excess return per unit of total volatility."),
        ("sug-max-sortino", "max_sortino", "Downside-Focused (Max Sortino)", "Maximizes excess return per unit of downside deviation."),
        ("sug-hrp", "hrp", "Resilient (HRP)", "Hierarchical Risk Parity clustering for out-of-sample stability."),
    ]

    added = 0
    for aid, obj, title, desc in alt_specs:
        if obj == request.objective or added >= 3:
            continue
        w_alt, _, _ = solve_optimal_weights(
            daily_returns=opt_daily_rets,
            rf_daily=rf_aligned,
            objective=obj,
            max_single_weight=request.max_single_weight,
            allow_leverage=False if obj == "hrp" else request.allow_leverage,
            max_leverage=request.max_leverage,
            margin_spread=request.margin_spread,
            extra_constraints=stock_constraints if (stock_constraints and obj != "hrp") else None,
            per_asset_upper_bounds=upper_bounds if (has_stocks and obj != "hrp") else None,
            seed=42 + added,
            n_random_starts=1,
        )
        h_alt = _enforce_max_holdings(
            _prune_and_normalize(w_alt, tickers, False if obj == "hrp" else request.allow_leverage),
            request.max_holdings,
            False if obj == "hrp" else request.allow_leverage,
        )
        m_alt = evaluate_holdings_exact(
            aid,
            title,
            h_alt,
            prices_df,
            rf_series,
            rebalance_frequency=request.rebalance_frequency,
            rebalance_band=request.rebalance_band,
            margin_spread=request.margin_spread,
            cpi_series=cpi_used,
        )
        suggestions.append(
            SuggestedPortfolio(
                id=aid,
                name=title,
                description=desc,
                objective_label=OBJECTIVE_LABELS[obj],
                holdings=h_alt,
                metrics=m_alt,
                est_yield=round(estimate_portfolio_yield(h_alt), 4),
                est_expense_ratio=round(_estimate_expense_ratio(h_alt), 5),
                is_optimal=False,
            )
        )
        added += 1

    frontier = compute_efficient_frontier(
        daily_returns=opt_daily_rets,
        rf_daily=rf_aligned,
        max_single_weight=request.max_single_weight,
        margin_spread=request.margin_spread,
        n_points=12,
    )
    for sp in suggestions:
        frontier.append(
            FrontierPoint(
                volatility=round(sp.metrics.volatility, 5),
                cagr=round(sp.metrics.cagr, 5),
                sharpe=round(sp.metrics.sharpe, 4),
                sortino=round(sp.metrics.sortino, 4),
                label=sp.name,
                kind="optimal" if sp.is_optimal else "alternative",
            )
        )

    return SuggestResponse(
        start_date=prices_df.index[0].strftime("%Y-%m-%d"),
        end_date=prices_df.index[-1].strftime("%Y-%m-%d"),
        feasible=feasible,
        feasibility_note=note,
        universe_mode=request.universe_mode,
        universe_tickers=tickers,
        evaluated_count=evaluated_count,
        stock_disclaimer=disclaimer,
        oos_validation=None,
        frontier=frontier,
        portfolios=suggestions,
        warnings=all_warnings,
    )
