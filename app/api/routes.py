from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import time
import uuid
from fastapi import APIRouter, HTTPException, Query

from app.config import CACHE_TTL_HOURS, SQLITE_PATH
from app.data.cache import SQLiteMarketCache
from app.data.provider import MarketDataError, MarketDataProvider, YahooFredDataProvider
from app.data.universe import (
    ALL_UNIVERSE_ASSETS,
    CURATED_UNIVERSE,
    PRESET_PORTFOLIOS,
    get_core_tickers,
    get_suggest_universe_tickers,
)
from app.data.simulator import SIMULATED_SPECS, SIMULATED_UNIVERSE_ASSETS
from app.engine.advanced import run_goal_optimizer, run_walk_forward
from app.engine.analyzer import run_portfolio_analysis, run_portfolio_wizard
from app.engine.backtester import parse_ticker_spec, run_backtest
from app.engine.future_planner import (
    run_blueprints_matcher,
    run_income_designer,
    run_macro_outlook_optimizer,
    run_milestone_planner,
    run_regime_readiness,
    run_risk_quiz,
    run_sequence_optimizer,
    run_tradeoff_candidates,
)
from app.engine.improver import improve_portfolio
from app.engine.montecarlo import run_monte_carlo
from app.engine.optimizer import suggest_portfolios
from app.engine.quant_lab import run_parameter_sweep, run_resampled_optimization
from app.models.schemas import (
    TICKER_RE,
    AnalyzeRequest,
    AnalyzeResponse,
    BacktestRequest,
    BacktestResponse,
    BlueprintMatchItem,
    BlueprintsMatchRequest,
    BlueprintsMatchResponse,
    GoalOptimizeRequest,
    GoalOptimizeResponse,
    ImproveRequest,
    ImproveResponse,
    IncomeDesignerRequest,
    IncomeDesignerResponse,
    MacroOutlookRequest,
    MacroOutlookResponse,
    MilestonePlanRequest,
    MilestonePlanResponse,
    MonteCarloRequest,
    MonteCarloResponse,
    PortfolioInput,
    PortfolioMetrics,
    RegimeReadinessRequest,
    RegimeReadinessResponse,
    ResampledOptimizeRequest,
    ResampledOptimizeResponse,
    RiskQuizRequest,
    RiskQuizResponse,
    SavedPortfolioCreate,
    SavedPortfolioListResponse,
    SavedPortfolioRecord,
    SavedPortfolioUpdate,
    SequenceOptimizeRequest,
    SequenceOptimizeResponse,
    SuggestRequest,
    SuggestResponse,
    SweepRequest,
    SweepResponse,
    TradeoffCandidatesRequest,
    TradeoffCandidatesResponse,
    UniverseAsset,
    UniverseResponse,
    WalkForwardRequest,
    WalkForwardResponse,
    WizardRequest,
    WizardResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

_cache = SQLiteMarketCache(SQLITE_PATH)
_provider: MarketDataProvider = YahooFredDataProvider(cache=_cache, ttl_hours=CACHE_TTL_HOURS)


def get_provider() -> MarketDataProvider:
    return _provider


@router.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "quantfolio-backend"}


@router.get("/universe", response_model=UniverseResponse)
def get_universe() -> UniverseResponse:
    assets = _cache.list_etf_universe(min_aum_billions=1.0)
    return UniverseResponse(assets=assets or ALL_UNIVERSE_ASSETS, presets=PRESET_PORTFOLIOS)


@router.get("/tickers/search")
def search_tickers(q: str = Query("", max_length=32)) -> dict[str, object]:
    query = q.strip().upper()
    all_assets = _cache.list_etf_universe(min_aum_billions=1.0) or ALL_UNIVERSE_ASSETS
    matches: list[UniverseAsset] = []
    if not query:
        matches = all_assets[:25]
    else:
        for asset in all_assets:
            if (
                query in asset.ticker
                or query in asset.name.upper()
                or query in asset.category.upper()
                or query in asset.asset_class.upper()
            ):
                matches.append(asset)
    is_valid_custom = bool(query and TICKER_RE.match(query) and all(a.ticker != query for a in matches))
    return {
        "query": query,
        "matches": [m.model_dump() for m in matches[:20]],
        "allow_custom": is_valid_custom,
    }


@router.post("/backtest", response_model=BacktestResponse)
def backtest_endpoint(request: BacktestRequest) -> BacktestResponse:
    base_tickers: list[str] = [parse_ticker_spec(request.benchmark)[0]]
    has_tactical = False
    for p in request.portfolios:
        for h in p.holdings:
            base_tickers.append(parse_ticker_spec(h.ticker)[0])
        if p.tactical and p.tactical.mode != "none":
            has_tactical = True
            base_tickers.append(parse_ticker_spec(p.tactical.signal_ticker)[0])
            if p.tactical.defensive_ticker.upper() != "CASH":
                base_tickers.append(parse_ticker_spec(p.tactical.defensive_ticker)[0])

    # Pull extra history before start_date so 200D/252D tactical indicators warm up cleanly
    fetch_start = request.start_date
    if has_tactical and request.start_date:
        try:
            warmup_dt = datetime.strptime(request.start_date, "%Y-%m-%d") - timedelta(days=420)
            fetch_start = warmup_dt.strftime("%Y-%m-%d")
        except ValueError:
            fetch_start = request.start_date

    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=base_tickers,
            start_date=fetch_start,
            end_date=request.end_date,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_backtest(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
            eval_start_date=request.start_date if has_tactical else None,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Backtest failed")
        raise HTTPException(status_code=500, detail=f"Backtest error: {exc}") from exc


@router.post("/montecarlo", response_model=MonteCarloResponse)
def montecarlo_endpoint(request: MonteCarloRequest) -> MonteCarloResponse:
    p = request.portfolio
    base_tickers: list[str] = [parse_ticker_spec(h.ticker)[0] for h in p.holdings]
    has_tactical = bool(p.tactical and p.tactical.mode != "none")
    if has_tactical and p.tactical is not None:
        base_tickers.append(parse_ticker_spec(p.tactical.signal_ticker)[0])
        if p.tactical.defensive_ticker.upper() != "CASH":
            base_tickers.append(parse_ticker_spec(p.tactical.defensive_ticker)[0])

    fetch_start = request.start_date
    if has_tactical and request.start_date:
        try:
            warmup_dt = datetime.strptime(request.start_date, "%Y-%m-%d") - timedelta(days=420)
            fetch_start = warmup_dt.strftime("%Y-%m-%d")
        except ValueError:
            fetch_start = request.start_date

    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=base_tickers,
            start_date=fetch_start,
            end_date=request.end_date,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_monte_carlo(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
            eval_start_date=request.start_date if has_tactical else None,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Monte Carlo simulation failed")
        raise HTTPException(status_code=500, detail=f"Monte Carlo error: {exc}") from exc


@router.post("/suggest", response_model=SuggestResponse)
def suggest_endpoint(request: SuggestRequest) -> SuggestResponse:
    if request.use_extended_sim and request.universe_mode == "etfs_only":
        allowed_ac = set(request.asset_classes)
        lev_skip = set() if request.allow_leverage else {"UPROSIM", "SSOSIM", "TQQQSIM", "QLDSIM", "TMFSIM"}
        sim_pool = [
            a for a in SIMULATED_UNIVERSE_ASSETS
            if a.asset_class in allowed_ac and a.ticker not in lev_skip
        ]
        if request.max_expense_ratio is not None:
            sim_pool = [a for a in sim_pool if a.expense_ratio <= request.max_expense_ratio]
        tickers = [a.ticker for a in sim_pool]
    else:
        if request.universe_mode == "stocks_only":
            db_assets = _cache.list_etf_universe(
                min_aum_billions=request.min_stock_mcap_billions,
                instrument_type="stock",
            )
        elif request.universe_mode == "core_satellite":
            etf_rows = _cache.list_etf_universe(
                asset_classes=list(request.asset_classes),
                min_aum_billions=request.min_aum_billions,
                instrument_type="etf",
            )
            stock_rows = _cache.list_etf_universe(
                min_aum_billions=request.min_stock_mcap_billions,
                instrument_type="stock",
            )
            db_assets = etf_rows + stock_rows
        else:
            db_assets = _cache.list_etf_universe(
                asset_classes=list(request.asset_classes),
                min_aum_billions=request.min_aum_billions,
                instrument_type="etf",
            )
        if request.max_expense_ratio is not None:
            db_assets = [
                a for a in db_assets
                if a.instrument_type == "stock" or a.expense_ratio <= request.max_expense_ratio
            ]

        tickers = get_suggest_universe_tickers(
            assets=db_assets or ALL_UNIVERSE_ASSETS,
            universe_mode=request.universe_mode,
            asset_classes=list(request.asset_classes),
            min_aum_billions=request.min_aum_billions,
            min_stock_mcap_billions=request.min_stock_mcap_billions,
            start_date=request.start_date,
        )
    if not tickers:
        raise HTTPException(
            status_code=400,
            detail="No ETFs/stocks match the selected universe mode, asset classes, size, and expense-ratio filters.",
        )

    provider = get_provider()
    t0 = time.monotonic()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=request.start_date,
            end_date=request.end_date,
            skip_missing_or_late=True,
        )
        t_fetch = time.monotonic() - t0
        logger.info("Suggest fetched %d/%d tickers in %.1fs", prices_df.shape[1], len(tickers), t_fetch)
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        t_opt = time.monotonic()
        resp = suggest_portfolios(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
        )
        logger.info("Suggest optimized in %.1fs (total %.1fs)", time.monotonic() - t_opt, time.monotonic() - t0)
        return resp
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Suggest optimization failed")
        raise HTTPException(status_code=500, detail=f"Optimization error: {exc}") from exc


@router.post("/improve", response_model=ImproveResponse)
def improve_endpoint(request: ImproveRequest) -> ImproveResponse:
    orig_tickers = [h.ticker for h in request.portfolio.holdings]
    has_sim = request.use_extended_sim or any(parse_ticker_spec(t)[0] in SIMULATED_SPECS for t in orig_tickers)
    if has_sim:
        core_tickers = [
            "SPYSIM", "VTISIM", "QQQSIM", "IWMSIM", "VXUSSIM",
            "BNDSIM", "TLTSIM", "IEFSIM", "SHYSIM", "BILSIM",
            "GLDSIM", "VNQSIM", "XLUSIM", "XLVSIM", "XLPSIM",
        ]
    else:
        core_tickers = list(dict.fromkeys(get_core_tickers() + ["DBMF", "KMLM", "CTA", "BTAL", "XLU"]))
    if request.include_stocks:
        # Add top liquid $100B+ blue-chip leaders across sectors when user opts in
        stock_rows = _cache.list_etf_universe(min_aum_billions=100.0, instrument_type="stock")
        stock_picks: list[str] = []
        seen_sec: dict[str, int] = {}
        for a in stock_rows:
            sec = a.sector or a.category
            if seen_sec.get(sec, 0) < 2:
                stock_picks.append(a.ticker)
                seen_sec[sec] = seen_sec.get(sec, 0) + 1
            if len(stock_picks) >= 18:
                break
        core_tickers = list(dict.fromkeys(core_tickers + stock_picks))
    all_tickers = list(dict.fromkeys(orig_tickers + core_tickers))

    provider = get_provider()
    try:
        # Ensure user's original tickers exist; allow skipping unavailable/late candidate ETFs
        prices_df, warnings = provider.get_price_history(
            tickers=all_tickers,
            start_date=request.start_date,
            end_date=request.end_date,
            skip_missing_or_late=True,
        )
        missing_orig = [t for t in orig_tickers if t not in prices_df.columns]
        if missing_orig:
            raise MarketDataError(
                f"Could not find historical data for portfolio ticker(s): {', '.join(missing_orig)}."
            )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return improve_portfolio(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Portfolio improve failed")
        raise HTTPException(status_code=500, detail=f"Improvement error: {exc}") from exc


_SIM_XRAY_POOL: list[str] = [
    "SPYSIM", "VTISIM", "QQQSIM", "IWMSIM", "VXUSSIM", "VEASIM",
    "BNDSIM", "TLTSIM", "IEFSIM", "SHYSIM", "BILSIM",
    "GLDSIM", "VNQSIM", "XLUSIM", "XLVSIM", "XLPSIM", "XLKSIM", "XLESIM",
]
_LIVE_XRAY_POOL: list[str] = [
    "VTI", "SPY", "QQQ", "IWM", "VBR", "VTV", "VUG", "MTUM", "VXUS", "VEA", "VWO",
    "BND", "TLT", "IEF", "SHY", "TIP", "BIL",
    "GLD", "VNQ", "DBC", "DBMF", "XLU", "XLP", "XLV",
]


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_endpoint(request: AnalyzeRequest) -> AnalyzeResponse:
    orig_tickers = [parse_ticker_spec(h.ticker)[0] for h in request.portfolio.holdings]
    bench_base = parse_ticker_spec(request.benchmark)[0]
    has_sim = any(t in SIMULATED_SPECS for t in orig_tickers) or (bench_base in SIMULATED_SPECS)

    cand_pool = _SIM_XRAY_POOL if has_sim else _LIVE_XRAY_POOL
    core_pool = cand_pool[:12]
    all_tickers = list(dict.fromkeys(orig_tickers + [bench_base] + cand_pool))

    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=all_tickers,
            start_date=request.start_date,
            end_date=request.end_date,
            skip_missing_or_late=True,
        )
        missing_orig = [t for t in orig_tickers if t not in prices_df.columns]
        if missing_orig:
            raise MarketDataError(
                f"Could not find historical data for portfolio ticker(s): {', '.join(missing_orig)}."
            )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_portfolio_analysis(
            request=request,
            candidate_tickers=cand_pool,
            core_tickers=core_pool,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Portfolio analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis error: {exc}") from exc


@router.post("/wizard", response_model=WizardResponse)
def wizard_endpoint(request: WizardRequest) -> WizardResponse:
    if request.use_extended_sim and not request.include_stocks:
        tickers = [
            "SPYSIM", "VTISIM", "QQQSIM", "IWMSIM", "VXUSSIM",
            "BNDSIM", "TLTSIM", "IEFSIM", "SHYSIM", "BILSIM",
            "GLDSIM", "VNQSIM", "XLUSIM", "XLVSIM", "XLPSIM", "XLKSIM",
        ]
    else:
        tickers = list(get_core_tickers())
        if request.include_stocks:
            stock_rows = _cache.list_etf_universe(min_aum_billions=100.0, instrument_type="stock")
            seen_sec: dict[str, int] = {}
            for a in stock_rows:
                sec = a.sector or a.category
                if seen_sec.get(sec, 0) < 2:
                    tickers.append(a.ticker)
                    seen_sec[sec] = seen_sec.get(sec, 0) + 1
                if len(tickers) >= 34:
                    break
        tickers = list(dict.fromkeys(tickers))

    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=None if (request.use_extended_sim and not request.include_stocks) else "2010-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_portfolio_wizard(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Wizard recommendation failed")
        raise HTTPException(status_code=500, detail=f"Wizard error: {exc}") from exc


_LAB_SIM_POOL: list[str] = [
    "SPYSIM", "QQQSIM", "IWMSIM", "VXUSSIM", "BNDSIM",
    "TLTSIM", "IEFSIM", "SHYSIM", "GLDSIM", "XLUSIM",
]
_LAB_CORE_POOL: list[str] = [
    "VTI", "QQQ", "VBR", "VXUS", "VWO",
    "BND", "TLT", "IEF", "SHY", "GLD", "VNQ",
]


@router.post("/walkforward", response_model=WalkForwardResponse)
def walkforward_endpoint(request: WalkForwardRequest) -> WalkForwardResponse:
    tickers = _LAB_SIM_POOL if request.universe_mode == "extended_sim" else _LAB_CORE_POOL
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=None if request.universe_mode == "extended_sim" else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_walk_forward(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Walk-forward validation failed")
        raise HTTPException(status_code=500, detail=f"Walk-forward error: {exc}") from exc


@router.post("/goal-optimize", response_model=GoalOptimizeResponse)
def goal_optimize_endpoint(request: GoalOptimizeRequest) -> GoalOptimizeResponse:
    allowed_ac = set(request.asset_classes) or {"us_equity", "intl_equity", "fixed_income", "real_assets"}
    if request.universe_mode == "extended_sim":
        lev_skip = set() if request.allow_leverage else {"UPROSIM", "SSOSIM", "TQQQSIM", "QLDSIM", "TMFSIM"}
        sim_pool = [
            a for a in SIMULATED_UNIVERSE_ASSETS
            if a.asset_class in allowed_ac and a.ticker not in lev_skip
        ]
        if request.max_expense_ratio is not None:
            sim_pool = [a for a in sim_pool if a.expense_ratio <= request.max_expense_ratio]
        universe_tickers = [a.ticker for a in sim_pool][:18]
        fetch_start = None
    elif request.universe_mode == "stocks_only":
        stock_rows = _cache.list_etf_universe(min_aum_billions=100.0, instrument_type="stock")
        seen_sec: dict[str, int] = {}
        universe_tickers = []
        for a in stock_rows:
            sec = a.sector or a.category
            if seen_sec.get(sec, 0) < 3:
                universe_tickers.append(a.ticker)
                seen_sec[sec] = seen_sec.get(sec, 0) + 1
            if len(universe_tickers) >= 24:
                break
        fetch_start = "2010-01-01"
    else:
        etf_rows = _cache.list_etf_universe(
            asset_classes=list(allowed_ac),
            min_aum_billions=1.0,
            instrument_type="etf",
        )
        if request.max_expense_ratio is not None:
            etf_rows = [a for a in etf_rows if a.expense_ratio <= request.max_expense_ratio]
        core_first = [a.ticker for a in etf_rows if a.core_default]
        bonus = [a.ticker for a in etf_rows if not a.core_default and a.inception_year <= 2018]
        universe_tickers = list(dict.fromkeys(core_first + bonus[:10]))[:20]
        if request.universe_mode == "core_satellite":
            stock_rows = _cache.list_etf_universe(min_aum_billions=100.0, instrument_type="stock")
            seen_sec = {}
            stk_picks: list[str] = []
            for a in stock_rows:
                sec = a.sector or a.category
                if seen_sec.get(sec, 0) < 2:
                    stk_picks.append(a.ticker)
                    seen_sec[sec] = seen_sec.get(sec, 0) + 1
                if len(stk_picks) >= 14:
                    break
            universe_tickers = list(dict.fromkeys(universe_tickers + stk_picks))
        fetch_start = "2008-01-01"

    if not universe_tickers:
        raise HTTPException(
            status_code=400,
            detail="No assets match the selected universe mode, asset classes, and expense-ratio filter.",
        )

    all_tickers = list(universe_tickers)
    if request.current_portfolio is not None:
        cp_base = [parse_ticker_spec(h.ticker)[0] for h in request.current_portfolio.holdings]
        all_tickers = list(dict.fromkeys(all_tickers + cp_base))

    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=all_tickers,
            start_date=fetch_start,
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_goal_optimizer(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
            universe_tickers=universe_tickers,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Goal optimization failed")
        raise HTTPException(status_code=500, detail=f"Goal optimizer error: {exc}") from exc


def _row_to_saved_record(row: dict[str, object]) -> SavedPortfolioRecord:
    p_data = json.loads(str(row["portfolio_json"]))
    m_raw = row.get("metrics_json")
    m_obj = PortfolioMetrics.model_validate(json.loads(str(m_raw))) if m_raw else None
    return SavedPortfolioRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        notes=str(row.get("notes") or ""),
        source=str(row.get("source") or "custom"),
        pinned=bool(row.get("pinned")),
        portfolio=PortfolioInput.model_validate(p_data),
        metrics=m_obj,
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


@router.get("/saved-portfolios", response_model=SavedPortfolioListResponse)
def list_saved_portfolios_endpoint() -> SavedPortfolioListResponse:
    rows = _cache.list_saved_portfolios()
    items: list[SavedPortfolioRecord] = []
    for row in rows:
        try:
            items.append(_row_to_saved_record(row))
        except Exception as exc:
            logger.warning("Skipping corrupt saved portfolio row %s: %s", row.get("id"), exc)
    return SavedPortfolioListResponse(items=items)


@router.post("/saved-portfolios", response_model=SavedPortfolioRecord)
def create_saved_portfolio_endpoint(request: SavedPortfolioCreate) -> SavedPortfolioRecord:
    rec_id = f"sp-{uuid.uuid4().hex[:10]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_portfolio = request.portfolio.model_copy(update={"name": request.name.strip()})
    p_json = clean_portfolio.model_dump_json()
    m_json = request.metrics.model_dump_json() if request.metrics is not None else None
    _cache.upsert_saved_portfolio(
        rec_id=rec_id,
        name=request.name.strip(),
        notes=request.notes.strip(),
        source=request.source.strip() or "custom",
        pinned=request.pinned,
        portfolio_json=p_json,
        metrics_json=m_json,
        created_at=now_iso,
        updated_at=now_iso,
    )
    return SavedPortfolioRecord(
        id=rec_id,
        name=request.name.strip(),
        notes=request.notes.strip(),
        source=request.source.strip() or "custom",
        pinned=request.pinned,
        portfolio=clean_portfolio,
        metrics=request.metrics,
        created_at=now_iso,
        updated_at=now_iso,
    )


@router.patch("/saved-portfolios/{saved_id}", response_model=SavedPortfolioRecord)
def update_saved_portfolio_endpoint(saved_id: str, request: SavedPortfolioUpdate) -> SavedPortfolioRecord:
    updated = _cache.update_saved_portfolio(
        rec_id=saved_id,
        name=request.name.strip() if request.name is not None else None,
        notes=request.notes.strip() if request.notes is not None else None,
        pinned=request.pinned,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Saved portfolio not found.")
    return _row_to_saved_record(updated)


@router.delete("/saved-portfolios/{saved_id}")
def delete_saved_portfolio_endpoint(saved_id: str) -> dict[str, object]:
    ok = _cache.delete_saved_portfolio(saved_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Saved portfolio not found.")
    return {"deleted": True, "id": saved_id}


@router.post("/resampled-optimize", response_model=ResampledOptimizeResponse)
def resampled_optimize_endpoint(request: ResampledOptimizeRequest) -> ResampledOptimizeResponse:
    tickers = _LAB_SIM_POOL if request.universe_mode == "extended_sim" else _LAB_CORE_POOL
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=None if request.universe_mode == "extended_sim" else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_resampled_optimization(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Resampled optimization failed")
        raise HTTPException(status_code=500, detail=f"Resampled optimization error: {exc}") from exc


@router.post("/sweep", response_model=SweepResponse)
def sweep_endpoint(request: SweepRequest) -> SweepResponse:
    base_tickers = [parse_ticker_spec(request.ticker_a)[0]]
    if request.mode == "blend":
        base_tickers.append(parse_ticker_spec(request.ticker_b)[0])
    elif request.defensive_ticker.upper() != "CASH":
        base_tickers.append(parse_ticker_spec(request.defensive_ticker)[0])

    fetch_start = request.start_date
    if request.mode == "tactical_2d" and request.start_date:
        try:
            fetch_start = (datetime.strptime(request.start_date, "%Y-%m-%d") - timedelta(days=420)).strftime("%Y-%m-%d")
        except ValueError:
            fetch_start = request.start_date

    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=base_tickers,
            start_date=fetch_start,
            end_date=request.end_date,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_parameter_sweep(
            request=request,
            prices_df=prices_df,
            rf_series=rf_series,
            cpi_series=cpi_series,
            warnings=warnings,
            eval_start_date=request.start_date if request.mode == "tactical_2d" else None,
        )
    except MarketDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Parameter sweep failed")
        raise HTTPException(status_code=500, detail=f"Sweep error: {exc}") from exc


# ---------------------------------------------------------------------------
# Future Planner Endpoints (#1, #3, #4, #5, #6, #8)
# ---------------------------------------------------------------------------

_FUTURE_SIM_POOL: list[str] = [
    "SPYSIM", "QQQSIM", "IWMSIM", "VXUSSIM", "BNDSIM",
    "TLTSIM", "IEFSIM", "SHYSIM", "BILSIM", "GLDSIM", "VNQSIM", "XLUSIM", "SCHDSIM",
]
_FUTURE_ETF_POOL: list[str] = [
    "VTI", "QQQ", "VBR", "VXUS", "VWO", "SCHD", "VIG",
    "BND", "TLT", "IEF", "SHY", "TIP", "BIL", "GLD", "VNQ", "DBC", "DBMF", "XLU",
]
_FUTURE_INCOME_POOL: list[str] = [
    "SCHD", "VYM", "VIG", "DGRO", "VTI", "VXUS",
    "BND", "IEF", "TLT", "SHY", "TIP", "VNQ", "GLD", "JEPI", "BIL",
]


@router.post("/future/macro-outlook", response_model=MacroOutlookResponse)
def future_macro_outlook_endpoint(request: MacroOutlookRequest) -> MacroOutlookResponse:
    tickers = _FUTURE_SIM_POOL if request.universe_mode == "extended_sim" else _FUTURE_ETF_POOL
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=None if request.universe_mode == "extended_sim" else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_macro_outlook_optimizer(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Macro outlook optimization failed")
        raise HTTPException(status_code=500, detail=f"Macro outlook error: {exc}") from exc


@router.post("/future/regime-readiness", response_model=RegimeReadinessResponse)
def future_regime_readiness_endpoint(request: RegimeReadinessRequest) -> RegimeReadinessResponse:
    orig_base = [parse_ticker_spec(h.ticker)[0] for h in request.portfolio.holdings]
    hedge_pool = (
        ["GLDSIM", "TLTSIM", "IEFSIM", "SHYSIM", "BILSIM", "VXUSSIM", "XLUSIM", "SPYSIM", "VTISIM"]
        if request.use_extended_sim
        else ["GLD", "TLT", "IEF", "SHY", "BIL", "TIP", "DBMF", "KMLM", "VXUS", "XLU", "DBC", "VTI"]
    )
    all_tickers = list(dict.fromkeys(orig_base + hedge_pool))
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=all_tickers,
            start_date=None if request.use_extended_sim else "2007-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        missing_orig = [t for t in orig_base if t not in prices_df.columns]
        if missing_orig:
            raise MarketDataError(f"Could not load data for portfolio ticker(s): {', '.join(missing_orig)}.")
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_regime_readiness(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Regime readiness grading failed")
        raise HTTPException(status_code=500, detail=f"Regime readiness error: {exc}") from exc


@router.post("/future/milestones", response_model=MilestonePlanResponse)
def future_milestones_endpoint(request: MilestonePlanRequest) -> MilestonePlanResponse:
    base_pool = ["SPYSIM", "VXUSSIM", "IEFSIM", "BILSIM", "GLDSIM", "BNDSIM", "SHYSIM"]
    if request.current_portfolio is not None:
        cp_base = [parse_ticker_spec(h.ticker)[0] for h in request.current_portfolio.holdings]
        base_pool = list(dict.fromkeys(base_pool + cp_base))
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=base_pool,
            start_date=None,
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_milestone_planner(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Milestone planning failed")
        raise HTTPException(status_code=500, detail=f"Milestone planner error: {exc}") from exc


@router.post("/future/tradeoff-candidates", response_model=TradeoffCandidatesResponse)
def future_tradeoff_candidates_endpoint(request: TradeoffCandidatesRequest) -> TradeoffCandidatesResponse:
    tickers = _FUTURE_SIM_POOL if request.universe_mode == "extended_sim" else _FUTURE_ETF_POOL
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=None if request.universe_mode == "extended_sim" else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_tradeoff_candidates(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Tradeoff candidates generation failed")
        raise HTTPException(status_code=500, detail=f"Trade-off picker error: {exc}") from exc


@router.post("/future/income-designer", response_model=IncomeDesignerResponse)
def future_income_designer_endpoint(request: IncomeDesignerRequest) -> IncomeDesignerResponse:
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=_FUTURE_INCOME_POOL,
            start_date="2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_income_designer(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Income designer failed")
        raise HTTPException(status_code=500, detail=f"Income designer error: {exc}") from exc


@router.post("/future/sequence-optimize", response_model=SequenceOptimizeResponse)
def future_sequence_optimize_endpoint(request: SequenceOptimizeRequest) -> SequenceOptimizeResponse:
    uni = _FUTURE_SIM_POOL if request.universe_mode == "extended_sim" else _FUTURE_ETF_POOL
    all_tickers = list(uni)
    if request.current_portfolio is not None:
        cp_base = [parse_ticker_spec(h.ticker)[0] for h in request.current_portfolio.holdings]
        all_tickers = list(dict.fromkeys(all_tickers + cp_base))
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=all_tickers,
            start_date=None if request.universe_mode == "extended_sim" else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_sequence_optimizer(request, prices_df, rf_series, cpi_series, warnings, universe_tickers=uni)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sequence risk optimizer failed")
        raise HTTPException(status_code=500, detail=f"Sequence risk error: {exc}") from exc


@router.post("/future/blueprints", response_model=BlueprintsMatchResponse)
def future_blueprints_endpoint(request: BlueprintsMatchRequest) -> BlueprintsMatchResponse:
    base_pool = (
        list(_FUTURE_SIM_POOL)
        if request.use_extended_sim
        else list(dict.fromkeys(_FUTURE_ETF_POOL + ["VOO", "VBR", "TIP"]))
    )
    if request.current_portfolio is not None:
        cp_base = [parse_ticker_spec(h.ticker)[0] for h in request.current_portfolio.holdings]
        base_pool = list(dict.fromkeys(base_pool + cp_base))
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=base_pool,
            start_date=None if request.use_extended_sim else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_blueprints_matcher(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Blueprints matcher failed")
        raise HTTPException(status_code=500, detail=f"Blueprints matcher error: {exc}") from exc


@router.post("/future/risk-quiz", response_model=RiskQuizResponse)
def future_risk_quiz_endpoint(request: RiskQuizRequest) -> RiskQuizResponse:
    tickers = _FUTURE_SIM_POOL if request.use_extended_sim else _FUTURE_ETF_POOL
    provider = get_provider()
    try:
        prices_df, warnings = provider.get_price_history(
            tickers=tickers,
            start_date=None if request.use_extended_sim else "2008-01-01",
            end_date=None,
            skip_missing_or_late=True,
        )
        rf_series, rf_warn = provider.get_risk_free_rate(prices_df.index)
        warnings.extend(rf_warn)
        cpi_series = None
        if request.inflation_adjusted:
            cpi_series, cpi_warn = provider.get_cpi(prices_df.index)
            warnings.extend(cpi_warn)
        return run_risk_quiz(request, prices_df, rf_series, cpi_series, warnings)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Risk quiz calibration failed")
        raise HTTPException(status_code=500, detail=f"Risk quiz error: {exc}") from exc
