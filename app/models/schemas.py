from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator

TICKER_RE = re.compile(r"^[A-Z0-9\.\-\^]{1,12}(\?[A-Z0-9=&\.\-\+]{1,40})?$")

AssetClass = Literal[
    "us_equity",
    "sector_equity",
    "intl_equity",
    "fixed_income",
    "real_assets",
]

InstrumentType = Literal["etf", "stock", "simulated"]
UniverseMode = Literal["etfs_only", "core_satellite", "stocks_only"]

RebalanceFrequency = Literal[
    "none",
    "monthly",
    "quarterly",
    "semiannual",
    "annual",
    "threshold",
]

CashflowFrequency = Literal["none", "monthly", "quarterly", "annual"]

OptimizationObjective = Literal[
    "max_sortino",
    "max_sharpe",
    "min_volatility",
    "min_drawdown",
    "max_cagr",
    "risk_parity",
    "hrp",
    "all_regime",
    "min_cvar",
    "max_omega",
    "max_yield",
]

TacticalMode = Literal["none", "sma_price", "sma_crossover", "dual_momentum"]
TacticalEvalFreq = Literal["daily", "monthly"]


def _normalize_ticker(value: str) -> str:
    cleaned = value.strip().upper()
    if not TICKER_RE.match(cleaned):
        raise ValueError(f"Invalid ticker symbol: '{value}'")
    return cleaned


class Holding(BaseModel):
    ticker: str
    weight: float = Field(..., ge=-3.0, le=5.0, description="Decimal weight (e.g. 0.60 for 60%). Negative = short.")

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, v: str) -> str:
        return _normalize_ticker(v)


class TacticalRule(BaseModel):
    mode: TacticalMode = "none"
    signal_ticker: str = "SPY"
    fast_window: int = Field(50, ge=5, le=250)
    slow_window: int = Field(200, ge=20, le=500)
    defensive_ticker: str = "BIL"
    eval_frequency: TacticalEvalFreq = "monthly"

    @field_validator("signal_ticker")
    @classmethod
    def validate_signal_ticker(cls, v: str) -> str:
        return _normalize_ticker(v)

    @field_validator("defensive_ticker")
    @classmethod
    def validate_defensive_ticker(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if cleaned == "CASH":
            return "CASH"
        return _normalize_ticker(cleaned)


class PortfolioInput(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=80)
    holdings: list[Holding] = Field(..., min_length=1, max_length=40)
    rebalance_frequency: RebalanceFrequency = "annual"
    rebalance_band: float = Field(0.05, ge=0.005, le=0.50)
    expense_ratio: float = Field(0.0, ge=0.0, le=0.10)
    leverage: float = Field(1.0, ge=0.25, le=4.0)
    tactical: TacticalRule | None = None


class BacktestRequest(BaseModel):
    portfolios: list[PortfolioInput] = Field(..., min_length=1, max_length=8)
    benchmark: str = "SPY"
    start_date: str | None = None
    end_date: str | None = None
    initial_amount: float = Field(10000.0, gt=0.0, le=1e9)
    cashflow_amount: float = Field(0.0, ge=-1e7, le=1e7)
    cashflow_frequency: CashflowFrequency = "none"
    inflation_adjusted: bool = False
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, v: str) -> str:
        return _normalize_ticker(v)


class PortfolioMetrics(BaseModel):
    cagr: float
    total_return: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    ulcer_index: float
    beta: float | None = None
    alpha: float | None = None
    best_year: float | None = None
    worst_year: float | None = None
    final_balance: float
    net_profit: float
    total_contributions: float


class AnnualReturnPoint(BaseModel):
    year: int
    value: float


class RollingPoint(BaseModel):
    date: str
    return_ann: float | None = None
    sharpe: float | None = None
    volatility: float | None = None


class StressTestEvent(BaseModel):
    id: str
    name: str
    start_date: str
    end_date: str
    total_return: float
    max_drawdown: float
    recovery_days: int | None = None


class DrawdownPeriod(BaseModel):
    rank: int
    start_date: str
    trough_date: str
    recovery_date: str | None = None
    depth: float
    to_trough_days: int
    recovery_days: int | None = None
    total_days: int


class RollingConsistencyRow(BaseModel):
    horizon: str
    periods_count: int
    positive_rate: float
    beat_benchmark_rate: float | None = None
    worst_ann: float
    median_ann: float
    best_ann: float


class MacroRegimePerformance(BaseModel):
    id: str
    name: str
    start_date: str
    end_date: str
    days: int
    cagr: float
    total_return: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float


class PortfolioBacktestResult(BaseModel):
    id: str
    name: str
    is_benchmark: bool = False
    holdings: list[Holding]
    metrics: PortfolioMetrics
    balance_series: list[float]
    growth_10k_series: list[float]
    drawdown_series: list[float]
    annual_returns: list[AnnualReturnPoint]
    rolling: dict[str, list[RollingPoint]]
    stress_tests: list[StressTestEvent] = Field(default_factory=list)
    top_drawdowns: list[DrawdownPeriod] = Field(default_factory=list)
    rolling_consistency: list[RollingConsistencyRow] = Field(default_factory=list)
    macro_regimes: list[MacroRegimePerformance] = Field(default_factory=list)
    tactical_time_in_market: float | None = None
    tactical_switches: int | None = None
    annual_turnover: float | None = None
    after_tax_cagr: float | None = None
    est_tax_drag: float | None = None


class BacktestResponse(BaseModel):
    start_date: str
    end_date: str
    dates: list[str]
    inflation_adjusted: bool
    benchmark: str
    warnings: list[str] = Field(default_factory=list)
    results: list[PortfolioBacktestResult]


class SuggestRequest(BaseModel):
    objective: OptimizationObjective = "max_sortino"
    universe_mode: UniverseMode = "etfs_only"
    asset_classes: list[AssetClass] = Field(
        default_factory=lambda: ["us_equity", "intl_equity", "fixed_income", "real_assets"]
    )
    min_aum_billions: float = Field(1.0, ge=1.0, le=500.0)
    min_stock_mcap_billions: float = Field(50.0, ge=10.0, le=1000.0)
    max_single_stock_weight: float = Field(0.15, ge=0.05, le=0.50)
    max_sector_weight: float = Field(0.30, ge=0.10, le=1.0)
    shrink_stock_returns: bool = True
    start_date: str | None = None
    end_date: str | None = None
    max_volatility: float | None = Field(None, ge=0.01, le=1.0)
    max_drawdown: float | None = Field(None, ge=0.02, le=0.95)
    min_cagr: float | None = Field(None, ge=-0.20, le=1.0)
    min_sharpe: float | None = Field(None, ge=-2.0, le=5.0)
    min_sortino: float | None = Field(None, ge=-2.0, le=10.0)
    min_yield: float | None = Field(None, ge=0.0, le=0.15)
    max_holdings: int | None = Field(None, ge=2, le=20)
    max_expense_ratio: float | None = Field(None, ge=0.0, le=0.05)
    use_extended_sim: bool = False
    max_single_weight: float = Field(0.45, ge=0.05, le=1.0)
    allow_leverage: bool = False
    max_leverage: float = Field(1.5, ge=1.0, le=2.5)
    rebalance_frequency: RebalanceFrequency = "annual"
    rebalance_band: float = Field(0.05, ge=0.005, le=0.50)
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)
    inflation_adjusted: bool = False


class FrontierPoint(BaseModel):
    volatility: float
    cagr: float
    sharpe: float
    sortino: float
    label: str | None = None
    kind: Literal["frontier", "optimal", "alternative", "current", "upgrade"] = "frontier"


class SuggestedPortfolio(BaseModel):
    id: str
    name: str
    description: str
    objective_label: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    est_yield: float | None = None
    est_expense_ratio: float | None = None
    is_optimal: bool = False


class MetricDeltas(BaseModel):
    cagr_delta: float
    volatility_delta: float
    sharpe_delta: float
    sortino_delta: float
    max_drawdown_delta: float


class ValidationComparison(BaseModel):
    split_date: str
    in_sample_start: str
    in_sample_end: str
    out_of_sample_start: str
    out_of_sample_end: str
    original_oos: PortfolioMetrics
    upgraded_oos: PortfolioMetrics
    oos_deltas: MetricDeltas


class SuggestResponse(BaseModel):
    start_date: str
    end_date: str
    feasible: bool
    feasibility_note: str | None = None
    universe_mode: UniverseMode = "etfs_only"
    universe_tickers: list[str]
    evaluated_count: int = 0
    stock_disclaimer: str | None = None
    oos_validation: ValidationComparison | None = None
    frontier: list[FrontierPoint]
    portfolios: list[SuggestedPortfolio]
    warnings: list[str] = Field(default_factory=list)


class ImproveRequest(BaseModel):
    portfolio: PortfolioInput
    objective: OptimizationObjective = "max_sortino"
    start_date: str | None = None
    end_date: str | None = None
    max_single_weight: float = Field(0.45, ge=0.10, le=1.0)
    include_stocks: bool = False
    use_extended_sim: bool = False
    max_single_stock_weight: float = Field(0.15, ge=0.05, le=0.50)
    allow_leverage: bool = False
    max_leverage: float = Field(1.5, ge=1.0, le=2.5)
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)
    inflation_adjusted: bool = False


class ImprovedPortfolioOption(BaseModel):
    id: str
    mode: Literal["reweight_only", "diversify_core", "frontier_upgrade", "crisis_hedge"]
    name: str
    summary: str
    added_tickers: list[str] = Field(default_factory=list)
    holdings: list[Holding]
    metrics: PortfolioMetrics
    deltas: MetricDeltas
    validation: ValidationComparison | None = None


class FeeSwapSuggestion(BaseModel):
    current_ticker: str
    cheaper_ticker: str
    current_er: float
    cheaper_er: float
    annual_savings_bps: float
    note: str


class ImproveResponse(BaseModel):
    start_date: str
    end_date: str
    original: PortfolioBacktestResult
    options: list[ImprovedPortfolioOption]
    frontier: list[FrontierPoint]
    fee_swaps: list[FeeSwapSuggestion] = Field(default_factory=list)
    stock_disclaimer: str | None = None
    warnings: list[str] = Field(default_factory=list)


class UniverseAsset(BaseModel):
    ticker: str
    name: str
    asset_class: AssetClass
    category: str
    core_default: bool = True
    expense_ratio: float = 0.0
    aum_billions: float = Field(1.0, ge=0.0)
    inception_year: int = Field(2010, ge=1900, le=2035)
    instrument_type: InstrumentType = "etf"
    sector: str | None = None


class PresetPortfolio(BaseModel):
    id: str
    name: str
    description: str
    portfolio: PortfolioInput


class UniverseResponse(BaseModel):
    assets: list[UniverseAsset]
    presets: list[PresetPortfolio]


class MonteCarloRequest(BaseModel):
    portfolio: PortfolioInput
    start_date: str | None = None
    end_date: str | None = None
    horizon_years: int = Field(20, ge=1, le=50)
    num_simulations: int = Field(2000, ge=200, le=10000)
    block_size_days: int = Field(21, ge=5, le=252)
    initial_amount: float = Field(100000.0, gt=0.0, le=1e9)
    periodic_cashflow: float = Field(0.0, ge=-1e7, le=1e7)
    cashflow_frequency: Literal["monthly", "annual"] = "annual"
    inflation_adjusted: bool = True
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)
    seed: int | None = 42


class MonteCarloYearPoint(BaseModel):
    year: int
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float


class MonteCarloBin(BaseModel):
    label: str
    min_val: float
    max_val: float
    count: int
    pct: float


class MonteCarloResponse(BaseModel):
    start_date: str
    end_date: str
    portfolio_name: str
    horizon_years: int
    num_simulations: int
    inflation_adjusted: bool
    success_rate: float
    beat_initial_rate: float
    median_final_balance: float
    p10_final_balance: float
    p90_final_balance: float
    median_cagr: float
    p10_cagr: float
    p90_cagr: float
    median_max_drawdown: float
    p90_worst_drawdown: float
    yearly_percentiles: list[MonteCarloYearPoint]
    terminal_bins: list[MonteCarloBin]
    warnings: list[str] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    portfolio: PortfolioInput
    benchmark: str = "SPY"
    start_date: str | None = None
    end_date: str | None = None
    inflation_adjusted: bool = True
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)
    add_weight: float = Field(0.15, ge=0.05, le=0.40)
    swr_horizon_years: int = Field(30, ge=5, le=50)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, v: str) -> str:
        return _normalize_ticker(v)


class RedundantPair(BaseModel):
    ticker_a: str
    ticker_b: str
    correlation: float


class RiskContributionItem(BaseModel):
    ticker: str
    weight: float
    risk_share: float
    standalone_vol: float
    corr_to_portfolio: float


class CorrelationAnalysis(BaseModel):
    tickers: list[str]
    full_matrix: list[list[float]]
    crisis_matrix: list[list[float]]
    crisis_days: int
    crisis_note: str
    redundant_pairs: list[RedundantPair] = Field(default_factory=list)
    risk_contributions: list[RiskContributionItem] = Field(default_factory=list)


class SingleAdditionIdea(BaseModel):
    ticker: str
    name: str
    category: str
    add_weight: float
    corr_to_portfolio: float
    holdings: list[Holding]
    metrics: PortfolioMetrics
    deltas: MetricDeltas


class SwrRateRow(BaseModel):
    withdrawal_rate: float
    survival_rate: float
    perpetual_rate: float
    median_end_multiple: float
    worst_end_multiple: float


class SwrAnalysis(BaseModel):
    requested_horizon_years: int
    effective_horizon_years: int
    cohorts_count: int
    inflation_adjusted: bool
    max_swr: float
    swr_95: float
    max_pwr: float
    note: str | None = None
    rates: list[SwrRateRow] = Field(default_factory=list)


class SimplifiedOption(BaseModel):
    id: str
    name: str
    description: str
    holding_count: int
    corr_to_original: float
    sortino_retention: float
    holdings: list[Holding]
    metrics: PortfolioMetrics
    deltas: MetricDeltas


class AssetLocationItem(BaseModel):
    ticker: str
    weight: float
    est_yield: float
    recommended_account: Literal["taxable", "tax_deferred", "roth"]
    account_label: str
    tax_efficiency: Literal["high", "medium", "low"]
    rationale: str


class AssetLocationAnalysis(BaseModel):
    portfolio_est_yield: float
    est_annual_tax_savings_bps: float
    disclaimer: str
    items: list[AssetLocationItem] = Field(default_factory=list)


class FactorLoading(BaseModel):
    name: str
    proxy: str
    beta: float
    t_stat: float
    interpretation: str


class FactorExposureAnalysis(BaseModel):
    annualized_alpha: float
    r_squared: float
    sample_days: int
    factors: list[FactorLoading] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)


class ScenarioBetas(BaseModel):
    equity_beta: float
    bond_beta: float
    gold_beta: float
    tech_beta: float


class ScenarioResult(BaseModel):
    id: str
    name: str
    description: str
    eq_shock: float
    bond_shock: float
    gold_shock: float
    tech_shock: float
    est_portfolio_return: float
    est_dollar_impact_100k: float


class ScenarioStressAnalysis(BaseModel):
    betas: ScenarioBetas
    presets: list[ScenarioResult] = Field(default_factory=list)
    disclaimer: str


class AnalyzeResponse(BaseModel):
    start_date: str
    end_date: str
    portfolio_name: str
    original_metrics: PortfolioMetrics
    correlation: CorrelationAnalysis
    best_additions: list[SingleAdditionIdea] = Field(default_factory=list)
    swr: SwrAnalysis
    simplified_options: list[SimplifiedOption] = Field(default_factory=list)
    asset_location: AssetLocationAnalysis | None = None
    factor_exposure: FactorExposureAnalysis | None = None
    scenarios: ScenarioStressAnalysis | None = None
    warnings: list[str] = Field(default_factory=list)


class WizardRequest(BaseModel):
    horizon_years: int = Field(15, ge=1, le=50)
    max_crash_loss: float = Field(0.25, ge=0.05, le=0.75)
    goal: Literal["growth", "balanced", "income", "preservation", "all_regime"] = "balanced"
    simplicity: Literal["simple_3", "diversified_6", "broad"] = "diversified_6"
    investment_amount: float = Field(100000.0, gt=0.0, le=1e9)
    use_extended_sim: bool = True
    include_stocks: bool = False
    inflation_adjusted: bool = False


class WizardRecommendation(BaseModel):
    id: str
    tier: str
    name: str
    fit_reason: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    worst_dollar_loss: float
    worst_dollar_trough: float
    worst_period_label: str | None = None
    is_best_match: bool = False


class WizardResponse(BaseModel):
    start_date: str
    end_date: str
    investment_amount: float
    mapped_objective: OptimizationObjective
    mapped_summary: str
    stock_disclaimer: str | None = None
    recommendations: list[WizardRecommendation]
    warnings: list[str] = Field(default_factory=list)


class WalkForwardRequest(BaseModel):
    objective: OptimizationObjective = "max_sortino"
    universe_mode: Literal["extended_sim", "core_etfs"] = "extended_sim"
    train_years: int = Field(5, ge=2, le=15)
    test_months: int = Field(12, ge=3, le=36)
    max_single_weight: float = Field(0.45, ge=0.15, le=1.0)
    inflation_adjusted: bool = False
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)


class WalkForwardFold(BaseModel):
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    wf_return: float
    eq_return: float
    top_holdings: list[Holding]


class WalkForwardResponse(BaseModel):
    start_date: str
    end_date: str
    objective_label: str
    folds_count: int
    dates: list[str]
    wf_growth_10k: list[float]
    eq_growth_10k: list[float]
    bench_60_40_growth_10k: list[float]
    wf_metrics: PortfolioMetrics
    eq_metrics: PortfolioMetrics
    bench_60_40_metrics: PortfolioMetrics
    latest_holdings: list[Holding]
    folds: list[WalkForwardFold]
    warnings: list[str] = Field(default_factory=list)


class GoalOptimizeRequest(BaseModel):
    initial_amount: float = Field(50000.0, gt=0.0, le=1e9)
    periodic_cashflow: float = Field(1500.0, ge=-1e7, le=1e7)
    cashflow_frequency: Literal["monthly", "annual"] = "monthly"
    target_amount: float = Field(1000000.0, gt=0.0, le=1e11)
    horizon_years: int = Field(18, ge=1, le=50)
    target_probability: float = Field(0.85, ge=0.50, le=0.99)
    universe_mode: Literal["extended_sim", "core_etfs", "etfs_only", "core_satellite", "stocks_only"] = "extended_sim"
    asset_classes: list[AssetClass] = Field(
        default_factory=lambda: ["us_equity", "intl_equity", "fixed_income", "real_assets"]
    )
    max_holdings: int | None = Field(None, ge=2, le=20)
    max_expense_ratio: float | None = Field(None, ge=0.0, le=0.05)
    max_single_weight: float = Field(0.45, ge=0.10, le=1.0)
    max_drawdown: float | None = Field(None, ge=0.05, le=0.80)
    min_yield: float | None = Field(None, ge=0.0, le=0.15)
    allow_leverage: bool = False
    max_leverage: float = Field(1.5, ge=1.0, le=2.0)
    current_portfolio: PortfolioInput | None = None
    inflation_adjusted: bool = True
    num_simulations: int = Field(1500, ge=300, le=5000)
    seed: int | None = 42


class GoalCandidate(BaseModel):
    id: str
    name: str
    label: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    est_yield: float
    est_expense_ratio: float | None = None
    hit_probability: float
    survival_probability: float
    median_final_balance: float
    p10_final_balance: float
    p90_final_balance: float
    meets_target: bool
    is_recommended: bool = False


class GoalOptimizeResponse(BaseModel):
    start_date: str
    end_date: str
    target_amount: float
    horizon_years: int
    target_probability: float
    inflation_adjusted: bool
    goal_achievable: bool
    summary_note: str
    recommended: GoalCandidate
    current_candidate: GoalCandidate | None = None
    est_required_cashflow: float | None = None
    est_required_horizon_years: int | None = None
    stock_disclaimer: str | None = None
    candidates: list[GoalCandidate]
    warnings: list[str] = Field(default_factory=list)


class SavedPortfolioCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    notes: str = Field("", max_length=1000)
    source: str = Field("backtester", max_length=40)
    pinned: bool = False
    portfolio: PortfolioInput
    metrics: PortfolioMetrics | None = None


class SavedPortfolioUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=100)
    notes: str | None = Field(None, max_length=1000)
    pinned: bool | None = None


class SavedPortfolioRecord(BaseModel):
    id: str
    name: str
    notes: str = ""
    source: str = "backtester"
    pinned: bool = False
    portfolio: PortfolioInput
    metrics: PortfolioMetrics | None = None
    created_at: str
    updated_at: str


class SavedPortfolioListResponse(BaseModel):
    items: list[SavedPortfolioRecord]


class ResampledOptimizeRequest(BaseModel):
    objective: OptimizationObjective = "max_sortino"
    universe_mode: Literal["extended_sim", "core_etfs"] = "extended_sim"
    n_resamples: int = Field(40, ge=15, le=100)
    block_size_days: int = Field(63, ge=21, le=252)
    max_single_weight: float = Field(0.45, ge=0.15, le=1.0)
    inflation_adjusted: bool = False
    seed: int | None = 42


class WeightStabilityItem(BaseModel):
    ticker: str
    mean_weight: float
    std_weight: float
    p10_weight: float
    p90_weight: float
    classical_weight: float
    inclusion_rate: float


class ResampledOptimizeResponse(BaseModel):
    start_date: str
    end_date: str
    objective_label: str
    n_resamples: int
    block_size_days: int
    stability_score: float
    resampled_holdings: list[Holding]
    classical_holdings: list[Holding]
    resampled_metrics: PortfolioMetrics
    classical_metrics: PortfolioMetrics
    stability_bands: list[WeightStabilityItem]
    warnings: list[str] = Field(default_factory=list)


class SweepRequest(BaseModel):
    mode: Literal["blend", "tactical_2d"] = "blend"
    ticker_a: str = "SPYSIM"
    ticker_b: str = "TLTSIM"
    defensive_ticker: str = "BILSIM"
    tactical_mode: TacticalMode = "sma_price"
    eval_frequency: TacticalEvalFreq = "monthly"
    metric: Literal["sortino", "sharpe", "cagr", "calmar", "max_drawdown"] = "sortino"
    rebalance_frequency: RebalanceFrequency = "annual"
    start_date: str | None = None
    end_date: str | None = None
    inflation_adjusted: bool = False
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)

    @field_validator("ticker_a", "ticker_b")
    @classmethod
    def validate_sweep_tickers(cls, v: str) -> str:
        return _normalize_ticker(v)

    @field_validator("defensive_ticker")
    @classmethod
    def validate_def_ticker(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if cleaned == "CASH":
            return "CASH"
        return _normalize_ticker(cleaned)


class BlendPoint(BaseModel):
    weight_a: float
    weight_b: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float


class HeatmapCell(BaseModel):
    window: int
    leverage: float
    metric_value: float
    cagr: float
    volatility: float
    sortino: float
    max_drawdown: float
    time_in_market: float | None = None


class SweepResponse(BaseModel):
    mode: Literal["blend", "tactical_2d"]
    start_date: str
    end_date: str
    ticker_a: str
    ticker_b: str
    metric: str
    best_label: str
    robustness_score: float | None = None
    robustness_note: str | None = None
    best_portfolio: PortfolioInput
    best_metrics: PortfolioMetrics
    blend_points: list[BlendPoint] = Field(default_factory=list)
    windows: list[int] = Field(default_factory=list)
    leverages: list[float] = Field(default_factory=list)
    heatmap_cells: list[HeatmapCell] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Future Planner Models (#1 Macro Outlook, #3 Regime Readiness, #4 Milestones,
# #5 Blind A/B Picker, #6 Income Paycheck Designer, #8 Sequence Risk)
# Strict bottom-up ordering for Pydantic v2 compatibility.
# ---------------------------------------------------------------------------

MacroOutlookPreset = Literal[
    "consensus_cma",
    "higher_inflation",
    "us_mean_reversion",
    "ai_boom",
    "stagflation",
    "custom",
]


class MacroOutlookRequest(BaseModel):
    preset: MacroOutlookPreset = "consensus_cma"
    universe_mode: Literal["extended_sim", "etfs_only"] = "extended_sim"
    objective: Literal["max_sharpe", "min_volatility", "risk_parity", "max_return_vol_cap"] = "max_sharpe"
    view_confidence: float = Field(0.75, ge=0.2, le=1.0)
    max_single_weight: float = Field(0.45, ge=0.15, le=1.0)
    max_volatility: float | None = Field(None, ge=0.04, le=0.35)
    custom_returns: dict[str, float] = Field(default_factory=dict)
    inflation_adjusted: bool = False


class MacroAssetAssumption(BaseModel):
    asset_class: str
    label: str
    forward_return: float
    historical_return: float
    blended_return: float


class MacroPortfolioOption(BaseModel):
    id: str
    name: str
    description: str
    holdings: list[Holding]
    expected_return: float
    expected_volatility: float
    expected_sharpe: float
    est_yield: float
    est_expense_ratio: float
    historical_metrics: PortfolioMetrics
    is_recommended: bool = False


class MacroOutlookResponse(BaseModel):
    preset: str
    preset_label: str
    preset_thesis: str
    start_date: str
    end_date: str
    view_confidence: float
    assumptions: list[MacroAssetAssumption]
    options: list[MacroPortfolioOption]
    historical_baseline: MacroPortfolioOption
    disclaimer: str
    warnings: list[str] = Field(default_factory=list)


class RegimeReadinessRequest(BaseModel):
    portfolio: PortfolioInput
    use_extended_sim: bool = True
    inflation_adjusted: bool = False
    margin_spread: float = Field(0.015, ge=0.0, le=0.20)


class QuadrantScore(BaseModel):
    id: str
    name: str
    description: str
    cagr: float
    max_drawdown: float
    sortino: float
    score: float
    grade: str
    sample_days: int


class RegimeFixOption(BaseModel):
    id: str
    name: str
    description: str
    added_tickers: list[str]
    holdings: list[Holding]
    overall_score: float
    overall_grade: str
    weakest_quadrant_before: float
    weakest_quadrant_after: float
    quadrants: list[QuadrantScore]
    metrics: PortfolioMetrics


class RegimeReadinessResponse(BaseModel):
    start_date: str
    end_date: str
    portfolio_name: str
    overall_score: float
    overall_grade: str
    weakest_quadrant_id: str
    weakest_quadrant_name: str
    blind_spot_diagnosis: str
    quadrants: list[QuadrantScore]
    original_metrics: PortfolioMetrics
    fixes: list[RegimeFixOption]
    warnings: list[str] = Field(default_factory=list)


class LifeMilestone(BaseModel):
    year: int = Field(..., ge=1, le=45)
    amount: float = Field(..., ge=-1e8, le=1e8)
    label: str = Field(..., min_length=1, max_length=60)
    recurring_years: int = Field(1, ge=1, le=35)


class MilestonePlanRequest(BaseModel):
    initial_amount: float = Field(100000.0, gt=0.0, le=1e9)
    periodic_cashflow: float = Field(1500.0, ge=-1e7, le=1e7)
    cashflow_frequency: Literal["monthly", "annual"] = "monthly"
    horizon_years: int = Field(20, ge=3, le=45)
    milestones: list[LifeMilestone] = Field(default_factory=list, max_length=8)
    current_portfolio: PortfolioInput | None = None
    inflation_adjusted: bool = True
    num_simulations: int = Field(1200, ge=300, le=3000)
    seed: int | None = 42


class GlideYearPoint(BaseModel):
    year: int
    growth_pct: float
    balanced_pct: float
    safety_pct: float
    p10: float
    p50: float
    p90: float


class BucketAllocation(BaseModel):
    name: str
    horizon_label: str
    target_dollars: float
    weight_pct: float
    holdings: list[Holding]


class MilestoneFundingStat(BaseModel):
    label: str
    year: int
    total_amount: float
    funded_probability: float


class MilestoneStrategySummary(BaseModel):
    id: str
    name: str
    description: str
    all_milestones_funded_prob: float
    survival_probability: float
    p10_final: float
    p50_final: float
    p90_final: float
    holdings: list[Holding]
    metrics: PortfolioMetrics
    is_recommended: bool = False


class MilestonePlanResponse(BaseModel):
    start_date: str
    end_date: str
    horizon_years: int
    recommended_id: str
    recommendation_note: str
    strategies: list[MilestoneStrategySummary]
    buckets: list[BucketAllocation]
    glide_schedule: list[GlideYearPoint]
    milestone_stats: list[MilestoneFundingStat]
    warnings: list[str] = Field(default_factory=list)


class TradeoffCandidatesRequest(BaseModel):
    initial_amount: float = Field(100000.0, gt=0.0, le=1e9)
    periodic_cashflow: float = Field(500.0, ge=-1e7, le=1e7)
    cashflow_frequency: Literal["monthly", "annual"] = "monthly"
    horizon_years: int = Field(15, ge=3, le=40)
    universe_mode: Literal["extended_sim", "etfs_only"] = "extended_sim"
    inflation_adjusted: bool = True
    seed: int | None = 42


class TradeoffCandidate(BaseModel):
    id: str
    name: str
    profile_tag: str
    profile_description: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    median_final_balance: float
    p10_final_balance: float
    p90_final_balance: float
    worst_dollar_crash: float
    max_recovery_months: float
    est_yield: float
    est_annual_income_yr1: float
    est_expense_ratio: float


class TradeoffCandidatesResponse(BaseModel):
    start_date: str
    end_date: str
    initial_amount: float
    horizon_years: int
    candidates: list[TradeoffCandidate]
    warnings: list[str] = Field(default_factory=list)


class IncomeDesignerRequest(BaseModel):
    target_monthly_income: float = Field(4000.0, gt=0.0, le=500000.0)
    years_to_income: int = Field(10, ge=0, le=40)
    payout_years: int = Field(30, ge=5, le=50)
    initial_amount: float = Field(150000.0, gt=0.0, le=1e9)
    monthly_contribution: float = Field(1500.0, ge=0.0, le=500000.0)
    income_style: Literal["balanced_swr", "dividend_growth", "high_yield"] = "balanced_swr"
    inflation_adjusted: bool = True
    num_simulations: int = Field(1200, ge=300, le=3000)
    seed: int | None = 42


class IncomeOption(BaseModel):
    id: str
    name: str
    description: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    est_yield: float
    est_expense_ratio: float
    swr_95: float
    paycheck_success_prob: float
    retirement_p50: float
    retirement_p10: float
    ending_p50: float
    est_monthly_dividends_at_start: float
    safe_monthly_paycheck_p50: float
    is_recommended: bool = False


class IncomeGapAdvice(BaseModel):
    meets_85_confidence: bool
    summary: str
    extra_monthly_savings_needed: float | None = None
    extra_years_to_delay: int | None = None
    sustainable_monthly_paycheck_85: float


class IncomeDesignerResponse(BaseModel):
    start_date: str
    end_date: str
    target_monthly_income: float
    years_to_income: int
    payout_years: int
    required_nest_egg_4pct: float
    recommended_id: str
    options: list[IncomeOption]
    gap_advice: IncomeGapAdvice
    warnings: list[str] = Field(default_factory=list)


class SequenceOptimizeRequest(BaseModel):
    initial_amount: float = Field(500000.0, gt=0.0, le=1e9)
    periodic_cashflow: float = Field(-20000.0, ge=-1e7, le=1e7)
    cashflow_frequency: Literal["monthly", "annual"] = "annual"
    horizon_years: int = Field(20, ge=5, le=45)
    shock_mode: Literal["natural_p10", "forced_year1_crash"] = "natural_p10"
    universe_mode: Literal["extended_sim", "etfs_only"] = "extended_sim"
    current_portfolio: PortfolioInput | None = None
    inflation_adjusted: bool = True
    num_simulations: int = Field(1200, ge=300, le=3000)
    seed: int | None = 42


class SequenceCandidate(BaseModel):
    id: str
    name: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    survival_probability: float
    early_crash_survival: float
    p10_final_balance: float
    median_final_balance: float
    early_crash_p50: float
    sequence_risk_score: float
    is_recommended: bool = False


class SequenceOptimizeResponse(BaseModel):
    start_date: str
    end_date: str
    horizon_years: int
    shock_mode: str
    recommended_id: str
    recommendation_note: str
    candidates: list[SequenceCandidate]
    current_portfolio: SequenceCandidate | None = None
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Future Planner Combo (#3 Famous Blueprints Matcher, #2 Sleep-at-Night Quiz)
# ---------------------------------------------------------------------------

class BlueprintsMatchRequest(BaseModel):
    goal: Literal["balanced", "growth", "capital_preservation", "retirement_swr", "income"] = "balanced"
    horizon_years: int = Field(15, ge=3, le=45)
    initial_amount: float = Field(100000.0, gt=0.0, le=1e9)
    max_drawdown_comfort: float = Field(0.25, ge=0.08, le=0.60)
    use_extended_sim: bool = True
    current_portfolio: PortfolioInput | None = None
    inflation_adjusted: bool = True
    num_simulations: int = Field(900, ge=300, le=2000)
    seed: int | None = 42


class BlueprintMatchItem(BaseModel):
    id: str
    name: str
    creator: str
    philosophy: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    est_yield: float
    est_expense_ratio: float
    swr_95: float
    p10_final: float
    p50_final: float
    goal_fit_score: float
    dna_similarity: float | None = None
    is_top_match: bool = False
    is_dna_twin: bool = False


class BlueprintsMatchResponse(BaseModel):
    start_date: str
    end_date: str
    horizon_years: int
    top_match_id: str
    dna_twin_id: str | None = None
    summary_note: str
    current_metrics: PortfolioMetrics | None = None
    current_name: str | None = None
    blueprints: list[BlueprintMatchItem]
    warnings: list[str] = Field(default_factory=list)


class RiskQuizRequest(BaseModel):
    investment_amount: float = Field(100000.0, gt=0.0, le=1e9)
    horizon_years: int = Field(15, ge=1, le=45)
    emergency_fund_months: int = Field(6, ge=0, le=36)
    income_stability: Literal["variable", "moderate", "very_stable", "retired"] = "moderate"
    investing_experience: Literal["beginner", "intermediate", "experienced"] = "intermediate"
    crash_reaction: Literal["sell_all", "sell_some", "hold_nervous", "hold_calm", "buy_more"] = "hold_nervous"
    max_dollar_pain_pct: float = Field(0.25, ge=0.05, le=0.55)
    use_extended_sim: bool = True
    inflation_adjusted: bool = True
    seed: int | None = 42


class RiskQuizPortfolio(BaseModel):
    id: str
    tier: str
    name: str
    description: str
    holdings: list[Holding]
    metrics: PortfolioMetrics
    worst_dollar_loss: float
    trough_balance: float
    worst_period_label: str | None = None
    max_recovery_months: float
    bad_year_dollar_loss: float
    good_year_dollar_gain: float
    median_horizon_wealth: float
    p10_horizon_wealth: float
    est_yield: float
    is_recommended: bool = False


class RiskQuizResponse(BaseModel):
    start_date: str
    end_date: str
    investment_amount: float
    horizon_years: int
    persona_title: str
    persona_summary: str
    risk_capacity_score: float
    risk_tolerance_score: float
    overall_risk_budget: float
    mismatch_warning: str | None = None
    calibrated_max_drawdown: float
    calibrated_target_vol: float
    portfolios: list[RiskQuizPortfolio]
    warnings: list[str] = Field(default_factory=list)
