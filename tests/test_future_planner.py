from __future__ import annotations

import numpy as np
import pandas as pd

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
from app.models.schemas import (
    BlueprintsMatchRequest,
    Holding,
    IncomeDesignerRequest,
    LifeMilestone,
    MacroOutlookRequest,
    MilestonePlanRequest,
    PortfolioInput,
    RegimeReadinessRequest,
    RiskQuizRequest,
    SequenceOptimizeRequest,
    TradeoffCandidatesRequest,
)


def _make_multi_regime_prices(seed: int = 21) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", "2024-12-31")
    n = len(dates)

    # Regime-dependent drift so quadrants behave distinctly
    is_crash = ((dates >= "2000-03-24") & (dates <= "2002-10-09")) | ((dates >= "2007-10-09") & (dates <= "2009-03-09"))
    is_stag = (dates >= "2022-01-01") & (dates <= "2022-12-31")

    r_spy = rng.normal(0.00045, 0.011, n)
    r_spy[is_crash] -= 0.0018
    r_spy[is_stag] -= 0.0011

    r_vxus = 0.72 * r_spy + rng.normal(0.00012, 0.007, n)
    r_qqq = 1.18 * r_spy + rng.normal(0.0001, 0.008, n)
    r_ief = rng.normal(0.00018, 0.004, n) - 0.25 * r_spy
    r_ief[is_stag] -= 0.0009
    r_tlt = rng.normal(0.00022, 0.0075, n) - 0.35 * r_spy
    r_tlt[is_stag] -= 0.0018
    r_bil = np.full(n, 0.025 / 252.0)
    r_gld = rng.normal(0.00032, 0.0085, n) + np.where(is_stag, 0.0008, 0.0)
    r_schd = 0.85 * r_spy + rng.normal(0.00018, 0.005, n)
    r_jepi = 0.65 * r_spy + rng.normal(0.00022, 0.0045, n)

    prices = pd.DataFrame(
        {
            "SPY": 100.0 * np.cumprod(1.0 + r_spy),
            "QQQ": 100.0 * np.cumprod(1.0 + r_qqq),
            "VXUS": 100.0 * np.cumprod(1.0 + r_vxus),
            "IEF": 100.0 * np.cumprod(1.0 + r_ief),
            "TLT": 100.0 * np.cumprod(1.0 + r_tlt),
            "BIL": 100.0 * np.cumprod(1.0 + r_bil),
            "GLD": 100.0 * np.cumprod(1.0 + r_gld),
            "SCHD": 100.0 * np.cumprod(1.0 + r_schd),
            "JEPI": 100.0 * np.cumprod(1.0 + r_jepi),
            "BND": 100.0 * np.cumprod(1.0 + (0.6 * r_ief + 0.4 * r_bil)),
            "SHY": 100.0 * np.cumprod(1.0 + (0.2 * r_ief + 0.8 * r_bil)),
            "VTI": 100.0 * np.cumprod(1.0 + r_spy),
        },
        index=dates,
    )
    rf = pd.Series(0.025 / 252.0, index=dates, dtype=float)
    cpi = pd.Series(100.0 * np.cumprod(np.full(n, 1.0 + 0.025 / 252.0)), index=dates, dtype=float)
    return prices, rf, cpi


def test_macro_outlook_optimizer() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    req = MacroOutlookRequest(preset="stagflation", universe_mode="etfs_only", view_confidence=0.80)
    resp = run_macro_outlook_optimizer(req, prices, rf, cpi)
    assert resp.preset == "stagflation"
    assert len(resp.assumptions) >= 3
    assert len(resp.options) == 3
    assert resp.options[0].is_recommended is True
    assert abs(sum(h.weight for h in resp.options[0].holdings) - 1.0) < 0.02
    assert resp.historical_baseline.id == "macro-hist"


def test_regime_readiness_grades_and_fixes() -> None:
    prices, rf, _ = _make_multi_regime_prices()
    req = RegimeReadinessRequest(
        portfolio=PortfolioInput(
            id="eq",
            name="100% SPY",
            holdings=[Holding(ticker="SPY", weight=1.0)],
        ),
        use_extended_sim=False,
    )
    resp = run_regime_readiness(req, prices, rf)
    assert 0.0 <= resp.overall_score <= 100.0
    assert len(resp.quadrants) >= 3
    assert len(resp.fixes) == 2
    assert resp.fixes[0].added_tickers


def test_milestone_planner_strategies_and_buckets() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    req = MilestonePlanRequest(
        initial_amount=150000.0,
        periodic_cashflow=1500.0,
        cashflow_frequency="monthly",
        horizon_years=15,
        milestones=[
            LifeMilestone(year=4, amount=-40000.0, label="Home Down Payment"),
            LifeMilestone(year=10, amount=-25000.0, label="Tuition", recurring_years=2),
        ],
        num_simulations=400,
    )
    resp = run_milestone_planner(req, prices, rf, cpi)
    assert len(resp.strategies) == 3
    assert len(resp.buckets) == 3
    assert abs(sum(b.weight_pct for b in resp.buckets) - 100.0) < 0.5
    assert len(resp.glide_schedule) == 15
    assert len(resp.milestone_stats) == 2
    assert any(s.is_recommended for s in resp.strategies)


def test_tradeoff_candidates_returns_six_archetypes() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    req = TradeoffCandidatesRequest(initial_amount=100000.0, periodic_cashflow=500.0, horizon_years=15, universe_mode="etfs_only")
    resp = run_tradeoff_candidates(req, prices, rf, cpi)
    assert len(resp.candidates) == 6
    assert all(c.median_final_balance >= c.p10_final_balance for c in resp.candidates)
    assert all(c.worst_dollar_crash >= 0.0 for c in resp.candidates)


def test_income_designer_and_gap_advice() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    req = IncomeDesignerRequest(
        target_monthly_income=4000.0,
        years_to_income=10,
        payout_years=25,
        initial_amount=120000.0,
        monthly_contribution=1500.0,
        num_simulations=400,
    )
    resp = run_income_designer(req, prices, rf, cpi)
    assert len(resp.options) == 3
    assert any(o.is_recommended for o in resp.options)
    assert resp.gap_advice.sustainable_monthly_paycheck_85 >= 0.0
    assert resp.required_nest_egg_4pct == 1200000.0


def test_sequence_optimizer_both_modes() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    curr = PortfolioInput(id="c1", name="60/40", holdings=[Holding(ticker="SPY", weight=0.6), Holding(ticker="IEF", weight=0.4)])
    for mode in ("natural_p10", "forced_year1_crash"):
        req = SequenceOptimizeRequest(
            initial_amount=500000.0,
            periodic_cashflow=-20000.0,
            cashflow_frequency="annual",
            horizon_years=20,
            shock_mode=mode,  # type: ignore[arg-type]
            universe_mode="etfs_only",
            current_portfolio=curr,
            num_simulations=400,
        )
        resp = run_sequence_optimizer(req, prices, rf, cpi)
        assert len(resp.candidates) == 8
        assert resp.candidates[0].is_recommended is True
        assert resp.current_portfolio is not None


def test_blueprints_matcher_and_dna_twin() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    curr = PortfolioInput(id="c2", name="My 60/40", holdings=[Holding(ticker="VTI", weight=0.6), Holding(ticker="BND", weight=0.4)])
    req = BlueprintsMatchRequest(
        goal="balanced",
        horizon_years=15,
        initial_amount=100000.0,
        max_drawdown_comfort=0.30,
        use_extended_sim=False,
        current_portfolio=curr,
        num_simulations=350,
    )
    resp = run_blueprints_matcher(req, prices, rf, cpi)
    assert len(resp.blueprints) == 12
    assert sum(1 for b in resp.blueprints if b.is_top_match) == 1
    assert sum(1 for b in resp.blueprints if b.is_dna_twin) == 1
    assert resp.dna_twin_id is not None
    assert all(b.dna_similarity is not None and 0.0 <= b.dna_similarity <= 100.0 for b in resp.blueprints)


def test_risk_quiz_mismatch_and_dollar_previews() -> None:
    prices, rf, cpi = _make_multi_regime_prices()
    req = RiskQuizRequest(
        investment_amount=200000.0,
        horizon_years=3,
        emergency_fund_months=2,
        income_stability="variable",
        investing_experience="experienced",
        crash_reaction="buy_more",
        max_dollar_pain_pct=0.45,
        use_extended_sim=False,
    )
    resp = run_risk_quiz(req, prices, rf, cpi)
    assert resp.mismatch_warning is not None
    assert resp.risk_tolerance_score > resp.risk_capacity_score + 20.0
    assert len(resp.portfolios) == 3
    assert sum(1 for p in resp.portfolios if p.is_recommended) == 1
    for p in resp.portfolios:
        assert p.worst_dollar_loss >= 0.0
        assert p.trough_balance <= 200000.0 + 1e-2
