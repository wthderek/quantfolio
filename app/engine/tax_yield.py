from __future__ import annotations

from app.data.universe import UNIVERSE_BY_TICKER
from app.models.schemas import AssetLocationAnalysis, AssetLocationItem, Holding

# Approximate reference annual distribution / dividend yields (decimal).
# Used for educational income filtering and tax-location guidance — not live dividend feeds.
REFERENCE_YIELDS: dict[str, float] = {
    # Broad US Equities & Dividend ETFs
    "SPY": 0.0125, "VOO": 0.0125, "IVV": 0.0125, "SPYM": 0.0125, "VTI": 0.0130, "ITOT": 0.0130,
    "QQQ": 0.0060, "QQQM": 0.0060, "VUG": 0.0055, "SCHG": 0.0050, "IWF": 0.0060, "MGK": 0.0055,
    "VTV": 0.0220, "IWD": 0.0200, "SCHV": 0.0240, "RSP": 0.0160, "DIA": 0.0170,
    "SCHD": 0.0355, "VYM": 0.0285, "VIG": 0.0175, "DGRO": 0.0220, "HDV": 0.0360,
    "DVY": 0.0370, "SDY": 0.0260, "NOBL": 0.0210, "JEPI": 0.0740, "JEPQ": 0.0950,
    "IWM": 0.0140, "IJR": 0.0145, "VB": 0.0140, "VBR": 0.0210, "AVUV": 0.0190,
    "IJH": 0.0145, "VO": 0.0155,
    # International
    "VXUS": 0.0300, "VEA": 0.0310, "IEFA": 0.0305, "EFA": 0.0300, "VEU": 0.0300,
    "VWO": 0.0330, "IEMG": 0.0280, "EEM": 0.0240, "VYMI": 0.0440, "SCHF": 0.0300,
    # Sectors
    "XLU": 0.0310, "VPU": 0.0300, "XLP": 0.0260, "VDC": 0.0250, "XLE": 0.0340, "VDE": 0.0330,
    "AMLP": 0.0760, "XLF": 0.0160, "XLV": 0.0155, "XLK": 0.0070, "VGT": 0.0070, "SMH": 0.0055,
    "XLI": 0.0145, "XLY": 0.0080, "XLB": 0.0190, "XLC": 0.0100, "XLRE": 0.0340,
    # Fixed Income & Cash
    "BND": 0.0440, "AGG": 0.0435, "BNDX": 0.0320, "TLT": 0.0430, "VGLT": 0.0430,
    "IEF": 0.0405, "VGIT": 0.0400, "SHY": 0.0420, "VGSH": 0.0425, "BIL": 0.0450,
    "SGOV": 0.0455, "USFR": 0.0470, "TFLO": 0.0465, "TIP": 0.0390, "VTIP": 0.0410,
    "LQD": 0.0500, "VCIT": 0.0510, "VCSH": 0.0480, "HYG": 0.0680, "JNK": 0.0690,
    "USHY": 0.0710, "BKLN": 0.0780, "EMB": 0.0580, "MUB": 0.0310, "VTEB": 0.0320,
    "MBB": 0.0420, "EDV": 0.0440,
    # Real Assets
    "GLD": 0.0, "IAU": 0.0, "GLDM": 0.0, "SLV": 0.0, "VNQ": 0.0390, "SCHH": 0.0360,
    "IYR": 0.0320, "VNQI": 0.0430, "DBC": 0.0400, "PDBC": 0.0450, "DBMF": 0.0450,
    # Return-Stacked, Crisis-Alpha, Factor & Thematic
    "NTSX": 0.0140, "NTSI": 0.0250, "NTSE": 0.0270, "RSSB": 0.0200, "GDE": 0.0110, "RSST": 0.0220,
    "KMLM": 0.0450, "CTA": 0.0450, "BTAL": 0.0420, "TAIL": 0.0360, "SVOL": 0.1600,
    "COWZ": 0.0180, "MOAT": 0.0140, "DGRW": 0.0180, "AVLV": 0.0210, "AVEM": 0.0310,
    "DFAC": 0.0140, "DFUV": 0.0220, "CIBR": 0.0050, "GRID": 0.0110, "URA": 0.0200,
    "BOTZ": 0.0030, "AIQ": 0.0025, "COPX": 0.0230, "IBIT": 0.0, "FBTC": 0.0,
    # Global ADRs
    "TSM": 0.0140, "ASML": 0.0095, "NVO": 0.0160, "SAP": 0.0100, "TM": 0.0280,
    "AZN": 0.0210, "SONY": 0.0065, "MELI": 0.0, "SHOP": 0.0,
    # Simulated *SIM
    "SPYSIM": 0.0125, "VOOSIM": 0.0125, "VTISIM": 0.0130, "QQQSIM": 0.0060,
    "IWMSIM": 0.0140, "DIASIM": 0.0170, "SCHDSIM": 0.0355,
    "VXUSSIM": 0.0300, "VEASIM": 0.0310, "VWOSIM": 0.0330,
    "BNDSIM": 0.0440, "AGGSIM": 0.0435, "TLTSIM": 0.0430, "IEFSIM": 0.0405,
    "SHYSIM": 0.0420, "BILSIM": 0.0450, "CASHX": 0.0450,
    "GLDSIM": 0.0, "VNQSIM": 0.0390,
    "XLKSIM": 0.0070, "XLUSIM": 0.0310, "XLFSIM": 0.0160, "XLVSIM": 0.0155,
    "XLESIM": 0.0340, "XLPSIM": 0.0260, "XLBSIM": 0.0190, "XLISIM": 0.0145,
    "XLYSIM": 0.0080, "XLCSIM": 0.0100, "XLRESIM": 0.0340, "VGTSIM": 0.0070, "SMHSIM": 0.0055,
    "UPROSIM": 0.0050, "SSOSIM": 0.0080, "TQQQSIM": 0.0030, "QLDSIM": 0.0040,
    "TMFSIM": 0.0320, "NTSXSIM": 0.0140,
    # Common high-yield / blue-chip stocks
    "VZ": 0.0640, "KO": 0.0300, "PEP": 0.0340, "PG": 0.0240, "JNJ": 0.0320,
    "XOM": 0.0340, "CVX": 0.0420, "PFE": 0.0620, "ABBV": 0.0340, "DUK": 0.0380,
    "SO": 0.0340, "NEE": 0.0290, "PLD": 0.0330, "AMT": 0.0310, "SPG": 0.0480,
    "AAPL": 0.0045, "MSFT": 0.0075, "NVDA": 0.0003, "AMZN": 0.0, "GOOGL": 0.0045,
    "META": 0.0035, "TSLA": 0.0, "BRK-B": 0.0,
}

_TAX_EXEMPT_MUNIS = {"MUB", "VTEB"}
_HIGH_INCOME_ETFS = {"JEPI", "JEPQ", "AMLP", "HYG", "JNK", "USHY", "BKLN", "EMB", "LQD", "VCIT", "VCSH", "BND", "BNDSIM", "AGG", "AGGSIM", "TLT", "TLTSIM", "IEF", "IEFSIM", "SHY", "SHYSIM", "BIL", "BILSIM", "CASHX", "SGOV", "USFR", "TFLO", "TIP", "VTIP", "MBB", "EDV", "VGLT", "VGIT", "VGSH"}
_REIT_TICKERS = {"VNQ", "VNQSIM", "SCHH", "IYR", "VNQI", "XLRE", "XLRESIM", "PLD", "AMT", "EQIX", "SPG"}
_HIGH_GROWTH_TICKERS = {"QQQ", "QQQSIM", "QQQM", "VUG", "SCHG", "IWF", "MGK", "VGT", "VGTSIM", "XLK", "XLKSIM", "SMH", "SMHSIM", "SOXX", "IGV", "UPRO", "UPROSIM", "SSO", "SSOSIM", "TQQQ", "TQQQSIM", "QLD", "QLDSIM", "TMF", "TMFSIM"}


def get_estimated_yield(ticker: str) -> float:
    """Return approximate reference annual dividend/distribution yield (decimal)."""
    base = ticker.upper().strip().split("?")[0]
    if base in REFERENCE_YIELDS:
        return REFERENCE_YIELDS[base]
    meta = UNIVERSE_BY_TICKER.get(base)
    if meta is not None:
        if meta.asset_class == "fixed_income":
            return 0.042
        if meta.asset_class == "intl_equity":
            return 0.030
        if meta.asset_class == "real_assets":
            return 0.032 if "REIT" in meta.category or "Real Estate" in meta.category else 0.005
        if meta.instrument_type == "stock":
            return 0.015
    return 0.015


def estimate_portfolio_yield(holdings: list[Holding]) -> float:
    """Compute weighted approximate annual dividend/distribution yield."""
    total_abs = sum(abs(h.weight) for h in holdings)
    if total_abs <= 1e-8:
        return 0.0
    return sum(max(h.weight, 0.0) * get_estimated_yield(h.ticker) for h in holdings)


def compute_asset_location(
    holdings: list[Holding],
    has_tactical: bool = False,
) -> AssetLocationAnalysis:
    """
    Recommend Taxable vs Tax-Deferred (401k/IRA) vs Roth IRA account placement
    for each holding to minimize ordinary-income & turnover tax drag.
    """
    total_w = sum(max(h.weight, 0.0) for h in holdings) or 1.0
    items: list[AssetLocationItem] = []
    est_savings = 0.0

    for h in holdings:
        base = h.ticker.upper().strip().split("?")[0]
        y = get_estimated_yield(base)
        w = float(h.weight)
        norm_w = max(w, 0.0) / total_w
        meta = UNIVERSE_BY_TICKER.get(base)
        is_intl = bool(meta and meta.asset_class == "intl_equity")
        is_cmdty_alt = bool(meta and meta.asset_class == "real_assets" and any(k in meta.category for k in ("Commodit", "Managed", "Crude")))
        is_gold = base in {"GLD", "IAU", "GLDM", "GLDSIM", "SLV"}

        if base in _TAX_EXEMPT_MUNIS:
            acct, label, eff = "taxable", "Taxable Brokerage", "high"
            rationale = "Federally tax-exempt municipal bond interest is wasted inside tax-advantaged accounts."
        elif has_tactical:
            acct, label, eff = "tax_deferred", "Tax-Deferred (401k / IRA)", "low"
            rationale = "Tactical switching creates frequent short-term gains — shelter inside an IRA/401k."
            est_savings += norm_w * 0.0065
        elif base in _REIT_TICKERS:
            acct, label, eff = "tax_deferred", "Tax-Deferred (401k / IRA)", "low"
            rationale = "REIT distributions are mostly taxed as ordinary income rather than qualified dividends."
            est_savings += norm_w * y * 0.22
        elif base in _HIGH_INCOME_ETFS or is_cmdty_alt or (meta and meta.asset_class == "fixed_income"):
            acct, label, eff = "tax_deferred", "Tax-Deferred (401k / IRA)", "low"
            rationale = f"Est. {y*100:.1f}% distributions taxed as ordinary income (interest/options/futures); best sheltered."
            est_savings += norm_w * y * 0.20
        elif base in _HIGH_GROWTH_TICKERS or (meta and meta.instrument_type == "stock" and y < 0.015):
            acct, label, eff = "roth", "Roth IRA (Tax-Free Growth)", "high"
            rationale = "Highest long-term compounding potential — let decades of gains grow completely tax-free."
            est_savings += norm_w * 0.0020
        elif is_gold:
            acct, label, eff = "tax_deferred", "Tax-Deferred / Taxable (Hold)", "medium"
            rationale = "Zero yield while held, though realized long-term gains face the 28% collectibles rate in taxable."
            est_savings += norm_w * 0.0010
        elif is_intl:
            acct, label, eff = "taxable", "Taxable Brokerage", "high"
            rationale = "Eligible for the Foreign Tax Credit in taxable accounts (lost inside IRAs/401ks)."
            est_savings += norm_w * 0.0020
        else:
            acct, label, eff = "taxable", "Taxable Brokerage", "high"
            rationale = "Broad low-turnover ETF with mostly qualified dividends and favorable long-term capital gains."

        items.append(
            AssetLocationItem(
                ticker=h.ticker,
                weight=round(w, 4),
                est_yield=round(y, 4),
                recommended_account=acct,  # type: ignore[arg-type]
                account_label=label,
                tax_efficiency=eff,  # type: ignore[arg-type]
                rationale=rationale,
            )
        )

    items.sort(key=lambda x: abs(x.weight), reverse=True)
    port_yield = estimate_portfolio_yield(holdings)
    return AssetLocationAnalysis(
        portfolio_est_yield=round(port_yield, 4),
        est_annual_tax_savings_bps=round(min(est_savings * 10000.0, 250.0), 1),
        disclaimer=(
            "Yield figures and account-placement suggestions use approximate reference US tax rules "
            "(ordinary income vs qualified dividends & Foreign Tax Credit) for educational planning only — not tax advice."
        ),
        items=items,
    )
