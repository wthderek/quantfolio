from __future__ import annotations

from app.data.simulator import SIMULATED_UNIVERSE_ASSETS
from app.models.schemas import Holding, PortfolioInput, PresetPortfolio, UniverseAsset

# Curated database of 164 liquid US-listed ETFs, ALL strictly >= $1.0B net assets (AUM).
# Note: AUM figures are approximate reference values (in USD billions) used for filtering/sorting.
CURATED_UNIVERSE: list[UniverseAsset] = [
    # --- US Equities (51 ETFs) ---
    UniverseAsset(ticker="SPY", name="SPDR S&P 500 ETF Trust", asset_class="us_equity", category="US Large Blend", core_default=True, expense_ratio=0.0009, aum_billions=620.0, inception_year=1993),
    UniverseAsset(ticker="VOO", name="Vanguard S&P 500 ETF", asset_class="us_equity", category="US Large Blend", core_default=False, expense_ratio=0.0003, aum_billions=590.0, inception_year=2010),
    UniverseAsset(ticker="IVV", name="iShares Core S&P 500 ETF", asset_class="us_equity", category="US Large Blend", core_default=False, expense_ratio=0.0003, aum_billions=565.0, inception_year=2000),
    UniverseAsset(ticker="VTI", name="Vanguard Total Stock Market ETF", asset_class="us_equity", category="US Total Market", core_default=True, expense_ratio=0.0003, aum_billions=465.0, inception_year=2001),
    UniverseAsset(ticker="QQQ", name="Invesco QQQ Trust (Nasdaq-100)", asset_class="us_equity", category="US Large Growth", core_default=True, expense_ratio=0.0020, aum_billions=310.0, inception_year=1999),
    UniverseAsset(ticker="VUG", name="Vanguard Growth ETF", asset_class="us_equity", category="US Large Growth", core_default=True, expense_ratio=0.0004, aum_billions=155.0, inception_year=2004),
    UniverseAsset(ticker="VTV", name="Vanguard Value ETF", asset_class="us_equity", category="US Large Value", core_default=True, expense_ratio=0.0004, aum_billions=130.0, inception_year=2004),
    UniverseAsset(ticker="IWF", name="iShares Russell 1000 Growth ETF", asset_class="us_equity", category="US Large Growth", core_default=False, expense_ratio=0.0019, aum_billions=105.0, inception_year=2000),
    UniverseAsset(ticker="IJH", name="iShares Core S&P Mid-Cap ETF", asset_class="us_equity", category="US Mid Blend", core_default=True, expense_ratio=0.0005, aum_billions=95.0, inception_year=2000),
    UniverseAsset(ticker="VIG", name="Vanguard Dividend Appreciation ETF", asset_class="us_equity", category="US Dividend Growth", core_default=True, expense_ratio=0.0005, aum_billions=90.0, inception_year=2006),
    UniverseAsset(ticker="IJR", name="iShares Core S&P Small-Cap ETF", asset_class="us_equity", category="US Small Blend", core_default=True, expense_ratio=0.0006, aum_billions=85.0, inception_year=2000),
    UniverseAsset(ticker="IWM", name="iShares Russell 2000 ETF", asset_class="us_equity", category="US Small Blend", core_default=True, expense_ratio=0.0019, aum_billions=72.0, inception_year=2000),
    UniverseAsset(ticker="VO", name="Vanguard Mid-Cap ETF", asset_class="us_equity", category="US Mid Blend", core_default=False, expense_ratio=0.0004, aum_billions=75.0, inception_year=2004),
    UniverseAsset(ticker="RSP", name="Invesco S&P 500 Equal Weight ETF", asset_class="us_equity", category="US Large Blend EW", core_default=True, expense_ratio=0.0020, aum_billions=70.0, inception_year=2003),
    UniverseAsset(ticker="SCHD", name="Schwab U.S. Dividend Equity ETF", asset_class="us_equity", category="US Dividend Value", core_default=False, expense_ratio=0.0006, aum_billions=66.0, inception_year=2011),
    UniverseAsset(ticker="ITOT", name="iShares Core S&P Total US Stock ETF", asset_class="us_equity", category="US Total Market", core_default=False, expense_ratio=0.0003, aum_billions=64.0, inception_year=2004),
    UniverseAsset(ticker="IWD", name="iShares Russell 1000 Value ETF", asset_class="us_equity", category="US Large Value", core_default=False, expense_ratio=0.0019, aum_billions=60.0, inception_year=2000),
    UniverseAsset(ticker="VYM", name="Vanguard High Dividend Yield ETF", asset_class="us_equity", category="US High Dividend", core_default=True, expense_ratio=0.0006, aum_billions=59.0, inception_year=2006),
    UniverseAsset(ticker="VB", name="Vanguard Small-Cap ETF", asset_class="us_equity", category="US Small Blend", core_default=False, expense_ratio=0.0005, aum_billions=62.0, inception_year=2004),
    UniverseAsset(ticker="SPYM", name="State Street SPDR Portfolio S&P 500 ETF", asset_class="us_equity", category="US Large Blend", core_default=False, expense_ratio=0.0002, aum_billions=55.0, inception_year=2005),
    UniverseAsset(ticker="SCHX", name="Schwab U.S. Large-Cap ETF", asset_class="us_equity", category="US Large Blend", core_default=False, expense_ratio=0.0003, aum_billions=50.0, inception_year=2009),
    UniverseAsset(ticker="QUAL", name="iShares MSCI USA Quality Factor ETF", asset_class="us_equity", category="US Quality Factor", core_default=False, expense_ratio=0.0015, aum_billions=49.0, inception_year=2013),
    UniverseAsset(ticker="VV", name="Vanguard Large-Cap ETF", asset_class="us_equity", category="US Large Blend", core_default=False, expense_ratio=0.0004, aum_billions=38.0, inception_year=2004),
    UniverseAsset(ticker="QQQM", name="Invesco NASDAQ 100 ETF", asset_class="us_equity", category="US Large Growth", core_default=False, expense_ratio=0.0015, aum_billions=40.0, inception_year=2020),
    UniverseAsset(ticker="SCHG", name="Schwab U.S. Large-Cap Growth ETF", asset_class="us_equity", category="US Large Growth", core_default=False, expense_ratio=0.0004, aum_billions=38.0, inception_year=2009),
    UniverseAsset(ticker="IWB", name="iShares Russell 1000 ETF", asset_class="us_equity", category="US Large Blend", core_default=False, expense_ratio=0.0015, aum_billions=39.0, inception_year=2000),
    UniverseAsset(ticker="DIA", name="SPDR Dow Jones Industrial Avg ETF", asset_class="us_equity", category="US Large Value", core_default=True, expense_ratio=0.0016, aum_billions=37.0, inception_year=1998),
    UniverseAsset(ticker="JEPI", name="JPMorgan Equity Premium Income ETF", asset_class="us_equity", category="US Covered Call", core_default=False, expense_ratio=0.0035, aum_billions=37.0, inception_year=2020),
    UniverseAsset(ticker="SCHB", name="Schwab U.S. Broad Market ETF", asset_class="us_equity", category="US Total Market", core_default=False, expense_ratio=0.0003, aum_billions=32.0, inception_year=2009),
    UniverseAsset(ticker="VBR", name="Vanguard Small-Cap Value ETF", asset_class="us_equity", category="US Small Value", core_default=True, expense_ratio=0.0007, aum_billions=31.0, inception_year=2004),
    UniverseAsset(ticker="DGRO", name="iShares Core Dividend Growth ETF", asset_class="us_equity", category="US Dividend Growth", core_default=False, expense_ratio=0.0008, aum_billions=31.0, inception_year=2014),
    UniverseAsset(ticker="SPYG", name="SPDR Portfolio S&P 500 Growth ETF", asset_class="us_equity", category="US Large Growth", core_default=False, expense_ratio=0.0004, aum_billions=33.0, inception_year=2000),
    UniverseAsset(ticker="MGK", name="Vanguard Mega Cap Growth ETF", asset_class="us_equity", category="US Mega Growth", core_default=False, expense_ratio=0.0007, aum_billions=25.0, inception_year=2007),
    UniverseAsset(ticker="MDY", name="SPDR S&P MidCap 400 ETF Trust", asset_class="us_equity", category="US Mid Blend", core_default=False, expense_ratio=0.0023, aum_billions=24.0, inception_year=1995),
    UniverseAsset(ticker="USMV", name="iShares MSCI USA Min Vol Factor ETF", asset_class="us_equity", category="US Low Volatility", core_default=False, expense_ratio=0.0015, aum_billions=24.0, inception_year=2011),
    UniverseAsset(ticker="SDY", name="SPDR S&P Dividend ETF", asset_class="us_equity", category="US Dividend Growth", core_default=False, expense_ratio=0.0035, aum_billions=20.0, inception_year=2005),
    UniverseAsset(ticker="JEPQ", name="JPMorgan Nasdaq Equity Prem Inc ETF", asset_class="us_equity", category="US Covered Call", core_default=False, expense_ratio=0.0035, aum_billions=21.0, inception_year=2022),
    UniverseAsset(ticker="DVY", name="iShares Select Dividend ETF", asset_class="us_equity", category="US High Dividend", core_default=False, expense_ratio=0.0038, aum_billions=19.0, inception_year=2003),
    UniverseAsset(ticker="VBK", name="Vanguard Small-Cap Growth ETF", asset_class="us_equity", category="US Small Growth", core_default=False, expense_ratio=0.0007, aum_billions=19.0, inception_year=2004),
    UniverseAsset(ticker="SCHA", name="Schwab U.S. Small-Cap ETF", asset_class="us_equity", category="US Small Blend", core_default=False, expense_ratio=0.0004, aum_billions=18.0, inception_year=2009),
    UniverseAsset(ticker="OEF", name="iShares S&P 100 ETF", asset_class="us_equity", category="US Mega Blend", core_default=False, expense_ratio=0.0020, aum_billions=16.0, inception_year=2000),
    UniverseAsset(ticker="MTUM", name="iShares MSCI USA Momentum Factor ETF", asset_class="us_equity", category="US Momentum", core_default=False, expense_ratio=0.0015, aum_billions=15.0, inception_year=2013),
    UniverseAsset(ticker="AVUV", name="Avantis U.S. Small Cap Value ETF", asset_class="us_equity", category="US Small Value", core_default=False, expense_ratio=0.0025, aum_billions=15.0, inception_year=2019),
    UniverseAsset(ticker="IWN", name="iShares Russell 2000 Value ETF", asset_class="us_equity", category="US Small Value", core_default=False, expense_ratio=0.0024, aum_billions=13.0, inception_year=2000),
    UniverseAsset(ticker="IWO", name="iShares Russell 2000 Growth ETF", asset_class="us_equity", category="US Small Growth", core_default=False, expense_ratio=0.0024, aum_billions=12.0, inception_year=2000),
    UniverseAsset(ticker="NOBL", name="ProShares S&P 500 Dividend Aristocrats", asset_class="us_equity", category="US Dividend Growth", core_default=False, expense_ratio=0.0035, aum_billions=12.0, inception_year=2013),
    UniverseAsset(ticker="SCHV", name="Schwab U.S. Large-Cap Value ETF", asset_class="us_equity", category="US Large Value", core_default=False, expense_ratio=0.0004, aum_billions=12.0, inception_year=2009),
    UniverseAsset(ticker="HDV", name="iShares Core High Dividend ETF", asset_class="us_equity", category="US High Dividend", core_default=False, expense_ratio=0.0008, aum_billions=11.0, inception_year=2011),
    UniverseAsset(ticker="VONG", name="Vanguard Russell 1000 Growth ETF", asset_class="us_equity", category="US Large Growth", core_default=False, expense_ratio=0.0008, aum_billions=26.0, inception_year=2010),
    UniverseAsset(ticker="SPLV", name="Invesco S&P 500 Low Volatility ETF", asset_class="us_equity", category="US Low Volatility", core_default=False, expense_ratio=0.0025, aum_billions=7.5, inception_year=2011),
    UniverseAsset(ticker="SPMO", name="Invesco S&P 500 Momentum ETF", asset_class="us_equity", category="US Momentum", core_default=False, expense_ratio=0.0013, aum_billions=4.5, inception_year=2015),

    # --- Sector Equities (29 ETFs) ---
    UniverseAsset(ticker="VGT", name="Vanguard Information Technology ETF", asset_class="sector_equity", category="Technology", core_default=False, expense_ratio=0.0009, aum_billions=82.0, inception_year=2004),
    UniverseAsset(ticker="XLK", name="Technology Select Sector SPDR", asset_class="sector_equity", category="Technology", core_default=False, expense_ratio=0.0009, aum_billions=72.0, inception_year=1998),
    UniverseAsset(ticker="XLF", name="Financial Select Sector SPDR", asset_class="sector_equity", category="Financials", core_default=False, expense_ratio=0.0009, aum_billions=49.0, inception_year=1998),
    UniverseAsset(ticker="XLV", name="Health Care Select Sector SPDR", asset_class="sector_equity", category="Healthcare", core_default=False, expense_ratio=0.0009, aum_billions=38.0, inception_year=1998),
    UniverseAsset(ticker="XLE", name="Energy Select Sector SPDR", asset_class="sector_equity", category="Energy", core_default=False, expense_ratio=0.0009, aum_billions=34.0, inception_year=1998),
    UniverseAsset(ticker="SMH", name="VanEck Semiconductor ETF", asset_class="sector_equity", category="Semiconductors", core_default=False, expense_ratio=0.0035, aum_billions=25.0, inception_year=2011),
    UniverseAsset(ticker="XLY", name="Consumer Discret Select Sector SPDR", asset_class="sector_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0009, aum_billions=22.0, inception_year=1998),
    UniverseAsset(ticker="XLI", name="Industrial Select Sector SPDR", asset_class="sector_equity", category="Industrials", core_default=False, expense_ratio=0.0009, aum_billions=21.0, inception_year=1998),
    UniverseAsset(ticker="XLC", name="Comm Services Select Sector SPDR", asset_class="sector_equity", category="Communication", core_default=False, expense_ratio=0.0009, aum_billions=20.0, inception_year=2018),
    UniverseAsset(ticker="XLU", name="Utilities Select Sector SPDR", asset_class="sector_equity", category="Utilities", core_default=False, expense_ratio=0.0009, aum_billions=18.0, inception_year=1998),
    UniverseAsset(ticker="XLP", name="Consumer Staples Select Sector SPDR", asset_class="sector_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0009, aum_billions=17.0, inception_year=1998),
    UniverseAsset(ticker="VHT", name="Vanguard Health Care ETF", asset_class="sector_equity", category="Healthcare", core_default=False, expense_ratio=0.0009, aum_billions=17.0, inception_year=2004),
    UniverseAsset(ticker="SOXX", name="iShares Semiconductor ETF", asset_class="sector_equity", category="Semiconductors", core_default=False, expense_ratio=0.0035, aum_billions=15.0, inception_year=2001),
    UniverseAsset(ticker="VFH", name="Vanguard Financials ETF", asset_class="sector_equity", category="Financials", core_default=False, expense_ratio=0.0009, aum_billions=12.0, inception_year=2004),
    UniverseAsset(ticker="IGV", name="iShares Expanded Tech-Software ETF", asset_class="sector_equity", category="Software", core_default=False, expense_ratio=0.0041, aum_billions=10.5, inception_year=2001),
    UniverseAsset(ticker="AMLP", name="Alerian MLP ETF", asset_class="sector_equity", category="Energy Infrastructure", core_default=False, expense_ratio=0.0085, aum_billions=10.0, inception_year=2010),
    UniverseAsset(ticker="PAVE", name="Global X U.S. Infrastructure Dev ETF", asset_class="sector_equity", category="Infrastructure", core_default=False, expense_ratio=0.0047, aum_billions=9.0, inception_year=2017),
    UniverseAsset(ticker="VDE", name="Vanguard Energy ETF", asset_class="sector_equity", category="Energy", core_default=False, expense_ratio=0.0009, aum_billions=8.5, inception_year=2004),
    UniverseAsset(ticker="IBB", name="iShares Biotechnology ETF", asset_class="sector_equity", category="Biotechnology", core_default=False, expense_ratio=0.0045, aum_billions=7.2, inception_year=2001),
    UniverseAsset(ticker="XLRE", name="Real Estate Select Sector SPDR", asset_class="sector_equity", category="Real Estate", core_default=False, expense_ratio=0.0009, aum_billions=7.0, inception_year=2015),
    UniverseAsset(ticker="VDC", name="Vanguard Consumer Staples ETF", asset_class="sector_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0009, aum_billions=7.0, inception_year=2004),
    UniverseAsset(ticker="ITA", name="iShares U.S. Aerospace & Defense ETF", asset_class="sector_equity", category="Aerospace & Defense", core_default=False, expense_ratio=0.0040, aum_billions=6.5, inception_year=2006),
    UniverseAsset(ticker="VCR", name="Vanguard Consumer Discretionary ETF", asset_class="sector_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0009, aum_billions=6.2, inception_year=2004),
    UniverseAsset(ticker="XBI", name="SPDR S&P Biotech ETF", asset_class="sector_equity", category="Biotechnology", core_default=False, expense_ratio=0.0035, aum_billions=6.0, inception_year=2006),
    UniverseAsset(ticker="VPU", name="Vanguard Utilities ETF", asset_class="sector_equity", category="Utilities", core_default=False, expense_ratio=0.0009, aum_billions=6.0, inception_year=2004),
    UniverseAsset(ticker="VIS", name="Vanguard Industrials ETF", asset_class="sector_equity", category="Industrials", core_default=False, expense_ratio=0.0009, aum_billions=5.5, inception_year=2004),
    UniverseAsset(ticker="XLB", name="Materials Select Sector SPDR", asset_class="sector_equity", category="Materials", core_default=False, expense_ratio=0.0009, aum_billions=5.5, inception_year=1998),
    UniverseAsset(ticker="KRE", name="SPDR S&P Regional Banking ETF", asset_class="sector_equity", category="Regional Banks", core_default=False, expense_ratio=0.0035, aum_billions=4.2, inception_year=2006),
    UniverseAsset(ticker="XHB", name="SPDR S&P Homebuilders ETF", asset_class="sector_equity", category="Homebuilders", core_default=False, expense_ratio=0.0035, aum_billions=2.0, inception_year=2006),

    # --- International Equities (31 ETFs) ---
    UniverseAsset(ticker="VEA", name="Vanguard FTSE Developed Markets ETF", asset_class="intl_equity", category="Developed ex-US", core_default=True, expense_ratio=0.0006, aum_billions=140.0, inception_year=2007),
    UniverseAsset(ticker="IEFA", name="iShares Core MSCI EAFE ETF", asset_class="intl_equity", category="Developed ex-US", core_default=False, expense_ratio=0.0007, aum_billions=125.0, inception_year=2012),
    UniverseAsset(ticker="VWO", name="Vanguard FTSE Emerging Markets ETF", asset_class="intl_equity", category="Emerging Markets", core_default=True, expense_ratio=0.0008, aum_billions=85.0, inception_year=2005),
    UniverseAsset(ticker="IEMG", name="iShares Core MSCI Emerging Markets", asset_class="intl_equity", category="Emerging Markets", core_default=False, expense_ratio=0.0009, aum_billions=82.0, inception_year=2012),
    UniverseAsset(ticker="VXUS", name="Vanguard Total International Stock ETF", asset_class="intl_equity", category="Intl Total Market", core_default=False, expense_ratio=0.0007, aum_billions=78.0, inception_year=2011),
    UniverseAsset(ticker="EFA", name="iShares MSCI EAFE ETF", asset_class="intl_equity", category="Developed ex-US", core_default=True, expense_ratio=0.0032, aum_billions=56.0, inception_year=2001),
    UniverseAsset(ticker="VEU", name="Vanguard FTSE All-World ex-US ETF", asset_class="intl_equity", category="Intl Total Market", core_default=True, expense_ratio=0.0007, aum_billions=42.0, inception_year=2007),
    UniverseAsset(ticker="IXUS", name="iShares Core MSCI Total Intl Stock", asset_class="intl_equity", category="Intl Total Market", core_default=False, expense_ratio=0.0007, aum_billions=40.0, inception_year=2012),
    UniverseAsset(ticker="VT", name="Vanguard Total World Stock ETF", asset_class="intl_equity", category="Global Equity", core_default=False, expense_ratio=0.0006, aum_billions=44.0, inception_year=2008),
    UniverseAsset(ticker="SCHF", name="Schwab International Equity ETF", asset_class="intl_equity", category="Developed ex-US", core_default=False, expense_ratio=0.0006, aum_billions=42.0, inception_year=2009),
    UniverseAsset(ticker="ACWI", name="iShares MSCI ACWI ETF", asset_class="intl_equity", category="Global Equity", core_default=False, expense_ratio=0.0032, aum_billions=20.0, inception_year=2008),
    UniverseAsset(ticker="EFV", name="iShares MSCI EAFE Value ETF", asset_class="intl_equity", category="Intl Value", core_default=False, expense_ratio=0.0034, aum_billions=18.0, inception_year=2005),
    UniverseAsset(ticker="EEM", name="iShares MSCI Emerging Markets ETF", asset_class="intl_equity", category="Emerging Markets", core_default=False, expense_ratio=0.0070, aum_billions=17.0, inception_year=2003),
    UniverseAsset(ticker="VGK", name="Vanguard FTSE Europe ETF", asset_class="intl_equity", category="Europe", core_default=False, expense_ratio=0.0006, aum_billions=19.0, inception_year=2005),
    UniverseAsset(ticker="EWJ", name="iShares MSCI Japan ETF", asset_class="intl_equity", category="Japan", core_default=False, expense_ratio=0.0050, aum_billions=16.0, inception_year=1996),
    UniverseAsset(ticker="EMXC", name="iShares MSCI EM ex China ETF", asset_class="intl_equity", category="Emerging ex-China", core_default=False, expense_ratio=0.0025, aum_billions=15.0, inception_year=2017),
    UniverseAsset(ticker="INDA", name="iShares MSCI India ETF", asset_class="intl_equity", category="India", core_default=False, expense_ratio=0.0062, aum_billions=10.5, inception_year=2012),
    UniverseAsset(ticker="FXI", name="iShares China Large-Cap ETF", asset_class="intl_equity", category="China", core_default=False, expense_ratio=0.0074, aum_billions=8.2, inception_year=2004),
    UniverseAsset(ticker="VYMI", name="Vanguard Intl High Dividend Yield ETF", asset_class="intl_equity", category="Intl Dividend", core_default=False, expense_ratio=0.0017, aum_billions=8.5, inception_year=2016),
    UniverseAsset(ticker="SCHE", name="Schwab Emerging Markets Equity ETF", asset_class="intl_equity", category="Emerging Markets", core_default=False, expense_ratio=0.0011, aum_billions=9.5, inception_year=2010),
    UniverseAsset(ticker="EZU", name="iShares MSCI Eurozone ETF", asset_class="intl_equity", category="Eurozone", core_default=False, expense_ratio=0.0050, aum_billions=7.5, inception_year=2000),
    UniverseAsset(ticker="AVDV", name="Avantis Intl Small Cap Value ETF", asset_class="intl_equity", category="Intl Small Value", core_default=False, expense_ratio=0.0036, aum_billions=7.0, inception_year=2019),
    UniverseAsset(ticker="KWEB", name="KraneShares CSI China Internet ETF", asset_class="intl_equity", category="China Tech", core_default=False, expense_ratio=0.0070, aum_billions=6.5, inception_year=2013),
    UniverseAsset(ticker="MCHI", name="iShares MSCI China ETF", asset_class="intl_equity", category="China", core_default=False, expense_ratio=0.0059, aum_billions=6.0, inception_year=2011),
    UniverseAsset(ticker="EWT", name="iShares MSCI Taiwan ETF", asset_class="intl_equity", category="Taiwan", core_default=False, expense_ratio=0.0059, aum_billions=5.8, inception_year=2000),
    UniverseAsset(ticker="EWZ", name="iShares MSCI Brazil ETF", asset_class="intl_equity", category="Brazil", core_default=False, expense_ratio=0.0059, aum_billions=4.8, inception_year=2000),
    UniverseAsset(ticker="DXJ", name="WisdomTree Japan Hedged Equity Fund", asset_class="intl_equity", category="Japan Hedged", core_default=False, expense_ratio=0.0048, aum_billions=4.5, inception_year=2006),
    UniverseAsset(ticker="EWY", name="iShares MSCI South Korea ETF", asset_class="intl_equity", category="South Korea", core_default=False, expense_ratio=0.0059, aum_billions=4.2, inception_year=2000),
    UniverseAsset(ticker="EWC", name="iShares MSCI Canada ETF", asset_class="intl_equity", category="Canada", core_default=False, expense_ratio=0.0050, aum_billions=3.2, inception_year=1996),
    UniverseAsset(ticker="EWU", name="iShares MSCI United Kingdom ETF", asset_class="intl_equity", category="United Kingdom", core_default=False, expense_ratio=0.0050, aum_billions=2.8, inception_year=1996),
    UniverseAsset(ticker="EWA", name="iShares MSCI Australia ETF", asset_class="intl_equity", category="Australia", core_default=False, expense_ratio=0.0050, aum_billions=1.8, inception_year=1996),

    # --- Fixed Income & Cash (38 ETFs) ---
    UniverseAsset(ticker="BND", name="Vanguard Total Bond Market ETF", asset_class="fixed_income", category="Total Bond", core_default=True, expense_ratio=0.0003, aum_billions=125.0, inception_year=2007),
    UniverseAsset(ticker="AGG", name="iShares Core U.S. Aggregate Bond ETF", asset_class="fixed_income", category="Total Bond", core_default=False, expense_ratio=0.0003, aum_billions=120.0, inception_year=2003),
    UniverseAsset(ticker="BNDX", name="Vanguard Total International Bond ETF", asset_class="fixed_income", category="Intl Bond", core_default=False, expense_ratio=0.0007, aum_billions=63.0, inception_year=2013),
    UniverseAsset(ticker="TLT", name="iShares 20+ Year Treasury Bond ETF", asset_class="fixed_income", category="Long Treasury", core_default=True, expense_ratio=0.0015, aum_billions=56.0, inception_year=2002),
    UniverseAsset(ticker="VCIT", name="Vanguard Interm-Term Corp Bond ETF", asset_class="fixed_income", category="Corporate Bond", core_default=False, expense_ratio=0.0004, aum_billions=50.0, inception_year=2009),
    UniverseAsset(ticker="VTEB", name="Vanguard Tax-Exempt Bond ETF", asset_class="fixed_income", category="Municipal Bond", core_default=False, expense_ratio=0.0005, aum_billions=36.0, inception_year=2015),
    UniverseAsset(ticker="MUB", name="iShares National Muni Bond ETF", asset_class="fixed_income", category="Municipal Bond", core_default=False, expense_ratio=0.0007, aum_billions=40.0, inception_year=2007),
    UniverseAsset(ticker="VCSH", name="Vanguard Short-Term Corp Bond ETF", asset_class="fixed_income", category="Short Corporate", core_default=False, expense_ratio=0.0004, aum_billions=35.0, inception_year=2009),
    UniverseAsset(ticker="BIL", name="SPDR Bloomberg 1-3 Month T-Bill ETF", asset_class="fixed_income", category="T-Bills / Cash", core_default=True, expense_ratio=0.0014, aum_billions=38.0, inception_year=2007),
    UniverseAsset(ticker="IEF", name="iShares 7-10 Year Treasury Bond ETF", asset_class="fixed_income", category="Intermediate Treasury", core_default=True, expense_ratio=0.0015, aum_billions=33.0, inception_year=2002),
    UniverseAsset(ticker="SGOV", name="iShares 0-3 Month Treasury Bond ETF", asset_class="fixed_income", category="T-Bills / Cash", core_default=False, expense_ratio=0.0009, aum_billions=32.0, inception_year=2020),
    UniverseAsset(ticker="MBB", name="iShares MBS ETF", asset_class="fixed_income", category="Mortgage-Backed", core_default=False, expense_ratio=0.0004, aum_billions=31.0, inception_year=2007),
    UniverseAsset(ticker="LQD", name="iShares iBoxx $ Inv Grade Corp Bond", asset_class="fixed_income", category="Corporate Bond", core_default=True, expense_ratio=0.0014, aum_billions=31.0, inception_year=2002),
    UniverseAsset(ticker="JPST", name="JPMorgan Ultra-Short Income ETF", asset_class="fixed_income", category="Ultra-Short Bond", core_default=False, expense_ratio=0.0018, aum_billions=29.0, inception_year=2017),
    UniverseAsset(ticker="GOVT", name="iShares U.S. Treasury Bond ETF", asset_class="fixed_income", category="All Treasury", core_default=False, expense_ratio=0.0005, aum_billions=29.0, inception_year=2012),
    UniverseAsset(ticker="SHY", name="iShares 1-3 Year Treasury Bond ETF", asset_class="fixed_income", category="Short Treasury", core_default=True, expense_ratio=0.0015, aum_billions=24.0, inception_year=2002),
    UniverseAsset(ticker="VGSH", name="Vanguard Short-Term Treasury ETF", asset_class="fixed_income", category="Short Treasury", core_default=False, expense_ratio=0.0004, aum_billions=24.0, inception_year=2009),
    UniverseAsset(ticker="VGIT", name="Vanguard Interm-Term Treasury ETF", asset_class="fixed_income", category="Intermediate Treasury", core_default=False, expense_ratio=0.0004, aum_billions=21.0, inception_year=2009),
    UniverseAsset(ticker="SHV", name="iShares Short Treasury Bond ETF", asset_class="fixed_income", category="T-Bills / Cash", core_default=False, expense_ratio=0.0015, aum_billions=20.0, inception_year=2007),
    UniverseAsset(ticker="TIP", name="iShares TIPS Bond ETF", asset_class="fixed_income", category="Inflation-Protected", core_default=True, expense_ratio=0.0019, aum_billions=19.0, inception_year=2003),
    UniverseAsset(ticker="USFR", name="WisdomTree Floating Rate Treasury", asset_class="fixed_income", category="Floating Rate Tsy", core_default=False, expense_ratio=0.0015, aum_billions=18.0, inception_year=2014),
    UniverseAsset(ticker="HYG", name="iShares iBoxx $ High Yield Corp Bond", asset_class="fixed_income", category="High Yield Bond", core_default=True, expense_ratio=0.0049, aum_billions=17.0, inception_year=2007),
    UniverseAsset(ticker="EMB", name="iShares J.P. Morgan USD EM Bond ETF", asset_class="fixed_income", category="EM Sovereign Bond", core_default=True, expense_ratio=0.0039, aum_billions=16.0, inception_year=2007),
    UniverseAsset(ticker="IGSB", name="iShares 1-5 Year Inv Grade Corp", asset_class="fixed_income", category="Short Corporate", core_default=False, expense_ratio=0.0004, aum_billions=21.0, inception_year=2007),
    UniverseAsset(ticker="VTIP", name="Vanguard Short-Term TIPS ETF", asset_class="fixed_income", category="Short TIPS", core_default=False, expense_ratio=0.0004, aum_billions=14.0, inception_year=2012),
    UniverseAsset(ticker="MINT", name="PIMCO Enhanced Short Maturity Active", asset_class="fixed_income", category="Ultra-Short Bond", core_default=False, expense_ratio=0.0035, aum_billions=13.0, inception_year=2009),
    UniverseAsset(ticker="SCHO", name="Schwab Short-Term U.S. Treasury ETF", asset_class="fixed_income", category="Short Treasury", core_default=False, expense_ratio=0.0003, aum_billions=12.0, inception_year=2010),
    UniverseAsset(ticker="SCHP", name="Schwab U.S. TIPS ETF", asset_class="fixed_income", category="Inflation-Protected", core_default=False, expense_ratio=0.0004, aum_billions=11.0, inception_year=2010),
    UniverseAsset(ticker="VGLT", name="Vanguard Long-Term Treasury ETF", asset_class="fixed_income", category="Long Treasury", core_default=False, expense_ratio=0.0004, aum_billions=10.5, inception_year=2009),
    UniverseAsset(ticker="IEI", name="iShares 3-7 Year Treasury Bond ETF", asset_class="fixed_income", category="Intermediate Treasury", core_default=False, expense_ratio=0.0015, aum_billions=14.0, inception_year=2007),
    UniverseAsset(ticker="SCHZ", name="Schwab U.S. Aggregate Bond ETF", asset_class="fixed_income", category="Total Bond", core_default=False, expense_ratio=0.0003, aum_billions=8.5, inception_year=2011),
    UniverseAsset(ticker="JNK", name="SPDR Bloomberg High Yield Bond ETF", asset_class="fixed_income", category="High Yield Bond", core_default=False, expense_ratio=0.0040, aum_billions=8.5, inception_year=2007),
    UniverseAsset(ticker="BKLN", name="Invesco Senior Loan ETF", asset_class="fixed_income", category="Senior Loans", core_default=False, expense_ratio=0.0065, aum_billions=8.0, inception_year=2011),
    UniverseAsset(ticker="STIP", name="iShares 0-5 Year TIPS Bond ETF", asset_class="fixed_income", category="Short TIPS", core_default=False, expense_ratio=0.0003, aum_billions=8.0, inception_year=2010),
    UniverseAsset(ticker="TLH", name="iShares 10-20 Year Treasury Bond ETF", asset_class="fixed_income", category="Long Treasury", core_default=False, expense_ratio=0.0015, aum_billions=7.0, inception_year=2007),
    UniverseAsset(ticker="TFLO", name="iShares Treasury Floating Rate Bond", asset_class="fixed_income", category="Floating Rate Tsy", core_default=False, expense_ratio=0.0015, aum_billions=7.5, inception_year=2014),
    UniverseAsset(ticker="USHY", name="iShares Broad USD High Yield Corp", asset_class="fixed_income", category="High Yield Bond", core_default=False, expense_ratio=0.0008, aum_billions=19.0, inception_year=2017),
    UniverseAsset(ticker="EDV", name="Vanguard Extended Duration Treasury", asset_class="fixed_income", category="Extended Treasury", core_default=False, expense_ratio=0.0006, aum_billions=3.5, inception_year=2007),

    # --- Real Assets & Alternatives (15 ETFs) ---
    UniverseAsset(ticker="GLD", name="SPDR Gold Shares", asset_class="real_assets", category="Gold", core_default=True, expense_ratio=0.0040, aum_billions=75.0, inception_year=2004),
    UniverseAsset(ticker="IAU", name="iShares Gold Trust", asset_class="real_assets", category="Gold", core_default=False, expense_ratio=0.0025, aum_billions=35.0, inception_year=2005),
    UniverseAsset(ticker="VNQ", name="Vanguard Real Estate ETF", asset_class="real_assets", category="REITs", core_default=True, expense_ratio=0.0012, aum_billions=36.0, inception_year=2004),
    UniverseAsset(ticker="GDX", name="VanEck Gold Miners ETF", asset_class="real_assets", category="Gold Miners", core_default=False, expense_ratio=0.0051, aum_billions=15.0, inception_year=2006),
    UniverseAsset(ticker="SLV", name="iShares Silver Trust", asset_class="real_assets", category="Silver", core_default=False, expense_ratio=0.0050, aum_billions=14.0, inception_year=2006),
    UniverseAsset(ticker="GLDM", name="SPDR Gold MiniShares Trust", asset_class="real_assets", category="Gold", core_default=False, expense_ratio=0.0010, aum_billions=10.0, inception_year=2018),
    UniverseAsset(ticker="SCHH", name="Schwab U.S. REIT ETF", asset_class="real_assets", category="REITs", core_default=False, expense_ratio=0.0007, aum_billions=7.5, inception_year=2011),
    UniverseAsset(ticker="PDBC", name="Invesco Optimum Yield Diversified Cmdty", asset_class="real_assets", category="Commodities", core_default=False, expense_ratio=0.0059, aum_billions=5.0, inception_year=2014),
    UniverseAsset(ticker="GDXJ", name="VanEck Junior Gold Miners ETF", asset_class="real_assets", category="Gold Miners", core_default=False, expense_ratio=0.0052, aum_billions=5.0, inception_year=2009),
    UniverseAsset(ticker="VNQI", name="Vanguard Global ex-U.S. Real Estate", asset_class="real_assets", category="Intl REITs", core_default=False, expense_ratio=0.0012, aum_billions=4.0, inception_year=2010),
    UniverseAsset(ticker="IYR", name="iShares U.S. Real Estate ETF", asset_class="real_assets", category="REITs", core_default=False, expense_ratio=0.0039, aum_billions=4.0, inception_year=2000),
    UniverseAsset(ticker="DBC", name="Invesco DB Commodity Index Tracking", asset_class="real_assets", category="Commodities", core_default=True, expense_ratio=0.0085, aum_billions=1.5, inception_year=2006),
    UniverseAsset(ticker="DBMF", name="iMGP DBi Managed Futures Strategy", asset_class="real_assets", category="Managed Futures", core_default=False, expense_ratio=0.0085, aum_billions=1.3, inception_year=2019),
    UniverseAsset(ticker="USO", name="United States Oil Fund", asset_class="real_assets", category="Crude Oil", core_default=False, expense_ratio=0.0060, aum_billions=1.2, inception_year=2006),
    UniverseAsset(ticker="GSG", name="iShares S&P GSCI Commodity-Indexed", asset_class="real_assets", category="Commodities", core_default=False, expense_ratio=0.0075, aum_billions=1.1, inception_year=2006),

    # --- Return-Stacked & Capital-Efficient ETFs (6) ---
    UniverseAsset(ticker="NTSX", name="WisdomTree U.S. Efficient Core (90/60)", asset_class="us_equity", category="Return Stacked", core_default=False, expense_ratio=0.0020, aum_billions=1.1, inception_year=2018),
    UniverseAsset(ticker="NTSI", name="WisdomTree Intl Efficient Core (90/60)", asset_class="intl_equity", category="Return Stacked", core_default=False, expense_ratio=0.0026, aum_billions=1.0, inception_year=2021),
    UniverseAsset(ticker="NTSE", name="WisdomTree EM Efficient Core (90/60)", asset_class="intl_equity", category="Return Stacked", core_default=False, expense_ratio=0.0032, aum_billions=1.0, inception_year=2021),
    UniverseAsset(ticker="RSSB", name="Return Stacked Global Stocks & Bonds", asset_class="us_equity", category="Return Stacked", core_default=False, expense_ratio=0.0036, aum_billions=1.0, inception_year=2023),
    UniverseAsset(ticker="GDE", name="WisdomTree Efficient Gold Plus Equity", asset_class="real_assets", category="Return Stacked", core_default=False, expense_ratio=0.0020, aum_billions=1.0, inception_year=2022),
    UniverseAsset(ticker="RSST", name="Return Stacked US Stocks & Managed Fut", asset_class="real_assets", category="Return Stacked", core_default=False, expense_ratio=0.0098, aum_billions=1.0, inception_year=2023),

    # --- Crisis-Alpha & Managed Futures ETFs (5) ---
    UniverseAsset(ticker="KMLM", name="KFA Mount Lucas Managed Futures", asset_class="real_assets", category="Managed Futures", core_default=False, expense_ratio=0.0090, aum_billions=1.0, inception_year=2020),
    UniverseAsset(ticker="CTA", name="Simplify Managed Futures Strategy", asset_class="real_assets", category="Managed Futures", core_default=False, expense_ratio=0.0075, aum_billions=1.0, inception_year=2022),
    UniverseAsset(ticker="BTAL", name="AGFiQ US Market Neutral Anti-Beta", asset_class="real_assets", category="Crisis Hedge", core_default=False, expense_ratio=0.0045, aum_billions=1.0, inception_year=2011),
    UniverseAsset(ticker="TAIL", name="Cambria Tail Risk ETF", asset_class="real_assets", category="Crisis Hedge", core_default=False, expense_ratio=0.0059, aum_billions=1.0, inception_year=2017),
    UniverseAsset(ticker="SVOL", name="Simplify Volatility Premium ETF", asset_class="real_assets", category="Volatility Income", core_default=False, expense_ratio=0.0050, aum_billions=1.2, inception_year=2021),

    # --- Factor & Free-Cash-Flow ETFs (7) ---
    UniverseAsset(ticker="COWZ", name="Pacer U.S. Cash Cows 100 ETF", asset_class="us_equity", category="US Free Cash Flow", core_default=False, expense_ratio=0.0049, aum_billions=25.0, inception_year=2016),
    UniverseAsset(ticker="MOAT", name="VanEck Morningstar Wide Moat ETF", asset_class="us_equity", category="US Quality Moat", core_default=False, expense_ratio=0.0047, aum_billions=15.0, inception_year=2012),
    UniverseAsset(ticker="DGRW", name="WisdomTree U.S. Quality Div Growth", asset_class="us_equity", category="US Quality Dividend", core_default=False, expense_ratio=0.0028, aum_billions=15.0, inception_year=2013),
    UniverseAsset(ticker="AVLV", name="Avantis U.S. Large Cap Value ETF", asset_class="us_equity", category="US Large Value", core_default=False, expense_ratio=0.0015, aum_billions=5.5, inception_year=2021),
    UniverseAsset(ticker="AVEM", name="Avantis Emerging Markets Equity ETF", asset_class="intl_equity", category="EM Factor Value", core_default=False, expense_ratio=0.0033, aum_billions=7.5, inception_year=2019),
    UniverseAsset(ticker="DFAC", name="Dimensional U.S. Core Equity 2 ETF", asset_class="us_equity", category="US Factor Core", core_default=False, expense_ratio=0.0017, aum_billions=32.0, inception_year=2021),
    UniverseAsset(ticker="DFUV", name="Dimensional U.S. Marketwide Value ETF", asset_class="us_equity", category="US Large Value", core_default=False, expense_ratio=0.0022, aum_billions=9.5, inception_year=2022),

    # --- Thematic & Spot Bitcoin ETFs (8) ---
    UniverseAsset(ticker="CIBR", name="First Trust NASDAQ Cybersecurity ETF", asset_class="sector_equity", category="Cybersecurity", core_default=False, expense_ratio=0.0059, aum_billions=7.5, inception_year=2015),
    UniverseAsset(ticker="GRID", name="First Trust Nasdaq Clean Edge Grid", asset_class="sector_equity", category="Smart Grid", core_default=False, expense_ratio=0.0057, aum_billions=2.0, inception_year=2009),
    UniverseAsset(ticker="URA", name="Global X Uranium ETF", asset_class="sector_equity", category="Uranium / Nuclear", core_default=False, expense_ratio=0.0069, aum_billions=3.5, inception_year=2010),
    UniverseAsset(ticker="BOTZ", name="Global X Robotics & AI ETF", asset_class="sector_equity", category="AI & Robotics", core_default=False, expense_ratio=0.0068, aum_billions=2.6, inception_year=2016),
    UniverseAsset(ticker="AIQ", name="Global X Artificial Intelligence & Tech", asset_class="sector_equity", category="AI & Robotics", core_default=False, expense_ratio=0.0068, aum_billions=2.8, inception_year=2018),
    UniverseAsset(ticker="COPX", name="Global X Copper Miners ETF", asset_class="sector_equity", category="Copper Miners", core_default=False, expense_ratio=0.0065, aum_billions=2.5, inception_year=2010),
    UniverseAsset(ticker="IBIT", name="iShares Bitcoin Trust ETF (Spot BTC)", asset_class="real_assets", category="Digital Assets", core_default=False, expense_ratio=0.0025, aum_billions=52.0, inception_year=2024),
    UniverseAsset(ticker="FBTC", name="Fidelity Wise Origin Bitcoin Fund", asset_class="real_assets", category="Digital Assets", core_default=False, expense_ratio=0.0025, aum_billions=20.0, inception_year=2024),
]

UNIVERSE_BY_TICKER: dict[str, UniverseAsset] = {}

STOCK_OPTIMIZATION_DISCLAIMER: str = (
    "Individual Stock Optimization Warning (Survivorship & Hindsight Bias): "
    "This mode includes current large-cap S&P 500 leaders (≥$50B market cap, 10+ yrs public history) "
    "and therefore excludes past companies that declined or delisted. Historical Sharpe/Sortino optimization "
    "on individual stocks tends to overweight past winners and carries significantly higher single-company risk "
    "than diversified ETFs. Guardrails applied: per-stock weight cap, GICS sector cap, and optional cross-sectional return shrinkage. For educational/research use only — not financial advice."
)

# 84 liquid, profitable S&P 500 blue-chip US stocks (>= $50B approx market cap, <= 2015 IPO)
# covering all 11 GICS sectors. `aum_billions` holds approximate reference market cap in USD billions.
CURATED_STOCKS: list[UniverseAsset] = [
    # Technology (12)
    UniverseAsset(ticker="AAPL", name="Apple Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=3500.0, inception_year=1980, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="MSFT", name="Microsoft Corporation", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=3200.0, inception_year=1986, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="NVDA", name="NVIDIA Corporation", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=3300.0, inception_year=1999, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="AVGO", name="Broadcom Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=850.0, inception_year=2009, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="ORCL", name="Oracle Corporation", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=460.0, inception_year=1986, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="CRM", name="Salesforce Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=310.0, inception_year=2004, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="ADBE", name="Adobe Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=230.0, inception_year=1986, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="CSCO", name="Cisco Systems Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=235.0, inception_year=1990, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="ACN", name="Accenture plc", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=220.0, inception_year=2001, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="IBM", name="IBM Corporation", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=210.0, inception_year=1962, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="TXN", name="Texas Instruments Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=180.0, inception_year=1972, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="QCOM", name="Qualcomm Inc.", asset_class="us_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=180.0, inception_year=1991, instrument_type="stock", sector="Technology"),

    # Healthcare (11)
    UniverseAsset(ticker="LLY", name="Eli Lilly and Company", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=750.0, inception_year=1972, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="UNH", name="UnitedHealth Group Inc.", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=500.0, inception_year=1984, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="JNJ", name="Johnson & Johnson", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=370.0, inception_year=1962, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="ABBV", name="AbbVie Inc.", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=320.0, inception_year=2013, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="MRK", name="Merck & Co. Inc.", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=260.0, inception_year=1970, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="TMO", name="Thermo Fisher Scientific Inc.", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=210.0, inception_year=1980, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="ABT", name="Abbott Laboratories", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=200.0, inception_year=1980, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="DHR", name="Danaher Corporation", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=175.0, inception_year=1978, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="PFE", name="Pfizer Inc.", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=150.0, inception_year=1972, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="AMGN", name="Amgen Inc.", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=155.0, inception_year=1983, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="SYK", name="Stryker Corporation", asset_class="us_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=145.0, inception_year=1979, instrument_type="stock", sector="Healthcare"),

    # Financials (10)
    UniverseAsset(ticker="BRK-B", name="Berkshire Hathaway Inc. (Class B)", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=1000.0, inception_year=1996, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="JPM", name="JPMorgan Chase & Co.", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=680.0, inception_year=1980, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="V", name="Visa Inc.", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=600.0, inception_year=2008, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="MA", name="Mastercard Incorporated", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=480.0, inception_year=2006, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="BAC", name="Bank of America Corporation", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=350.0, inception_year=1973, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="WFC", name="Wells Fargo & Company", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=235.0, inception_year=1972, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="GS", name="The Goldman Sachs Group Inc.", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=185.0, inception_year=1999, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="MS", name="Morgan Stanley", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=205.0, inception_year=1986, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="BLK", name="BlackRock Inc.", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=155.0, inception_year=1999, instrument_type="stock", sector="Financials"),
    UniverseAsset(ticker="CB", name="Chubb Limited", asset_class="us_equity", category="Financials", core_default=False, expense_ratio=0.0, aum_billions=115.0, inception_year=1993, instrument_type="stock", sector="Financials"),

    # Consumer Discretionary (8)
    UniverseAsset(ticker="AMZN", name="Amazon.com Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=2200.0, inception_year=1997, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="TSLA", name="Tesla Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=1100.0, inception_year=2010, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="HD", name="The Home Depot Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=400.0, inception_year=1981, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="MCD", name="McDonald's Corporation", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=215.0, inception_year=1966, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="LOW", name="Lowe's Companies Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=150.0, inception_year=1980, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="TJX", name="The TJX Companies Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=140.0, inception_year=1987, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="BKNG", name="Booking Holdings Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=165.0, inception_year=1999, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="NKE", name="NIKE Inc.", asset_class="us_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=115.0, inception_year=1980, instrument_type="stock", sector="Consumer Discretionary"),

    # Consumer Staples (8)
    UniverseAsset(ticker="WMT", name="Walmart Inc.", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=740.0, inception_year=1972, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="COST", name="Costco Wholesale Corporation", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=420.0, inception_year=1986, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="PG", name="The Procter & Gamble Company", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=400.0, inception_year=1962, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="KO", name="The Coca-Cola Company", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=275.0, inception_year=1962, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="PEP", name="PepsiCo Inc.", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=220.0, inception_year=1972, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="PM", name="Philip Morris International Inc.", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=200.0, inception_year=2008, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="MDLZ", name="Mondelez International Inc.", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=85.0, inception_year=2001, instrument_type="stock", sector="Consumer Staples"),
    UniverseAsset(ticker="CL", name="Colgate-Palmolive Company", asset_class="us_equity", category="Consumer Staples", core_default=False, expense_ratio=0.0, aum_billions=75.0, inception_year=1973, instrument_type="stock", sector="Consumer Staples"),

    # Communication Services (6)
    UniverseAsset(ticker="GOOGL", name="Alphabet Inc. (Class A)", asset_class="us_equity", category="Communication Services", core_default=False, expense_ratio=0.0, aum_billions=2300.0, inception_year=2004, instrument_type="stock", sector="Communication Services"),
    UniverseAsset(ticker="META", name="Meta Platforms Inc.", asset_class="us_equity", category="Communication Services", core_default=False, expense_ratio=0.0, aum_billions=1550.0, inception_year=2012, instrument_type="stock", sector="Communication Services"),
    UniverseAsset(ticker="NFLX", name="Netflix Inc.", asset_class="us_equity", category="Communication Services", core_default=False, expense_ratio=0.0, aum_billions=380.0, inception_year=2002, instrument_type="stock", sector="Communication Services"),
    UniverseAsset(ticker="DIS", name="The Walt Disney Company", asset_class="us_equity", category="Communication Services", core_default=False, expense_ratio=0.0, aum_billions=200.0, inception_year=1962, instrument_type="stock", sector="Communication Services"),
    UniverseAsset(ticker="CMCSA", name="Comcast Corporation", asset_class="us_equity", category="Communication Services", core_default=False, expense_ratio=0.0, aum_billions=155.0, inception_year=1980, instrument_type="stock", sector="Communication Services"),
    UniverseAsset(ticker="VZ", name="Verizon Communications Inc.", asset_class="us_equity", category="Communication Services", core_default=False, expense_ratio=0.0, aum_billions=175.0, inception_year=1983, instrument_type="stock", sector="Communication Services"),

    # Industrials (10)
    UniverseAsset(ticker="GE", name="GE Aerospace", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=190.0, inception_year=1962, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="CAT", name="Caterpillar Inc.", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=185.0, inception_year=1962, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="RTX", name="RTX Corporation", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=160.0, inception_year=1962, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="HON", name="Honeywell International Inc.", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=145.0, inception_year=1970, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="UNP", name="Union Pacific Corporation", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=145.0, inception_year=1980, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="ETN", name="Eaton Corporation plc", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=135.0, inception_year=1972, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="DE", name="Deere & Company", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=120.0, inception_year=1972, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="LMT", name="Lockheed Martin Corporation", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=125.0, inception_year=1977, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="ADP", name="Automatic Data Processing Inc.", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=120.0, inception_year=1980, instrument_type="stock", sector="Industrials"),
    UniverseAsset(ticker="WM", name="Waste Management Inc.", asset_class="us_equity", category="Industrials", core_default=False, expense_ratio=0.0, aum_billions=85.0, inception_year=1988, instrument_type="stock", sector="Industrials"),

    # Energy (5)
    UniverseAsset(ticker="XOM", name="Exxon Mobil Corporation", asset_class="us_equity", category="Energy", core_default=False, expense_ratio=0.0, aum_billions=490.0, inception_year=1962, instrument_type="stock", sector="Energy"),
    UniverseAsset(ticker="CVX", name="Chevron Corporation", asset_class="us_equity", category="Energy", core_default=False, expense_ratio=0.0, aum_billions=275.0, inception_year=1962, instrument_type="stock", sector="Energy"),
    UniverseAsset(ticker="COP", name="ConocoPhillips", asset_class="us_equity", category="Energy", core_default=False, expense_ratio=0.0, aum_billions=125.0, inception_year=1981, instrument_type="stock", sector="Energy"),
    UniverseAsset(ticker="EOG", name="EOG Resources Inc.", asset_class="us_equity", category="Energy", core_default=False, expense_ratio=0.0, aum_billions=72.0, inception_year=1989, instrument_type="stock", sector="Energy"),
    UniverseAsset(ticker="SLB", name="SLB (Schlumberger)", asset_class="us_equity", category="Energy", core_default=False, expense_ratio=0.0, aum_billions=60.0, inception_year=1981, instrument_type="stock", sector="Energy"),

    # Utilities (5)
    UniverseAsset(ticker="NEE", name="NextEra Energy Inc.", asset_class="us_equity", category="Utilities", core_default=False, expense_ratio=0.0, aum_billions=155.0, inception_year=1973, instrument_type="stock", sector="Utilities"),
    UniverseAsset(ticker="SO", name="The Southern Company", asset_class="us_equity", category="Utilities", core_default=False, expense_ratio=0.0, aum_billions=95.0, inception_year=1981, instrument_type="stock", sector="Utilities"),
    UniverseAsset(ticker="DUK", name="Duke Energy Corporation", asset_class="us_equity", category="Utilities", core_default=False, expense_ratio=0.0, aum_billions=85.0, inception_year=1980, instrument_type="stock", sector="Utilities"),
    UniverseAsset(ticker="SRE", name="Sempra", asset_class="us_equity", category="Utilities", core_default=False, expense_ratio=0.0, aum_billions=55.0, inception_year=1998, instrument_type="stock", sector="Utilities"),
    UniverseAsset(ticker="AEP", name="American Electric Power Co.", asset_class="us_equity", category="Utilities", core_default=False, expense_ratio=0.0, aum_billions=52.0, inception_year=1970, instrument_type="stock", sector="Utilities"),

    # Materials (5)
    UniverseAsset(ticker="LIN", name="Linde plc", asset_class="us_equity", category="Materials", core_default=False, expense_ratio=0.0, aum_billions=215.0, inception_year=1992, instrument_type="stock", sector="Materials"),
    UniverseAsset(ticker="SHW", name="The Sherwin-Williams Company", asset_class="us_equity", category="Materials", core_default=False, expense_ratio=0.0, aum_billions=90.0, inception_year=1980, instrument_type="stock", sector="Materials"),
    UniverseAsset(ticker="APD", name="Air Products and Chemicals Inc.", asset_class="us_equity", category="Materials", core_default=False, expense_ratio=0.0, aum_billions=68.0, inception_year=1980, instrument_type="stock", sector="Materials"),
    UniverseAsset(ticker="ECL", name="Ecolab Inc.", asset_class="us_equity", category="Materials", core_default=False, expense_ratio=0.0, aum_billions=70.0, inception_year=1980, instrument_type="stock", sector="Materials"),
    UniverseAsset(ticker="FCX", name="Freeport-McMoRan Inc.", asset_class="us_equity", category="Materials", core_default=False, expense_ratio=0.0, aum_billions=60.0, inception_year=1995, instrument_type="stock", sector="Materials"),

    # Real Estate (4)
    UniverseAsset(ticker="PLD", name="Prologis Inc.", asset_class="real_assets", category="Real Estate", core_default=False, expense_ratio=0.0, aum_billions=105.0, inception_year=1997, instrument_type="stock", sector="Real Estate"),
    UniverseAsset(ticker="AMT", name="American Tower Corporation", asset_class="real_assets", category="Real Estate", core_default=False, expense_ratio=0.0, aum_billions=92.0, inception_year=1998, instrument_type="stock", sector="Real Estate"),
    UniverseAsset(ticker="EQIX", name="Equinix Inc.", asset_class="real_assets", category="Real Estate", core_default=False, expense_ratio=0.0, aum_billions=88.0, inception_year=2000, instrument_type="stock", sector="Real Estate"),
    UniverseAsset(ticker="SPG", name="Simon Property Group Inc.", asset_class="real_assets", category="Real Estate", core_default=False, expense_ratio=0.0, aum_billions=56.0, inception_year=1993, instrument_type="stock", sector="Real Estate"),

    # Global Blue-Chip ADRs (9)
    UniverseAsset(ticker="TSM", name="Taiwan Semiconductor Mfg. (ADR)", asset_class="intl_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=1000.0, inception_year=1997, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="ASML", name="ASML Holding N.V. (ADR)", asset_class="intl_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=300.0, inception_year=1995, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="NVO", name="Novo Nordisk A/S (ADR)", asset_class="intl_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=380.0, inception_year=1981, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="SAP", name="SAP SE (ADR)", asset_class="intl_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=290.0, inception_year=1998, instrument_type="stock", sector="Technology"),
    UniverseAsset(ticker="TM", name="Toyota Motor Corporation (ADR)", asset_class="intl_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=240.0, inception_year=1976, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="AZN", name="AstraZeneca PLC (ADR)", asset_class="intl_equity", category="Healthcare", core_default=False, expense_ratio=0.0, aum_billions=210.0, inception_year=1993, instrument_type="stock", sector="Healthcare"),
    UniverseAsset(ticker="SONY", name="Sony Group Corporation (ADR)", asset_class="intl_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=130.0, inception_year=1970, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="MELI", name="MercadoLibre Inc.", asset_class="intl_equity", category="Consumer Discretionary", core_default=False, expense_ratio=0.0, aum_billions=100.0, inception_year=2007, instrument_type="stock", sector="Consumer Discretionary"),
    UniverseAsset(ticker="SHOP", name="Shopify Inc.", asset_class="intl_equity", category="Technology", core_default=False, expense_ratio=0.0, aum_billions=140.0, inception_year=2015, instrument_type="stock", sector="Technology"),
]

ALL_UNIVERSE_ASSETS: list[UniverseAsset] = CURATED_UNIVERSE + CURATED_STOCKS + SIMULATED_UNIVERSE_ASSETS
UNIVERSE_BY_TICKER = {a.ticker: a for a in ALL_UNIVERSE_ASSETS}

PRESET_PORTFOLIOS: list[PresetPortfolio] = [
    PresetPortfolio(
        id="preset-60-40",
        name="60/40 Classic",
        description="Traditional balanced benchmark: 60% US Stocks / 40% Intermediate Bonds.",
        portfolio=PortfolioInput(
            id="p-60-40",
            name="60/40 Classic",
            holdings=[
                Holding(ticker="VTI", weight=0.60),
                Holding(ticker="BND", weight=0.40),
            ],
            rebalance_frequency="annual",
        ),
    ),
    PresetPortfolio(
        id="preset-three-fund",
        name="Three-Fund Boglehead",
        description="Simple global market diversification: US, International, and Total Bond.",
        portfolio=PortfolioInput(
            id="p-three-fund",
            name="Three-Fund Boglehead",
            holdings=[
                Holding(ticker="VTI", weight=0.50),
                Holding(ticker="VEA", weight=0.20),
                Holding(ticker="BND", weight=0.30),
            ],
            rebalance_frequency="annual",
        ),
    ),
    PresetPortfolio(
        id="preset-golden-butterfly",
        name="Golden Butterfly",
        description="All-weather 5-sleeve allocation balancing growth, small value, bonds, and gold.",
        portfolio=PortfolioInput(
            id="p-golden-butterfly",
            name="Golden Butterfly",
            holdings=[
                Holding(ticker="VTI", weight=0.20),
                Holding(ticker="VBR", weight=0.20),
                Holding(ticker="TLT", weight=0.20),
                Holding(ticker="SHY", weight=0.20),
                Holding(ticker="GLD", weight=0.20),
            ],
            rebalance_frequency="threshold",
            rebalance_band=0.05,
        ),
    ),
    PresetPortfolio(
        id="preset-all-weather",
        name="All-Weather Inspired",
        description="Risk-balanced allocation across equities, Treasuries, gold, and commodities.",
        portfolio=PortfolioInput(
            id="p-all-weather",
            name="All-Weather Inspired",
            holdings=[
                Holding(ticker="VTI", weight=0.30),
                Holding(ticker="TLT", weight=0.40),
                Holding(ticker="IEF", weight=0.15),
                Holding(ticker="GLD", weight=0.075),
                Holding(ticker="DBC", weight=0.075),
            ],
            rebalance_frequency="annual",
        ),
    ),
    PresetPortfolio(
        id="preset-levered-60-40",
        name="1.5x Levered 60/40",
        description="Return-stacked 90% US Equity / 60% Treasury using margin borrowing (T-Bill + spread).",
        portfolio=PortfolioInput(
            id="p-levered-60-40",
            name="1.5x Levered 60/40",
            holdings=[
                Holding(ticker="SPY", weight=0.90),
                Holding(ticker="IEF", weight=0.60),
            ],
            rebalance_frequency="quarterly",
        ),
    ),
    PresetPortfolio(
        id="preset-sim-60-40",
        name="60/40 Extended (1962+, *SIM)",
        description="Simulated pre-inception 60% SPYSIM / 40% IEFSIM testing 1970s stagflation, 1987 crash & beyond.",
        portfolio=PortfolioInput(
            id="p-sim-60-40",
            name="60/40 Extended (*SIM)",
            holdings=[
                Holding(ticker="SPYSIM", weight=0.60),
                Holding(ticker="IEFSIM", weight=0.40),
            ],
            rebalance_frequency="annual",
        ),
    ),
    PresetPortfolio(
        id="preset-sim-hfea",
        name="HFEA Extended (UPROSIM / TMFSIM)",
        description="Simulated 55% 3x S&P 500 / 45% 3x Long Treasury pre-inception stress test back to 1962.",
        portfolio=PortfolioInput(
            id="p-sim-hfea",
            name="HFEA Extended (*SIM)",
            holdings=[
                Holding(ticker="UPROSIM", weight=0.55),
                Holding(ticker="TMFSIM", weight=0.45),
            ],
            rebalance_frequency="quarterly",
        ),
    ),
    PresetPortfolio(
        id="preset-sim-gb",
        name="Golden Butterfly Extended (*SIM)",
        description="Simulated 5-sleeve all-weather mix (VTISIM / IWMSIM / TLTSIM / SHYSIM / GLDSIM).",
        portfolio=PortfolioInput(
            id="p-sim-gb",
            name="Golden Butterfly (*SIM)",
            holdings=[
                Holding(ticker="VTISIM", weight=0.20),
                Holding(ticker="IWMSIM", weight=0.20),
                Holding(ticker="TLTSIM", weight=0.20),
                Holding(ticker="SHYSIM", weight=0.20),
                Holding(ticker="GLDSIM", weight=0.20),
            ],
            rebalance_frequency="threshold",
            rebalance_band=0.05,
        ),
    ),
]


def get_core_tickers(asset_classes: list[str] | None = None) -> list[str]:
    allowed = set(asset_classes) if asset_classes else None
    tickers = [
        a.ticker
        for a in CURATED_UNIVERSE
        if a.core_default and (allowed is None or a.asset_class in allowed)
    ]
    if not tickers and allowed is not None:
        tickers = [a.ticker for a in CURATED_UNIVERSE if a.asset_class in allowed]
    return tickers


def get_suggest_tickers(
    assets: list[UniverseAsset],
    asset_classes: list[str] | None = None,
    min_aum_billions: float = 1.0,
    start_date: str | None = None,
    max_etfs: int = 36,
) -> list[str]:
    """
    Filter ETF universe by asset class, AUM >= min_aum_billions, and inception year vs start_date.
    When more than `max_etfs` match, keep a diverse set of leaders (core defaults, top per category,
    then highest AUM) so cold cloud downloads stay fast and well within 512 MB RAM limits.
    """
    allowed = set(asset_classes) if asset_classes else None
    start_year: int | None = None
    if start_date and len(start_date) >= 4:
        try:
            start_year = int(start_date[:4])
        except ValueError:
            start_year = None

    filtered = [
        a
        for a in assets
        if a.aum_billions >= min_aum_billions and (allowed is None or a.asset_class in allowed)
    ]

    if start_year is not None:
        eligible = [a for a in filtered if a.inception_year <= start_year]
        if len(eligible) >= 4:
            filtered = eligible
    else:
        deep = [a for a in filtered if a.inception_year <= 2012 or a.core_default]
        if len(deep) >= 6:
            filtered = deep

    if len(filtered) <= max_etfs:
        return [a.ticker for a in filtered]

    sorted_by_aum = sorted(filtered, key=lambda a: a.aum_billions, reverse=True)
    picked: list[str] = []
    seen: set[str] = set()

    def _add(ticker: str) -> None:
        if ticker not in seen and len(picked) < max_etfs:
            picked.append(ticker)
            seen.add(ticker)

    # 1. Core default anchors first
    for a in sorted_by_aum:
        if a.core_default:
            _add(a.ticker)

    # 2. Up to 2 top-AUM ETFs per distinct category for broad coverage without duplicates
    cat_counts: dict[str, int] = {}
    for a in sorted_by_aum:
        cnt = cat_counts.get(a.category, 0)
        if cnt < 2:
            _add(a.ticker)
            cat_counts[a.category] = cnt + 1

    # 3. Fill any remaining slots by highest AUM
    for a in sorted_by_aum:
        _add(a.ticker)
        if len(picked) >= max_etfs:
            break

    return picked


def get_suggest_universe_tickers(
    assets: list[UniverseAsset],
    universe_mode: str = "etfs_only",
    asset_classes: list[str] | None = None,
    min_aum_billions: float = 1.0,
    min_stock_mcap_billions: float = 50.0,
    start_date: str | None = None,
) -> list[str]:
    """Return eligible tickers for etfs_only, core_satellite, or stocks_only modes."""
    etfs = [a for a in assets if a.instrument_type == "etf"]
    stocks = [a for a in assets if a.instrument_type == "stock"]

    start_year: int | None = None
    if start_date and len(start_date) >= 4:
        try:
            start_year = int(start_date[:4])
        except ValueError:
            start_year = None

    if universe_mode == "etfs_only":
        return get_suggest_tickers(etfs, asset_classes, min_aum_billions, start_date, max_etfs=36)

    # Filter stocks by market cap floor and inception year
    eligible_stocks = [a for a in stocks if a.aum_billions >= min_stock_mcap_billions]
    if start_year is not None:
        in_range = [a for a in eligible_stocks if a.inception_year <= start_year]
        if len(in_range) >= 8:
            eligible_stocks = in_range
    else:
        deep = [a for a in eligible_stocks if a.inception_year <= 2012]
        if len(deep) >= 8:
            eligible_stocks = deep

    def _pick_diverse_stocks(pool: list[UniverseAsset], limit: int, per_sector: int) -> list[str]:
        by_cap = sorted(pool, key=lambda a: a.aum_billions, reverse=True)
        out: list[str] = []
        seen_t: set[str] = set()
        sec_cnt: dict[str, int] = {}
        for a in by_cap:
            sec = a.sector or a.category
            if sec_cnt.get(sec, 0) < per_sector and a.ticker not in seen_t:
                out.append(a.ticker)
                seen_t.add(a.ticker)
                sec_cnt[sec] = sec_cnt.get(sec, 0) + 1
            if len(out) >= limit:
                return out
        for a in by_cap:
            if a.ticker not in seen_t:
                out.append(a.ticker)
                seen_t.add(a.ticker)
            if len(out) >= limit:
                break
        return out

    if universe_mode == "stocks_only":
        return _pick_diverse_stocks(eligible_stocks, limit=30, per_sector=3)

    # core_satellite: capped diverse ETFs + top sector-balanced blue-chip stocks (<= 36 total)
    etf_tickers = get_suggest_tickers(etfs, asset_classes, min_aum_billions, start_date, max_etfs=20)
    picked_stocks = _pick_diverse_stocks(eligible_stocks, limit=16, per_sector=2)
    return list(dict.fromkeys(etf_tickers + picked_stocks))
