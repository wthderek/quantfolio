---
title: QuantFolio
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Free stock & ETF backtester, optimizer & Monte Carlo tool
---

# QuantFolio

A free, open-source portfolio backtester, goal-based optimizer, inline portfolio improver, and block-bootstrap Monte Carlo simulator inspired by testfol.io.

## Features
- **Portfolio Backtester:** Multi-portfolio comparison, leverage, margin borrow spread, tactical/trend-following signals (`SMA`, `SMA Crossover`, `Dual Momentum`), CPI inflation adjustment, Historical Crash & Stress-Test table, and Top 5 Drawdowns with recovery duration.
- **Portfolio Suggester:** Curated 248-asset database (164 ETFs > \$1B AUM + 84 large-cap S&P 500 stocks) with Ledoit-Wolf shrinkage, Sortino/Sharpe/Min-Vol/Min-Drawdown/Max-CAGR/Risk Parity/HRP optimization, Efficient Frontier, and optional 70/30 out-of-sample check.
- **Inline Portfolio Improver:** Re-weight only, Keep Core + Diversify, or Full Frontier Upgrade suggestions with optional blue-chip stock inclusion.
- **Monte Carlo Simulator:** Vectorized circular block-bootstrap projections with wealth percentiles, survival rate, and terminal distribution histogram.

## Disclaimer
Historical market data is sourced from Yahoo Finance and FRED public series for **educational and research use only — not financial advice**. Individual stock optimization is subject to survivorship and hindsight bias and carries higher single-company risk than diversified ETFs.
