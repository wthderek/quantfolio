from __future__ import annotations

import gc
import io
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from app.config import CACHE_TTL_HOURS, DEFAULT_RF_FALLBACK_ANNUAL, TRADING_DAYS_PER_YEAR
from app.data.cache import SQLiteMarketCache
from app.data.simulator import (
    SIMULATED_SPECS,
    build_leveraged_pre_inception,
    build_stacked_pre_inception,
    splice_pre_inception,
    synthesize_bond_total_return_index,
    synthesize_tbill_total_return_index,
)

logger = logging.getLogger(__name__)


class MarketDataError(RuntimeError):
    """Raised when required market price data cannot be fetched."""


class MarketDataProvider(ABC):
    """Pluggable interface so Yahoo Finance + FRED can be swapped for Tiingo/Polygon later."""

    @abstractmethod
    def get_price_history(
        self,
        tickers: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        skip_missing_or_late: bool = False,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Return (adjusted_close_df, warnings)."""

    @abstractmethod
    def get_risk_free_rate(self, index: pd.DatetimeIndex) -> tuple[pd.Series, list[str]]:
        """Return (daily_rf_decimal_series aligned to index, warnings)."""

    @abstractmethod
    def get_cpi(self, index: pd.DatetimeIndex) -> tuple[pd.Series | None, list[str]]:
        """Return (cpi_index_series aligned to index, warnings)."""


def _extract_close_frame(raw: pd.DataFrame, requested: list[str]) -> dict[str, pd.Series]:
    """Safely extract adjusted close series from yfinance DataFrame across versions."""
    out: dict[str, pd.Series] = {}
    if raw is None or raw.empty:
        return out

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = list(raw.columns.get_level_values(0).unique())
        level1 = list(raw.columns.get_level_values(1).unique())

        price_field = None
        for candidate in ("Adj Close", "Close"):
            if candidate in level0:
                price_field = candidate
                break

        if price_field is not None:
            sub = raw[price_field]
            for ticker in requested:
                if ticker in sub.columns:
                    s = pd.to_numeric(sub[ticker], errors="coerce").dropna()
                    if not s.empty:
                        out[ticker] = s
        else:
            # Handle Ticker-first MultiIndex (group_by='ticker')
            for ticker in requested:
                if ticker in level0:
                    sub = raw[ticker]
                    for candidate in ("Adj Close", "Close"):
                        if candidate in sub.columns:
                            s = pd.to_numeric(sub[candidate], errors="coerce").dropna()
                            if not s.empty:
                                out[ticker] = s
                            break
                elif ticker in level1:
                    sub = raw.xs(ticker, level=1, axis=1)
                    for candidate in ("Adj Close", "Close"):
                        if candidate in sub.columns:
                            s = pd.to_numeric(sub[candidate], errors="coerce").dropna()
                            if not s.empty:
                                out[ticker] = s
                            break
    else:
        # Single-ticker flat DataFrame
        price_col = None
        for candidate in ("Adj Close", "Close"):
            if candidate in raw.columns:
                price_col = candidate
                break
        if price_col is not None and requested:
            s = pd.to_numeric(raw[price_col], errors="coerce").dropna()
            if not s.empty:
                out[requested[0]] = s

    # Normalize timezone-naive DatetimeIndex
    normalized: dict[str, pd.Series] = {}
    for t, s in out.items():
        idx = pd.to_datetime(s.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(None)
        idx = idx.normalize()
        ser = pd.Series(s.values, index=idx, name=t, dtype=float)
        ser = ser[~ser.index.duplicated(keep="last")].sort_index()
        ser = ser[ser > 0]
        if not ser.empty:
            normalized[t] = ser
    return normalized


class YahooFredDataProvider(MarketDataProvider):
    """Zero-cost provider using yfinance (total-return adj close) + FRED public CSVs."""

    FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    GOLD_MONTHLY_CSV_URL = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"

    def __init__(self, cache: SQLiteMarketCache, ttl_hours: float = CACHE_TTL_HOURS) -> None:
        self.cache = cache
        self.ttl_hours = ttl_hours

    def _fetch_stooq_ticker(self, ticker: str, start: str) -> pd.Series | None:
        """Free fallback using Stooq daily US CSV when Yahoo Finance rate-limits shared cloud IPs."""
        sym = ticker.upper().strip()
        if not sym or any(ch in sym for ch in ("^", "=", " ")):
            return None
        url = f"https://stooq.com/q/d/l/?s={sym.lower().replace('.', '-')}.us&i=d"
        try:
            resp = requests.get(url, timeout=6)
            if resp.status_code != 200 or not resp.text or "Date,Open" not in resp.text[:80]:
                return None
            df = pd.read_csv(io.StringIO(resp.text))
            if "Date" not in df.columns or "Close" not in df.columns or df.empty:
                return None
            idx = pd.to_datetime(df["Date"], errors="coerce")
            vals = pd.to_numeric(df["Close"], errors="coerce")
            ser = pd.Series(vals.values, index=idx, name=sym, dtype=float).dropna().sort_index()
            ser = ser[ser > 0]
            ser = ser[~ser.index.duplicated(keep="last")]
            if start:
                ser = ser.loc[ser.index >= pd.to_datetime(start)]
            return ser if not ser.empty else None
        except Exception as exc:
            logger.debug("Stooq fallback failed for %s: %s", sym, exc)
            return None

    def _download_yfinance(
        self,
        tickers: list[str],
        start: str,
        chunk_size: int = 4,
        max_seconds: float | None = None,
    ) -> dict[str, pd.Series]:
        if not tickers:
            return {}
        results: dict[str, pd.Series] = {}
        t0 = time.monotonic()

        def _budget_exceeded() -> bool:
            return max_seconds is not None and (time.monotonic() - t0) >= max_seconds

        # Pass 1: Small single-threaded batches with short timeout so Yahoo 429s fail fast
        for i in range(0, len(tickers), chunk_size):
            if _budget_exceeded():
                logger.info("Download time budget (%.0fs) reached with %d tickers.", max_seconds or 0, len(results))
                break
            chunk = tickers[i : i + chunk_size]
            if i > 0:
                time.sleep(0.25)
            try:
                raw = yf.download(
                    tickers=chunk if len(chunk) > 1 else chunk[0],
                    start=start,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                    timeout=6,
                )
            except Exception as exc:
                logger.warning("yfinance pass 1 failed for chunk %s: %s", chunk[:5], exc)
                continue
            results.update(_extract_close_frame(raw, chunk))
            del raw
            if len(tickers) > chunk_size:
                gc.collect()

        # Pass 2: Serial retry on any tickers missed due to rate limits / crumb race
        missing = [t for t in tickers if t not in results or results[t].empty]
        if missing and not (max_seconds is not None and len(results) >= 8) and not _budget_exceeded():
            logger.info("Retrying %d missing ticker(s) serially via yfinance...", len(missing))
            time.sleep(0.35)
            for i in range(0, len(missing), 4):
                if _budget_exceeded():
                    break
                chunk = missing[i : i + 4]
                if i > 0:
                    time.sleep(0.25)
                try:
                    raw = yf.download(
                        tickers=chunk if len(chunk) > 1 else chunk[0],
                        start=start,
                        auto_adjust=True,
                        progress=False,
                        threads=False,
                        timeout=6,
                    )
                except Exception as exc:
                    logger.warning("yfinance pass 2 failed for chunk %s: %s", chunk, exc)
                    continue
                results.update(_extract_close_frame(raw, chunk))
                del raw
                if len(missing) > 4:
                    gc.collect()

        # Pass 3: Stooq CSV fallback (zero Yahoo 429) then single-ticker Yahoo fallback (up to 6)
        still_missing = [t for t in tickers if t not in results or results[t].empty]
        if still_missing and not (max_seconds is not None and len(results) >= 10) and not _budget_exceeded():
            for t in still_missing[:6]:
                if _budget_exceeded():
                    break
                stooq_s = self._fetch_stooq_ticker(t, start)
                if stooq_s is not None and not stooq_s.empty:
                    results[t] = stooq_s
                    continue
                time.sleep(0.2)
                try:
                    hist = yf.Ticker(t).history(start=start, auto_adjust=True, timeout=6)
                    extracted = _extract_close_frame(hist, [t])
                    if t in extracted and not extracted[t].empty:
                        results[t] = extracted[t]
                except Exception as exc:
                    logger.warning("yfinance single-ticker fallback failed for %s: %s", t, exc)

        return results

    def _has_restatement(self, cached: pd.Series, fresh: pd.Series, tol: float = 0.001) -> bool:
        overlap = cached.index.intersection(fresh.index)
        if overlap.empty:
            return False
        c_vals = cached.loc[overlap].astype(float)
        f_vals = fresh.loc[overlap].astype(float)
        rel_diff = np.abs(c_vals - f_vals) / np.maximum(np.abs(c_vals), 1e-12)
        return bool((rel_diff > tol).any())

    def _ensure_tickers_cached(
        self,
        tickers: list[str],
        force_deep_history: bool = False,
        max_seconds: float | None = None,
        max_cold_fetch: int | None = None,
    ) -> list[str]:
        warnings: list[str] = []
        unique = list(dict.fromkeys([t.upper().strip() for t in tickers if t.strip()]))

        missing_full: list[str] = []
        incremental: list[tuple[str, str]] = []

        for t in unique:
            first_date = self.cache.get_ticker_first_date(t) if force_deep_history else None
            if force_deep_history and first_date and first_date >= "1989-12-01":
                missing_full.append(t)
                continue
            if self.cache.is_ticker_fresh(t, ttl_hours=self.ttl_hours):
                continue
            last_date = self.cache.get_ticker_last_date(t)
            if last_date:
                incremental.append((t, last_date))
            else:
                missing_full.append(t)

        # Cap cold uncached downloads per screening request so cloud containers never time out
        if max_cold_fetch is not None and len(missing_full) > max_cold_fetch:
            deferred = len(missing_full) - max_cold_fetch
            missing_full = missing_full[:max_cold_fetch]
            warnings.append(
                f"Fetched first {max_cold_fetch} uncached ticker(s) to stay fast; run again to cache {deferred} more."
            )

        # Fetch brand new tickers (or deep-history upgrades) from 1960-01-01
        if missing_full:
            fetched = self._download_yfinance(
                missing_full, start="1960-01-01", chunk_size=4, max_seconds=max_seconds
            )
            failed_tickers: list[str] = []
            for t in missing_full:
                if t in fetched and not fetched[t].empty:
                    self.cache.upsert_prices(t, fetched[t], replace_all=True)
                else:
                    # Keep existing cache if a deep-history refetch failed
                    if self.cache.get_prices(t).empty:
                        failed_tickers.append(t)
            if failed_tickers:
                sample = ", ".join(failed_tickers[:10])
                more = f" (+{len(failed_tickers) - 10} more)" if len(failed_tickers) > 10 else ""
                warnings.append(f"No historical price data returned for: {sample}{more}.")

        # Incremental refresh with 7-day overlap restatement guard
        if incremental:
            min_overlap = min(
                (datetime.strptime(d, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")
                for _, d in incremental
            )
            inc_tickers = [t for t, _ in incremental]
            fetched = self._download_yfinance(
                inc_tickers, start=min_overlap, chunk_size=4, max_seconds=max_seconds
            )
            restated: list[str] = []
            for t in inc_tickers:
                fresh = fetched.get(t)
                if fresh is None or fresh.empty:
                    # Keep stale cache rather than breaking user request
                    self.cache.touch_ticker(t)
                    continue
                cached = self.cache.get_prices(t)
                if not cached.empty and self._has_restatement(cached, fresh):
                    restated.append(t)
                else:
                    self.cache.upsert_prices(t, fresh, replace_all=False)

            if restated:
                logger.info("Detected split/dividend restatement for %s; refetching full history.", restated)
                full_refetch = self._download_yfinance(restated, start="1960-01-01")
                for t in restated:
                    if t in full_refetch and not full_refetch[t].empty:
                        self.cache.upsert_prices(t, full_refetch[t], replace_all=True)
                        warnings.append(
                            f"Refreshed full adjusted history for '{t}' after split/dividend restatement."
                        )

        return warnings

    def _get_or_fetch_fred_series(self, series_id: str, ttl_hours: float = 24.0) -> pd.Series:
        sid = series_id.upper().strip()
        cached = self.cache.get_macro(sid)
        if not self.cache.is_macro_fresh(sid, ttl_hours=ttl_hours) or cached.empty:
            fresh = self._fetch_fred_csv(sid)
            if fresh is not None and not fresh.empty:
                self.cache.upsert_macro(sid, fresh)
                return fresh
        return cached

    def _get_or_fetch_gold_monthly(self) -> pd.Series:
        cached = self.cache.get_macro("GOLD_MONTHLY")
        if not self.cache.is_macro_fresh("GOLD_MONTHLY", ttl_hours=720.0) or cached.empty:
            try:
                resp = requests.get(self.GOLD_MONTHLY_CSV_URL, timeout=12)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                if df.shape[1] >= 2:
                    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
                    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
                    s = pd.Series(vals.values, index=dates, name="GOLD_MONTHLY").dropna().sort_index()
                    s = s[s > 0]
                    s = s[~s.index.duplicated(keep="last")]
                    if not s.empty:
                        self.cache.upsert_macro("GOLD_MONTHLY", s)
                        cached = s
            except Exception as exc:
                logger.warning("Open gold monthly CSV fetch failed: %s", exc)
        if cached.empty:
            return cached
        # Smoothly interpolate monthly spot gold onto business days for splicing before GC=F
        b_idx = pd.date_range(start=cached.index[0], end=cached.index[-1], freq="B")
        combined = cached.reindex(cached.index.union(b_idx)).sort_index().interpolate(method="time").ffill().bfill()
        return combined.reindex(b_idx).dropna()

    def _get_rf_daily_for_index(self, index: pd.DatetimeIndex) -> pd.Series:
        if len(index) == 0:
            return pd.Series(dtype=float)
        annual_pct = self._get_or_fetch_fred_series("DTB3", ttl_hours=24.0)
        if annual_pct.empty:
            return pd.Series(DEFAULT_RF_FALLBACK_ANNUAL / TRADING_DAYS_PER_YEAR, index=index, dtype=float)
        combined = annual_pct.reindex(annual_pct.index.union(index)).sort_index().ffill().bfill()
        aligned_pct = combined.reindex(index).clip(lower=0.0)
        annual_dec = aligned_pct / 100.0
        return ((1.0 + annual_dec) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0).fillna(0.0)

    def _resolve_simulated_ticker(
        self,
        sim_ticker: str,
        memo: dict[str, pd.Series],
        warnings: list[str],
        skip_fetch: bool = False,
    ) -> pd.Series:
        key = sim_ticker.upper().strip()
        if key in memo:
            return memo[key]
        spec = SIMULATED_SPECS.get(key)
        if spec is None:
            return pd.Series(dtype=float)

        # Gather all Yahoo symbols needed directly by this spec (live + proxy legs)
        if not skip_fetch:
            yahoo_needed: list[str] = []
            if spec.live_ticker:
                yahoo_needed.append(spec.live_ticker)
            for leg in spec.legs:
                if leg.source == "yahoo":
                    yahoo_needed.append(leg.symbol)
            if yahoo_needed:
                self._ensure_tickers_cached(yahoo_needed, force_deep_history=True)

        live_s = self.cache.get_prices(spec.live_ticker) if spec.live_ticker else pd.Series(dtype=float)
        if not live_s.empty:
            live_s = live_s.sort_index()

        # Derived leveraged or return-stacked simulated ticker
        if spec.derived_kind == "leveraged" and spec.base_sim_ticker:
            base_s = self._resolve_simulated_ticker(spec.base_sim_ticker, memo, warnings, skip_fetch=skip_fetch)
            if base_s.empty:
                memo[key] = live_s
                return live_s
            rf_daily = self._get_rf_daily_for_index(base_s.index)
            proxy_curve = build_leveraged_pre_inception(
                base_series=base_s,
                rf_daily=rf_daily,
                leverage=spec.leverage,
                financing_spread=spec.financing_spread,
                expense_ratio=spec.expense_ratio,
            )
            combined, pre_end = splice_pre_inception(live_s, proxy_curve, annual_adj=0.0)
            if pre_end and not combined.empty:
                warnings.append(
                    f"{key}: simulated {combined.index[0].strftime('%Y-%m-%d')} → {pre_end} "
                    f"({spec.methodology}). Proxy model, not actual fund history."
                )
            memo[key] = combined
            return combined

        if spec.derived_kind == "stacked" and spec.stacked_weights:
            comp_map: dict[str, pd.Series] = {}
            union_idx = pd.DatetimeIndex([])
            for comp_t, _ in spec.stacked_weights:
                cs = self._resolve_simulated_ticker(comp_t, memo, warnings, skip_fetch=skip_fetch)
                if not cs.empty:
                    comp_map[comp_t] = cs
                    union_idx = union_idx.union(cs.index)
            rf_daily = self._get_rf_daily_for_index(union_idx)
            proxy_curve = build_stacked_pre_inception(
                component_map=comp_map,
                weights=spec.stacked_weights,
                rf_daily=rf_daily,
                financing_spread=spec.financing_spread,
                expense_ratio=spec.expense_ratio,
            )
            combined, pre_end = splice_pre_inception(live_s, proxy_curve, annual_adj=0.0)
            if pre_end and not combined.empty:
                warnings.append(
                    f"{key}: simulated {combined.index[0].strftime('%Y-%m-%d')} → {pre_end} "
                    f"({spec.methodology}). Proxy model, not actual fund history."
                )
            memo[key] = combined
            return combined

        # Standard chained proxy legs (from newest -> oldest)
        current = live_s.copy()
        first_pre_end: str | None = None
        for leg in spec.legs:
            leg_s = pd.Series(dtype=float)
            if leg.source == "yahoo":
                leg_s = self.cache.get_prices(leg.symbol)
            elif leg.source == "fred_bond":
                y_primary = self._get_or_fetch_fred_series(leg.symbol, ttl_hours=24.0)
                y_comb = y_primary.copy()
                if leg.fallback_fred_ids:
                    for fb_id in leg.fallback_fred_ids:
                        fb_s = self._get_or_fetch_fred_series(fb_id, ttl_hours=24.0)
                        if not fb_s.empty:
                            if y_comb.empty:
                                y_comb = fb_s
                            else:
                                # Combine on union business-day index to bridge gaps like DGS20 (1987-1993)
                                b_union = y_comb.index.union(fb_s.index).sort_values()
                                y_comb = y_comb.reindex(b_union).combine_first(fb_s.reindex(b_union))
                if not y_comb.empty:
                    leg_s = synthesize_bond_total_return_index(
                        yield_pct_series=y_comb,
                        maturity_years=leg.maturity_years or 10.0,
                        expense_ratio=spec.expense_ratio,
                    )
            elif leg.source == "fred_tbill":
                dtb3 = self._get_or_fetch_fred_series(leg.symbol, ttl_hours=24.0)
                if not dtb3.empty:
                    leg_s = synthesize_tbill_total_return_index(
                        dtb3_pct_series=dtb3,
                        expense_ratio=spec.expense_ratio,
                    )
            elif leg.source == "gold_monthly":
                leg_s = self._get_or_fetch_gold_monthly()

            if leg_s.empty:
                continue
            current, pre_end = splice_pre_inception(current, leg_s, annual_adj=leg.annual_adj)
            if first_pre_end is None and pre_end is not None:
                first_pre_end = pre_end

        if first_pre_end and not current.empty and spec.live_ticker is not None:
            warnings.append(
                f"{key}: simulated {current.index[0].strftime('%Y-%m-%d')} → {first_pre_end} "
                f"({spec.methodology}). Proxy model, not actual fund history."
            )
        memo[key] = current
        return current

    def get_price_history(
        self,
        tickers: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        skip_missing_or_late: bool = False,
    ) -> tuple[pd.DataFrame, list[str]]:
        unique = list(dict.fromkeys([t.upper().strip() for t in tickers if t.strip()]))
        regular_tickers = [t for t in unique if t not in SIMULATED_SPECS]
        sim_tickers = [t for t in unique if t in SIMULATED_SPECS]

        warnings: list[str] = []
        if regular_tickers:
            warnings.extend(
                self._ensure_tickers_cached(
                    regular_tickers,
                    max_seconds=15.0 if skip_missing_or_late else None,
                    max_cold_fetch=12 if skip_missing_or_late else None,
                )
            )

        series_map: dict[str, pd.Series] = {}
        missing: list[str] = []
        for t in regular_tickers:
            s = self.cache.get_prices(t)
            if s.empty:
                missing.append(t)
            else:
                series_map[t] = s

        if sim_tickers:
            # Batch-collect all underlying Yahoo symbols across all requested *SIM specs once
            # instead of making 15-20 slow serial Yahoo requests.
            sim_yahoo_all: list[str] = []
            visited_specs: set[str] = set()

            def _collect_sim_yahoo(sym: str) -> None:
                k = sym.upper().strip()
                if k in visited_specs:
                    return
                visited_specs.add(k)
                sp = SIMULATED_SPECS.get(k)
                if sp is None:
                    return
                if sp.live_ticker:
                    sim_yahoo_all.append(sp.live_ticker)
                for lg in sp.legs:
                    if lg.source == "yahoo":
                        sim_yahoo_all.append(lg.symbol)
                if sp.base_sim_ticker:
                    _collect_sim_yahoo(sp.base_sim_ticker)
                if sp.stacked_weights:
                    for comp_t, _ in sp.stacked_weights:
                        _collect_sim_yahoo(comp_t)

            for st in sim_tickers:
                _collect_sim_yahoo(st)
            if sim_yahoo_all:
                self._ensure_tickers_cached(
                    list(dict.fromkeys(sim_yahoo_all)),
                    force_deep_history=True,
                    max_seconds=15.0 if skip_missing_or_late else None,
                    max_cold_fetch=12 if skip_missing_or_late else None,
                )

            sim_memo: dict[str, pd.Series] = {}
            for st in sim_tickers:
                s = self._resolve_simulated_ticker(st, sim_memo, warnings, skip_fetch=True)
                if s.empty:
                    missing.append(st)
                else:
                    series_map[st] = s

        if missing and not skip_missing_or_late:
            raise MarketDataError(
                f"Could not find historical data for ticker(s): {', '.join(missing)}. "
                "Verify the ticker symbol(s) or check network access."
            )
        if not series_map:
            raise MarketDataError(
                "Could not find historical data for any of the requested ticker(s)."
            )
        if missing and skip_missing_or_late:
            warnings.append(f"Skipped {len(missing)} ticker(s) with unavailable price history.")

        df = pd.DataFrame(series_map).sort_index()

        # When screening a large universe with a target start_date, drop ETFs that launched late
        if skip_missing_or_late and start_date and df.shape[1] > 6:
            req_start = pd.to_datetime(start_date)
            cutoff = req_start + timedelta(days=45)
            first_valid = df.apply(lambda col: col.first_valid_index())
            eligible_cols = [c for c in df.columns if first_valid[c] is not None and first_valid[c] <= cutoff]
            if len(eligible_cols) >= 6 and len(eligible_cols) < df.shape[1]:
                dropped_n = df.shape[1] - len(eligible_cols)
                warnings.append(
                    f"Skipped {dropped_n} newer ETF(s) with inception after {start_date} to preserve full history."
                )
                df = df[eligible_cols]

        # Use common inception window across all remaining tickers
        common_start = df.apply(lambda col: col.first_valid_index()).max()
        if common_start is not None:
            df = df.loc[common_start:]

        # Forward-fill occasional single-day exchange/holiday gaps, then drop remaining NaNs
        df = df.ffill().dropna()

        if start_date:
            req_start = pd.to_datetime(start_date)
            if df.index.min() > req_start + timedelta(days=5):
                warnings.append(
                    f"Adjusted start date to {df.index.min().strftime('%Y-%m-%d')} "
                    "(earliest common history across selected tickers)."
                )
            df = df.loc[df.index >= req_start]

        if end_date:
            req_end = pd.to_datetime(end_date)
            df = df.loc[df.index <= req_end]

        if len(df) < 20:
            raise MarketDataError(
                "Not enough overlapping trading days (<20) for the selected tickers and date range."
            )

        return df, warnings

    def _fetch_fred_csv(self, series_id: str) -> pd.Series | None:
        url = self.FRED_CSV_URL.format(series_id=series_id)
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if df.shape[1] < 2:
                return None
            date_col = df.columns[0]
            val_col = df.columns[1]
            dates = pd.to_datetime(df[date_col], errors="coerce")
            vals = pd.to_numeric(df[val_col], errors="coerce")
            s = pd.Series(vals.values, index=dates, name=series_id).dropna().sort_index()
            s = s[~s.index.duplicated(keep="last")]
            return s if not s.empty else None
        except Exception as exc:
            logger.warning("FRED fetch failed for %s: %s", series_id, exc)
            return None

    def get_risk_free_rate(self, index: pd.DatetimeIndex) -> tuple[pd.Series, list[str]]:
        warnings: list[str] = []
        annual_pct = self.cache.get_macro("DTB3")
        if not self.cache.is_macro_fresh("DTB3", ttl_hours=24.0) or annual_pct.empty:
            fresh = self._fetch_fred_csv("DTB3")
            if fresh is not None and not fresh.empty:
                self.cache.upsert_macro("DTB3", fresh)
                annual_pct = fresh

        # Secondary free fallback: Yahoo Finance 13-week T-Bill (^IRX)
        if annual_pct.empty:
            irx_map = self._download_yfinance(["^IRX"], start="1990-01-01")
            if "^IRX" in irx_map and not irx_map["^IRX"].empty:
                annual_pct = irx_map["^IRX"]
                self.cache.upsert_macro("DTB3", annual_pct)
                warnings.append("FRED DTB3 unavailable; used Yahoo Finance 13-week T-Bill (^IRX) as risk-free rate.")

        if annual_pct.empty:
            warnings.append(
                f"FRED DTB3 and ^IRX unavailable; falling back to constant "
                f"{DEFAULT_RF_FALLBACK_ANNUAL * 100:.1f}% annual risk-free rate."
            )
            daily_rf = pd.Series(DEFAULT_RF_FALLBACK_ANNUAL / TRADING_DAYS_PER_YEAR, index=index, dtype=float)
            return daily_rf, warnings

        # Convert annualized % (e.g. 4.5) to daily decimal compound rate
        combined = annual_pct.reindex(annual_pct.index.union(index)).sort_index().ffill().bfill()
        aligned_pct = combined.reindex(index).clip(lower=0.0)
        annual_dec = aligned_pct / 100.0
        daily_rf = (1.0 + annual_dec) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
        return daily_rf.fillna(0.0), warnings

    def get_cpi(self, index: pd.DatetimeIndex) -> tuple[pd.Series | None, list[str]]:
        warnings: list[str] = []
        cpi = self.cache.get_macro("CPIAUCSL")
        if not self.cache.is_macro_fresh("CPIAUCSL", ttl_hours=72.0) or cpi.empty:
            fresh = self._fetch_fred_csv("CPIAUCSL")
            if fresh is not None and not fresh.empty:
                self.cache.upsert_macro("CPIAUCSL", fresh)
                cpi = fresh

        if cpi.empty:
            warnings.append("FRED CPIAUCSL unavailable; inflation adjustment skipped (showing nominal returns).")
            return None, warnings

        combined = cpi.reindex(cpi.index.union(index)).sort_index().interpolate(method="time").ffill().bfill()
        aligned = combined.reindex(index)
        if aligned.isna().any() or (aligned <= 0).any():
            warnings.append("CPI series incomplete for selected range; inflation adjustment skipped.")
            return None, warnings
        return aligned, warnings
