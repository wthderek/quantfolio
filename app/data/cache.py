from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from app.models.schemas import UniverseAsset


class SQLiteMarketCache:
    """Thread-safe local SQLite end-of-day cache for prices and macro series."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_db()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, commit on success, rollback on error, and ALWAYS close it."""
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._lock, self._session() as conn:
            try:
                # Avoid WAL inside OneDrive-synced folders where .db-wal/.db-shm locks can hang
                conn.execute("PRAGMA journal_mode=DELETE;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            except sqlite3.OperationalError:
                pass
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_prices (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    adj_close REAL NOT NULL,
                    PRIMARY KEY (ticker, date)
                );

                CREATE TABLE IF NOT EXISTS ticker_meta (
                    ticker TEXT PRIMARY KEY,
                    first_date TEXT,
                    last_date TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS macro_series (
                    series_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    value REAL NOT NULL,
                    PRIMARY KEY (series_id, date)
                );

                CREATE TABLE IF NOT EXISTS macro_meta (
                    series_id TEXT PRIMARY KEY,
                    last_date TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS etf_universe (
                    ticker TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    category TEXT NOT NULL,
                    core_default INTEGER NOT NULL,
                    expense_ratio REAL NOT NULL,
                    aum_billions REAL NOT NULL,
                    inception_year INTEGER NOT NULL,
                    instrument_type TEXT NOT NULL DEFAULT 'etf',
                    sector TEXT
                );

                CREATE TABLE IF NOT EXISTS saved_portfolios (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'custom',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    portfolio_json TEXT NOT NULL,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing SQLite databases created before stock support
            cols = {row[1] for row in conn.execute("PRAGMA table_info(etf_universe)").fetchall()}
            if "instrument_type" not in cols:
                conn.execute("ALTER TABLE etf_universe ADD COLUMN instrument_type TEXT NOT NULL DEFAULT 'etf'")
            if "sector" not in cols:
                conn.execute("ALTER TABLE etf_universe ADD COLUMN sector TEXT")

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def is_ticker_fresh(self, ticker: str, ttl_hours: float = 12.0) -> bool:
        with self._lock, self._session() as conn:
            row = conn.execute(
                "SELECT updated_at, last_date FROM ticker_meta WHERE ticker = ?",
                (ticker.upper(),),
            ).fetchone()
        if not row or not row[0] or not row[1]:
            return False
        updated = datetime.fromisoformat(row[0])
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - updated) < timedelta(hours=ttl_hours)

    def get_ticker_first_date(self, ticker: str) -> str | None:
        with self._lock, self._session() as conn:
            row = conn.execute(
                "SELECT first_date FROM ticker_meta WHERE ticker = ?",
                (ticker.upper(),),
            ).fetchone()
        return row[0] if row and row[0] else None

    def get_ticker_last_date(self, ticker: str) -> str | None:
        with self._lock, self._session() as conn:
            row = conn.execute(
                "SELECT last_date FROM ticker_meta WHERE ticker = ?",
                (ticker.upper(),),
            ).fetchone()
        return row[0] if row and row[0] else None

    def get_prices(self, ticker: str) -> pd.Series:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                "SELECT date, adj_close FROM daily_prices WHERE ticker = ? ORDER BY date ASC",
                (ticker.upper(),),
            ).fetchall()
        if not rows:
            return pd.Series(dtype=float, name=ticker.upper())
        dates = pd.to_datetime([r[0] for r in rows])
        values = [float(r[1]) for r in rows]
        return pd.Series(values, index=dates, name=ticker.upper(), dtype=float)

    def upsert_prices(
        self,
        ticker: str,
        series: pd.Series,
        replace_all: bool = False,
    ) -> None:
        t = ticker.upper()
        clean = series.dropna().sort_index()
        if clean.empty:
            return
        rows = [
            (t, idx.strftime("%Y-%m-%d"), float(val))
            for idx, val in clean.items()
            if float(val) > 0
        ]
        if not rows:
            return
        with self._lock, self._session() as conn:
            if replace_all:
                conn.execute("DELETE FROM daily_prices WHERE ticker = ?", (t,))
            conn.executemany(
                """
                INSERT INTO daily_prices (ticker, date, adj_close)
                VALUES (?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET adj_close = excluded.adj_close
                """,
                rows,
            )
            bounds = conn.execute(
                "SELECT MIN(date), MAX(date) FROM daily_prices WHERE ticker = ?",
                (t,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO ticker_meta (ticker, first_date, last_date, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    first_date = excluded.first_date,
                    last_date = excluded.last_date,
                    updated_at = excluded.updated_at
                """,
                (t, bounds[0], bounds[1], self._now_iso()),
            )

    def touch_ticker(self, ticker: str) -> None:
        t = ticker.upper()
        with self._lock, self._session() as conn:
            conn.execute(
                "UPDATE ticker_meta SET updated_at = ? WHERE ticker = ?",
                (self._now_iso(), t),
            )

    def is_macro_fresh(self, series_id: str, ttl_hours: float = 24.0) -> bool:
        with self._lock, self._session() as conn:
            row = conn.execute(
                "SELECT updated_at, last_date FROM macro_meta WHERE series_id = ?",
                (series_id.upper(),),
            ).fetchone()
        if not row or not row[0] or not row[1]:
            return False
        updated = datetime.fromisoformat(row[0])
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - updated) < timedelta(hours=ttl_hours)

    def get_macro(self, series_id: str) -> pd.Series:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                "SELECT date, value FROM macro_series WHERE series_id = ? ORDER BY date ASC",
                (series_id.upper(),),
            ).fetchall()
        if not rows:
            return pd.Series(dtype=float, name=series_id.upper())
        dates = pd.to_datetime([r[0] for r in rows])
        values = [float(r[1]) for r in rows]
        return pd.Series(values, index=dates, name=series_id.upper(), dtype=float)

    def upsert_macro(self, series_id: str, series: pd.Series) -> None:
        sid = series_id.upper()
        clean = series.dropna().sort_index()
        if clean.empty:
            return
        rows = [(sid, idx.strftime("%Y-%m-%d"), float(val)) for idx, val in clean.items()]
        with self._lock, self._session() as conn:
            conn.executemany(
                """
                INSERT INTO macro_series (series_id, date, value)
                VALUES (?, ?, ?)
                ON CONFLICT(series_id, date) DO UPDATE SET value = excluded.value
                """,
                rows,
            )
            max_date = conn.execute(
                "SELECT MAX(date) FROM macro_series WHERE series_id = ?",
                (sid,),
            ).fetchone()[0]
            conn.execute(
                """
                INSERT INTO macro_meta (series_id, last_date, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(series_id) DO UPDATE SET
                    last_date = excluded.last_date,
                    updated_at = excluded.updated_at
                """,
                (sid, max_date, self._now_iso()),
            )

    def seed_etf_universe(self, assets: list[UniverseAsset]) -> None:
        if not assets:
            return
        rows = [
            (
                a.ticker.upper(),
                a.name,
                a.asset_class,
                a.category,
                1 if a.core_default else 0,
                float(a.expense_ratio),
                float(a.aum_billions),
                int(a.inception_year),
                a.instrument_type,
                a.sector,
            )
            for a in assets
        ]
        keep_tickers = [r[0] for r in rows]
        placeholders = ",".join("?" for _ in keep_tickers)
        with self._lock, self._session() as conn:
            conn.execute(
                f"DELETE FROM etf_universe WHERE ticker NOT IN ({placeholders})",
                keep_tickers,
            )
            conn.executemany(
                """
                INSERT INTO etf_universe (
                    ticker, name, asset_class, category, core_default,
                    expense_ratio, aum_billions, inception_year, instrument_type, sector
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    name = excluded.name,
                    asset_class = excluded.asset_class,
                    category = excluded.category,
                    core_default = excluded.core_default,
                    expense_ratio = excluded.expense_ratio,
                    aum_billions = excluded.aum_billions,
                    inception_year = excluded.inception_year,
                    instrument_type = excluded.instrument_type,
                    sector = excluded.sector
                """,
                rows,
            )

    def list_etf_universe(
        self,
        asset_classes: list[str] | None = None,
        min_aum_billions: float = 1.0,
        core_only: bool = False,
        instrument_type: str | None = None,
    ) -> list[UniverseAsset]:
        clauses = ["aum_billions >= ?"]
        params: list[object] = [float(min_aum_billions)]
        if core_only:
            clauses.append("core_default = 1")
        if instrument_type:
            clauses.append("instrument_type = ?")
            params.append(instrument_type)
        if asset_classes:
            placeholders = ",".join("?" for _ in asset_classes)
            clauses.append(f"asset_class IN ({placeholders})")
            params.extend(asset_classes)
        where_sql = " AND ".join(clauses)
        query = (
            "SELECT ticker, name, asset_class, category, core_default, "
            "expense_ratio, aum_billions, inception_year, instrument_type, sector "
            f"FROM etf_universe WHERE {where_sql} ORDER BY aum_billions DESC, ticker ASC"
        )
        with self._lock, self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            UniverseAsset(
                ticker=r[0],
                name=r[1],
                asset_class=r[2],
                category=r[3],
                core_default=bool(r[4]),
                expense_ratio=float(r[5]),
                aum_billions=float(r[6]),
                inception_year=int(r[7]),
                instrument_type=r[8] or "etf",
                sector=r[9],
            )
            for r in rows
        ]

    def list_saved_portfolios(self) -> list[dict[str, object]]:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                """
                SELECT id, name, notes, source, pinned, portfolio_json, metrics_json, created_at, updated_at
                FROM saved_portfolios
                ORDER BY pinned DESC, updated_at DESC
                """
            ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "notes": r[2] or "",
                "source": r[3] or "custom",
                "pinned": bool(r[4]),
                "portfolio_json": r[5],
                "metrics_json": r[6],
                "created_at": r[7],
                "updated_at": r[8],
            }
            for r in rows
        ]

    def upsert_saved_portfolio(
        self,
        rec_id: str,
        name: str,
        notes: str,
        source: str,
        pinned: bool,
        portfolio_json: str,
        metrics_json: str | None,
        created_at: str,
        updated_at: str,
    ) -> None:
        with self._lock, self._session() as conn:
            conn.execute(
                """
                INSERT INTO saved_portfolios (
                    id, name, notes, source, pinned, portfolio_json, metrics_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    notes = excluded.notes,
                    source = excluded.source,
                    pinned = excluded.pinned,
                    portfolio_json = excluded.portfolio_json,
                    metrics_json = excluded.metrics_json,
                    updated_at = excluded.updated_at
                """,
                (
                    rec_id,
                    name,
                    notes,
                    source,
                    1 if pinned else 0,
                    portfolio_json,
                    metrics_json,
                    created_at,
                    updated_at,
                ),
            )

    def update_saved_portfolio(
        self,
        rec_id: str,
        name: str | None = None,
        notes: str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, object] | None:
        with self._lock, self._session() as conn:
            row = conn.execute(
                """
                SELECT id, name, notes, source, pinned, portfolio_json, metrics_json, created_at, updated_at
                FROM saved_portfolios WHERE id = ?
                """,
                (rec_id,),
            ).fetchone()
            if not row:
                return None
            new_name = row[1] if name is None else name
            new_notes = row[2] if notes is None else notes
            new_pinned = bool(row[4]) if pinned is None else bool(pinned)
            new_updated = self._now_iso()
            conn.execute(
                """
                UPDATE saved_portfolios
                SET name = ?, notes = ?, pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_name, new_notes, 1 if new_pinned else 0, new_updated, rec_id),
            )
            return {
                "id": row[0],
                "name": new_name,
                "notes": new_notes,
                "source": row[3] or "custom",
                "pinned": new_pinned,
                "portfolio_json": row[5],
                "metrics_json": row[6],
                "created_at": row[7],
                "updated_at": new_updated,
            }

    def delete_saved_portfolio(self, rec_id: str) -> bool:
        with self._lock, self._session() as conn:
            cur = conn.execute("DELETE FROM saved_portfolios WHERE id = ?", (rec_id,))
            return cur.rowcount > 0
