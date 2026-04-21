"""
SQLite persistence layer for trade logging, calibration tracking,
and portfolio state.

Tables:
  - recommendations: every recommendation the system makes
  - market_snapshots: point-in-time market data
  - calibration_log: predicted vs actual outcomes for resolved markets
  - portfolio: current open positions and exposure
"""

import sqlite3
import json
import os
import time
from datetime import datetime, timezone
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(__file__), "pricer.db")


@contextmanager
def get_db(db_path=DB_PATH):
    """Context manager for database connections."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_add_columns(conn, table, columns):
    """Safely add columns to a table if they don't already exist."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info({})".format(table)).fetchall()}
    for col_name, col_type in columns:
        if col_name not in existing:
            conn.execute("ALTER TABLE {} ADD COLUMN {} {}".format(table, col_name, col_type))


def init_db(db_path=DB_PATH):
    """Create tables if they don't exist."""
    with get_db(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                source TEXT NOT NULL,
                market_id TEXT NOT NULL,
                question TEXT NOT NULL,
                slug TEXT,
                side TEXT NOT NULL,
                market_price REAL NOT NULL,
                fair_value REAL NOT NULL,
                edge REAL NOT NULL,
                bet_amount REAL NOT NULL,
                kelly_fraction REAL NOT NULL,
                expected_value REAL NOT NULL,
                confidence REAL NOT NULL,
                kelly_mode TEXT,
                correlation_group TEXT,
                barrier_model_prob REAL,
                barrier_spot REAL,
                barrier_vol REAL,
                barrier_vrp REAL,
                barrier_skew REAL,
                cross_platform_arb_edge REAL,
                reasoning TEXT,
                resolved INTEGER DEFAULT 0,
                resolution_outcome REAL,
                resolution_pnl REAL,
                resolution_date TEXT
            );

            CREATE TABLE IF NOT EXISTS market_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                source TEXT NOT NULL,
                market_id TEXT NOT NULL,
                question TEXT NOT NULL,
                yes_price REAL,
                no_price REAL,
                midpoint REAL,
                spread REAL,
                volume_24h REAL,
                liquidity REAL,
                metadata_json TEXT
            );

            CREATE TABLE IF NOT EXISTS calibration_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                recommendation_id INTEGER REFERENCES recommendations(id),
                predicted_prob REAL NOT NULL,
                actual_outcome REAL,
                edge_at_entry REAL,
                confidence_at_entry REAL,
                pnl REAL,
                bucket TEXT,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS portfolio (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_id TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                question TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                entry_date TEXT NOT NULL,
                bet_amount REAL NOT NULL,
                current_price REAL,
                unrealized_pnl REAL,
                correlation_group TEXT,
                status TEXT DEFAULT 'open'
            );

            CREATE TABLE IF NOT EXISTS backtest_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                total_trades INTEGER NOT NULL,
                winning_trades INTEGER NOT NULL,
                losing_trades INTEGER NOT NULL,
                hit_rate REAL NOT NULL,
                total_pnl REAL NOT NULL,
                total_wagered REAL NOT NULL,
                roi REAL NOT NULL,
                avg_edge REAL NOT NULL,
                avg_pnl_per_trade REAL NOT NULL,
                max_drawdown REAL NOT NULL,
                markets_tested INTEGER NOT NULL,
                equity_curve_json TEXT,
                params_json TEXT
            );

            CREATE TABLE IF NOT EXISTS backtest_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL REFERENCES backtest_runs(id),
                question TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                fair_value REAL NOT NULL,
                edge REAL NOT NULL,
                kelly_fraction REAL NOT NULL,
                bet_amount REAL NOT NULL,
                outcome REAL NOT NULL,
                pnl REAL NOT NULL,
                days_to_resolution INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_rec_market ON recommendations(market_id);
            CREATE INDEX IF NOT EXISTS idx_rec_resolved ON recommendations(resolved);
            CREATE INDEX IF NOT EXISTS idx_snap_market ON market_snapshots(market_id);
            CREATE INDEX IF NOT EXISTS idx_portfolio_status ON portfolio(status);
            CREATE INDEX IF NOT EXISTS idx_bt_trades_run ON backtest_trades(run_id);
        """)

        # --- Schema migrations for new columns ---
        # Add columns introduced by paper-inspired enhancements if missing
        _migrate_add_columns(conn, "recommendations", [
            ("barrier_vrp", "REAL"),
            ("barrier_skew", "REAL"),
            ("cross_platform_arb_edge", "REAL"),
        ])


# ---------------------------------------------------------------------------
# Backtest persistence
# ---------------------------------------------------------------------------

def save_backtest_results(result, markets_tested, params=None, db_path=DB_PATH):
    """Save a backtest run and its individual trades to the database."""
    import json as _json
    with get_db(db_path) as conn:
        cur = conn.execute("""
            INSERT INTO backtest_runs (
                total_trades, winning_trades, losing_trades, hit_rate,
                total_pnl, total_wagered, roi, avg_edge,
                avg_pnl_per_trade, max_drawdown, markets_tested,
                equity_curve_json, params_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result.total_trades,
            result.winning_trades,
            result.losing_trades,
            result.hit_rate,
            result.total_pnl,
            result.total_wagered,
            result.roi,
            result.avg_edge,
            result.avg_pnl_per_trade,
            result.max_drawdown,
            markets_tested,
            _json.dumps(result.equity_curve),
            _json.dumps(params or {}),
        ))
        run_id = cur.lastrowid
        conn.executemany("""
            INSERT INTO backtest_trades (
                run_id, question, entry_date, side, entry_price,
                fair_value, edge, kelly_fraction, bet_amount,
                outcome, pnl, days_to_resolution
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                run_id, t.question, t.entry_date, t.side, t.entry_price,
                t.fair_value, t.edge, t.kelly_fraction, t.bet_amount,
                t.outcome, t.pnl, t.days_to_resolution,
            )
            for t in result.trades
        ])
    return run_id


def get_backtest_runs(limit=10, db_path=DB_PATH):
    """Return the most recent backtest run summaries."""
    with get_db(db_path) as conn:
        rows = conn.execute("""
            SELECT * FROM backtest_runs ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()
        return [dict(r) for r in rows]


def get_backtest_trades(run_id, db_path=DB_PATH):
    """Return all trades for a given backtest run."""
    with get_db(db_path) as conn:
        rows = conn.execute("""
            SELECT * FROM backtest_trades WHERE run_id = ? ORDER BY entry_date
        """, (run_id,)).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Recommendation logging
# ---------------------------------------------------------------------------

def log_recommendation(rec, barrier_pricing=None, db_path=DB_PATH):
    """Log a trade recommendation to the database."""
    with get_db(db_path) as conn:
        conn.execute("""
            INSERT INTO recommendations (
                source, market_id, question, slug, side,
                market_price, fair_value, edge, bet_amount,
                kelly_fraction, expected_value, confidence,
                kelly_mode, correlation_group,
                barrier_model_prob, barrier_spot, barrier_vol,
                barrier_vrp, barrier_skew,
                cross_platform_arb_edge,
                reasoning
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            rec.market.source,
            rec.market.market_id,
            rec.market.question,
            rec.market.slug,
            rec.side,
            rec.market_price,
            rec.fair_value,
            rec.edge,
            rec.bet_amount,
            rec.kelly_fraction,
            rec.expected_value,
            rec.confidence,
            getattr(rec, 'kelly_mode', 'dynamic'),
            getattr(rec, 'group', ''),
            getattr(barrier_pricing, 'model_probability', None) or getattr(barrier_pricing, 'probability', None) if barrier_pricing else None,
            getattr(barrier_pricing, 'spot_price', None) if barrier_pricing else None,
            getattr(barrier_pricing, 'annual_volatility', None) or getattr(barrier_pricing, 'implied_vol', None) if barrier_pricing else None,
            getattr(barrier_pricing, 'vrp', None) if barrier_pricing else None,
            getattr(barrier_pricing, 'skew', None) if barrier_pricing else None,
            None,  # cross_platform_arb_edge — populated below if available
            rec.reasoning,
        ))


def log_recommendations_batch(recs, barrier_cache=None, db_path=DB_PATH):
    """Log multiple recommendations at once."""
    for rec in recs:
        bp = barrier_cache.get(rec.market.market_id) if barrier_cache else None
        log_recommendation(rec, barrier_pricing=bp, db_path=db_path)


# ---------------------------------------------------------------------------
# Market snapshots
# ---------------------------------------------------------------------------

def log_market_snapshot(market, db_path=DB_PATH):
    """Save a point-in-time snapshot of market data."""
    with get_db(db_path) as conn:
        conn.execute("""
            INSERT INTO market_snapshots (
                source, market_id, question, yes_price, no_price,
                midpoint, spread, volume_24h, liquidity, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            market.source,
            market.market_id,
            market.question,
            market.yes_price,
            market.no_price,
            market.midpoint,
            market.spread,
            market.volume_24h,
            market.liquidity,
            json.dumps(market.metadata),
        ))


def log_market_snapshots_batch(markets, db_path=DB_PATH):
    """Save snapshots for multiple markets."""
    with get_db(db_path) as conn:
        for m in markets:
            conn.execute("""
                INSERT INTO market_snapshots (
                    source, market_id, question, yes_price, no_price,
                    midpoint, spread, volume_24h, liquidity, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                m.source, m.market_id, m.question,
                m.yes_price, m.no_price, m.midpoint, m.spread,
                m.volume_24h, m.liquidity, json.dumps(m.metadata),
            ))


# ---------------------------------------------------------------------------
# Portfolio tracking
# ---------------------------------------------------------------------------

def add_position(rec, db_path=DB_PATH):
    """Add or update a portfolio position from a recommendation."""
    with get_db(db_path) as conn:
        conn.execute("""
            INSERT INTO portfolio (
                market_id, source, question, side,
                entry_price, entry_date, bet_amount,
                current_price, correlation_group
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(market_id) DO UPDATE SET
                bet_amount = bet_amount + excluded.bet_amount,
                current_price = excluded.current_price
        """, (
            rec.market.market_id,
            rec.market.source,
            rec.market.question,
            rec.side,
            rec.market_price,
            datetime.now(timezone.utc).isoformat(),
            rec.bet_amount,
            rec.market_price,
            getattr(rec, 'group', ''),
        ))


def get_open_positions(db_path=DB_PATH):
    """Get all open portfolio positions."""
    with get_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio WHERE status = 'open' ORDER BY bet_amount DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_total_exposure(db_path=DB_PATH):
    """Get total open exposure in dollars."""
    with get_db(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(bet_amount), 0) as total FROM portfolio WHERE status = 'open'"
        ).fetchone()
        return row["total"]


def get_group_exposure(db_path=DB_PATH):
    """Get exposure by correlation group."""
    with get_db(db_path) as conn:
        rows = conn.execute("""
            SELECT correlation_group, SUM(bet_amount) as total
            FROM portfolio WHERE status = 'open'
            GROUP BY correlation_group
            ORDER BY total DESC
        """).fetchall()
        return {r["correlation_group"]: r["total"] for r in rows}


# ---------------------------------------------------------------------------
# Calibration queries
# ---------------------------------------------------------------------------

def get_recommendation_history(days=30, db_path=DB_PATH):
    """Get recent recommendation history."""
    with get_db(db_path) as conn:
        rows = conn.execute("""
            SELECT * FROM recommendations
            WHERE timestamp > datetime('now', ?)
            ORDER BY timestamp DESC
        """, ("-{} days".format(days),)).fetchall()
        return [dict(r) for r in rows]


def get_calibration_stats(db_path=DB_PATH):
    """Get calibration statistics from resolved recommendations."""
    with get_db(db_path) as conn:
        rows = conn.execute("""
            SELECT
                CASE
                    WHEN fair_value < 0.2 THEN '0-20%'
                    WHEN fair_value < 0.4 THEN '20-40%'
                    WHEN fair_value < 0.6 THEN '40-60%'
                    WHEN fair_value < 0.8 THEN '60-80%'
                    ELSE '80-100%'
                END as bucket,
                COUNT(*) as count,
                AVG(fair_value) as avg_predicted,
                AVG(resolution_outcome) as avg_actual,
                AVG(fair_value) - AVG(resolution_outcome) as overconfidence,
                SUM(resolution_pnl) as total_pnl
            FROM recommendations
            WHERE resolved = 1
            GROUP BY bucket
            ORDER BY bucket
        """).fetchall()
        return [dict(r) for r in rows]


def get_performance_summary(db_path=DB_PATH):
    """Get overall performance summary."""
    with get_db(db_path) as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) as total_recs,
                SUM(CASE WHEN resolved = 1 THEN 1 ELSE 0 END) as resolved,
                SUM(CASE WHEN resolved = 1 AND resolution_pnl > 0 THEN 1 ELSE 0 END) as winners,
                SUM(CASE WHEN resolved = 1 THEN resolution_pnl ELSE 0 END) as total_pnl,
                SUM(CASE WHEN resolved = 1 THEN bet_amount ELSE 0 END) as total_wagered,
                AVG(CASE WHEN resolved = 1 THEN edge ELSE NULL END) as avg_edge,
                AVG(CASE WHEN resolved = 1 THEN confidence ELSE NULL END) as avg_confidence
            FROM recommendations
        """).fetchone()
        return dict(row)


# ---------------------------------------------------------------------------
# Initialize on import
# ---------------------------------------------------------------------------

init_db()
