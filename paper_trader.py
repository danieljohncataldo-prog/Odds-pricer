"""
Paper trading engine with mark-to-market P&L tracking.

Simulates executing the recommendations produced by the pricer against
real live market data, then tracks the portfolio over time:
  - Enters positions sized by Kelly
  - Marks positions to market on each cycle (best-bid for conservatism)
  - Closes positions when markets resolve or expire
  - Tracks daily P&L, drawdown, win rate, Sharpe ratio

Designed to mirror what your friend's Kalshi bot does on its dashboard:
account value over time, open positions, win rate, Sharpe.

Separate table 'paper_positions' so it doesn't collide with the live
'portfolio' table (for when real trading is wired up).
"""

import math
import os
import sys
import json
import requests
from datetime import datetime, timezone
from contextlib import contextmanager

from persistence import DB_PATH, get_db, _migrate_add_columns
from config import POLYMARKET_CLOB_API, REQUEST_TIMEOUT


STARTING_BANKROLL = 1_000.0  # Match your friend's bot default


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def init_paper_schema(db_path=DB_PATH):
    """Create paper-trading tables."""
    with get_db(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS paper_account (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                cycle INTEGER NOT NULL,
                cash REAL NOT NULL,
                deployed REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                total_value REAL NOT NULL,
                open_positions INTEGER NOT NULL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS paper_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_id TEXT NOT NULL,
                source TEXT NOT NULL,
                question TEXT NOT NULL,
                slug TEXT,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                entry_date TEXT NOT NULL,
                contracts REAL NOT NULL,
                capital_deployed REAL NOT NULL,
                current_price REAL,
                unrealized_pnl REAL,
                signal_source TEXT,
                confidence REAL,
                edge REAL,
                reasoning TEXT,
                status TEXT DEFAULT 'open',
                close_price REAL,
                close_date TEXT,
                realized_pnl REAL,
                resolution_outcome REAL,
                correlation_group TEXT,
                token_id TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_paper_pos_status ON paper_positions(status);
            CREATE INDEX IF NOT EXISTS idx_paper_pos_market ON paper_positions(market_id);
            CREATE INDEX IF NOT EXISTS idx_paper_account_cycle ON paper_account(cycle);
        """)


init_paper_schema()


# ---------------------------------------------------------------------------
# Account state
# ---------------------------------------------------------------------------

def get_cash(db_path=DB_PATH):
    """Get current cash balance (starts at STARTING_BANKROLL)."""
    with get_db(db_path) as conn:
        row = conn.execute(
            "SELECT cash FROM paper_account ORDER BY cycle DESC LIMIT 1"
        ).fetchone()
        if row:
            return row["cash"]
        return STARTING_BANKROLL


def get_next_cycle(db_path=DB_PATH):
    """Get the next cycle number."""
    with get_db(db_path) as conn:
        row = conn.execute("SELECT MAX(cycle) as max_c FROM paper_account").fetchone()
        if row and row["max_c"] is not None:
            return row["max_c"] + 1
        return 1


def get_open_positions(db_path=DB_PATH):
    """Get all open paper positions."""
    with get_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM paper_positions WHERE status = 'open' ORDER BY entry_date DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def has_open_position(market_id, db_path=DB_PATH):
    """Check if we already hold a position in this market."""
    with get_db(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM paper_positions WHERE market_id = ? AND status = 'open'",
            (market_id,)
        ).fetchone()
        return row is not None


# ---------------------------------------------------------------------------
# Position entry
# ---------------------------------------------------------------------------

def enter_position(rec, max_bet=None, db_path=DB_PATH):
    """
    Enter a paper position from a recommendation.

    Returns the inserted position ID, or None if skipped (e.g., insufficient
    cash, duplicate, zero bet).
    """
    if rec.bet_amount <= 0:
        return None

    if has_open_position(rec.market.market_id, db_path):
        return None  # already in this market

    cash = get_cash(db_path)

    # Cap bet at available cash
    bet = min(rec.bet_amount, cash * 0.95)  # keep 5% cash reserve
    if max_bet is not None:
        bet = min(bet, max_bet)

    if bet < 1.0:
        return None  # too small to bother

    # Entry price = price of the side we're buying
    entry_price = rec.market_price
    if entry_price <= 0 or entry_price >= 1:
        return None

    # Contracts = bet / entry_price (each contract pays $1 if YES resolves true)
    contracts = bet / entry_price

    token_id = ""
    if rec.side == "YES":
        token_id = rec.market.metadata.get("token_yes", "")
    else:
        token_id = rec.market.metadata.get("token_no", "")

    with get_db(db_path) as conn:
        cur = conn.execute("""
            INSERT INTO paper_positions (
                market_id, source, question, slug, side,
                entry_price, entry_date, contracts, capital_deployed,
                current_price, unrealized_pnl,
                signal_source, confidence, edge, reasoning,
                correlation_group, token_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            rec.market.market_id,
            rec.market.source,
            rec.market.question,
            rec.market.slug,
            rec.side,
            entry_price,
            datetime.now(timezone.utc).isoformat(),
            contracts,
            bet,
            entry_price,
            0.0,
            getattr(rec, 'signal_source', 'unknown'),
            rec.confidence,
            rec.edge,
            rec.reasoning,
            getattr(rec, 'group', ''),
            token_id,
        ))
        return cur.lastrowid


# ---------------------------------------------------------------------------
# Mark-to-market
# ---------------------------------------------------------------------------

def _fetch_polymarket_price(token_id):
    """
    Fetch current best-bid from Polymarket CLOB for conservative mark-to-market.

    Uses best-bid (not midpoint) because that's what we could actually exit at.
    """
    if not token_id:
        return None
    try:
        r = requests.get(
            "{}/book".format(POLYMARKET_CLOB_API),
            params={"token_id": token_id},
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        book = r.json()
        bids = book.get("bids", [])
        asks = book.get("asks", [])
        if bids:
            # Best bid = highest price buyers willing to pay
            best_bid = max(float(b.get("price", 0)) for b in bids)
            return best_bid
        if asks:
            # Fall back to best ask if no bids
            best_ask = min(float(a.get("price", 1)) for a in asks)
            return best_ask * 0.95  # discount for the spread we'd cross
    except Exception:
        pass
    return None


def _fetch_polymarket_midpoint(token_id):
    """Fetch midpoint as a fallback."""
    if not token_id:
        return None
    try:
        r = requests.get(
            "{}/midpoint".format(POLYMARKET_CLOB_API),
            params={"token_id": token_id},
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        mid = r.json().get("mid")
        if mid is not None:
            return float(mid)
    except Exception:
        pass
    return None


def mark_positions_to_market(current_markets=None, db_path=DB_PATH):
    """
    Update current_price and unrealized_pnl for all open positions.

    Args:
        current_markets: optional dict of {market_id: MarketData} from a fresh
                         pipeline fetch. Used first before falling back to
                         individual CLOB calls.

    Returns:
        (total_unrealized_pnl, positions_marked)
    """
    positions = get_open_positions(db_path)
    total_unrealized = 0.0
    marked = 0

    with get_db(db_path) as conn:
        for pos in positions:
            mkt_id = pos["market_id"]
            side = pos["side"]
            entry_price = pos["entry_price"]
            contracts = pos["contracts"]
            token_id = pos.get("token_id", "")

            current_yes = None

            # Try the fresh market data first (fast, no extra API call)
            if current_markets and mkt_id in current_markets:
                m = current_markets[mkt_id]
                # Use best-available: midpoint > last trade > yes_price
                current_yes = m.midpoint if m.midpoint is not None else m.yes_price

            # Fall back to live CLOB best-bid for conservatism
            if current_yes is None and pos["source"] == "polymarket":
                current_yes = _fetch_polymarket_price(token_id)

            if current_yes is None:
                # No fresh data — keep existing mark
                current_yes = pos["current_price"] or entry_price

            # Convert to our side's price
            current_price = current_yes if side == "YES" else (1.0 - current_yes)
            current_price = max(0.001, min(0.999, current_price))

            # P&L = contracts * (current_price - entry_price)
            unrealized_pnl = contracts * (current_price - entry_price)
            total_unrealized += unrealized_pnl

            conn.execute("""
                UPDATE paper_positions
                SET current_price = ?, unrealized_pnl = ?
                WHERE id = ?
            """, (current_price, unrealized_pnl, pos["id"]))
            marked += 1

    return total_unrealized, marked


# ---------------------------------------------------------------------------
# Position closing
# ---------------------------------------------------------------------------

def close_position(position_id, close_price, reason="manual", db_path=DB_PATH):
    """
    Close a paper position and realize the P&L.

    close_price is the price for our side (YES price if side=YES, 1-YES if NO).
    """
    with get_db(db_path) as conn:
        pos = conn.execute(
            "SELECT * FROM paper_positions WHERE id = ? AND status = 'open'",
            (position_id,)
        ).fetchone()
        if not pos:
            return None

        pos = dict(pos)
        close_price = max(0.001, min(0.999, close_price))
        realized = pos["contracts"] * (close_price - pos["entry_price"])

        conn.execute("""
            UPDATE paper_positions
            SET status = 'closed',
                close_price = ?,
                close_date = ?,
                realized_pnl = ?
            WHERE id = ?
        """, (
            close_price,
            datetime.now(timezone.utc).isoformat(),
            realized,
            position_id,
        ))
        return realized


def close_resolved_positions(current_markets, db_path=DB_PATH):
    """
    Close positions where the underlying market has resolved (closed=true
    on Polymarket, or end_date is in the past).

    Returns total realized P&L from closures.
    """
    positions = get_open_positions(db_path)
    total_realized = 0.0
    closed = 0

    now = datetime.now(timezone.utc)

    for pos in positions:
        mkt_id = pos["market_id"]

        # If market no longer in current fetch, it may have closed
        if mkt_id not in current_markets:
            # Try to resolve by endDate
            # Without outcome data, we mark-to-last-known-price and close
            close_price = pos["current_price"] or pos["entry_price"]
            # Round to 0 or 1 based on which side we expect won
            # Without ground truth, keep the mark-to-market value
            realized = close_position(pos["id"], close_price, reason="market_delisted", db_path=db_path)
            if realized is not None:
                total_realized += realized
                closed += 1
            continue

        m = current_markets[mkt_id]
        # Check if market has expired
        if m.end_date:
            try:
                # Parse ISO date
                end_dt_str = m.end_date.replace("Z", "+00:00")
                end_dt = datetime.fromisoformat(end_dt_str)
                if end_dt.tzinfo is None:
                    end_dt = end_dt.replace(tzinfo=timezone.utc)
                if end_dt < now:
                    # Market expired — close at current price
                    current_yes = m.midpoint if m.midpoint is not None else m.yes_price
                    close_price = current_yes if pos["side"] == "YES" else (1.0 - current_yes)
                    # If the price has collapsed to 0 or 1, it resolved
                    if close_price < 0.05:
                        close_price = 0.0
                    elif close_price > 0.95:
                        close_price = 1.0
                    realized = close_position(pos["id"], close_price, reason="expired", db_path=db_path)
                    if realized is not None:
                        total_realized += realized
                        closed += 1
            except (ValueError, AttributeError):
                pass

    return total_realized, closed


# ---------------------------------------------------------------------------
# Cycle tick — the main engine loop
# ---------------------------------------------------------------------------

def run_cycle(recommendations, markets, max_new_positions=5, min_confidence=0.3,
              db_path=DB_PATH):
    """
    Run one paper trading cycle:
      1. Mark existing positions to market using fresh data
      2. Close any expired/resolved positions
      3. Enter new positions from top recommendations (up to max_new_positions)
      4. Snapshot account state

    Returns a dict summarizing the cycle.
    """
    cycle = get_next_cycle(db_path)
    cash_before = get_cash(db_path)

    # Build lookup of fresh market data
    market_lookup = {m.market_id: m for m in markets}

    # --- 1. Mark to market ---
    total_unrealized, marked = mark_positions_to_market(market_lookup, db_path)

    # --- 2. Close expired/resolved ---
    realized_this_cycle, closed = close_resolved_positions(market_lookup, db_path)

    # Refresh cash after closures
    cash = cash_before + realized_this_cycle

    # --- 3. Enter new positions ---
    entered = 0
    new_positions = []
    for rec in recommendations:
        if entered >= max_new_positions:
            break
        if rec.confidence < min_confidence:
            continue
        if rec.bet_amount <= 0:
            continue
        if rec.bet_amount > cash * 0.3:  # never risk more than 30% on one trade
            rec.bet_amount = cash * 0.3

        pos_id = enter_position(rec, db_path=db_path)
        if pos_id is not None:
            cash -= rec.bet_amount
            entered += 1
            new_positions.append({
                "id": pos_id,
                "market_id": rec.market.market_id,
                "question": rec.market.question[:60],
                "side": rec.side,
                "price": rec.market_price,
                "bet": rec.bet_amount,
                "signal_source": getattr(rec, 'signal_source', '?'),
            })

    # Re-mark after entries to get accurate deployed amount
    total_unrealized, _ = mark_positions_to_market(market_lookup, db_path)

    # --- 4. Compute account state ---
    with get_db(db_path) as conn:
        agg = conn.execute("""
            SELECT
                COUNT(*) as open_count,
                COALESCE(SUM(capital_deployed), 0) as deployed,
                COALESCE(SUM(COALESCE(unrealized_pnl, 0)), 0) as unrealized
            FROM paper_positions WHERE status = 'open'
        """).fetchone()
        open_count = agg["open_count"]
        deployed = agg["deployed"]
        unrealized = agg["unrealized"]

        cumulative_realized = conn.execute("""
            SELECT COALESCE(SUM(realized_pnl), 0) as total
            FROM paper_positions WHERE status = 'closed'
        """).fetchone()["total"]

    total_value = cash + deployed + unrealized

    # --- 5. Snapshot account ---
    with get_db(db_path) as conn:
        conn.execute("""
            INSERT INTO paper_account (
                cycle, cash, deployed, unrealized_pnl,
                realized_pnl, total_value, open_positions, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            cycle, cash, deployed, unrealized,
            cumulative_realized, total_value, open_count,
            "entered={}, closed={}, marked={}".format(entered, closed, marked),
        ))

    return {
        "cycle": cycle,
        "cash": round(cash, 2),
        "deployed": round(deployed, 2),
        "unrealized_pnl": round(unrealized, 2),
        "realized_pnl_cumulative": round(cumulative_realized, 2),
        "total_value": round(total_value, 2),
        "pnl_vs_start": round(total_value - STARTING_BANKROLL, 2),
        "open_positions": open_count,
        "new_positions": new_positions,
        "closed_this_cycle": closed,
        "marked_to_market": marked,
    }


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def get_performance_metrics(db_path=DB_PATH):
    """
    Compute paper trading performance metrics like your friend's bot:
    win rate, Sharpe ratio, max drawdown, avg win, avg loss.
    """
    with get_db(db_path) as conn:
        # Win rate from closed positions
        wins = conn.execute("""
            SELECT COUNT(*) as n FROM paper_positions
            WHERE status = 'closed' AND realized_pnl > 0
        """).fetchone()["n"]
        losses = conn.execute("""
            SELECT COUNT(*) as n FROM paper_positions
            WHERE status = 'closed' AND realized_pnl <= 0
        """).fetchone()["n"]
        total_closed = wins + losses
        win_rate = (wins / total_closed) if total_closed > 0 else 0.0

        # Avg win / loss
        avg_win = conn.execute("""
            SELECT AVG(realized_pnl) as avg FROM paper_positions
            WHERE status = 'closed' AND realized_pnl > 0
        """).fetchone()["avg"] or 0.0
        avg_loss = conn.execute("""
            SELECT AVG(realized_pnl) as avg FROM paper_positions
            WHERE status = 'closed' AND realized_pnl <= 0
        """).fetchone()["avg"] or 0.0

        # Account value history for Sharpe and drawdown
        history = conn.execute("""
            SELECT cycle, total_value FROM paper_account ORDER BY cycle
        """).fetchall()

        if len(history) < 2:
            sharpe = 0.0
            max_dd = 0.0
            returns = []
        else:
            values = [h["total_value"] for h in history]
            returns = []
            for i in range(1, len(values)):
                if values[i - 1] > 0:
                    returns.append((values[i] - values[i - 1]) / values[i - 1])

            if returns:
                mean_r = sum(returns) / len(returns)
                var = sum((r - mean_r) ** 2 for r in returns) / max(1, len(returns) - 1)
                std_r = math.sqrt(var)
                # Annualize assuming ~1 cycle per hour, 24/365 crypto markets
                sharpe = (mean_r / std_r * math.sqrt(24 * 365)) if std_r > 0 else 0.0
            else:
                sharpe = 0.0

            # Max drawdown from peak
            peak = values[0]
            max_dd = 0.0
            for v in values:
                if v > peak:
                    peak = v
                dd = (peak - v) / peak if peak > 0 else 0
                if dd > max_dd:
                    max_dd = dd

        latest = conn.execute("""
            SELECT * FROM paper_account ORDER BY cycle DESC LIMIT 1
        """).fetchone()

        return {
            "total_closed": total_closed,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 3),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "sharpe_ratio": round(sharpe, 2),
            "max_drawdown": round(max_dd, 3),
            "cycles_run": len(history),
            "current_value": round(latest["total_value"], 2) if latest else STARTING_BANKROLL,
            "current_cash": round(latest["cash"], 2) if latest else STARTING_BANKROLL,
            "deployed": round(latest["deployed"], 2) if latest else 0.0,
            "unrealized_pnl": round(latest["unrealized_pnl"], 2) if latest else 0.0,
            "realized_pnl": round(latest["realized_pnl"], 2) if latest else 0.0,
            "pnl_vs_start": round((latest["total_value"] if latest else STARTING_BANKROLL) - STARTING_BANKROLL, 2),
            "open_positions": latest["open_positions"] if latest else 0,
        }


def get_account_history(db_path=DB_PATH):
    """Get time series of account value for charting."""
    with get_db(db_path) as conn:
        rows = conn.execute("""
            SELECT timestamp, cycle, cash, deployed, unrealized_pnl,
                   realized_pnl, total_value, open_positions
            FROM paper_account ORDER BY cycle
        """).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def reset_paper_account(db_path=DB_PATH):
    """Wipe all paper trading data (careful!)."""
    with get_db(db_path) as conn:
        conn.execute("DELETE FROM paper_positions")
        conn.execute("DELETE FROM paper_account")
    print("Paper account reset. Cash = ${:,.2f}".format(STARTING_BANKROLL))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_status(db_path=DB_PATH):
    """Print account status in a format similar to your friend's bot."""
    metrics = get_performance_metrics(db_path)
    positions = get_open_positions(db_path)

    print("=" * 70)
    print("  PAPER TRADING STATUS")
    print("=" * 70)
    print()
    print("  Account value:    ${:,.2f}  ({:+.2f} vs ${:,.0f} start)".format(
        metrics["current_value"],
        metrics["pnl_vs_start"],
        STARTING_BANKROLL,
    ))
    print("  Cash:             ${:,.2f}".format(metrics["current_cash"]))
    print("  Deployed:         ${:,.2f}  ({} open positions)".format(
        metrics["deployed"], metrics["open_positions"]))
    print("  Unrealized P&L:   ${:+,.2f}".format(metrics["unrealized_pnl"]))
    print("  Realized P&L:     ${:+,.2f}".format(metrics["realized_pnl"]))
    print()
    print("  Win rate:         {:.0f}%  ({} W / {} L)".format(
        metrics["win_rate"] * 100, metrics["wins"], metrics["losses"]))
    print("  Avg win:          ${:+.2f}".format(metrics["avg_win"]))
    print("  Avg loss:         ${:+.2f}".format(metrics["avg_loss"]))
    print("  Sharpe ratio:     {:.2f}".format(metrics["sharpe_ratio"]))
    print("  Max drawdown:     {:.1%}".format(metrics["max_drawdown"]))
    print("  Cycles run:       {}".format(metrics["cycles_run"]))
    print()

    if positions:
        print("  OPEN POSITIONS ({})".format(len(positions)))
        print("  " + "-" * 66)
        for p in positions[:15]:
            print("  [{}] {} @ {:.3f} -> {:.3f}  P&L: ${:+.2f}  ({})".format(
                p["side"],
                p["question"][:42],
                p["entry_price"],
                p["current_price"] or p["entry_price"],
                p["unrealized_pnl"] or 0,
                p["signal_source"],
            ))
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper trading engine")
    parser.add_argument("--status", action="store_true", help="Show account status")
    parser.add_argument("--reset", action="store_true", help="Reset paper account")
    parser.add_argument("--history", action="store_true", help="Show account history")
    args = parser.parse_args()

    if args.reset:
        confirm = input("Reset paper account? This wipes all positions. [yes/NO]: ")
        if confirm.strip().lower() == "yes":
            reset_paper_account()
    elif args.history:
        history = get_account_history()
        print("Cycle  Timestamp              Cash      Deployed  Unrealized  Realized  Total")
        for h in history[-30:]:
            print("{:5}  {}  ${:8.2f}  ${:8.2f}  ${:+9.2f}  ${:+8.2f}  ${:9.2f}".format(
                h["cycle"], h["timestamp"][:19],
                h["cash"], h["deployed"], h["unrealized_pnl"],
                h["realized_pnl"], h["total_value"],
            ))
    else:
        print_status()
