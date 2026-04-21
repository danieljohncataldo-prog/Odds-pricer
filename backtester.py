#!/usr/bin/env python3
"""
Backtester for the crypto prediction market pricer.

Fetches resolved Polymarket crypto markets with daily price history,
simulates the fractional Kelly strategy at each entry point, and
tracks P&L to resolution.
"""

import json
import sys
import time
import requests
import math
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

from config import (
    POLYMARKET_GAMMA_API,
    POLYMARKET_CLOB_API,
    KELLY_FRACTION,
    MIN_EDGE_THRESHOLD,
    MAX_POSITION_PCT,
    DEFAULT_BANKROLL,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
)
from persistence import init_db, save_backtest_results


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ResolvedMarket:
    """A resolved market with its daily price history."""
    question: str
    condition_id: str
    token_yes: str
    resolved_yes: float          # 1.0 if YES won, 0.0 if NO won
    history: list                 # list of {"t": unix_ts, "p": float}
    liquidity: float
    total_volume: float
    slug: str


@dataclass
class BacktestTrade:
    """A single simulated trade."""
    question: str
    entry_date: str
    side: str                    # "YES" or "NO"
    entry_price: float
    fair_value: float
    edge: float
    kelly_fraction: float
    bet_amount: float
    outcome: float               # 1.0 if won, 0.0 if lost
    pnl: float                   # profit/loss in dollars
    days_to_resolution: int


@dataclass
class BacktestResult:
    """Aggregate backtest results."""
    trades: list
    total_trades: int
    winning_trades: int
    losing_trades: int
    hit_rate: float
    total_pnl: float
    total_wagered: float
    roi: float
    avg_edge: float
    avg_pnl_per_trade: float
    max_drawdown: float
    equity_curve: list           # list of (date_str, cumulative_pnl)
    edge_vs_outcome: list        # list of (edge, pnl) for scatter plot
    pnl_by_market: dict          # market question -> total pnl


# ---------------------------------------------------------------------------
# Fetch resolved markets
# ---------------------------------------------------------------------------

def _get_retry(url, params=None):
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
    return {}


def fetch_resolved_crypto_markets(limit=50):
    """Fetch resolved crypto markets with sufficient price history."""
    markets = []
    offset = 0

    print("Fetching resolved crypto markets...", file=sys.stderr)
    while len(markets) < limit:
        params = {
            "closed": "true",
            "tag_slug": "crypto",
            "limit": 50,
            "offset": offset,
        }
        try:
            data = _get_retry("{}/events".format(POLYMARKET_GAMMA_API), params=params)
        except Exception as e:
            print("  Error fetching events: {}".format(e), file=sys.stderr)
            break

        if not data:
            break

        for event in data:
            for mkt in event.get("markets", []):
                raw_ids = mkt.get("clobTokenIds", "[]")
                if isinstance(raw_ids, str):
                    try:
                        ids = json.loads(raw_ids)
                    except json.JSONDecodeError:
                        continue
                else:
                    ids = raw_ids or []

                if not ids:
                    continue

                token_yes = ids[0]

                # Get resolution outcome
                outcome_raw = mkt.get("outcomePrices", "[]")
                if isinstance(outcome_raw, str):
                    try:
                        outcome_parsed = json.loads(outcome_raw)
                    except json.JSONDecodeError:
                        continue
                else:
                    outcome_parsed = outcome_raw or []

                if not outcome_parsed:
                    continue
                resolved_yes = float(outcome_parsed[0])

                # Only include cleanly resolved markets (YES=1 or YES=0)
                if resolved_yes not in (0.0, 1.0):
                    continue

                # Fetch price history
                try:
                    hist_data = _get_retry(
                        "{}/prices-history".format(POLYMARKET_CLOB_API),
                        params={"market": token_yes, "interval": "max", "fidelity": 1440},
                    )
                except Exception:
                    continue

                history = hist_data.get("history", [])
                if len(history) < 5:
                    continue

                rm = ResolvedMarket(
                    question=mkt.get("question", event.get("title", "")),
                    condition_id=mkt.get("conditionId", ""),
                    token_yes=token_yes,
                    resolved_yes=resolved_yes,
                    history=history,
                    liquidity=float(mkt.get("liquidity", 0) or 0),
                    total_volume=float(mkt.get("volumeClob", 0) or mkt.get("volume", 0) or 0),
                    slug=mkt.get("slug", ""),
                )
                markets.append(rm)
                print("  [{}/{}] {} ({} days)".format(
                    len(markets), limit,
                    rm.question[:50],
                    len(history),
                ), file=sys.stderr)

                if len(markets) >= limit:
                    break

            if len(markets) >= limit:
                break

        offset += 50
        if len(data) < 50:
            break

    print("  Fetched {} resolved markets with history\n".format(len(markets)), file=sys.stderr)
    return markets


# ---------------------------------------------------------------------------
# Simulate strategy
# ---------------------------------------------------------------------------

def _simple_fair_value(prices, idx, window=5):
    """
    Simple fair value: moving average of recent prices.
    This simulates what our estimator does with spread-adjusted midpoint.
    We use a lagged moving average to avoid lookahead bias.
    """
    start = max(0, idx - window)
    end = idx  # exclude current price (no lookahead)
    if start == end:
        return None

    vals = [prices[i]["p"] for i in range(start, end)]
    return sum(vals) / len(vals)


def _kelly_size(fair_value, market_price, side, bankroll, fraction, max_pos):
    """Calculate fractional Kelly bet size."""
    if side == "YES":
        p = fair_value
        price = market_price
    else:
        p = 1.0 - fair_value
        price = 1.0 - market_price

    if price <= 0 or price >= 1:
        return 0.0, 0.0

    odds = 1.0 / price
    b = odds - 1.0
    q = 1.0 - p

    f_star = (b * p - q) / b
    sized = f_star * fraction

    if sized <= 0:
        return 0.0, 0.0

    capped = min(sized, max_pos)
    return capped, capped * bankroll


def simulate_strategy(
    markets,
    bankroll=DEFAULT_BANKROLL,
    kelly_frac=KELLY_FRACTION,
    min_edge=MIN_EDGE_THRESHOLD,
    max_pos=MAX_POSITION_PCT,
    entry_points_per_market=3,
):
    """
    Simulate the strategy on resolved markets.

    For each market, we enter at multiple points during its lifetime
    (25%, 50%, 75% of the way through) and evaluate whether our
    fair value estimate would have led to a profitable trade.
    """
    all_trades = []

    for rm in markets:
        n = len(rm.history)
        # Entry at 25%, 50%, 75% of market lifetime
        entry_indices = [
            int(n * 0.25),
            int(n * 0.50),
            int(n * 0.75),
        ][:entry_points_per_market]

        for idx in entry_indices:
            if idx < 2 or idx >= n:
                continue

            current_price = rm.history[idx]["p"]
            ts = rm.history[idx]["t"]
            entry_date = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")

            # Skip extreme prices
            if current_price <= 0.02 or current_price >= 0.98:
                continue

            # Get fair value estimate (moving average of prior prices)
            fair_val = _simple_fair_value(rm.history, idx, window=5)
            if fair_val is None:
                continue

            # Determine side and edge
            edge_yes = fair_val - current_price
            edge_no = (1.0 - fair_val) - (1.0 - current_price)

            if abs(edge_yes) > abs(edge_no) and edge_yes > min_edge:
                side = "YES"
                edge = edge_yes
            elif edge_no > min_edge:
                side = "NO"
                edge = edge_no
            else:
                continue  # no actionable edge

            # Kelly sizing
            kelly_f, bet_amt = _kelly_size(
                fair_val, current_price, side,
                bankroll, kelly_frac, max_pos,
            )
            if bet_amt <= 0:
                continue

            # Determine outcome
            if side == "YES":
                won = rm.resolved_yes == 1.0
                payout = bet_amt / current_price if won else 0.0
            else:
                won = rm.resolved_yes == 0.0
                payout = bet_amt / (1.0 - current_price) if won else 0.0

            pnl = payout - bet_amt

            days_left = n - idx

            trade = BacktestTrade(
                question=rm.question,
                entry_date=entry_date,
                side=side,
                entry_price=current_price if side == "YES" else 1.0 - current_price,
                fair_value=fair_val if side == "YES" else 1.0 - fair_val,
                edge=edge,
                kelly_fraction=kelly_f,
                bet_amount=round(bet_amt, 2),
                outcome=1.0 if won else 0.0,
                pnl=round(pnl, 2),
                days_to_resolution=days_left,
            )
            all_trades.append(trade)

    return all_trades


# ---------------------------------------------------------------------------
# Aggregate results
# ---------------------------------------------------------------------------

def compute_backtest_results(trades, bankroll=DEFAULT_BANKROLL):
    """Compute aggregate statistics from backtest trades."""
    if not trades:
        return BacktestResult(
            trades=[], total_trades=0, winning_trades=0, losing_trades=0,
            hit_rate=0, total_pnl=0, total_wagered=0, roi=0,
            avg_edge=0, avg_pnl_per_trade=0, max_drawdown=0,
            equity_curve=[], edge_vs_outcome=[], pnl_by_market={},
        )

    # Sort by entry date for equity curve
    trades_sorted = sorted(trades, key=lambda t: t.entry_date)

    winners = [t for t in trades_sorted if t.pnl > 0]
    losers = [t for t in trades_sorted if t.pnl <= 0]
    total_pnl = sum(t.pnl for t in trades_sorted)
    total_wagered = sum(t.bet_amount for t in trades_sorted)

    # Equity curve
    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0
    equity_curve = [(trades_sorted[0].entry_date, 0.0)]

    for t in trades_sorted:
        cumulative += t.pnl
        equity_curve.append((t.entry_date, cumulative))
        if cumulative > peak:
            peak = cumulative
        dd = peak - cumulative
        if dd > max_dd:
            max_dd = dd

    # Edge vs outcome scatter
    edge_vs_outcome = [(t.edge, t.pnl) for t in trades_sorted]

    # PnL by market
    pnl_by_market = {}
    for t in trades_sorted:
        q = t.question[:60]
        pnl_by_market[q] = pnl_by_market.get(q, 0) + t.pnl

    return BacktestResult(
        trades=trades_sorted,
        total_trades=len(trades_sorted),
        winning_trades=len(winners),
        losing_trades=len(losers),
        hit_rate=len(winners) / len(trades_sorted),
        total_pnl=round(total_pnl, 2),
        total_wagered=round(total_wagered, 2),
        roi=round(total_pnl / total_wagered, 4) if total_wagered > 0 else 0,
        avg_edge=sum(t.edge for t in trades_sorted) / len(trades_sorted),
        avg_pnl_per_trade=round(total_pnl / len(trades_sorted), 2),
        max_drawdown=round(max_dd, 2),
        equity_curve=equity_curve,
        edge_vs_outcome=edge_vs_outcome,
        pnl_by_market=pnl_by_market,
    )


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def generate_charts(result, output_dir="."):
    """Generate backtest visualization charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Crypto Prediction Market Backtest — Fractional Kelly Strategy",
        fontsize=16, fontweight="bold", y=0.98,
    )

    # --- 1. Equity Curve (top left) ---
    ax1 = axes[0][0]
    dates = [e[0] for e in result.equity_curve]
    pnls = [e[1] for e in result.equity_curve]
    ax1.fill_between(range(len(pnls)), pnls, alpha=0.3,
                     color="green" if pnls[-1] > 0 else "red")
    ax1.plot(range(len(pnls)), pnls, linewidth=2,
             color="darkgreen" if pnls[-1] > 0 else "darkred")
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax1.set_title("Equity Curve (Cumulative P&L)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Trade #")
    ax1.set_ylabel("Cumulative P&L ($)")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))
    ax1.grid(True, alpha=0.3)

    # Annotate final P&L
    ax1.annotate(
        "${:,.0f}".format(pnls[-1]),
        xy=(len(pnls) - 1, pnls[-1]),
        fontsize=12, fontweight="bold",
        color="darkgreen" if pnls[-1] > 0 else "darkred",
    )

    # --- 2. Edge vs P&L Scatter (top right) ---
    ax2 = axes[0][1]
    edges = [e[0] * 100 for e in result.edge_vs_outcome]
    outcomes = [e[1] for e in result.edge_vs_outcome]
    colors = ["green" if o > 0 else "red" for o in outcomes]
    ax2.scatter(edges, outcomes, c=colors, alpha=0.6, s=50, edgecolors="white", linewidth=0.5)
    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax2.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_title("Edge vs Trade P&L", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Estimated Edge (%)")
    ax2.set_ylabel("Trade P&L ($)")
    ax2.grid(True, alpha=0.3)

    # --- 3. Win/Loss Distribution (bottom left) ---
    ax3 = axes[1][0]
    trade_pnls = [t.pnl for t in result.trades]
    n_bins = min(30, max(10, len(trade_pnls) // 3))
    ax3.hist(trade_pnls, bins=n_bins, color="steelblue", edgecolor="white", alpha=0.8)
    ax3.axvline(x=0, color="red", linestyle="--", alpha=0.7, linewidth=1.5)
    avg_pnl = result.avg_pnl_per_trade
    ax3.axvline(x=avg_pnl, color="green", linestyle="--", alpha=0.7, linewidth=1.5,
                label="Avg: ${:.0f}".format(avg_pnl))
    ax3.set_title("P&L Distribution per Trade", fontsize=13, fontweight="bold")
    ax3.set_xlabel("P&L ($)")
    ax3.set_ylabel("Frequency")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # --- 4. Stats Summary Table (bottom right) ---
    ax4 = axes[1][1]
    ax4.axis("off")

    stats = [
        ["Total Trades", str(result.total_trades)],
        ["Winning Trades", "{} ({:.1f}%)".format(result.winning_trades, result.hit_rate * 100)],
        ["Losing Trades", str(result.losing_trades)],
        ["", ""],
        ["Total P&L", "${:,.2f}".format(result.total_pnl)],
        ["Total Wagered", "${:,.2f}".format(result.total_wagered)],
        ["ROI", "{:.1f}%".format(result.roi * 100)],
        ["Avg P&L per Trade", "${:,.2f}".format(result.avg_pnl_per_trade)],
        ["Avg Edge at Entry", "{:.1f}%".format(result.avg_edge * 100)],
        ["Max Drawdown", "${:,.2f}".format(result.max_drawdown)],
        ["", ""],
        ["Kelly Fraction", "{:.0f}%".format(KELLY_FRACTION * 100)],
        ["Min Edge Threshold", "{:.0f}%".format(MIN_EDGE_THRESHOLD * 100)],
        ["Max Position Size", "{:.0f}%".format(MAX_POSITION_PCT * 100)],
    ]

    table = ax4.table(
        cellText=stats,
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
        colWidths=[0.5, 0.4],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)

    # Style header
    for j in range(2):
        table[0, j].set_facecolor("#2c3e50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Color P&L row
    for i, row in enumerate(stats):
        if row[0] == "Total P&L":
            color = "#d4edda" if result.total_pnl >= 0 else "#f8d7da"
            table[i + 1, 0].set_facecolor(color)
            table[i + 1, 1].set_facecolor(color)
        elif row[0] == "ROI":
            color = "#d4edda" if result.roi >= 0 else "#f8d7da"
            table[i + 1, 0].set_facecolor(color)
            table[i + 1, 1].set_facecolor(color)

    ax4.set_title("Backtest Summary", fontsize=13, fontweight="bold", pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    chart_path = "{}/backtest_results.png".format(output_dir)
    plt.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Chart saved to: {}".format(chart_path), file=sys.stderr)
    return chart_path


def print_backtest_report(result):
    """Print a text summary of backtest results."""
    print("=" * 80)
    print("  BACKTEST RESULTS — Fractional Kelly on Resolved Crypto Markets")
    print("=" * 80)
    print()
    print("  Total Trades:      {}".format(result.total_trades))
    print("  Winners:           {} ({:.1f}%)".format(result.winning_trades, result.hit_rate * 100))
    print("  Losers:            {}".format(result.losing_trades))
    print()
    print("  Total Wagered:     ${:,.2f}".format(result.total_wagered))
    print("  Total P&L:         ${:,.2f}".format(result.total_pnl))
    print("  ROI:               {:.1f}%".format(result.roi * 100))
    print("  Avg P&L/Trade:     ${:,.2f}".format(result.avg_pnl_per_trade))
    print("  Avg Edge at Entry: {:.1f}%".format(result.avg_edge * 100))
    print("  Max Drawdown:      ${:,.2f}".format(result.max_drawdown))
    print()
    print("  Top 5 Trades by P&L:")
    print("  " + "-" * 70)
    top_trades = sorted(result.trades, key=lambda t: t.pnl, reverse=True)[:5]
    for t in top_trades:
        won = "WIN" if t.pnl > 0 else "LOSS"
        print("  [{:4s}] {:+8.2f}  {} @ {:.3f} (edge {:.1f}%)  {}".format(
            won, t.pnl, t.side, t.entry_price, t.edge * 100, t.question[:40],
        ))

    print()
    print("  Bottom 5 Trades by P&L:")
    print("  " + "-" * 70)
    bottom_trades = sorted(result.trades, key=lambda t: t.pnl)[:5]
    for t in bottom_trades:
        won = "WIN" if t.pnl > 0 else "LOSS"
        print("  [{:4s}] {:+8.2f}  {} @ {:.3f} (edge {:.1f}%)  {}".format(
            won, t.pnl, t.side, t.entry_price, t.edge * 100, t.question[:40],
        ))

    print()
    print("=" * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Backtest the crypto prediction market pricer")
    parser.add_argument("--markets", type=int, default=30, help="Number of resolved markets to test")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL)
    parser.add_argument("--kelly-fraction", type=float, default=KELLY_FRACTION)
    parser.add_argument("--min-edge", type=float, default=MIN_EDGE_THRESHOLD)
    parser.add_argument("--output-dir", default="/Users/danielcataldo/crypto-odds-pricer")
    args = parser.parse_args()

    import config
    config.KELLY_FRACTION = args.kelly_fraction
    config.MIN_EDGE_THRESHOLD = args.min_edge

    # Fetch resolved markets
    resolved = fetch_resolved_crypto_markets(limit=args.markets)

    if not resolved:
        print("No resolved markets with history found.", file=sys.stderr)
        sys.exit(1)

    # Simulate strategy
    print("Simulating strategy...", file=sys.stderr)
    trades = simulate_strategy(
        resolved,
        bankroll=args.bankroll,
        kelly_frac=args.kelly_fraction,
        min_edge=args.min_edge,
    )

    # Compute results
    result = compute_backtest_results(trades, bankroll=args.bankroll)

    # Output
    print_backtest_report(result)
    if result.total_trades > 0:
        generate_charts(result, output_dir=args.output_dir)

    # Persist to database
    init_db()
    run_id = save_backtest_results(
        result,
        markets_tested=len(resolved),
        params={
            "kelly_fraction": args.kelly_fraction,
            "min_edge": args.min_edge,
            "bankroll": args.bankroll,
            "markets": args.markets,
        },
    )
    print("Backtest saved to database (run_id={}).".format(run_id), file=sys.stderr)
