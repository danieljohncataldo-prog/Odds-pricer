#!/usr/bin/env python3
"""
Scheduled runner with alerts.

Runs the full pricer pipeline on a schedule, logs results to SQLite,
and alerts via terminal notification + optional webhook when new
high-edge trades are detected.

Usage:
    python3 scheduler.py                     # run once
    python3 scheduler.py --interval 30       # run every 30 minutes
    python3 scheduler.py --webhook URL       # POST alerts to webhook
    python3 scheduler.py --alert-edge 0.05   # alert on 5%+ edge
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from config import DEFAULT_BANKROLL, MIN_EDGE_THRESHOLD
from data_pipeline import fetch_all_crypto_markets
from barrier_pricer import price_all_barrier_markets, prefetch_spot_prices, parse_price_question, ASSET_MAP
from estimator import estimate_all
from recommender import generate_recommendations, format_recommendations
from persistence import (
    log_recommendations_batch,
    log_market_snapshots_batch,
    get_recommendation_history,
    get_total_exposure,
    get_performance_summary,
)
from kalshi_client import get_kalshi_client


def run_pipeline(bankroll=DEFAULT_BANKROLL, limit=50):
    """Run the full pipeline once and return recommendations."""
    timestamp = datetime.now(timezone.utc).isoformat()
    print("\n[{}] Starting pipeline run...".format(timestamp), file=sys.stderr)

    # --- Fetch markets ---
    print("  Fetching markets...", file=sys.stderr)
    markets = fetch_all_crypto_markets(limit_per_source=limit)

    # Also try Kalshi authenticated
    kalshi = get_kalshi_client()
    if kalshi.is_authenticated:
        kalshi_markets = kalshi.get_crypto_markets(limit=limit)
        print("  Kalshi (auth): {} markets".format(len(kalshi_markets)), file=sys.stderr)
        markets.extend(kalshi_markets)
    else:
        print("  Kalshi: no auth credentials (set KALSHI_API_KEY + KALSHI_PRIVATE_KEY_PATH)", file=sys.stderr)

    if not markets:
        print("  No markets found.", file=sys.stderr)
        return []

    # --- Log market snapshots ---
    log_market_snapshots_batch(markets)

    # --- Barrier pricing ---
    print("  Running barrier option pricer...", file=sys.stderr)
    # Prefetch spot prices in batch to avoid rate limits
    asset_ids = set()
    for m in markets:
        parsed = parse_price_question(m.question)
        if parsed:
            asset_ids.add(parsed.coingecko_id)
    if asset_ids:
        prefetch_spot_prices(list(asset_ids))
        # Small delay to respect rate limits before vol fetches
        time.sleep(1)

    barrier_cache = price_all_barrier_markets(markets)
    barrier_count = len(barrier_cache)
    print("  Barrier model priced {} markets".format(barrier_count), file=sys.stderr)

    # --- Generate recommendations ---
    print("  Generating recommendations...", file=sys.stderr)
    recs = generate_recommendations(markets, bankroll=bankroll)

    # --- Log recommendations ---
    if recs:
        log_recommendations_batch(recs, barrier_cache=barrier_cache)
        print("  Logged {} recommendations to database".format(len(recs)), file=sys.stderr)

    return recs, barrier_cache


# ---------------------------------------------------------------------------
# Alerting
# ---------------------------------------------------------------------------

def send_alert(recs, alert_edge=0.05, webhook_url=None):
    """Alert on high-edge trades via terminal notification and optional webhook."""
    high_edge = [r for r in recs if abs(r.edge) >= alert_edge]
    if not high_edge:
        return

    # Terminal notification (macOS)
    for rec in high_edge[:3]:  # top 3 alerts
        title = "Crypto Pricer Alert"
        msg = "{} {} @ {:.1f}% (edge {:+.1f}%, ${:,.0f})".format(
            rec.side, rec.market.question[:50],
            rec.market_price * 100, rec.edge * 100, rec.bet_amount,
        )
        try:
            subprocess.run([
                "osascript", "-e",
                'display notification "{}" with title "{}"'.format(msg, title),
            ], capture_output=True, timeout=5)
        except Exception:
            pass

        print("  ALERT: {}".format(msg), file=sys.stderr)

    # Webhook (Slack, Discord, etc.)
    if webhook_url:
        payload = {
            "text": "Crypto Pricer: {} high-edge trades detected".format(len(high_edge)),
            "trades": [],
        }
        for rec in high_edge:
            payload["trades"].append({
                "question": rec.market.question,
                "side": rec.side,
                "edge": "{:+.1f}%".format(rec.edge * 100),
                "bet_amount": "${:,.0f}".format(rec.bet_amount),
                "confidence": "{:.0f}%".format(rec.confidence * 100),
            })

        try:
            import requests
            requests.post(webhook_url, json=payload, timeout=10)
        except Exception as e:
            print("  Webhook failed: {}".format(e), file=sys.stderr)


# ---------------------------------------------------------------------------
# Status report
# ---------------------------------------------------------------------------

def print_status():
    """Print current portfolio and performance status."""
    summary = get_performance_summary()
    exposure = get_total_exposure()

    print("\n  --- Portfolio Status ---", file=sys.stderr)
    print("  Total recommendations: {}".format(summary.get("total_recs", 0)), file=sys.stderr)
    print("  Resolved: {}".format(summary.get("resolved", 0)), file=sys.stderr)
    if summary.get("resolved"):
        print("  Winners: {}".format(summary.get("winners", 0)), file=sys.stderr)
        pnl = summary.get("total_pnl", 0) or 0
        print("  Total P&L: ${:,.2f}".format(pnl), file=sys.stderr)
    print("  Current exposure: ${:,.2f}".format(exposure), file=sys.stderr)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Scheduled crypto pricer runner")
    parser.add_argument("--interval", type=int, default=0,
                        help="Run interval in minutes (0 = run once)")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--alert-edge", type=float, default=0.05,
                        help="Min edge to trigger alert (default: 5%%)")
    parser.add_argument("--webhook", type=str, default=None,
                        help="Webhook URL for alerts (Slack, Discord, etc.)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true",
                        help="Only output alerts and JSON, no full report")
    args = parser.parse_args()

    run_count = 0
    while True:
        run_count += 1
        try:
            recs, barrier_cache = run_pipeline(
                bankroll=args.bankroll,
                limit=args.limit,
            )

            # Output
            if args.json:
                output = []
                for rec in recs:
                    output.append({
                        "rank": rec.rank,
                        "source": rec.market.source,
                        "question": rec.market.question,
                        "side": rec.side,
                        "market_price": round(rec.market_price, 4),
                        "fair_value": round(rec.fair_value, 4),
                        "edge": round(rec.edge, 4),
                        "bet_amount": rec.bet_amount,
                        "confidence": round(rec.confidence, 3),
                        "group": getattr(rec, 'group', ''),
                        "reasoning": rec.reasoning,
                    })
                print(json.dumps(output, indent=2))
            elif not args.quiet:
                print(format_recommendations(recs, bankroll=args.bankroll))

            # Alerts
            send_alert(recs, alert_edge=args.alert_edge, webhook_url=args.webhook)

            # Status
            print_status()

        except Exception as e:
            print("\n  ERROR in pipeline run: {}".format(e), file=sys.stderr)
            import traceback
            traceback.print_exc(file=sys.stderr)

        if args.interval <= 0:
            break

        next_run = datetime.now(timezone.utc).isoformat()
        print("\n  Next run in {} minutes... (Ctrl+C to stop)".format(args.interval), file=sys.stderr)
        try:
            time.sleep(args.interval * 60)
        except KeyboardInterrupt:
            print("\n  Stopped.", file=sys.stderr)
            break


if __name__ == "__main__":
    main()
