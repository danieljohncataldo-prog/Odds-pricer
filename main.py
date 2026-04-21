#!/usr/bin/env python3
"""
Crypto Prediction Market Fair Value Pricer v2

Signal hierarchy:
  1. Deribit implied vol — options market probability for price-target markets
  2. Structural arbitrage — tier constraint violations (monotonicity, sum)
  3. Cross-platform consensus — same question on multiple venues
  4. Spread-adjusted midpoint — fallback (circular, no real edge)

Usage:
    python3 main.py                     # full run with all signals
    python3 main.py --fast              # skip Deribit (faster, less accurate)
    python3 main.py --json              # machine-readable output
    python3 main.py --arb-only          # only show structural arbitrage
"""

import argparse
import json
import sys
import time

from config import DEFAULT_BANKROLL, MIN_EDGE_THRESHOLD
from data_pipeline import fetch_all_crypto_markets
from structural_arb import find_structural_arbitrage, format_structural_report
from recommender import generate_recommendations, format_recommendations
from persistence import log_recommendations_batch, log_market_snapshots_batch
from kalshi_client import get_kalshi_client


def parse_args():
    parser = argparse.ArgumentParser(description="Crypto prediction market pricer v2")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL)
    parser.add_argument("--min-edge", type=float, default=MIN_EDGE_THRESHOLD)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Skip Deribit vol (faster)")
    parser.add_argument("--arb-only", action="store_true", help="Only show structural arb scan")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--paper", action="store_true",
                        help="Execute paper trades on top recommendations and track P&L")
    parser.add_argument("--paper-status", action="store_true",
                        help="Show paper trading status and exit")
    parser.add_argument("--max-new-positions", type=int, default=5,
                        help="Max new paper positions per cycle (default 5)")
    return parser.parse_args()


def main():
    args = parse_args()

    import config
    config.MIN_EDGE_THRESHOLD = args.min_edge

    # --- Paper status short-circuit ---
    if args.paper_status:
        from paper_trader import print_status
        print_status()
        return

    # --- Step 1: Fetch markets ---
    print("Fetching markets...", file=sys.stderr)
    markets = fetch_all_crypto_markets(limit_per_source=args.limit)

    kalshi = get_kalshi_client()
    if kalshi.is_authenticated:
        kalshi_markets = kalshi.get_crypto_markets(limit=args.limit)
        print("  Kalshi (auth): {} markets".format(len(kalshi_markets)), file=sys.stderr)
        markets.extend(kalshi_markets)

    print("  Total: {} markets".format(len(markets)), file=sys.stderr)
    if not markets:
        print("No markets found.", file=sys.stderr)
        sys.exit(1)

    # --- Step 2: Structural arbitrage scan ---
    print("Scanning for structural arbitrage...", file=sys.stderr)
    violations, tier_groups = find_structural_arbitrage(markets)
    print("  {} tier groups, {} violations".format(len(tier_groups), len(violations)), file=sys.stderr)

    if args.arb_only:
        print(format_structural_report(violations, tier_groups))
        return

    # --- Step 3: Deribit implied vol ---
    deribit_cache = {}
    if not args.fast:
        print("Fetching Deribit implied vol...", file=sys.stderr)
        try:
            from barrier_pricer import parse_price_question, ASSET_MAP
            from deribit_vol import price_with_deribit, DERIBIT_CURRENCIES

            # Find which markets are priceable
            for m in markets:
                parsed = parse_price_question(m.question)
                if parsed is None:
                    continue
                if parsed.coingecko_id not in DERIBIT_CURRENCIES:
                    continue

                expiry_str = None
                if parsed.expiry_date:
                    expiry_str = parsed.expiry_date.strftime("%Y-%m-%d")
                elif m.end_date:
                    expiry_str = m.end_date

                if not expiry_str:
                    continue

                result = price_with_deribit(
                    parsed.coingecko_id,
                    parsed.barrier,
                    parsed.direction,
                    expiry_str,
                    m.yes_price,
                )
                if result:
                    deribit_cache[m.market_id] = result
                    vrp_str = ""
                    if result.vrp is not None:
                        vrp_str = " VRP={:+.0f}pp".format(result.vrp * 100)
                    skew_str = ""
                    if result.skew is not None:
                        skew_str = " skew={:+.0f}pp".format(result.skew * 100)
                    print("  {} {} ${:,.0f}: IV={:.0f}% model={:.1f}% mkt={:.1f}% edge={:+.1f}%{}{}".format(
                        result.asset.upper(), result.direction,
                        result.barrier, result.implied_vol * 100,
                        result.probability * 100, m.yes_price * 100,
                        (result.probability - m.yes_price) * 100,
                        vrp_str, skew_str,
                    ), file=sys.stderr)

            print("  Deribit priced {} markets".format(len(deribit_cache)), file=sys.stderr)
        except Exception as e:
            print("  Deribit failed: {}".format(e), file=sys.stderr)

    # --- Step 4: Generate recommendations ---
    print("Generating recommendations...", file=sys.stderr)
    recs = generate_recommendations(
        markets,
        bankroll=args.bankroll,
        deribit_cache=deribit_cache,
        structural_cache=violations,
    )

    # --- Step 5: Log ---
    if not args.no_log:
        log_market_snapshots_batch(markets)
        if recs:
            log_recommendations_batch(recs, barrier_cache=deribit_cache)
            print("  Logged {} recs".format(len(recs)), file=sys.stderr)

    # --- Step 5b: Paper trading cycle ---
    if args.paper:
        from paper_trader import run_cycle, print_status
        print("Running paper trading cycle...", file=sys.stderr)
        result = run_cycle(
            recs, markets,
            max_new_positions=args.max_new_positions,
            min_confidence=0.3,
        )
        print("  Cycle #{}: cash=${:,.2f} deployed=${:,.2f} unrealized=${:+,.2f} total=${:,.2f}".format(
            result["cycle"], result["cash"], result["deployed"],
            result["unrealized_pnl"], result["total_value"],
        ), file=sys.stderr)
        if result["new_positions"]:
            print("  Entered {} new positions:".format(len(result["new_positions"])), file=sys.stderr)
            for p in result["new_positions"]:
                print("    [{}] {} @ {:.3f} bet=${:.2f} [{}]".format(
                    p["side"], p["question"][:50], p["price"],
                    p["bet"], p["signal_source"],
                ), file=sys.stderr)
        if result["closed_this_cycle"] > 0:
            print("  Closed {} positions".format(result["closed_this_cycle"]), file=sys.stderr)
        print("", file=sys.stderr)
        print_status()
        return

    # --- Step 6: Output ---
    print("", file=sys.stderr)
    if args.json:
        output = []
        for rec in recs:
            d = {
                "rank": rec.rank,
                "source": rec.market.source,
                "question": rec.market.question,
                "side": rec.side,
                "market_price": round(rec.market_price, 4),
                "fair_value": round(rec.fair_value, 4),
                "edge": round(rec.edge, 4),
                "ev_per_dollar": round(rec.expected_value, 4),
                "bet_amount": rec.bet_amount,
                "confidence": round(rec.confidence, 3),
                "reasoning": rec.reasoning,
                "group": getattr(rec, 'group', ''),
                "slug": rec.market.slug,
            }
            dp = deribit_cache.get(rec.market.market_id)
            if dp:
                d["deribit"] = {
                    "implied_vol": round(dp.implied_vol, 3),
                    "model_prob": round(dp.probability, 4),
                    "spot": dp.spot_price,
                    "barrier": dp.barrier,
                    "vrp": round(dp.vrp, 4) if dp.vrp is not None else None,
                    "vrp_confidence": round(dp.vrp_confidence, 3) if dp.vrp_confidence is not None else None,
                    "skew": round(dp.skew, 4) if dp.skew is not None else None,
                }
            output.append(d)
        print(json.dumps(output, indent=2))
    else:
        # Print structural arb first if violations exist
        if violations:
            print(format_structural_report(violations, tier_groups))
            print("")

        print(format_recommendations(recs, bankroll=args.bankroll))


if __name__ == "__main__":
    main()
