#!/usr/bin/env python3
"""
Status check — verifies all API connections and prints live sample data.

Run this to demonstrate the system works end-to-end without needing
any authentication (Kalshi is optional).

Usage:
    python3 status_check.py
"""

import os
import sys
import time
import json


def check(name, fn):
    """Run a check and print PASS/FAIL."""
    print("  [{}] ".format(name), end="", flush=True)
    try:
        result = fn()
        if result is False:
            print("FAIL")
            return False
        if result is True or result is None:
            print("OK")
        else:
            print("OK — {}".format(result))
        return True
    except Exception as e:
        print("FAIL: {}".format(e))
        return False


def main():
    print("=" * 70)
    print("  CRYPTO PREDICTION MARKET PRICER — STATUS CHECK")
    print("=" * 70)
    print()

    # --- 1. Dependencies ---
    print("[1/6] Python dependencies")
    deps_ok = True
    deps_ok &= check("requests", lambda: __import__("requests").__version__)
    deps_ok &= check("cryptography", lambda: __import__("cryptography").__version__)
    print()

    # --- 2. Polymarket Gamma ---
    print("[2/6] Polymarket Gamma API (public, no auth)")
    import requests

    r = requests.get(
        "https://gamma-api.polymarket.com/events",
        params={"active": "true", "closed": "false", "tag_slug": "crypto", "limit": 5},
        timeout=15,
    )
    data = r.json()
    check("HTTP 200", lambda: r.status_code == 200)
    check("events returned", lambda: "{} events".format(len(data)) if data else False)

    # Count markets with valid prices + CLOB token IDs
    total_markets = 0
    with_tokens = 0
    for ev in data:
        for m in ev.get("markets", []):
            total_markets += 1
            clob_ids = m.get("clobTokenIds", [])
            if isinstance(clob_ids, str):
                try:
                    clob_ids = json.loads(clob_ids)
                except Exception:
                    clob_ids = []
            if clob_ids:
                with_tokens += 1

    check("markets discovered", lambda: "{} total, {} with CLOB token IDs".format(total_markets, with_tokens))
    print()

    # --- 3. Polymarket CLOB ---
    print("[3/6] Polymarket CLOB API (public, no auth)")

    # Try up to 10 live tokens until we find one with an active order book
    # (many Polymarket markets have empty books — long-dated, illiquid, etc.)
    candidate_tokens = []
    for ev in data:
        for m in ev.get("markets", []):
            clob_ids = m.get("clobTokenIds", [])
            if isinstance(clob_ids, str):
                try:
                    clob_ids = json.loads(clob_ids)
                except Exception:
                    clob_ids = []
            if clob_ids and float(m.get("liquidity", 0) or 0) > 0:
                candidate_tokens.append({
                    "token_id": clob_ids[0],
                    "question": m.get("question", "?")[:60],
                    "liquidity": float(m.get("liquidity", 0) or 0),
                })

    # Prefer highest-liquidity markets
    candidate_tokens.sort(key=lambda x: x["liquidity"], reverse=True)

    found_live = False
    for candidate in candidate_tokens[:10]:
        r = requests.get(
            "https://clob.polymarket.com/book",
            params={"token_id": candidate["token_id"]},
            timeout=10,
        )
        book = r.json()
        bids = book.get("bids", [])
        asks = book.get("asks", [])
        if bids and asks:
            token_id = candidate["token_id"]
            sample_question = candidate["question"]
            print("  Testing with: {} (liq ${:,.0f})".format(sample_question, candidate["liquidity"]))

            def check_midpoint():
                r = requests.get(
                    "https://clob.polymarket.com/midpoint",
                    params={"token_id": token_id},
                    timeout=10,
                )
                data = r.json()
                if "mid" in data:
                    return "mid={}".format(data["mid"])
                return False

            def check_spread():
                r = requests.get(
                    "https://clob.polymarket.com/spread",
                    params={"token_id": token_id},
                    timeout=10,
                )
                data = r.json()
                if "spread" in data:
                    return "spread={}".format(data["spread"])
                return False

            check("midpoint", check_midpoint)
            check("spread", check_spread)
            check("order book depth", lambda: "{} bids, {} asks (top bid {} @ {}, top ask {} @ {})".format(
                len(bids), len(asks),
                bids[0].get("size"), bids[0].get("price"),
                asks[0].get("size"), asks[0].get("price"),
            ))
            found_live = True
            break

    if not found_live:
        print("  [no live order books in sampled markets — expected outside US trading hours]")
    print()

    # --- 4. Deribit ---
    print("[4/6] Deribit API (public, no auth)")

    def check_deribit_instruments():
        r = requests.get(
            "https://www.deribit.com/api/v2/public/get_instruments",
            params={"currency": "BTC", "kind": "option", "expired": "false"},
            timeout=10,
        )
        instruments = r.json().get("result", [])
        return "{} BTC options".format(len(instruments))

    def check_deribit_perpetual():
        now_ms = int(time.time() * 1000)
        start_ms = now_ms - (30 * 86400 * 1000)
        r = requests.get(
            "https://www.deribit.com/api/v2/public/get_tradingview_chart_data",
            params={
                "instrument_name": "BTC-PERPETUAL",
                "start_timestamp": start_ms,
                "end_timestamp": now_ms,
                "resolution": "1D",
            },
            timeout=10,
        )
        closes = r.json().get("result", {}).get("close", [])
        return "{} daily candles (for realized vol)".format(len(closes))

    check("option instruments", check_deribit_instruments)
    check("perpetual history", check_deribit_perpetual)
    print()

    # --- 5. Kalshi (optional) ---
    print("[5/6] Kalshi API (optional — RSA-PSS auth)")

    kalshi_key = os.environ.get("KALSHI_API_KEY")
    kalshi_pk = os.environ.get("KALSHI_PRIVATE_KEY_PATH")

    if not kalshi_key or not kalshi_pk:
        print("  [skipped — KALSHI_API_KEY / KALSHI_PRIVATE_KEY_PATH not set]")
    else:
        try:
            sys.path.insert(0, os.path.dirname(__file__))
            from kalshi_client import KalshiClient

            client = KalshiClient()
            check("authentication", lambda: client.is_authenticated)

            def check_kalshi_markets():
                data = client._request(
                    "GET", "/markets",
                    params={"limit": 5, "status": "open", "series_ticker": "KXBTC"},
                )
                mkts = data.get("markets", [])
                priced = [m for m in mkts if m.get("yes_ask") is not None]
                return "{} KXBTC markets, {} with live prices".format(len(mkts), len(priced))

            check("crypto markets", check_kalshi_markets)
        except Exception as e:
            print("  [error loading kalshi_client: {}]".format(e))
    print()

    # --- 6. Live signal demo ---
    print("[6/6] Live signal — Deribit IV for BTC $150k target")
    try:
        sys.path.insert(0, os.path.dirname(__file__))
        from deribit_vol import get_vol_surface_fast, interpolate_vol, compute_realized_vol, compute_vrp, compute_skew

        surface = get_vol_surface_fast("BTC")
        if surface:
            spot = surface.underlying_price
            atm_iv = interpolate_vol(surface, spot, 30)
            rv = compute_realized_vol("BTC", days=30)

            print("  Spot:         ${:,.0f}".format(spot))
            if atm_iv:
                print("  30d ATM IV:   {:.1f}%".format(atm_iv * 100))
            if rv:
                print("  30d Realized: {:.1f}%".format(rv * 100))
            if atm_iv and rv:
                vrp, conf = compute_vrp(atm_iv, rv)
                print("  VRP:          {:+.1f}pp (confidence multiplier: {:.2f}x)".format(vrp * 100, conf))

            skew = compute_skew(surface, spot, 30)
            if skew is not None:
                print("  Put/Call Skew: {:+.1f}pp".format(skew * 100))
        else:
            print("  [failed to build surface]")
    except Exception as e:
        print("  [error: {}]".format(e))

    print()
    print("=" * 70)
    print("  Status check complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
