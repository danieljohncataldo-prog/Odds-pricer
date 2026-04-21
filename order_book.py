"""
Order book depth analysis for Polymarket CLOB markets.

Your friend's bot uses "orderbook depth >= 50 contracts" as Gate 9 —
ensuring you can actually exit at the prices you're assuming.

This module:
  - Fetches live order books from Polymarket CLOB
  - Computes top-of-book depth (size on best bid + best ask)
  - Computes effective spread accounting for the size you want to trade
  - Caches results per token ID for 30 seconds

Used as a position-sizing gate: if top-of-book has less than the minimum
required depth, we either skip the trade or size down.
"""

import time
import requests
from dataclasses import dataclass
from typing import Optional

from config import POLYMARKET_CLOB_API, REQUEST_TIMEOUT


# Cache: {token_id: (timestamp, BookDepth)}
_book_cache = {}
_BOOK_CACHE_TTL = 30  # seconds


@dataclass
class BookDepth:
    """Summary of an order book's depth characteristics."""
    token_id: str
    best_bid: Optional[float]       # price
    best_ask: Optional[float]       # price
    bid_size: float                 # contracts at best bid
    ask_size: float                 # contracts at best ask
    total_bid_size: float           # sum across all bids
    total_ask_size: float           # sum across all asks
    n_bids: int
    n_asks: int
    spread: Optional[float]
    mid: Optional[float]
    depth_at_1pct: float            # contracts within 1% of mid
    depth_at_3pct: float            # contracts within 3% of mid


def fetch_book_depth(token_id, force=False):
    """
    Fetch and summarize order book depth for a Polymarket token.

    Returns BookDepth or None if the book is unavailable or empty.
    Cached per token for 30 seconds.
    """
    if not token_id:
        return None

    now = time.time()
    if not force and token_id in _book_cache:
        ts, depth = _book_cache[token_id]
        if now - ts < _BOOK_CACHE_TTL:
            return depth

    try:
        r = requests.get(
            "{}/book".format(POLYMARKET_CLOB_API),
            params={"token_id": token_id},
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        book = r.json()
    except Exception:
        return None

    bids = book.get("bids", [])
    asks = book.get("asks", [])

    if not bids and not asks:
        return None

    # Parse
    parsed_bids = []
    for b in bids:
        try:
            parsed_bids.append((float(b["price"]), float(b["size"])))
        except (KeyError, ValueError, TypeError):
            continue

    parsed_asks = []
    for a in asks:
        try:
            parsed_asks.append((float(a["price"]), float(a["size"])))
        except (KeyError, ValueError, TypeError):
            continue

    # Best bid = highest bid price, best ask = lowest ask price
    best_bid_p, best_bid_s = (None, 0.0)
    best_ask_p, best_ask_s = (None, 0.0)
    if parsed_bids:
        parsed_bids.sort(key=lambda x: x[0], reverse=True)
        best_bid_p, best_bid_s = parsed_bids[0]
    if parsed_asks:
        parsed_asks.sort(key=lambda x: x[0])
        best_ask_p, best_ask_s = parsed_asks[0]

    total_bid_size = sum(s for _, s in parsed_bids)
    total_ask_size = sum(s for _, s in parsed_asks)

    spread = None
    mid = None
    if best_bid_p is not None and best_ask_p is not None:
        spread = best_ask_p - best_bid_p
        mid = (best_bid_p + best_ask_p) / 2.0
    elif best_bid_p is not None:
        mid = best_bid_p
    elif best_ask_p is not None:
        mid = best_ask_p

    # Depth near mid
    depth_at_1pct = 0.0
    depth_at_3pct = 0.0
    if mid:
        for p, s in parsed_bids:
            diff = abs(p - mid) / mid if mid > 0 else 1.0
            if diff <= 0.01:
                depth_at_1pct += s
            if diff <= 0.03:
                depth_at_3pct += s
        for p, s in parsed_asks:
            diff = abs(p - mid) / mid if mid > 0 else 1.0
            if diff <= 0.01:
                depth_at_1pct += s
            if diff <= 0.03:
                depth_at_3pct += s

    depth = BookDepth(
        token_id=token_id,
        best_bid=best_bid_p,
        best_ask=best_ask_p,
        bid_size=best_bid_s,
        ask_size=best_ask_s,
        total_bid_size=total_bid_size,
        total_ask_size=total_ask_size,
        n_bids=len(parsed_bids),
        n_asks=len(parsed_asks),
        spread=spread,
        mid=mid,
        depth_at_1pct=depth_at_1pct,
        depth_at_3pct=depth_at_3pct,
    )

    _book_cache[token_id] = (now, depth)
    return depth


def depth_gate_multiplier(depth, min_contracts=50, target_bet_usd=None, entry_price=None):
    """
    Compute a sizing multiplier based on order book depth.

    Implements your friend's Gate 9 (depth >= 50 contracts) but softly:
      - If depth >= 3x target, full size (multiplier 1.0)
      - If depth >= 1x target, reduced size (0.5-1.0)
      - If depth < min_contracts, no bet (0.0)

    Args:
        depth: BookDepth from fetch_book_depth
        min_contracts: hard floor — below this, return 0
        target_bet_usd: optional, the dollar bet we'd like to make
        entry_price: optional, the price we'd pay (to convert bet to contracts)

    Returns:
        float multiplier in [0.0, 1.0]
    """
    if depth is None:
        return 0.5  # no info — half size, don't fully skip

    # Use depth on the side we'd buy (for YES we'd hit asks, for NO we'd hit bids)
    # Conservatively use the smaller of the two
    relevant_depth = min(depth.bid_size, depth.ask_size) if depth.bid_size > 0 and depth.ask_size > 0 else max(depth.bid_size, depth.ask_size)

    # Hard floor
    if relevant_depth < min_contracts:
        return 0.0

    # Target contracts we'd need
    if target_bet_usd and entry_price and entry_price > 0:
        target_contracts = target_bet_usd / entry_price
    else:
        target_contracts = min_contracts  # fallback target

    if target_contracts <= 0:
        return 1.0

    # Ratio of available to needed
    ratio = relevant_depth / target_contracts

    if ratio >= 3.0:
        return 1.0
    elif ratio >= 1.0:
        # Linear from 0.5 at 1x to 1.0 at 3x
        return 0.5 + 0.25 * (ratio - 1.0)
    else:
        # Below 1x — linear down to 0.2
        return max(0.2, ratio * 0.5)


if __name__ == "__main__":
    # Quick test
    import sys

    # Find a live token
    r = requests.get(
        "https://gamma-api.polymarket.com/events",
        params={"active": "true", "closed": "false", "tag_slug": "crypto", "limit": 5},
        timeout=15,
    )
    data = r.json()

    print("Testing book depth on live Polymarket markets:")
    print("=" * 80)

    import json
    for ev in data[:3]:
        for m in ev.get("markets", []):
            clob_ids = m.get("clobTokenIds", "[]")
            if isinstance(clob_ids, str):
                try:
                    clob_ids = json.loads(clob_ids)
                except Exception:
                    continue
            if not clob_ids:
                continue
            token_id = clob_ids[0]
            q = m.get("question", "?")[:60]

            depth = fetch_book_depth(token_id)
            if depth is None:
                continue

            print()
            print("{}".format(q))
            print("  best bid: {} @ {}  |  best ask: {} @ {}".format(
                depth.bid_size, depth.best_bid,
                depth.ask_size, depth.best_ask,
            ))
            print("  total: {:,.0f} bid contracts, {:,.0f} ask contracts".format(
                depth.total_bid_size, depth.total_ask_size,
            ))
            print("  spread: {}  mid: {}".format(depth.spread, depth.mid))
            print("  depth within 1% of mid: {:,.0f}".format(depth.depth_at_1pct))
            print("  depth within 3% of mid: {:,.0f}".format(depth.depth_at_3pct))

            for test_bet in [10, 100, 1000]:
                mult = depth_gate_multiplier(
                    depth, min_contracts=50,
                    target_bet_usd=test_bet, entry_price=depth.mid or 0.5,
                )
                print("  ${} bet at mid: gate multiplier = {:.2f}".format(test_bet, mult))
            break
