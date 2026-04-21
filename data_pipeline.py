"""
Data pipeline: fetches crypto prediction market data from Polymarket and Kalshi.
"""

import requests
import time
import sys
from dataclasses import dataclass, field
from typing import Optional
from config import (
    POLYMARKET_GAMMA_API,
    POLYMARKET_CLOB_API,
    KALSHI_API,
    KALSHI_CRYPTO_CATEGORIES,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
)


@dataclass
class MarketData:
    """Unified market data representation across platforms."""
    source: str                     # "polymarket" or "kalshi"
    market_id: str                  # platform-specific ID
    question: str                   # human-readable market question
    yes_price: float                # implied probability of YES (0-1)
    no_price: float                 # implied probability of NO (0-1)
    midpoint: Optional[float]       # order book midpoint if available
    spread: Optional[float]         # bid-ask spread if available
    volume_24h: float               # 24h volume in USD (or weekly if daily unavailable)
    total_volume: float             # lifetime volume in USD
    liquidity: float                # available liquidity in USD
    end_date: Optional[str]         # market resolution date
    slug: str                       # URL-friendly identifier
    tags: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def _get_with_retry(url, params=None, headers=None):
    """GET request with retries and backoff."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
    return {}


# ---------------------------------------------------------------------------
# Polymarket
# ---------------------------------------------------------------------------

def fetch_polymarket_crypto_markets(limit=100):
    """Fetch active crypto-related markets from Polymarket Gamma API using tag_slug=crypto."""
    markets = []
    offset = 0
    page_size = min(50, limit)

    while len(markets) < limit:
        params = {
            "active": "true",
            "closed": "false",
            "tag_slug": "crypto",
            "limit": page_size,
            "offset": offset,
        }
        try:
            data = _get_with_retry("{}/events".format(POLYMARKET_GAMMA_API), params=params)
        except Exception as e:
            print("  Warning: Polymarket fetch failed: {}".format(e), file=sys.stderr)
            break

        if not data:
            break

        for event in data:
            # Skip closed/inactive events that sneak through
            if event.get("closed") or not event.get("active"):
                continue

            tags = [t.get("label", "").lower() for t in event.get("tags", [])]

            for mkt in event.get("markets", []):
                # Skip closed/non-accepting markets
                if mkt.get("closed") or not mkt.get("acceptingOrders", True):
                    continue

                yes_price = _safe_float(mkt.get("outcomePrices", "[]"), idx=0)
                no_price = _safe_float(mkt.get("outcomePrices", "[]"), idx=1)

                # Skip degenerate prices
                if yes_price <= 0.001 or yes_price >= 0.999:
                    continue

                # Use best available volume metric
                vol_24h = float(mkt.get("volume1wk", 0) or 0) / 7.0  # approximate daily from weekly
                total_vol = float(mkt.get("volumeClob", 0) or mkt.get("volume", 0) or 0)

                # Get spread from market data if available
                spread_val = float(mkt.get("spread", 0) or 0) if mkt.get("spread") else None

                # clobTokenIds is usually returned as a JSON-encoded string list,
                # e.g. '["123...","456..."]'. Parse it before indexing.
                import json as _json
                clob_ids = mkt.get("clobTokenIds", [])
                if isinstance(clob_ids, str):
                    try:
                        clob_ids = _json.loads(clob_ids)
                    except (_json.JSONDecodeError, TypeError, ValueError):
                        clob_ids = []
                token_yes = clob_ids[0] if clob_ids and len(clob_ids) > 0 else ""
                token_no = clob_ids[1] if clob_ids and len(clob_ids) > 1 else ""

                md = MarketData(
                    source="polymarket",
                    market_id=str(mkt.get("id", "")),
                    question=mkt.get("question", event.get("title", "")),
                    yes_price=yes_price,
                    no_price=no_price,
                    midpoint=None,  # enriched separately via CLOB
                    spread=spread_val,
                    volume_24h=vol_24h,
                    total_volume=total_vol,
                    liquidity=float(mkt.get("liquidity", 0) or 0),
                    end_date=mkt.get("endDate"),
                    slug=mkt.get("slug", ""),
                    tags=tags,
                    metadata={
                        "condition_id": mkt.get("conditionId", ""),
                        "token_yes": token_yes,
                        "token_no": token_no,
                        "event_slug": event.get("slug", ""),
                        "last_trade_price": float(mkt.get("lastTradePrice", 0) or 0),
                    },
                )
                markets.append(md)

        offset += page_size
        if len(data) < page_size:
            break

    return markets[:limit]


def enrich_polymarket_clob(markets):
    """Add CLOB midpoint and spread data to Polymarket markets."""
    for mkt in markets:
        token_id = mkt.metadata.get("token_yes", "")
        if not token_id:
            continue
        try:
            mid_data = _get_with_retry(
                "{}/midpoint".format(POLYMARKET_CLOB_API),
                params={"token_id": token_id},
            )
            mkt.midpoint = float(mid_data.get("mid", 0))
        except Exception:
            pass

        try:
            spread_data = _get_with_retry(
                "{}/spread".format(POLYMARKET_CLOB_API),
                params={"token_id": token_id},
            )
            mkt.spread = float(spread_data.get("spread", 0))
        except Exception:
            pass

    return markets


# ---------------------------------------------------------------------------
# Kalshi
# ---------------------------------------------------------------------------

def fetch_kalshi_crypto_markets(limit=100):
    """Fetch active crypto prediction markets from Kalshi."""
    markets = []

    for category in KALSHI_CRYPTO_CATEGORIES:
        params = {
            "limit": min(100, limit),
            "status": "open",
            "series_ticker": category,
        }
        try:
            data = _get_with_retry("{}/markets".format(KALSHI_API), params=params)
        except Exception:
            # Kalshi may require auth — degrade gracefully
            continue

        for mkt in data.get("markets", []):
            yes_price = float(mkt.get("yes_ask", mkt.get("last_price", 0)) or 0) / 100
            no_price = 1.0 - yes_price
            if yes_price <= 0.001 or yes_price >= 0.999:
                continue

            md = MarketData(
                source="kalshi",
                market_id=mkt.get("ticker", ""),
                question=mkt.get("title", ""),
                yes_price=yes_price,
                no_price=no_price,
                midpoint=yes_price,
                spread=_kalshi_spread(mkt),
                volume_24h=float(mkt.get("volume_24h", 0) or 0),
                total_volume=float(mkt.get("volume", 0) or 0),
                liquidity=float(mkt.get("open_interest", 0) or 0),
                end_date=mkt.get("close_time") or mkt.get("expiration_time"),
                slug=mkt.get("ticker", ""),
                tags=[category],
                metadata={
                    "event_ticker": mkt.get("event_ticker", ""),
                    "subtitle": mkt.get("subtitle", ""),
                },
            )
            markets.append(md)

    return markets[:limit]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(raw, idx=0):
    """Parse a float from a JSON-encoded list string or list."""
    import json
    try:
        if isinstance(raw, str):
            parsed = json.loads(raw)
        else:
            parsed = raw
        return float(parsed[idx])
    except (json.JSONDecodeError, IndexError, TypeError, ValueError):
        return 0.0


def _kalshi_spread(mkt):
    """Calculate spread from Kalshi bid/ask if available."""
    bid = mkt.get("yes_bid")
    ask = mkt.get("yes_ask")
    if bid is not None and ask is not None:
        return (float(ask) - float(bid)) / 100
    return None


# ---------------------------------------------------------------------------
# Unified fetcher
# ---------------------------------------------------------------------------

def fetch_all_crypto_markets(limit_per_source=100):
    """Fetch and merge crypto markets from all supported platforms."""
    poly_markets = fetch_polymarket_crypto_markets(limit=limit_per_source)
    print("  Polymarket: {} crypto markets".format(len(poly_markets)), file=sys.stderr)

    # Enrich with CLOB data (limit to top markets to avoid rate limits)
    if poly_markets:
        top_n = min(len(poly_markets), 15)
        poly_markets[:top_n] = enrich_polymarket_clob(poly_markets[:top_n])
        print("  Enriched top {} with CLOB midpoint/spread".format(top_n), file=sys.stderr)

    kalshi_markets = fetch_kalshi_crypto_markets(limit=limit_per_source)
    print("  Kalshi: {} crypto markets".format(len(kalshi_markets)), file=sys.stderr)

    all_markets = poly_markets + kalshi_markets
    # Sort by liquidity descending (most reliable signal)
    all_markets.sort(key=lambda m: m.liquidity, reverse=True)
    return all_markets


if __name__ == "__main__":
    print("Fetching crypto prediction markets...\n")
    markets = fetch_all_crypto_markets(limit_per_source=20)
    for m in markets[:10]:
        print("[{}] {}".format(m.source, m.question))
        print("  YES: {:.3f}  NO: {:.3f}  Mid: {}  Liq: ${:,.0f}".format(
            m.yes_price, m.no_price, m.midpoint or 'N/A', m.liquidity))
        print()
