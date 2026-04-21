"""
Barrier option pricer for crypto price-threshold prediction markets.

For markets like "Will BTC hit $150k by Dec 31, 2026?" this module
prices the probability using:
  - Current spot price (from CoinGecko)
  - Historical volatility (from daily returns)
  - Time to expiry
  - Black-Scholes-style barrier probability with drift adjustment

This replaces the weak midpoint-based estimate for price-target markets
with a model-derived fair value.
"""

import re
import math
import time
import sys
import requests
from dataclasses import dataclass
from typing import Optional
from datetime import datetime, timezone

from config import REQUEST_TIMEOUT, MAX_RETRIES


# ---------------------------------------------------------------------------
# Supported assets
# ---------------------------------------------------------------------------

ASSET_MAP = {
    # keyword -> coingecko id
    "bitcoin": "bitcoin",
    "btc": "bitcoin",
    "ethereum": "ethereum",
    "eth": "ethereum",
    "solana": "solana",
    "sol": "solana",
    "xrp": "ripple",
    "ripple": "ripple",
    "dogecoin": "dogecoin",
    "doge": "dogecoin",
    "cardano": "cardano",
    "ada": "cardano",
    "avalanche": "avalanche-2",
    "avax": "avalanche-2",
    "bnb": "binancecoin",
    "matic": "matic-network",
    "polygon": "matic-network",
    "chainlink": "chainlink",
    "link": "chainlink",
}

# Cache for spot prices and vol (avoid repeated API calls)
_price_cache = {}  # {coingecko_id: (timestamp, price)}
_vol_cache = {}    # {coingecko_id: (timestamp, annual_vol)}
CACHE_TTL = 300    # 5 minutes


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BarrierPricing:
    """Result of barrier option pricing."""
    asset: str
    spot_price: float
    barrier: float
    direction: str             # "above" or "below"
    days_to_expiry: float
    annual_volatility: float
    drift: float               # annualized drift
    model_probability: float   # probability from the model
    market_probability: float  # what the market is pricing
    edge: float                # model - market
    confidence: float          # how much to trust this estimate


# ---------------------------------------------------------------------------
# Market data from CoinGecko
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


def prefetch_spot_prices(coingecko_ids):
    """Batch-fetch spot prices for multiple assets in one call."""
    now = time.time()
    ids_to_fetch = []
    for cid in set(coingecko_ids):
        if cid in _price_cache:
            ts, _ = _price_cache[cid]
            if now - ts < CACHE_TTL:
                continue
        ids_to_fetch.append(cid)

    if not ids_to_fetch:
        return

    try:
        data = _get_retry(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": ",".join(ids_to_fetch), "vs_currencies": "usd"},
        )
        for cid in ids_to_fetch:
            price = data.get(cid, {}).get("usd")
            if price:
                _price_cache[cid] = (now, float(price))
    except Exception:
        pass


def get_spot_price(coingecko_id):
    """Get current spot price in USD."""
    now = time.time()
    if coingecko_id in _price_cache:
        ts, price = _price_cache[coingecko_id]
        if now - ts < CACHE_TTL:
            return price

    try:
        data = _get_retry(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": coingecko_id, "vs_currencies": "usd"},
        )
        price = data.get(coingecko_id, {}).get("usd")
        if price:
            _price_cache[coingecko_id] = (now, float(price))
        return float(price) if price else None
    except Exception:
        return None


_drift_cache = {}  # {coingecko_id: (timestamp, drift)}


def _fetch_returns(coingecko_id, days=90):
    """Fetch daily log returns for an asset. Shared by vol and drift."""
    try:
        data = _get_retry(
            "https://api.coingecko.com/api/v3/coins/{}/market_chart".format(coingecko_id),
            params={"vs_currency": "usd", "days": str(days), "interval": "daily"},
        )
    except Exception:
        return None

    prices = data.get("prices", [])
    if len(prices) < 10:
        return None

    close_prices = [p[1] for p in prices]
    log_returns = []
    for i in range(1, len(close_prices)):
        if close_prices[i - 1] > 0 and close_prices[i] > 0:
            log_returns.append(math.log(close_prices[i] / close_prices[i - 1]))

    if len(log_returns) < 5:
        return None
    return log_returns


def _compute_vol_and_drift(coingecko_id, days=90):
    """Compute both vol and drift from one API call, cache both."""
    now = time.time()

    # Check if both are cached
    vol_cached = coingecko_id in _vol_cache and (now - _vol_cache[coingecko_id][0]) < CACHE_TTL
    drift_cached = coingecko_id in _drift_cache and (now - _drift_cache[coingecko_id][0]) < CACHE_TTL
    if vol_cached and drift_cached:
        return _vol_cache[coingecko_id][1], _drift_cache[coingecko_id][1]

    log_returns = _fetch_returns(coingecko_id, days)
    if log_returns is None:
        return None, 0.0

    mean_ret = sum(log_returns) / len(log_returns)
    var = sum((r - mean_ret) ** 2 for r in log_returns) / (len(log_returns) - 1)
    daily_vol = math.sqrt(var)
    annual_vol = daily_vol * math.sqrt(365)
    annual_drift = mean_ret * 365

    _vol_cache[coingecko_id] = (now, annual_vol)
    _drift_cache[coingecko_id] = (now, annual_drift)
    return annual_vol, annual_drift


def get_historical_volatility(coingecko_id, days=90):
    """Calculate annualized volatility from daily log returns."""
    vol, _ = _compute_vol_and_drift(coingecko_id, days)
    return vol


def get_drift(coingecko_id, days=90):
    """Calculate annualized drift from daily log returns."""
    _, drift = _compute_vol_and_drift(coingecko_id, days)
    return drift


# ---------------------------------------------------------------------------
# Barrier probability model
# ---------------------------------------------------------------------------

def _norm_cdf(x):
    """Standard normal CDF (no scipy dependency)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def prob_above_barrier(spot, barrier, vol, T, drift=0.0):
    """
    Probability that price will be >= barrier at any point before time T,
    using geometric Brownian motion with drift.

    This is the "first passage time" probability for a barrier option:
      P(max S(t) >= B for t in [0,T])

    Uses the reflection principle result:
      P = N(d1) + (B/S)^(2mu/sigma^2) * N(d2)

    where:
      d1 = (ln(B/S) - (mu + sigma^2/2)*T) / (sigma*sqrt(T))
            ... actually we use the exact formula below.

    For simplicity and robustness, we use the "probability of finishing above"
    plus an adjustment for the probability of touching the barrier and falling back.
    """
    if spot <= 0 or barrier <= 0 or vol <= 0 or T <= 0:
        return 0.5

    # If already above barrier
    if spot >= barrier:
        return 1.0 if drift >= 0 else max(0.5, 1.0 - 0.1 * abs(drift))

    sigma = vol
    mu = drift - 0.5 * sigma ** 2  # risk-neutral drift adjustment

    sqrt_T = math.sqrt(T)
    log_ratio = math.log(barrier / spot)

    # Probability of finishing above barrier at time T (GBM terminal distribution)
    d = (log_ratio - (drift - 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    p_finish_above = _norm_cdf(-d)

    # Probability of ever touching barrier (first passage time)
    # Using reflection principle for GBM
    if sigma * sqrt_T > 0:
        d1 = (-log_ratio + mu * T) / (sigma * sqrt_T)
        d2 = (-log_ratio - mu * T) / (sigma * sqrt_T)

        if mu != 0:
            ratio_exp = 2.0 * mu / (sigma ** 2)
            # Clamp to avoid overflow
            ratio_exp_clamped = max(-50, min(50, ratio_exp * log_ratio))
            p_touch = _norm_cdf(d1) + math.exp(ratio_exp_clamped) * _norm_cdf(d2)
        else:
            p_touch = 2.0 * _norm_cdf(-abs(log_ratio) / (sigma * sqrt_T))

        p_touch = max(0.0, min(1.0, p_touch))
    else:
        p_touch = 0.0

    # Use the higher of finishing above or ever touching
    # (for "will hit X by date" markets, touching is what matters)
    probability = max(p_finish_above, p_touch)
    return max(0.001, min(0.999, probability))


def prob_below_barrier(spot, barrier, vol, T, drift=0.0):
    """Probability that price will be <= barrier at any point before time T."""
    if spot <= barrier:
        return 1.0
    # Mirror the above problem
    return prob_above_barrier(1.0 / spot, 1.0 / barrier, vol, T, drift=-drift)


# ---------------------------------------------------------------------------
# Market question parser
# ---------------------------------------------------------------------------

@dataclass
class ParsedQuestion:
    """Parsed components of a price-threshold market question."""
    asset_keyword: str
    coingecko_id: str
    barrier: float
    direction: str          # "above" or "below"
    expiry_date: Optional[datetime]
    raw_question: str


def parse_price_question(question):
    """
    Attempt to parse a prediction market question into barrier option components.

    Handles patterns like:
      "Will Bitcoin hit $150k by June 30, 2026?"
      "BTC above $100,000 on April 5?"
      "Will ETH reach $5,000 by December 31, 2026?"
      "Bitcoin above $70,000 on April 5?"
      "Will Bitcoin reach $80,000 in April?"
    """
    q = question.lower().strip()

    # Reject non-price-target markets (FDV, market cap, TVL, etc.)
    non_price_keywords = [
        "market cap", "fdv", "mcap", "tvl", "volume", "dominance",
        "airdrop", "launch", "token", "list", "insolvent", "sell",
        "defeat", "winner", "mention", "crash", "flip", "remove",
        "perform", "nic carter",
    ]
    for kw in non_price_keywords:
        if kw in q:
            return None

    # Detect direction
    above_patterns = ["hit", "reach", "above", "over", "exceed", "surpass", ">"]
    below_patterns = ["below", "under", "fall to", "drop to", "beneath", "<"]

    direction = None
    for p in above_patterns:
        if p in q:
            direction = "above"
            break
    if direction is None:
        for p in below_patterns:
            if p in q:
                direction = "below"
                break
    if direction is None:
        return None

    # Detect asset
    asset_id = None
    asset_kw = None
    for keyword, cg_id in ASSET_MAP.items():
        if keyword in q:
            asset_id = cg_id
            asset_kw = keyword
            break
    if asset_id is None:
        return None

    # Extract price barrier
    # Patterns: $150k, $150,000, $100000, 150k, 150000
    price_match = re.search(r'\$?([\d,]+(?:\.\d+)?)\s*([kmbt])?', q)
    if not price_match:
        return None

    price_str = price_match.group(1).replace(",", "")
    multiplier_char = price_match.group(2)

    try:
        barrier = float(price_str)
    except ValueError:
        return None

    multipliers = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000, "t": 1_000_000_000_000}
    if multiplier_char and multiplier_char in multipliers:
        barrier *= multipliers[multiplier_char]

    # Sanity check — barrier should be reasonable for the asset
    if barrier < 1:
        return None

    # Extract expiry date
    expiry = _parse_expiry(q)

    return ParsedQuestion(
        asset_keyword=asset_kw,
        coingecko_id=asset_id,
        barrier=barrier,
        direction=direction,
        expiry_date=expiry,
        raw_question=question,
    )


def _parse_expiry(q):
    """Try to extract an expiry date from a question string."""
    months = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12,
    }

    # Pattern: "Month DD, YYYY" or "Month YYYY"
    for month_name, month_num in months.items():
        # "June 30, 2026"
        m = re.search(r'{}\s+(\d{{1,2}})\s*,?\s*(\d{{4}})'.format(month_name), q)
        if m:
            day = int(m.group(1))
            year = int(m.group(2))
            try:
                return datetime(year, month_num, day, tzinfo=timezone.utc)
            except ValueError:
                pass

        # "December 31, 2026"
        m = re.search(r'{}\s+(\d{{4}})'.format(month_name), q)
        if m:
            year = int(m.group(1))
            # Default to end of month
            if month_num == 12:
                day = 31
            elif month_num in (4, 6, 9, 11):
                day = 30
            elif month_num == 2:
                day = 28
            else:
                day = 31
            try:
                return datetime(year, month_num, day, tzinfo=timezone.utc)
            except ValueError:
                pass

        # "in April" (assume current/next year)
        if month_name in q and not re.search(r'{}\s+\d'.format(month_name), q):
            now = datetime.now(timezone.utc)
            year = now.year
            if month_num < now.month:
                year += 1
            day = 30 if month_num in (4, 6, 9, 11) else 31
            if month_num == 2:
                day = 28
            try:
                return datetime(year, month_num, day, tzinfo=timezone.utc)
            except ValueError:
                pass

    return None


# ---------------------------------------------------------------------------
# Main pricing function
# ---------------------------------------------------------------------------

def price_barrier_market(question, market_yes_price, end_date_str=None):
    """
    Price a prediction market question using the barrier option model.

    Returns BarrierPricing if the question is parseable, None otherwise.
    """
    parsed = parse_price_question(question)
    if parsed is None:
        return None

    # Get spot price
    spot = get_spot_price(parsed.coingecko_id)
    if spot is None:
        return None

    # Get volatility
    vol = get_historical_volatility(parsed.coingecko_id)
    if vol is None:
        return None

    # Get drift
    drift = get_drift(parsed.coingecko_id)

    # Calculate time to expiry
    expiry = parsed.expiry_date
    if expiry is None and end_date_str:
        try:
            # Try ISO format
            expiry = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            pass

    if expiry is None:
        # Default to 90 days
        T = 90.0 / 365.0
    else:
        now = datetime.now(timezone.utc)
        delta = expiry - now
        T = max(delta.total_seconds() / (365.25 * 86400), 1.0 / 365.0)  # min 1 day

    # Price the barrier
    if parsed.direction == "above":
        model_prob = prob_above_barrier(spot, parsed.barrier, vol, T, drift)
    else:
        model_prob = prob_below_barrier(spot, parsed.barrier, vol, T, drift)

    # Confidence based on:
    # - How far the barrier is from spot (closer = higher confidence)
    # - Vol stability (lower vol = higher confidence)
    # - Time to expiry (shorter = higher confidence)
    distance_ratio = abs(math.log(parsed.barrier / spot)) if spot > 0 else 1.0
    distance_conf = max(0.3, 1.0 - distance_ratio * 0.5)
    time_conf = max(0.4, 1.0 - T * 0.5)
    vol_conf = max(0.3, 1.0 - vol * 0.3)
    confidence = (distance_conf * 0.4 + time_conf * 0.3 + vol_conf * 0.3)
    confidence = max(0.1, min(0.95, confidence))

    edge = model_prob - market_yes_price

    return BarrierPricing(
        asset=parsed.asset_keyword,
        spot_price=spot,
        barrier=parsed.barrier,
        direction=parsed.direction,
        days_to_expiry=T * 365,
        annual_volatility=vol,
        drift=drift,
        model_probability=model_prob,
        market_probability=market_yes_price,
        edge=edge,
        confidence=confidence,
    )


def price_all_barrier_markets(markets):
    """
    Attempt to price all markets using the barrier model.
    Returns dict of {market_id: BarrierPricing} for parseable markets.
    """
    results = {}
    for mkt in markets:
        pricing = price_barrier_market(
            mkt.question,
            mkt.yes_price,
            end_date_str=mkt.end_date,
        )
        if pricing is not None:
            results[mkt.market_id] = pricing
    return results


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_questions = [
        ("Will Bitcoin hit $150k by June 30, 2026?", 0.017),
        ("Will Bitcoin hit $150k by December 31, 2026?", 0.095),
        ("Will Bitcoin reach $80,000 in April?", 0.25),
        ("ETH above $3,500 on Mar 29?", 0.10),
        ("Will Solana reach $200 by December 31, 2026?", 0.30),
    ]

    print("Barrier Option Pricer — Test Results")
    print("=" * 80)

    for question, market_price in test_questions:
        result = price_barrier_market(question, market_price)
        if result:
            print("\n  Q: {}".format(question))
            print("  Asset: {} | Spot: ${:,.0f} | Barrier: ${:,.0f} | Direction: {}".format(
                result.asset, result.spot_price, result.barrier, result.direction))
            print("  Vol: {:.1f}% | Drift: {:+.1f}% | Days to expiry: {:.0f}".format(
                result.annual_volatility * 100, result.drift * 100, result.days_to_expiry))
            print("  Model prob:  {:.3f} ({:.1f}%)".format(
                result.model_probability, result.model_probability * 100))
            print("  Market prob: {:.3f} ({:.1f}%)".format(
                result.market_probability, result.market_probability * 100))
            print("  Edge:        {:+.3f} ({:+.1f}%)".format(result.edge, result.edge * 100))
            print("  Confidence:  {:.0f}%".format(result.confidence * 100))
        else:
            print("\n  Q: {} -- NOT PARSEABLE".format(question))
