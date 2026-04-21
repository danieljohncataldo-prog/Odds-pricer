"""
Deribit implied volatility integration.

Fetches real implied vol from the options market instead of using
backward-looking historical vol. This gives the market's forward-looking
view of volatility including tail risk.

Also provides direct option-implied probabilities for price barrier markets
by interpolating the vol surface to the exact strike and expiry.
"""

import math
import time
import sys
import requests
from datetime import datetime, timezone
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from config import REQUEST_TIMEOUT, MAX_RETRIES


DERIBIT_API = "https://www.deribit.com/api/v2/public"

# Supported currencies on Deribit
DERIBIT_CURRENCIES = {
    "bitcoin": "BTC",
    "ethereum": "ETH",
    "solana": "SOL",
}

# Cache
_vol_surface_cache = {}  # {currency: (timestamp, surface_data)}
_instrument_cache = {}   # {currency: (timestamp, instruments)}
CACHE_TTL = 300  # 5 minutes


@dataclass
class ImpliedVolPoint:
    """A single point on the volatility surface."""
    strike: float
    expiry_date: str         # YYYY-MM-DD
    days_to_expiry: float
    mark_iv: float           # annualized implied vol (e.g., 0.65 = 65%)
    bid_iv: Optional[float]
    ask_iv: Optional[float]
    open_interest: float
    underlying_price: float


@dataclass
class VolSurface:
    """Implied volatility surface for an asset."""
    currency: str
    underlying_price: float
    points: list             # list of ImpliedVolPoint
    timestamp: float


@dataclass
class OptionImpliedProbability:
    """Probability derived from the options market."""
    asset: str
    spot_price: float
    barrier: float
    direction: str
    expiry_date: str
    days_to_expiry: float
    implied_vol: float       # interpolated IV at the barrier strike
    probability: float       # option-implied probability
    confidence: float        # based on liquidity/spread
    source: str              # "deribit_direct" or "deribit_interpolated"
    vrp: Optional[float] = None             # volatility risk premium (IV - RV)
    vrp_confidence: Optional[float] = None  # confidence adjustment from VRP
    skew: Optional[float] = None            # put-call skew at this expiry


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _get_deribit(endpoint, params=None):
    """Make a request to Deribit public API."""
    url = "{}/{}".format(DERIBIT_API, endpoint)
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            if "result" in data:
                return data["result"]
            return data
        except requests.RequestException:
            if attempt == MAX_RETRIES - 1:
                return None
            time.sleep(1)
    return None


# ---------------------------------------------------------------------------
# Fetch vol surface
# ---------------------------------------------------------------------------

def get_instruments(currency):
    """Get all active option instruments for a currency."""
    now = time.time()
    if currency in _instrument_cache:
        ts, instruments = _instrument_cache[currency]
        if now - ts < CACHE_TTL:
            return instruments

    result = _get_deribit("get_instruments", params={
        "currency": currency,
        "kind": "option",
        "expired": "false",
    })

    if result is None:
        return []

    _instrument_cache[currency] = (now, result)
    return result


def build_vol_surface(currency):
    """
    Build the implied volatility surface from Deribit option tickers.
    Fetches mark IV for all active options.
    """
    now = time.time()
    if currency in _vol_surface_cache:
        ts, surface = _vol_surface_cache[currency]
        if now - ts < CACHE_TTL:
            return surface

    instruments = get_instruments(currency)
    if not instruments:
        return None

    # Only use calls (puts give same IV by put-call parity)
    calls = [i for i in instruments if i.get("option_type") == "call"]

    # Group by expiration to batch-fetch tickers
    by_exp = defaultdict(list)
    for c in calls:
        exp_ms = c["expiration_timestamp"]
        exp_date = datetime.utcfromtimestamp(exp_ms / 1000).strftime("%Y-%m-%d")
        by_exp[exp_date].append(c)

    points = []
    underlying_price = None

    # Fetch tickers for options near key strikes to avoid rate limits
    # Focus on strikes within 0.3x to 3x of spot
    # First get spot price from any ticker
    if calls:
        sample_ticker = _get_deribit("ticker", params={
            "instrument_name": calls[0]["instrument_name"],
        })
        if sample_ticker:
            underlying_price = sample_ticker.get("underlying_price", 0)

    if not underlying_price:
        return None

    for exp_date, exp_calls in by_exp.items():
        exp_ms = exp_calls[0]["expiration_timestamp"]
        now_dt = datetime.now(timezone.utc)
        exp_dt = datetime.utcfromtimestamp(exp_ms / 1000).replace(tzinfo=timezone.utc)
        days = max(0.1, (exp_dt - now_dt).total_seconds() / 86400)

        # Filter to strikes in useful range
        relevant = [c for c in exp_calls
                     if c["strike"] >= underlying_price * 0.3
                     and c["strike"] <= underlying_price * 4.0]

        # Limit to ~10 strikes per expiry to manage API calls
        if len(relevant) > 10:
            # Sample evenly
            step = max(1, len(relevant) // 10)
            relevant = relevant[::step]

        for c in relevant:
            ticker = _get_deribit("ticker", params={
                "instrument_name": c["instrument_name"],
            })
            if not ticker:
                continue

            mark_iv = ticker.get("mark_iv")
            if mark_iv is None or mark_iv <= 0:
                continue

            point = ImpliedVolPoint(
                strike=c["strike"],
                expiry_date=exp_date,
                days_to_expiry=days,
                mark_iv=mark_iv / 100.0,  # Convert from % to decimal
                bid_iv=(ticker.get("bid_iv") or 0) / 100.0,
                ask_iv=(ticker.get("ask_iv") or 0) / 100.0,
                open_interest=ticker.get("open_interest", 0),
                underlying_price=underlying_price,
            )
            points.append(point)

    surface = VolSurface(
        currency=currency,
        underlying_price=underlying_price,
        points=points,
        timestamp=now,
    )
    _vol_surface_cache[currency] = (now, surface)
    return surface


def get_vol_surface_fast(currency):
    """
    Build a lightweight vol surface using only a few key strikes per expiry.
    Much faster than full surface — suitable for real-time use.
    """
    now = time.time()
    if currency in _vol_surface_cache:
        ts, surface = _vol_surface_cache[currency]
        if now - ts < CACHE_TTL:
            return surface

    instruments = get_instruments(currency)
    if not instruments:
        return None

    calls = [i for i in instruments if i.get("option_type") == "call"]
    by_exp = defaultdict(list)
    for c in calls:
        exp_ms = c["expiration_timestamp"]
        exp_date = datetime.utcfromtimestamp(exp_ms / 1000).strftime("%Y-%m-%d")
        by_exp[exp_date].append(c)

    # Get underlying price
    sample = _get_deribit("ticker", params={
        "instrument_name": calls[0]["instrument_name"],
    })
    if not sample:
        return None
    underlying_price = sample.get("underlying_price", 0)
    if not underlying_price:
        return None

    points = []
    now_dt = datetime.now(timezone.utc)

    for exp_date in sorted(by_exp.keys()):
        exp_calls = by_exp[exp_date]
        exp_ms = exp_calls[0]["expiration_timestamp"]
        exp_dt = datetime.utcfromtimestamp(exp_ms / 1000).replace(tzinfo=timezone.utc)
        days = max(0.1, (exp_dt - now_dt).total_seconds() / 86400)

        # Pick 3 strikes: ATM, 1.5x, 2x spot
        target_strikes = [
            underlying_price,
            underlying_price * 1.5,
            underlying_price * 2.0,
        ]

        for target in target_strikes:
            # Find closest available strike
            closest = min(exp_calls, key=lambda c: abs(c["strike"] - target))
            if abs(closest["strike"] - target) / target > 0.2:
                continue  # too far from target

            ticker = _get_deribit("ticker", params={
                "instrument_name": closest["instrument_name"],
            })
            if not ticker or not ticker.get("mark_iv"):
                continue

            points.append(ImpliedVolPoint(
                strike=closest["strike"],
                expiry_date=exp_date,
                days_to_expiry=days,
                mark_iv=ticker["mark_iv"] / 100.0,
                bid_iv=(ticker.get("bid_iv") or 0) / 100.0,
                ask_iv=(ticker.get("ask_iv") or 0) / 100.0,
                open_interest=ticker.get("open_interest", 0),
                underlying_price=underlying_price,
            ))

    surface = VolSurface(
        currency=currency,
        underlying_price=underlying_price,
        points=points,
        timestamp=now,
    )
    _vol_surface_cache[currency] = (now, surface)
    return surface


# ---------------------------------------------------------------------------
# Interpolate vol surface
# ---------------------------------------------------------------------------

def interpolate_vol(surface, strike, days_to_expiry):
    """
    Interpolate the vol surface to get IV at a specific strike and expiry.
    Uses bilinear interpolation between nearest points.
    """
    if not surface or not surface.points:
        return None

    # Find the two nearest expiries
    unique_expiries = sorted(set(p.days_to_expiry for p in surface.points))
    if not unique_expiries:
        return None

    # Bracket the target expiry
    exp_below = max((e for e in unique_expiries if e <= days_to_expiry), default=None)
    exp_above = min((e for e in unique_expiries if e >= days_to_expiry), default=None)

    if exp_below is None:
        exp_below = unique_expiries[0]
    if exp_above is None:
        exp_above = unique_expiries[-1]

    def _interp_at_expiry(target_exp):
        """Interpolate IV at a given expiry for the target strike."""
        exp_points = [p for p in surface.points if abs(p.days_to_expiry - target_exp) < 1]
        if not exp_points:
            return None

        # Find strikes bracketing target
        strikes = sorted(set(p.strike for p in exp_points))
        s_below = max((s for s in strikes if s <= strike), default=None)
        s_above = min((s for s in strikes if s >= strike), default=None)

        if s_below is None and s_above is None:
            return None
        if s_below is None:
            s_below = s_above
        if s_above is None:
            s_above = s_below

        iv_below = next((p.mark_iv for p in exp_points if p.strike == s_below), None)
        iv_above = next((p.mark_iv for p in exp_points if p.strike == s_above), None)

        if iv_below is None or iv_above is None:
            return iv_below or iv_above

        if s_above == s_below:
            return iv_below

        # Linear interpolation in strike
        w = (strike - s_below) / (s_above - s_below)
        return iv_below + w * (iv_above - iv_below)

    iv_below = _interp_at_expiry(exp_below)
    iv_above = _interp_at_expiry(exp_above)

    if iv_below is None and iv_above is None:
        return None
    if iv_below is None:
        return iv_above
    if iv_above is None:
        return iv_below

    if exp_above == exp_below:
        return iv_below

    # Linear interpolation in time
    w = (days_to_expiry - exp_below) / (exp_above - exp_below)
    return iv_below + w * (iv_above - iv_below)


# ---------------------------------------------------------------------------
# Option-implied probability
# ---------------------------------------------------------------------------

def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def option_implied_probability(spot, barrier, vol, T, direction="above"):
    """
    Compute the risk-neutral probability of breaching a barrier
    using implied vol from the options market.

    For an "above" barrier, this is essentially the delta of a
    digital call option at that strike, adjusted for the barrier
    touch probability.
    """
    if spot <= 0 or barrier <= 0 or vol <= 0 or T <= 0:
        return 0.5

    if direction == "above" and spot >= barrier:
        return 0.99
    if direction == "below" and spot <= barrier:
        return 0.99

    sigma = vol
    sqrt_T = math.sqrt(T)
    log_ratio = math.log(barrier / spot)

    # Digital call probability: P(S_T > K)
    # d2 = (ln(S/K) + (r - sigma^2/2)*T) / (sigma*sqrt(T))
    # Use r=0 for crypto (no risk-free rate in prediction markets)
    d2 = (-log_ratio - 0.5 * sigma ** 2 * T) / (sigma * sqrt_T)
    p_finish = _norm_cdf(d2) if direction == "above" else _norm_cdf(-d2)

    # First-passage (touch) probability — higher than finishing probability
    # P(touch) = N(a) + exp(2*mu*log(B/S)/sigma^2) * N(b)
    mu = -0.5 * sigma ** 2  # drift under risk-neutral
    a = (-log_ratio + mu * T) / (sigma * sqrt_T)
    b = (-log_ratio - mu * T) / (sigma * sqrt_T)

    exp_term = 2.0 * mu * log_ratio / (sigma ** 2)
    exp_term = max(-50, min(50, exp_term))
    p_touch = _norm_cdf(a) + math.exp(exp_term) * _norm_cdf(b)
    p_touch = max(0.0, min(1.0, p_touch))

    if direction == "above":
        prob = max(p_finish, p_touch)
    else:
        prob = max(1.0 - p_finish, p_touch)

    return max(0.001, min(0.999, prob))


def compute_realized_vol(currency, days=30):
    """
    Fetch recent trade history from Deribit and compute realized volatility.
    Uses the underlying index (e.g., btc_usd) close-to-close returns.
    """
    # Use Deribit's get_tradingview_chart_data for index history
    index_name = "deribit_{}_index".format(currency.lower())
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - (days * 86400 * 1000)

    result = _get_deribit("get_tradingview_chart_data", params={
        "instrument_name": "{}-PERPETUAL".format(currency),
        "start_timestamp": start_ms,
        "end_timestamp": now_ms,
        "resolution": "1D",  # daily candles
    })

    if not result or "close" not in result:
        return None

    closes = result["close"]
    if len(closes) < 5:
        return None

    # Compute daily log returns, then annualize
    log_returns = []
    for i in range(1, len(closes)):
        if closes[i] > 0 and closes[i - 1] > 0:
            log_returns.append(math.log(closes[i] / closes[i - 1]))

    if len(log_returns) < 3:
        return None

    mean_r = sum(log_returns) / len(log_returns)
    var = sum((r - mean_r) ** 2 for r in log_returns) / (len(log_returns) - 1)
    daily_vol = math.sqrt(var)
    annual_vol = daily_vol * math.sqrt(365)  # crypto trades 365 days
    return annual_vol


def compute_vrp(iv_current, realized_vol):
    """
    Volatility Risk Premium = IV - RV (§7.4 of Kakushadze & Serur).

    When VRP is high (IV >> RV), options are "overpriced" relative to
    actual moves — our model edge from selling overpriced prediction
    market contracts is more reliable.

    When VRP is negative (RV > IV, fear spike), reduce confidence
    because the market is underpricing tail risk.

    Returns (vrp, vrp_confidence_multiplier).
    """
    if iv_current is None or realized_vol is None:
        return None, 1.0

    vrp = iv_current - realized_vol

    # Map VRP to a confidence multiplier:
    #   VRP > +0.15 (IV 15pp above RV): confidence boost (1.15)
    #   VRP ~ 0: neutral (1.0)
    #   VRP < -0.10 (RV exceeds IV): confidence penalty (0.7)
    if vrp > 0.20:
        vrp_conf = 1.20
    elif vrp > 0.10:
        vrp_conf = 1.0 + vrp * 0.5  # linear 1.05-1.10
    elif vrp > -0.05:
        vrp_conf = 1.0
    elif vrp > -0.15:
        vrp_conf = 0.85
    else:
        vrp_conf = 0.70  # big fear spike — reduce confidence

    return vrp, vrp_conf


def compute_skew(surface, spot, days_to_expiry):
    """
    Compute put-call volatility skew (§7.5 of Kakushadze & Serur).

    Compares IV at 0.8 * spot (put-like / downside) vs 1.2 * spot
    (call-like / upside). Positive skew = market prices more
    downside risk than upside.

    For "above" barrier markets, high skew means the market is
    fearful and upside YES contracts may be underpriced.
    For "below" barrier markets, high skew means downside is
    already priced in.

    Returns skew value (positive = puts richer than calls).
    """
    if not surface or not surface.points:
        return None

    put_strike = spot * 0.80
    call_strike = spot * 1.20

    put_iv = interpolate_vol(surface, put_strike, days_to_expiry)
    call_iv = interpolate_vol(surface, call_strike, days_to_expiry)

    if put_iv is not None and call_iv is not None and call_iv > 0:
        return put_iv - call_iv
    return None


# VRP cache to avoid repeated API calls per asset
_vrp_cache = {}  # {currency: (timestamp, rv, vrp, vrp_conf)}
VRP_CACHE_TTL = 600  # 10 minutes


def _get_vrp_cached(currency, iv_atm):
    """Get cached VRP or compute fresh."""
    now = time.time()
    if currency in _vrp_cache:
        ts, rv, vrp, vrp_conf = _vrp_cache[currency]
        if now - ts < VRP_CACHE_TTL:
            # Recompute VRP with current IV but cached RV
            vrp_new, vrp_conf_new = compute_vrp(iv_atm, rv)
            return rv, vrp_new, vrp_conf_new

    rv = compute_realized_vol(currency)
    vrp, vrp_conf = compute_vrp(iv_atm, rv)
    if rv is not None:
        _vrp_cache[currency] = (now, rv, vrp, vrp_conf)
    return rv, vrp, vrp_conf


def price_with_deribit(asset_cg_id, barrier, direction, expiry_date_str, market_price):
    """
    Price a barrier market using Deribit implied vol.

    Enhanced with:
      - Volatility Risk Premium (VRP) tracking per §7.4
      - Put-call skew signal per §7.5
      - VRP-adjusted confidence

    Returns OptionImpliedProbability or None if data unavailable.
    """
    # Map coingecko ID to Deribit currency
    currency = DERIBIT_CURRENCIES.get(asset_cg_id)
    if not currency:
        return None

    # Build vol surface (fast mode)
    surface = get_vol_surface_fast(currency)
    if not surface:
        return None

    spot = surface.underlying_price

    # Calculate days to expiry
    try:
        if "T" in expiry_date_str:
            expiry_dt = datetime.fromisoformat(expiry_date_str.replace("Z", "+00:00"))
        else:
            expiry_dt = datetime.strptime(expiry_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None

    now = datetime.now(timezone.utc)
    days = max(0.5, (expiry_dt - now).total_seconds() / 86400)
    T = days / 365.0

    # Interpolate IV at the barrier strike and expiry
    iv = interpolate_vol(surface, barrier, days)
    if iv is None:
        return None

    # Compute probability
    prob = option_implied_probability(spot, barrier, iv, T, direction)

    # --- VRP: Volatility Risk Premium (§7.4) ---
    # Get ATM IV for VRP calculation
    iv_atm = interpolate_vol(surface, spot, days)
    if iv_atm is None:
        iv_atm = iv  # fallback to barrier IV
    rv, vrp, vrp_conf = _get_vrp_cached(currency, iv_atm)

    # --- Skew: Put-call skew signal (§7.5) ---
    skew = compute_skew(surface, spot, days)

    # Confidence based on how well the surface covers this point
    # Higher OI and tighter bid-ask spread = higher confidence
    nearby = [p for p in surface.points
              if abs(p.strike - barrier) / barrier < 0.3
              and abs(p.days_to_expiry - days) / max(days, 1) < 0.5]

    if nearby:
        avg_oi = sum(p.open_interest for p in nearby) / len(nearby)
        avg_spread = sum(abs(p.ask_iv - p.bid_iv) for p in nearby if p.ask_iv and p.bid_iv) / max(1, len(nearby))
        oi_conf = min(1.0, math.log10(max(avg_oi, 1)) / 3.0)
        spread_conf = max(0.3, 1.0 - avg_spread * 2)
        confidence = (oi_conf * 0.6 + spread_conf * 0.4)
    else:
        confidence = 0.3  # extrapolating beyond surface

    # Apply VRP confidence adjustment
    if vrp_conf is not None:
        confidence *= vrp_conf

    return OptionImpliedProbability(
        asset=asset_cg_id,
        spot_price=spot,
        barrier=barrier,
        direction=direction,
        expiry_date=expiry_date_str,
        days_to_expiry=days,
        implied_vol=iv,
        probability=prob,
        confidence=max(0.1, min(0.95, confidence)),
        source="deribit_interpolated" if nearby else "deribit_extrapolated",
        vrp=vrp,
        vrp_confidence=vrp_conf,
        skew=skew,
    )


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Deribit Implied Vol — Test (with VRP & Skew)")
    print("=" * 70)

    # Build BTC vol surface
    print("\nBuilding BTC vol surface (fast)...")
    surface = get_vol_surface_fast("BTC")
    if surface:
        print("  Underlying: ${:,.0f}".format(surface.underlying_price))
        print("  Points: {}".format(len(surface.points)))
        for p in surface.points[:10]:
            print("    {} K={:>8,.0f}  IV={:.1f}%  OI={:,.0f}".format(
                p.expiry_date, p.strike, p.mark_iv * 100, p.open_interest))

        # Show realized vol and VRP
        print("\n--- Volatility Risk Premium ---")
        rv = compute_realized_vol("BTC", days=30)
        if rv:
            atm_iv = interpolate_vol(surface, surface.underlying_price, 30)
            if atm_iv:
                vrp_val, vrp_conf = compute_vrp(atm_iv, rv)
                print("  30d Realized Vol: {:.1f}%".format(rv * 100))
                print("  30d ATM IV:       {:.1f}%".format(atm_iv * 100))
                print("  VRP (IV - RV):    {:+.1f}pp".format((vrp_val or 0) * 100))
                print("  VRP Confidence:   {:.2f}x".format(vrp_conf))

        # Show skew
        print("\n--- Put-Call Skew ---")
        skew_30d = compute_skew(surface, surface.underlying_price, 30)
        skew_90d = compute_skew(surface, surface.underlying_price, 90)
        if skew_30d is not None:
            print("  30d Skew (0.8x vs 1.2x spot): {:+.1f}pp".format(skew_30d * 100))
        if skew_90d is not None:
            print("  90d Skew (0.8x vs 1.2x spot): {:+.1f}pp".format(skew_90d * 100))

        # Price BTC $150k by Dec 2026
        print("\n--- BTC $150k by Dec 2026 ---")
        result = price_with_deribit("bitcoin", 150000, "above", "2026-12-31", 0.095)
        if result:
            print("  Spot: ${:,.0f}".format(result.spot_price))
            print("  IV at strike: {:.1f}%".format(result.implied_vol * 100))
            print("  Model prob:   {:.1f}%".format(result.probability * 100))
            print("  Market prob:  {:.1f}%".format(0.095 * 100))
            print("  Edge:         {:+.1f}%".format((result.probability - 0.095) * 100))
            print("  Confidence:   {:.0f}%".format(result.confidence * 100))
            if result.vrp is not None:
                print("  VRP:          {:+.1f}pp".format(result.vrp * 100))
                print("  VRP conf adj: {:.2f}x".format(result.vrp_confidence or 1.0))
            if result.skew is not None:
                print("  Skew:         {:+.1f}pp".format(result.skew * 100))

        # Price BTC $150k by June 2026
        print("\n--- BTC $150k by June 2026 ---")
        result2 = price_with_deribit("bitcoin", 150000, "above", "2026-06-30", 0.017)
        if result2:
            print("  Spot: ${:,.0f}".format(result2.spot_price))
            print("  IV at strike: {:.1f}%".format(result2.implied_vol * 100))
            print("  Model prob:   {:.1f}%".format(result2.probability * 100))
            print("  Market prob:  {:.1f}%".format(0.017 * 100))
            print("  Edge:         {:+.1f}%".format((result2.probability - 0.017) * 100))

    else:
        print("  Failed to build surface")
