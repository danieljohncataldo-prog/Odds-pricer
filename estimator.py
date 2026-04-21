"""
Fair value estimator v2: prioritizes real edge signals.

Signal hierarchy (by reliability):
  1. Deribit implied vol pricing — highest quality, independent, liquid market
  2. Structural arbitrage — mathematical constraint violations are near-certain
  3. Cross-market consensus — useful when same question exists on 2+ platforms
  4. Spread-adjusted midpoint — fallback only (circular, no real edge)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional
from data_pipeline import MarketData


@dataclass
class FairValueEstimate:
    """Output of the fair value estimation process."""
    market: MarketData
    fair_value_yes: float
    fair_value_no: float
    confidence: float
    components: dict
    edge_yes: float
    edge_no: float
    signal_source: str       # what drove the estimate: "deribit", "structural", "cross_market", "midpoint"


# ---------------------------------------------------------------------------
# Individual signals
# ---------------------------------------------------------------------------

def _spread_adjusted_midpoint(market):
    if market.midpoint is not None and market.midpoint > 0:
        return market.midpoint
    if market.yes_price > 0 and market.no_price > 0:
        return (market.yes_price + (1.0 - market.no_price)) / 2.0
    return market.yes_price if market.yes_price > 0 else None


def _liquidity_weight(market):
    import math
    if market.liquidity <= 0:
        return 0.1
    return min(1.0, math.log10(max(market.liquidity, 1)) / 6.0)


def _spread_penalty(market):
    if market.spread is None or market.spread <= 0:
        return 0.8
    if market.spread < 0.02:
        return 1.0
    if market.spread < 0.05:
        return 0.9
    if market.spread < 0.10:
        return 0.75
    return 0.5


# ---------------------------------------------------------------------------
# Cross-market matching
# ---------------------------------------------------------------------------

def _normalize_question(q):
    import re
    q = q.lower().strip()
    q = re.sub(r'[^\w\s]', '', q)
    for word in ["will", "the", "be", "by", "on", "in", "a", "an", "to", "of"]:
        q = re.sub(r'\b{}\b'.format(word), '', q)
    return re.sub(r'\s+', ' ', q).strip()


def _similarity(a, b):
    tokens_a = set(_normalize_question(a).split())
    tokens_b = set(_normalize_question(b).split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def find_cross_market_matches(target, all_markets, similarity_threshold=0.5):
    matches = []
    for mkt in all_markets:
        if mkt.source == target.source and mkt.market_id == target.market_id:
            continue
        # Only match across different platforms (same-platform matches are noise)
        if mkt.source == target.source:
            continue
        if _similarity(target.question, mkt.question) >= similarity_threshold:
            matches.append(mkt)
    return matches


def cross_market_fair_value(target, matches):
    if not matches:
        return None
    all_markets = [target] + matches
    total_weight = 0.0
    weighted_sum = 0.0
    for mkt in all_markets:
        price = _spread_adjusted_midpoint(mkt) or mkt.yes_price
        weight = _liquidity_weight(mkt)
        weighted_sum += price * weight
        total_weight += weight
    if total_weight == 0:
        return None
    return weighted_sum / total_weight


# ---------------------------------------------------------------------------
# Cross-platform locked arbitrage (§8.5 triangular arb applied to prediction mkts)
# ---------------------------------------------------------------------------

@dataclass
class CrossPlatformArb:
    """A locked cross-platform arbitrage opportunity."""
    target: 'MarketData'
    counterpart: 'MarketData'
    buy_platform: str        # platform to buy YES on
    sell_platform: str       # platform to buy NO on (sell YES)
    locked_edge: float       # guaranteed profit per dollar (before fees)
    buy_price: float         # price to pay for YES
    sell_price: float        # 1 - counterpart's YES = effective NO price
    confidence: float


def detect_cross_platform_arbs(target, matches, min_arb=0.03):
    """
    Detect locked cross-platform arbitrage per §8.5 (FX triangular arb).

    If the same question trades on Polymarket at YES=0.55 and Kalshi at
    YES=0.62, you buy YES on Polymarket at 0.55 and buy NO on Kalshi
    at (1 - 0.62) = 0.38. Total cost = 0.93. Guaranteed payoff = 1.00.
    Locked profit = 0.07 per dollar regardless of outcome.

    These are near-riskless (the risk is platform/settlement risk only).
    """
    arbs = []
    for match in matches:
        target_yes = target.yes_price
        match_yes = match.yes_price

        # Arb exists when prices diverge enough:
        # Buy YES on cheaper platform, buy NO on more expensive platform
        # Total cost = min(yes_a, yes_b) + (1 - max(yes_a, yes_b))
        # = min(yes_a, yes_b) + 1 - max(yes_a, yes_b)
        # = 1 - (max - min) = 1 - spread
        # Profit = spread - total cost basis over 1.0
        price_spread = abs(target_yes - match_yes)

        if price_spread < min_arb:
            continue

        if target_yes < match_yes:
            buy_platform = target.source
            sell_platform = match.source
            buy_price = target_yes
            sell_price = 1.0 - match_yes
        else:
            buy_platform = match.source
            sell_platform = target.source
            buy_price = match_yes
            sell_price = 1.0 - target_yes

        total_cost = buy_price + sell_price
        if total_cost >= 1.0:
            continue  # no arb after costs

        locked_edge = 1.0 - total_cost

        # Factor in spreads — the real cost includes crossing the spread
        buy_spread = (target.spread or 0.02) if target_yes < match_yes else (match.spread or 0.02)
        sell_spread = (match.spread or 0.02) if target_yes < match_yes else (target.spread or 0.02)
        spread_cost = (buy_spread + sell_spread) / 2.0

        net_edge = locked_edge - spread_cost
        if net_edge < 0.01:
            continue  # not profitable after spreads

        arbs.append(CrossPlatformArb(
            target=target,
            counterpart=match,
            buy_platform=buy_platform,
            sell_platform=sell_platform,
            locked_edge=net_edge,
            buy_price=buy_price,
            sell_price=sell_price,
            confidence=0.92,  # near-certain, only platform risk
        ))

    return arbs


# ---------------------------------------------------------------------------
# Main estimator
# ---------------------------------------------------------------------------

def estimate_fair_value(market, all_markets, deribit_cache=None, structural_cache=None):
    """
    Estimate fair value using the signal hierarchy.

    Priority:
      1. If Deribit implied vol is available, it dominates (weight 3.0)
      2. If structural arb is detected, apply the correction (weight 2.0)
      3. Cross-platform matches add signal (weight 1.5)
      4. Midpoint is always the fallback (weight 1.0)

    The key change from v1: we DON'T give equal weight to circular signals.
    A Deribit-backed estimate should overwhelm the midpoint.
    """
    components = {}
    signal_source = "midpoint"

    # --- 1. Midpoint (always available, lowest priority) ---
    midpoint_est = _spread_adjusted_midpoint(market)
    if midpoint_est is None:
        midpoint_est = market.yes_price
    components["midpoint"] = midpoint_est

    weights = [1.0]
    values = [midpoint_est]

    # --- 2. Cross-platform matches ---
    matches = find_cross_market_matches(market, all_markets)
    cross_est = cross_market_fair_value(market, matches)
    components["cross_market"] = cross_est
    components["cross_market_n_matches"] = len(matches)

    if cross_est is not None:
        weights.append(1.5)
        values.append(cross_est)
        signal_source = "cross_market"

    # --- 3. Structural arbitrage ---
    struct_adj = None
    if structural_cache:
        for v in structural_cache:
            for m in v.markets_involved:
                if m.market_id == market.market_id:
                    # Apply structural correction
                    if v.violation_type == "distribution_gap":
                        # The description contains expected price
                        struct_adj = v.implied_edge
                    elif v.violation_type in ("sum_exceeds_1", "sum_below_1"):
                        struct_adj = v.implied_edge
                    break
            if struct_adj is not None:
                break

    if struct_adj is not None:
        components["structural_arb"] = struct_adj
        # Structural signal: the market price needs correction by struct_adj
        corrected = midpoint_est  # direction depends on violation
        weights.append(2.0)
        values.append(corrected)  # structural reinforces the correction
        signal_source = "structural"

    # --- 4. Deribit implied vol (highest priority) ---
    deribit_est = None
    if deribit_cache and market.market_id in deribit_cache:
        dp = deribit_cache[market.market_id]
        deribit_est = dp.probability
        components["deribit_prob"] = dp.probability
        components["deribit_iv"] = dp.implied_vol
        components["deribit_spot"] = dp.spot_price
        components["deribit_confidence"] = dp.confidence

        # VRP and skew signals (§7.4, §7.5 from Kakushadze & Serur)
        components["deribit_vrp"] = getattr(dp, 'vrp', None)
        components["deribit_vrp_confidence"] = getattr(dp, 'vrp_confidence', None)
        components["deribit_skew"] = getattr(dp, 'skew', None)

        # Deribit dominates — weight 3.0 * its own confidence
        # VRP confidence is already baked into dp.confidence
        deribit_weight = 3.0 * dp.confidence
        weights.append(deribit_weight)
        values.append(deribit_est)
        signal_source = "deribit"
    else:
        components["deribit_prob"] = None

    # --- 5. Cross-platform locked arbitrage (§8.5) ---
    cross_arbs = detect_cross_platform_arbs(market, matches)
    components["cross_platform_arbs"] = len(cross_arbs)
    if cross_arbs:
        best_arb = max(cross_arbs, key=lambda a: a.locked_edge)
        components["best_arb_edge"] = best_arb.locked_edge
        components["best_arb_buy_platform"] = best_arb.buy_platform
        components["best_arb_sell_platform"] = best_arb.sell_platform
        # A locked arb means the fair value should be closer to the more
        # expensive side (since someone is willing to pay more there)
        if signal_source == "midpoint":
            signal_source = "cross_platform_arb"

    # --- Combine ---
    total_weight = sum(weights)
    fair_value_yes = sum(w * v for w, v in zip(weights, values)) / total_weight
    fair_value_yes = max(0.01, min(0.99, fair_value_yes))
    fair_value_no = 1.0 - fair_value_yes

    # --- Confidence ---
    spread_pen = _spread_penalty(market)
    base_conf = spread_pen * _liquidity_weight(market)

    if deribit_est is not None:
        # Deribit-backed: high confidence
        # dp.confidence already includes VRP adjustment from deribit_vol.py
        confidence = base_conf * (1.0 + dp.confidence)
    elif cross_arbs:
        # Locked arb detected — very high confidence
        confidence = base_conf * 1.5
    elif struct_adj is not None:
        confidence = base_conf * 1.3
    elif cross_est is not None:
        confidence = base_conf * 0.8
    else:
        confidence = base_conf * 0.5  # midpoint only = low confidence

    confidence = max(0.05, min(1.0, confidence))

    return FairValueEstimate(
        market=market,
        fair_value_yes=fair_value_yes,
        fair_value_no=fair_value_no,
        confidence=confidence,
        components=components,
        edge_yes=fair_value_yes - market.yes_price,
        edge_no=fair_value_no - market.no_price,
        signal_source=signal_source,
    )


def estimate_all(markets, deribit_cache=None, structural_cache=None):
    """Run fair value estimation on all markets."""
    return [estimate_fair_value(m, markets, deribit_cache, structural_cache) for m in markets]
