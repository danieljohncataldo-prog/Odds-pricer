"""
Structural arbitrage checker.

Detects mispricings in multi-tier prediction markets where the
probabilities should satisfy mathematical constraints:

1. Monotonicity: P(X > 100k) >= P(X > 150k) >= P(X > 200k)
2. Sum constraint: For exhaustive tiers, probabilities should sum to ~1
3. Implied distribution: The tier prices imply a probability distribution
   that should be smooth and consistent

When these constraints are violated, there's a structural arbitrage.
"""

import re
import sys
from dataclasses import dataclass
from collections import defaultdict
from typing import Optional

from data_pipeline import MarketData


@dataclass
class TierMarket:
    """A single tier within a multi-tier event."""
    market: MarketData
    threshold: float          # the numeric threshold (e.g., 150000 for "$150k")
    direction: str            # "above" or "below" or "between"
    lower_bound: Optional[float]   # for "between X and Y" tiers
    upper_bound: Optional[float]
    yes_price: float


@dataclass
class StructuralMispricing:
    """A detected structural arbitrage opportunity."""
    group_name: str
    violation_type: str       # "monotonicity", "sum_exceeds_1", "sum_below_1", "distribution_gap"
    description: str
    markets_involved: list    # list of MarketData
    implied_edge: float       # estimated edge from the structural violation
    confidence: float
    trade_suggestion: str     # human-readable trade suggestion


# ---------------------------------------------------------------------------
# Parse tier structure from market questions
# ---------------------------------------------------------------------------

def _extract_threshold(question):
    """
    Extract numeric threshold from a market question.
    Returns (threshold, direction, lower_bound, upper_bound).
    """
    q = question.lower().strip()

    # "between X and Y" pattern
    between = re.search(r'between\s+\$?([\d,.]+)\s*([kmbt])?\s*(?:and|-)\s*\$?([\d,.]+)\s*([kmbt])?', q)
    if between:
        lo = _parse_number(between.group(1), between.group(2))
        hi = _parse_number(between.group(3), between.group(4))
        if lo is not None and hi is not None:
            return ((lo + hi) / 2, "between", lo, hi)

    # "greater than X" / "more than X" / ">X"
    above = re.search(r'(?:greater than|more than|above|over|>|exceed)\s*\$?([\d,.]+)\s*([kmbt])?', q)
    if above:
        val = _parse_number(above.group(1), above.group(2))
        if val is not None:
            return (val, "above", val, None)

    # "less than X" / "below X" / "<X"
    below = re.search(r'(?:less than|below|under|<)\s*\$?([\d,.]+)\s*([kmbt])?', q)
    if below:
        val = _parse_number(below.group(1), below.group(2))
        if val is not None:
            return (val, "below", None, val)

    # "$Xk" or "$X,000" patterns with "hit" or "reach"
    price_target = re.search(r'(?:hit|reach)\s*\$?([\d,.]+)\s*([kmbt])?', q)
    if price_target:
        val = _parse_number(price_target.group(1), price_target.group(2))
        if val is not None:
            return (val, "above", val, None)

    return None


def _parse_number(num_str, multiplier):
    """Parse a number string with optional multiplier."""
    try:
        val = float(num_str.replace(",", ""))
    except (ValueError, TypeError):
        return None

    multipliers = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
    if multiplier and multiplier.lower() in multipliers:
        val *= multipliers[multiplier.lower()]
    return val


def _extract_event_stem(question):
    """
    Extract the core event stem (removing thresholds but KEEPING dates).
    Dates are kept so "BTC $150k by June" and "BTC $150k by December"
    are correctly treated as separate groups.
    """
    q = question.lower().strip()
    # Remove threshold values only
    q = re.sub(r'\$?[\d,.]+\s*[kmbt]?\b', '', q)
    q = re.sub(r'between\s+and', '', q)
    q = re.sub(r'(?:greater|more|less)\s+than', '', q)
    q = re.sub(r'[^\w\s]', ' ', q)
    q = re.sub(r'\s+', ' ', q).strip()
    return q


# ---------------------------------------------------------------------------
# Group markets into tier sets
# ---------------------------------------------------------------------------

def find_tier_groups(markets):
    """
    Identify groups of markets that form multi-tier events.
    Returns dict of {stem: [TierMarket]}.
    """
    # Parse all markets
    parsed = []
    for m in markets:
        result = _extract_threshold(m.question)
        if result is None:
            continue
        threshold, direction, lower, upper = result
        stem = _extract_event_stem(m.question)

        parsed.append((stem, TierMarket(
            market=m,
            threshold=threshold,
            direction=direction,
            lower_bound=lower,
            upper_bound=upper,
            yes_price=m.yes_price,
        )))

    # Group by stem
    groups = defaultdict(list)
    for stem, tier in parsed:
        groups[stem].append(tier)

    # Only keep groups with 2+ tiers
    return {stem: sorted(tiers, key=lambda t: t.threshold)
            for stem, tiers in groups.items()
            if len(tiers) >= 2}


# ---------------------------------------------------------------------------
# Check structural constraints
# ---------------------------------------------------------------------------

def check_monotonicity(group_name, tiers):
    """
    For "above threshold" tiers, P(X > 100) >= P(X > 150).
    Violation means the market prices are structurally inconsistent.
    """
    violations = []
    above_tiers = [t for t in tiers if t.direction == "above"]
    above_tiers.sort(key=lambda t: t.threshold)

    for i in range(len(above_tiers) - 1):
        lo = above_tiers[i]
        hi = above_tiers[i + 1]

        # P(above lower threshold) should >= P(above higher threshold)
        if lo.yes_price < hi.yes_price:
            edge = hi.yes_price - lo.yes_price
            violations.append(StructuralMispricing(
                group_name=group_name,
                violation_type="monotonicity",
                description=(
                    "P({} > ${:,.0f}) = {:.1f}% but P({} > ${:,.0f}) = {:.1f}%. "
                    "The lower threshold should have higher probability."
                ).format(
                    group_name[:20], lo.threshold, lo.yes_price * 100,
                    group_name[:20], hi.threshold, hi.yes_price * 100,
                ),
                markets_involved=[lo.market, hi.market],
                implied_edge=edge,
                confidence=0.9,  # monotonicity violations are near-certain arb
                trade_suggestion="BUY YES on {} > ${:,.0f} at {:.1f}%, SELL YES on {} > ${:,.0f} at {:.1f}%".format(
                    group_name[:20], lo.threshold, lo.yes_price * 100,
                    group_name[:20], hi.threshold, hi.yes_price * 100,
                ),
            ))

    return violations


def check_sum_constraint(group_name, tiers):
    """
    For exhaustive tiers (between X-Y, between Y-Z, ..., above Z),
    the YES probabilities should sum to approximately 1.0.
    """
    violations = []

    between_tiers = [t for t in tiers if t.direction == "between"]
    above_tiers = [t for t in tiers if t.direction == "above"]
    below_tiers = [t for t in tiers if t.direction == "below"]

    # If we have a mix of between + boundary tiers, check sum
    if len(between_tiers) >= 2 or (between_tiers and (above_tiers or below_tiers)):
        all_tiers = between_tiers + above_tiers + below_tiers
        total_prob = sum(t.yes_price for t in all_tiers)

        if total_prob > 1.05:
            excess = total_prob - 1.0
            violations.append(StructuralMispricing(
                group_name=group_name,
                violation_type="sum_exceeds_1",
                description=(
                    "Tier probabilities sum to {:.1f}% (should be ~100%). "
                    "Overpriced by {:.1f}pp total — sell the most overpriced tier."
                ).format(total_prob * 100, excess * 100),
                markets_involved=[t.market for t in all_tiers],
                implied_edge=excess / len(all_tiers),  # spread across tiers
                confidence=0.85,
                trade_suggestion="SELL YES on the tier with highest price relative to neighbors",
            ))
        elif total_prob < 0.90:
            deficit = 1.0 - total_prob
            violations.append(StructuralMispricing(
                group_name=group_name,
                violation_type="sum_below_1",
                description=(
                    "Tier probabilities sum to {:.1f}% (should be ~100%). "
                    "Underpriced by {:.1f}pp — buy the most underpriced tier."
                ).format(total_prob * 100, deficit * 100),
                markets_involved=[t.market for t in all_tiers],
                implied_edge=deficit / len(all_tiers),
                confidence=0.85,
                trade_suggestion="BUY YES on the tier with lowest price relative to model expectation",
            ))

    return violations


def check_distribution_gaps(group_name, tiers):
    """
    Check if the implied probability distribution has unreasonable gaps.
    Adjacent tiers should have smoothly declining probabilities.
    """
    violations = []
    above_tiers = [t for t in tiers if t.direction == "above"]
    above_tiers.sort(key=lambda t: t.threshold)

    if len(above_tiers) < 3:
        return violations

    for i in range(1, len(above_tiers) - 1):
        prev = above_tiers[i - 1]
        curr = above_tiers[i]
        next_t = above_tiers[i + 1]

        # Expected: prices should decline roughly linearly or convexly
        # Check if middle tier is way out of line
        expected = (prev.yes_price + next_t.yes_price) / 2
        actual = curr.yes_price
        gap = abs(actual - expected)

        if gap > 0.08:  # 8pp gap from interpolation
            violations.append(StructuralMispricing(
                group_name=group_name,
                violation_type="distribution_gap",
                description=(
                    "${:,.0f} tier at {:.1f}% but interpolation of neighbors suggests {:.1f}%. "
                    "Gap of {:.1f}pp."
                ).format(curr.threshold, actual * 100, expected * 100, gap * 100),
                markets_involved=[prev.market, curr.market, next_t.market],
                implied_edge=gap * 0.5,  # conservative
                confidence=0.6,
                trade_suggestion="{} YES on ${:,.0f} tier (currently {:.1f}%, expected ~{:.1f}%)".format(
                    "BUY" if actual < expected else "SELL",
                    curr.threshold, actual * 100, expected * 100,
                ),
            ))

    return violations


# ---------------------------------------------------------------------------
# Main checker
# ---------------------------------------------------------------------------

def find_structural_arbitrage(markets):
    """
    Run all structural checks on a set of markets.
    Returns list of StructuralMispricing.
    """
    groups = find_tier_groups(markets)
    all_violations = []

    for stem, tiers in groups.items():
        all_violations.extend(check_monotonicity(stem, tiers))
        all_violations.extend(check_sum_constraint(stem, tiers))
        all_violations.extend(check_distribution_gaps(stem, tiers))

    # Sort by edge * confidence
    all_violations.sort(key=lambda v: v.implied_edge * v.confidence, reverse=True)
    return all_violations, groups


def format_structural_report(violations, groups):
    """Format structural arbitrage results as a report."""
    lines = []
    lines.append("=" * 80)
    lines.append("  STRUCTURAL ARBITRAGE SCAN")
    lines.append("  {} tier groups found | {} violations detected".format(
        len(groups), len(violations)))
    lines.append("=" * 80)

    if not violations:
        lines.append("\n  No structural mispricings detected. Tier pricing is consistent.")
    else:
        for i, v in enumerate(violations):
            lines.append("")
            lines.append("  #{} [{}] {}".format(i + 1, v.violation_type.upper(), v.group_name[:50]))
            lines.append("  " + "-" * 70)
            lines.append("  {}".format(v.description))
            lines.append("  Implied edge: {:.1f}% | Confidence: {:.0f}%".format(
                v.implied_edge * 100, v.confidence * 100))
            lines.append("  Trade: {}".format(v.trade_suggestion))

    # Show tier structure for each group
    lines.append("")
    lines.append("=" * 80)
    lines.append("  TIER STRUCTURE")
    lines.append("=" * 80)

    for stem, tiers in groups.items():
        lines.append("\n  {} ({} tiers)".format(stem[:50], len(tiers)))
        total = 0
        for t in tiers:
            marker = ""
            if t.direction == "above":
                marker = "> ${:,.0f}".format(t.threshold)
            elif t.direction == "below":
                marker = "< ${:,.0f}".format(t.threshold)
            elif t.direction == "between":
                marker = "${:,.0f} - ${:,.0f}".format(t.lower_bound or 0, t.upper_bound or 0)
            lines.append("    {:>20s}  YES: {:.1f}%  Liq: ${:,.0f}".format(
                marker, t.yes_price * 100, t.market.liquidity))
            total += t.yes_price
        lines.append("    {:>20s}  SUM: {:.1f}%".format("", total * 100))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_pipeline import fetch_all_crypto_markets

    print("Fetching markets...", file=sys.stderr)
    markets = fetch_all_crypto_markets(limit_per_source=50)
    print("Found {} markets".format(len(markets)), file=sys.stderr)

    violations, groups = find_structural_arbitrage(markets)
    print(format_structural_report(violations, groups))
