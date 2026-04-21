"""
Fractional Kelly criterion bet sizer.

Given a fair value probability and market odds, calculates optimal position size
as a fraction of bankroll, subject to risk constraints.

Supports three modes:
  - Fixed fractional Kelly (original)
  - Dynamic Kelly (confidence-tiered)
  - Correlated Kelly (group-aware allocation)
"""

from dataclasses import dataclass
from estimator import FairValueEstimate
from config import KELLY_FRACTION, MIN_EDGE_THRESHOLD, MAX_POSITION_PCT


# ---------------------------------------------------------------------------
# Dynamic Kelly confidence tiers
# ---------------------------------------------------------------------------

CONFIDENCE_TIERS = [
    # (min_confidence, max_confidence, kelly_multiplier)
    (0.00, 0.25, 0.10),   # very low confidence -> tenth Kelly
    (0.25, 0.40, 0.15),   # low confidence -> ~sixth Kelly
    (0.40, 0.55, 0.25),   # medium confidence -> quarter Kelly
    (0.55, 0.70, 0.35),   # medium-high -> third Kelly
    (0.70, 0.85, 0.50),   # high confidence -> half Kelly
    (0.85, 1.01, 0.65),   # very high confidence -> two-thirds Kelly
]


def dynamic_kelly_fraction(confidence):
    """Map confidence score to a Kelly fraction multiplier."""
    for lo, hi, frac in CONFIDENCE_TIERS:
        if lo <= confidence < hi:
            return frac
    return 0.25


@dataclass
class KellySizing:
    """Output of Kelly criterion calculation."""
    side: str                   # "YES" or "NO" or "NO_BET"
    edge: float                 # our estimated edge (positive = favorable)
    market_price: float         # price we'd pay
    fair_value: float           # our estimated true probability
    full_kelly_fraction: float  # optimal fraction of bankroll (full Kelly)
    sized_fraction: float       # after applying Kelly fraction multiplier
    capped_fraction: float      # after applying max position cap
    bet_amount: float           # dollar amount to bet given bankroll
    expected_value: float       # expected profit per dollar risked
    confidence: float           # from the fair value estimate
    mode: str = "fixed"         # "fixed", "dynamic", or "correlated"


def kelly_fraction_calc(p, odds):
    """
    Classic Kelly formula: f* = (bp - q) / b

    Args:
        p: estimated true probability of winning
        odds: decimal odds (payout per $1 bet, including stake)
              For a binary market at price c, odds = 1/c

    Returns:
        Optimal fraction of bankroll to wager (can be negative = don't bet)
    """
    if odds <= 1.0 or p <= 0 or p >= 1:
        return 0.0

    b = odds - 1.0    # net profit per $1 if you win
    q = 1.0 - p       # probability of losing

    f_star = (b * p - q) / b
    return f_star


def _pick_side(estimate):
    """Evaluate both YES and NO sides and pick the one with positive edge."""
    yes_price = estimate.market.yes_price
    yes_fair = estimate.fair_value_yes
    yes_edge = yes_fair - yes_price

    no_price = estimate.market.no_price
    no_fair = estimate.fair_value_no
    no_edge = no_fair - no_price

    if yes_edge > no_edge and yes_edge > 0:
        return "YES", yes_edge, yes_price, yes_fair
    elif no_edge > 0:
        return "NO", no_edge, no_price, no_fair
    else:
        return None, max(yes_edge, no_edge), yes_price, yes_fair


def _no_bet(edge, price, fair, confidence):
    """Return a NO_BET sizing result."""
    return KellySizing(
        side="NO_BET", edge=edge, market_price=price, fair_value=fair,
        full_kelly_fraction=0.0, sized_fraction=0.0, capped_fraction=0.0,
        bet_amount=0.0, expected_value=0.0, confidence=confidence,
    )


def calculate_kelly(
    estimate,
    bankroll,
    fraction=KELLY_FRACTION,
    min_edge=MIN_EDGE_THRESHOLD,
    max_position=MAX_POSITION_PCT,
    mode="dynamic",
    book_depth=None,
    min_book_depth=50,
):
    """
    Calculate bet size for a market.

    Modes:
      - "fixed":   static fractional Kelly (original behavior)
      - "dynamic": confidence-tiered Kelly fraction (recommended)

    Args:
        book_depth: optional BookDepth for order book-aware sizing.
                    If provided, applies a liquidity gate (your friend's Gate 9).
        min_book_depth: hard floor on top-of-book contracts. Below this, no bet.
    """
    side, edge, price, fair = _pick_side(estimate)

    if side is None or abs(edge) < min_edge:
        return _no_bet(edge, price, fair, estimate.confidence)

    # Full Kelly
    decimal_odds = 1.0 / price if price > 0 else 0.0
    full_kelly = kelly_fraction_calc(fair, decimal_odds)

    # Apply fraction based on mode
    if mode == "dynamic":
        frac = dynamic_kelly_fraction(estimate.confidence)
    else:
        frac = fraction

    sized = full_kelly * frac

    # Confidence scaling (always applied)
    sized *= estimate.confidence

    # Spread-adjusted Kelly (§17.3 of Kakushadze & Serur):
    # Account for the fact that you can't exit at mid — you'd cross
    # the spread. Effective Kelly should discount by half the spread.
    spread = estimate.market.spread
    if spread is not None and spread > 0:
        # effective_kelly = kelly * (1 - spread/2)
        # Wide spreads (>8%) reduce sizing significantly
        spread_discount = max(0.5, 1.0 - spread / 2.0)
        sized *= spread_discount

    # Cap at max position size
    capped = min(max(sized, 0.0), max_position)

    bet_amount = capped * bankroll

    # Order book depth gate (Gate 9 from your friend's bot)
    # Applied after sizing so the gate sees the actual bet we want to place
    if book_depth is not None:
        from order_book import depth_gate_multiplier
        depth_mult = depth_gate_multiplier(
            book_depth,
            min_contracts=min_book_depth,
            target_bet_usd=bet_amount,
            entry_price=price,
        )
        if depth_mult <= 0.0:
            return _no_bet(edge, price, fair, estimate.confidence)
        bet_amount = bet_amount * depth_mult
        capped = capped * depth_mult

    # Expected value per dollar
    ev = (fair / price - 1.0) if price > 0 else 0.0

    return KellySizing(
        side=side,
        edge=edge,
        market_price=price,
        fair_value=fair,
        full_kelly_fraction=full_kelly,
        sized_fraction=sized,
        capped_fraction=capped,
        bet_amount=round(bet_amount, 2),
        expected_value=ev,
        confidence=estimate.confidence,
        mode=mode,
    )
