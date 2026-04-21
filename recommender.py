"""
Trade recommendation engine.

Takes fair value estimates + Kelly sizing and produces ranked trade recommendations.
Uses dynamic Kelly, correlation grouping, and calibration-aware sizing.
"""

import re
from dataclasses import dataclass
from collections import defaultdict
from estimator import FairValueEstimate, estimate_all
from kelly import KellySizing, calculate_kelly
from data_pipeline import MarketData
from config import DEFAULT_BANKROLL, MIN_EDGE_THRESHOLD, MIN_LIQUIDITY_USD, MAX_POSITION_PCT


@dataclass
class TradeRecommendation:
    """A single actionable trade recommendation."""
    rank: int
    market: MarketData
    side: str                   # "YES" or "NO"
    market_price: float
    fair_value: float
    edge: float
    bet_amount: float
    kelly_fraction: float
    expected_value: float
    confidence: float
    reasoning: str
    group: str = ""             # correlation group name, if any
    kelly_mode: str = "dynamic"
    signal_source: str = "midpoint"  # "deribit", "structural", "cross_platform_arb", "cross_market", "midpoint"


# ---------------------------------------------------------------------------
# Correlation grouping (live version)
# ---------------------------------------------------------------------------

def _extract_event_stem(question):
    """Extract the core topic from a market question to detect related markets."""
    q = question.lower().strip()
    q = re.sub(r'[\$><=]+[\d,.]+[bmk]?\b', '', q)
    q = re.sub(r'\b\d+[\d,.]*\s*(billion|million|b|m|k|thousand)?\b', '', q)
    q = re.sub(r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\b', '', q)
    q = re.sub(r'\b\d{4}\b', '', q)
    q = re.sub(r'\b(by|before|after|on|in|the|a|an|will|be|to|of)\b', '', q)
    q = re.sub(r'[^\w\s]', '', q)
    q = re.sub(r'\s+', ' ', q).strip()
    return q


def _group_markets(markets):
    """Group markets by event stem. Returns {stem: [indices]}."""
    stem_map = defaultdict(list)
    for i, m in enumerate(markets):
        stem = _extract_event_stem(m.question)
        stem_map[stem].append(i)
    return {stem: indices for stem, indices in stem_map.items() if len(indices) > 1}


# ---------------------------------------------------------------------------
# Reasoning builder
# ---------------------------------------------------------------------------

def _build_reasoning(est, sizing, group_name=""):
    """Generate human-readable reasoning for the recommendation."""
    parts = []

    edge_pct = abs(sizing.edge) * 100
    parts.append("{:.1f}% edge on {} side".format(edge_pct, sizing.side))

    # Signal source badge
    source = getattr(est, 'signal_source', 'midpoint')
    source_labels = {
        "deribit": "DERIBIT IV",
        "structural": "STRUCTURAL ARB",
        "cross_market": "CROSS-MKT",
        "cross_platform_arb": "LOCKED ARB",
        "midpoint": "MIDPOINT ONLY",
    }
    parts.append("[{}]".format(source_labels.get(source, source)))

    # Deribit details
    if est.components.get("deribit_prob") is not None:
        parts.append("options-implied: {:.1f}% (IV={:.0f}%)".format(
            est.components["deribit_prob"] * 100,
            est.components.get("deribit_iv", 0) * 100))

        # VRP signal (§7.4)
        vrp = est.components.get("deribit_vrp")
        if vrp is not None:
            if vrp > 0.10:
                parts.append("VRP={:+.0f}pp (options rich)".format(vrp * 100))
            elif vrp < -0.05:
                parts.append("VRP={:+.0f}pp (fear spike)".format(vrp * 100))

        # Skew signal (§7.5)
        skew = est.components.get("deribit_skew")
        if skew is not None:
            if abs(skew) > 0.05:
                parts.append("skew={:+.0f}pp".format(skew * 100))

    # Cross-platform locked arb (§8.5)
    n_arbs = est.components.get("cross_platform_arbs", 0)
    if n_arbs > 0:
        arb_edge = est.components.get("best_arb_edge", 0)
        buy_plat = est.components.get("best_arb_buy_platform", "?")
        sell_plat = est.components.get("best_arb_sell_platform", "?")
        parts.append("LOCKED ARB: buy {}, sell {} ({:.1f}pp)".format(
            buy_plat, sell_plat, arb_edge * 100))

    n_matches = est.components.get("cross_market_n_matches", 0)
    if n_matches > 0 and n_arbs == 0:
        cross_val = est.components.get("cross_market")
        parts.append("cross-mkt ({}): {:.3f}".format(n_matches, cross_val))

    if est.market.spread is not None:
        if est.market.spread < 0.03:
            parts.append("tight spread")
        elif est.market.spread > 0.08:
            parts.append("wide spread (caution)")

    if est.market.volume_24h > 50_000:
        parts.append("high vol (${:,.0f})".format(est.market.volume_24h))
    elif est.market.volume_24h < 5_000:
        parts.append("low vol (${:,.0f})".format(est.market.volume_24h))

    if sizing.confidence > 0.7:
        parts.append("high confidence")
    elif sizing.confidence < 0.3:
        parts.append("low confidence")

    parts.append("{} Kelly".format(sizing.mode))

    if group_name:
        parts.append("best in group: '{}'".format(group_name[:30]))

    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def generate_recommendations(
    markets,
    bankroll=DEFAULT_BANKROLL,
    mode="dynamic",
    group_max_allocation=0.15,
    deribit_cache=None,
    structural_cache=None,
    check_book_depth=False,
    min_book_depth=50,
):
    """
    Full pipeline: estimate fair values, size with dynamic Kelly,
    apply correlation grouping, rank, and return recommendations.

    Args:
        check_book_depth: if True, fetches live order book for each market
                          with a positive Kelly bet and applies the depth gate.
                          Adds ~1 API call per candidate trade.
        min_book_depth: hard floor on top-of-book contracts (your friend's Gate 9)
    """
    # Step 1: Fair value estimation
    estimates = estimate_all(markets, deribit_cache=deribit_cache, structural_cache=structural_cache)

    # Step 2: Kelly sizing for all markets
    sized = []
    book_depth_cache = {}

    # First pass: size without depth check, to know which markets to fetch books for
    preliminary = []
    for est in estimates:
        ks = calculate_kelly(est, bankroll=bankroll, mode=mode)
        preliminary.append((est, ks))

    # For markets with positive bets, fetch order book depth (if enabled)
    if check_book_depth:
        from order_book import fetch_book_depth
        for est, ks in preliminary:
            if ks.side == "NO_BET" or ks.bet_amount <= 0:
                continue
            if est.market.source != "polymarket":
                continue  # depth gate only for CLOB markets
            token_id = est.market.metadata.get(
                "token_yes" if ks.side == "YES" else "token_no", ""
            )
            if token_id:
                depth = fetch_book_depth(token_id)
                if depth is not None:
                    book_depth_cache[est.market.market_id] = depth

    # Second pass: re-size with depth gate
    for est, ks in preliminary:
        depth = book_depth_cache.get(est.market.market_id) if check_book_depth else None
        if check_book_depth and ks.side != "NO_BET" and ks.bet_amount > 0:
            ks = calculate_kelly(
                est, bankroll=bankroll, mode=mode,
                book_depth=depth, min_book_depth=min_book_depth,
            )
        sized.append((est, ks))

    # Step 3: Detect correlated groups
    groups = _group_markets(markets)
    grouped_indices = set()
    for indices in groups.values():
        grouped_indices.update(indices)

    # Step 4: For correlated groups, keep only the best trade per group
    group_best = {}
    for stem, indices in groups.items():
        best_idx = None
        best_score = -1.0
        for i in indices:
            est, ks = sized[i]
            if ks.side == "NO_BET":
                continue
            if abs(ks.edge) < MIN_EDGE_THRESHOLD:
                continue
            if est.market.liquidity < MIN_LIQUIDITY_USD:
                continue
            score = ks.edge * ks.confidence
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx is not None:
            group_best[stem] = best_idx

    # Step 5: Build recommendations
    recommendations = []

    # Add best-in-group trades (with group allocation cap)
    for stem, idx in group_best.items():
        est, ks = sized[idx]
        # Cap group allocation
        capped_amount = min(ks.bet_amount, group_max_allocation * bankroll)
        rec = TradeRecommendation(
            rank=0,
            market=est.market,
            side=ks.side,
            market_price=ks.market_price,
            fair_value=ks.fair_value,
            edge=ks.edge,
            bet_amount=round(capped_amount, 2),
            kelly_fraction=capped_amount / bankroll,
            expected_value=ks.expected_value,
            confidence=ks.confidence,
            reasoning=_build_reasoning(est, ks, group_name=stem),
            group=stem,
            kelly_mode=ks.mode,
            signal_source=getattr(est, 'signal_source', 'midpoint'),
        )
        recommendations.append(rec)

    # Add ungrouped trades normally
    for i, (est, ks) in enumerate(sized):
        if i in grouped_indices:
            continue
        if ks.side == "NO_BET":
            continue
        if abs(ks.edge) < MIN_EDGE_THRESHOLD:
            continue
        if est.market.liquidity < MIN_LIQUIDITY_USD:
            continue

        rec = TradeRecommendation(
            rank=0,
            market=est.market,
            side=ks.side,
            market_price=ks.market_price,
            fair_value=ks.fair_value,
            edge=ks.edge,
            bet_amount=ks.bet_amount,
            kelly_fraction=ks.capped_fraction,
            expected_value=ks.expected_value,
            confidence=ks.confidence,
            reasoning=_build_reasoning(est, ks),
            kelly_mode=ks.mode,
            signal_source=getattr(est, 'signal_source', 'midpoint'),
        )
        recommendations.append(rec)

    # Step 6: Rank by risk-adjusted edge
    recommendations.sort(key=lambda r: r.edge * r.confidence, reverse=True)
    for i, rec in enumerate(recommendations):
        rec.rank = i + 1

    return recommendations


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def format_recommendations(recs, bankroll=DEFAULT_BANKROLL):
    """Format recommendations as a readable report."""
    if not recs:
        return "No actionable trades found. All markets are within fair value thresholds."

    grouped = [r for r in recs if r.group]
    ungrouped = [r for r in recs if not r.group]

    lines = []
    lines.append("=" * 80)
    lines.append("  CRYPTO PREDICTION MARKET TRADE RECOMMENDATIONS")
    lines.append("  Bankroll: ${:,.0f} | Mode: Dynamic + Correlated Kelly | {} trades".format(
        bankroll, len(recs)))
    lines.append("=" * 80)

    if grouped:
        lines.append("")
        lines.append("  Correlated groups detected: {}".format(len(set(r.group for r in grouped))))
        lines.append("  (Only the best trade per correlated group is shown)")

    total_exposure = 0.0

    for rec in recs:
        total_exposure += rec.bet_amount
        lines.append("")
        group_tag = "  [GROUP]" if rec.group else ""
        lines.append("  #{:<3d} [{}] {}{}".format(
            rec.rank, rec.market.source.upper(), rec.market.question, group_tag))
        lines.append("  {}".format("-" * 70))
        lines.append("  Side:         {}".format(rec.side))
        lines.append("  Market Price: {:.3f}  ({:.1f}%)".format(rec.market_price, rec.market_price * 100))
        lines.append("  Fair Value:   {:.3f}  ({:.1f}%)".format(rec.fair_value, rec.fair_value * 100))
        lines.append("  Edge:         {:+.3f}  ({:+.1f}%)".format(rec.edge, rec.edge * 100))
        lines.append("  EV per $1:    {:+.3f}".format(rec.expected_value))
        lines.append("  Bet Size:     ${:,.2f}  ({:.1f}% of bankroll)".format(
            rec.bet_amount, rec.kelly_fraction * 100))
        lines.append("  Confidence:   {:.0%}".format(rec.confidence))
        lines.append("  Reasoning:    {}".format(rec.reasoning))

    lines.append("")
    lines.append("-" * 80)
    lines.append("  Total Exposure: ${:,.2f} ({:.1f}% of bankroll)".format(
        total_exposure, total_exposure / bankroll * 100))
    lines.append("-" * 80)

    return "\n".join(lines)
