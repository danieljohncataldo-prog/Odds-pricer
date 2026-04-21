#!/usr/bin/env python3
"""
Kelly criterion optimizer.

1. Fraction sweep — find optimal Kelly fraction via backtest
2. Dynamic Kelly — scale fraction by confidence tier
3. Correlation grouping — detect related markets, allocate as a group
4. Calibration tracker — measure estimate accuracy and auto-adjust

Run: python3 optimizer.py --markets 40
"""

import sys
import json
import math
import re
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

from config import (
    DEFAULT_BANKROLL,
    MIN_EDGE_THRESHOLD,
    MAX_POSITION_PCT,
    KELLY_FRACTION,
)
from backtester import (
    fetch_resolved_crypto_markets,
    simulate_strategy,
    compute_backtest_results,
    ResolvedMarket,
    BacktestTrade,
    BacktestResult,
)


# =========================================================================
# 1. KELLY FRACTION SWEEP
# =========================================================================

def sweep_kelly_fractions(
    markets,
    fractions=None,
    bankroll=DEFAULT_BANKROLL,
    min_edge=MIN_EDGE_THRESHOLD,
):
    """
    Run the backtest at many Kelly fraction values and collect
    ROI, max drawdown, and Sharpe-like ratio for each.
    """
    if fractions is None:
        fractions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00]

    sweep_results = []
    for frac in fractions:
        trades = simulate_strategy(
            markets,
            bankroll=bankroll,
            kelly_frac=frac,
            min_edge=min_edge,
        )
        result = compute_backtest_results(trades, bankroll=bankroll)

        # Sharpe-like: mean P&L / std P&L per trade
        if result.total_trades > 1:
            pnls = [t.pnl for t in result.trades]
            mean_pnl = sum(pnls) / len(pnls)
            var_pnl = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
            std_pnl = math.sqrt(var_pnl) if var_pnl > 0 else 1.0
            sharpe = mean_pnl / std_pnl
        else:
            sharpe = 0.0

        # ROI / drawdown ratio
        roi_dd_ratio = (result.roi / (result.max_drawdown / bankroll)) if result.max_drawdown > 0 else 0.0

        sweep_results.append({
            "fraction": frac,
            "total_trades": result.total_trades,
            "hit_rate": result.hit_rate,
            "total_pnl": result.total_pnl,
            "roi": result.roi,
            "max_drawdown": result.max_drawdown,
            "sharpe": round(sharpe, 3),
            "roi_dd_ratio": round(roi_dd_ratio, 3),
            "avg_edge": result.avg_edge,
            "total_wagered": result.total_wagered,
        })

    return sweep_results


def find_optimal_fraction(sweep_results):
    """Pick the fraction that maximizes ROI/drawdown ratio."""
    best = max(sweep_results, key=lambda r: r["roi_dd_ratio"])
    return best


# =========================================================================
# 2. DYNAMIC KELLY — confidence-tiered fraction
# =========================================================================

CONFIDENCE_TIERS = [
    # (min_confidence, max_confidence, kelly_multiplier)
    (0.00, 0.25, 0.10),   # very low confidence → tenth Kelly
    (0.25, 0.40, 0.15),   # low confidence → ~sixth Kelly
    (0.40, 0.55, 0.25),   # medium confidence → quarter Kelly
    (0.55, 0.70, 0.35),   # medium-high → third Kelly
    (0.70, 0.85, 0.50),   # high confidence → half Kelly
    (0.85, 1.01, 0.65),   # very high confidence → two-thirds Kelly
]


def dynamic_kelly_fraction(confidence):
    """Map confidence score to a Kelly fraction multiplier."""
    for lo, hi, frac in CONFIDENCE_TIERS:
        if lo <= confidence < hi:
            return frac
    return 0.25  # default


def simulate_dynamic_kelly(
    markets,
    bankroll=DEFAULT_BANKROLL,
    min_edge=MIN_EDGE_THRESHOLD,
    max_pos=MAX_POSITION_PCT,
):
    """
    Same as simulate_strategy but uses dynamic Kelly fraction
    based on confidence tier instead of a fixed fraction.
    """
    from backtester import _simple_fair_value, _kelly_size
    from datetime import datetime

    all_trades = []

    for rm in markets:
        n = len(rm.history)
        entry_indices = [int(n * 0.25), int(n * 0.50), int(n * 0.75)]

        for idx in entry_indices:
            if idx < 2 or idx >= n:
                continue

            current_price = rm.history[idx]["p"]
            ts = rm.history[idx]["t"]
            entry_date = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")

            if current_price <= 0.02 or current_price >= 0.98:
                continue

            fair_val = _simple_fair_value(rm.history, idx, window=5)
            if fair_val is None:
                continue

            edge_yes = fair_val - current_price
            edge_no = (1.0 - fair_val) - (1.0 - current_price)

            if abs(edge_yes) > abs(edge_no) and edge_yes > min_edge:
                side = "YES"
                edge = edge_yes
            elif edge_no > min_edge:
                side = "NO"
                edge = edge_no
            else:
                continue

            # Estimate confidence from market characteristics
            confidence = _estimate_confidence(rm, idx)

            # Dynamic fraction based on confidence
            frac = dynamic_kelly_fraction(confidence)

            kelly_f, bet_amt = _kelly_size(
                fair_val, current_price, side,
                bankroll, frac, max_pos,
            )
            # Also apply confidence scaling on top
            bet_amt *= confidence
            kelly_f *= confidence

            if bet_amt <= 0:
                continue

            if side == "YES":
                won = rm.resolved_yes == 1.0
                payout = bet_amt / current_price if won else 0.0
            else:
                won = rm.resolved_yes == 0.0
                payout = bet_amt / (1.0 - current_price) if won else 0.0

            pnl = payout - bet_amt

            trade = BacktestTrade(
                question=rm.question,
                entry_date=entry_date,
                side=side,
                entry_price=current_price if side == "YES" else 1.0 - current_price,
                fair_value=fair_val if side == "YES" else 1.0 - fair_val,
                edge=edge,
                kelly_fraction=kelly_f,
                bet_amount=round(bet_amt, 2),
                outcome=1.0 if won else 0.0,
                pnl=round(pnl, 2),
                days_to_resolution=n - idx,
            )
            all_trades.append(trade)

    return all_trades


def _estimate_confidence(rm, idx):
    """
    Estimate confidence for a historical market at a point in time.
    Uses: price volatility, history depth, volume proxy.
    """
    # Price volatility over recent window
    start = max(0, idx - 10)
    prices = [rm.history[i]["p"] for i in range(start, idx)]
    if len(prices) < 2:
        return 0.3

    mean_p = sum(prices) / len(prices)
    var_p = sum((p - mean_p) ** 2 for p in prices) / len(prices)
    volatility = math.sqrt(var_p)

    # Lower vol = higher confidence (price has stabilized)
    vol_score = max(0.2, 1.0 - volatility * 5)

    # History depth — more history = more confident
    depth_score = min(1.0, len(rm.history) / 100.0)

    # Position in market lifetime — middle is better than extremes
    life_pct = idx / len(rm.history)
    life_score = 1.0 - 2 * abs(life_pct - 0.5)  # peaks at 0.5

    confidence = (vol_score * 0.5 + depth_score * 0.3 + life_score * 0.2)
    return max(0.05, min(1.0, confidence))


# =========================================================================
# 3. CORRELATION GROUPING
# =========================================================================

def _extract_event_stem(question):
    """
    Extract the 'stem' of a market question to detect related markets.
    e.g. "MegaETH FDV >$600M..." and "MegaETH FDV >$2B..." share stem "megaeth fdv".
    """
    q = question.lower().strip()
    # Remove price/threshold targets
    q = re.sub(r'[\$><=]+[\d,.]+[bmk]?\b', '', q)
    q = re.sub(r'\b\d+[\d,.]*\s*(billion|million|b|m|k)\b', '', q)
    # Remove date fragments
    q = re.sub(r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\b', '', q)
    q = re.sub(r'\b\d{4}\b', '', q)
    q = re.sub(r'\b(by|before|after|on|in)\b', '', q)
    # Clean up
    q = re.sub(r'[^\w\s]', '', q)
    q = re.sub(r'\s+', ' ', q).strip()
    return q


def group_correlated_markets(markets):
    """
    Group markets by their event stem.
    Returns dict of {stem: [market_indices]}.
    """
    stem_map = defaultdict(list)
    for i, rm in enumerate(markets):
        stem = _extract_event_stem(rm.question)
        stem_map[stem].append(i)

    # Only keep groups with 2+ markets
    return {stem: indices for stem, indices in stem_map.items() if len(indices) > 1}


def simulate_correlated_kelly(
    markets,
    bankroll=DEFAULT_BANKROLL,
    min_edge=MIN_EDGE_THRESHOLD,
    max_pos=MAX_POSITION_PCT,
    group_max_allocation=0.15,
):
    """
    Kelly with correlation awareness.

    For correlated market groups (same event, different thresholds),
    allocate a group-level budget and distribute within the group
    to the highest edge trade only.
    """
    from backtester import _simple_fair_value, _kelly_size
    from datetime import datetime

    groups = group_correlated_markets(markets)

    # Build a set of market indices that belong to a group
    grouped_indices = set()
    for indices in groups.values():
        grouped_indices.update(indices)

    all_trades = []

    # --- Process grouped markets: pick best trade per group per entry ---
    for stem, indices in groups.items():
        group_markets = [markets[i] for i in indices]

        # For each entry timing, pick the single best trade in the group
        for entry_pct in [0.25, 0.50, 0.75]:
            best_trade = None
            best_edge = 0.0

            for rm in group_markets:
                n = len(rm.history)
                idx = int(n * entry_pct)
                if idx < 2 or idx >= n:
                    continue

                current_price = rm.history[idx]["p"]
                ts = rm.history[idx]["t"]
                entry_date = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")

                if current_price <= 0.02 or current_price >= 0.98:
                    continue

                fair_val = _simple_fair_value(rm.history, idx, window=5)
                if fair_val is None:
                    continue

                edge_yes = fair_val - current_price
                edge_no = (1.0 - fair_val) - (1.0 - current_price)

                if abs(edge_yes) > abs(edge_no) and edge_yes > min_edge:
                    side = "YES"
                    edge = edge_yes
                elif edge_no > min_edge:
                    side = "NO"
                    edge = edge_no
                else:
                    continue

                confidence = _estimate_confidence(rm, idx)
                frac = dynamic_kelly_fraction(confidence)

                kelly_f, bet_amt = _kelly_size(
                    fair_val, current_price, side,
                    bankroll, frac, min(max_pos, group_max_allocation),
                )
                bet_amt *= confidence
                kelly_f *= confidence

                if bet_amt <= 0:
                    continue

                risk_adj_edge = edge * confidence

                if risk_adj_edge > best_edge:
                    if side == "YES":
                        won = rm.resolved_yes == 1.0
                        payout = bet_amt / current_price if won else 0.0
                    else:
                        won = rm.resolved_yes == 0.0
                        payout = bet_amt / (1.0 - current_price) if won else 0.0

                    best_edge = risk_adj_edge
                    best_trade = BacktestTrade(
                        question=rm.question,
                        entry_date=entry_date,
                        side=side,
                        entry_price=current_price if side == "YES" else 1.0 - current_price,
                        fair_value=fair_val if side == "YES" else 1.0 - fair_val,
                        edge=edge,
                        kelly_fraction=kelly_f,
                        bet_amount=round(bet_amt, 2),
                        outcome=1.0 if won else 0.0,
                        pnl=round(payout - bet_amt, 2),
                        days_to_resolution=n - idx,
                    )

            if best_trade is not None:
                all_trades.append(best_trade)

    # --- Process ungrouped markets normally with dynamic Kelly ---
    for i, rm in enumerate(markets):
        if i in grouped_indices:
            continue

        n = len(rm.history)
        for entry_pct in [0.25, 0.50, 0.75]:
            idx = int(n * entry_pct)
            if idx < 2 or idx >= n:
                continue

            current_price = rm.history[idx]["p"]
            ts = rm.history[idx]["t"]
            entry_date = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")

            if current_price <= 0.02 or current_price >= 0.98:
                continue

            fair_val = _simple_fair_value(rm.history, idx, window=5)
            if fair_val is None:
                continue

            edge_yes = fair_val - current_price
            edge_no = (1.0 - fair_val) - (1.0 - current_price)

            if abs(edge_yes) > abs(edge_no) and edge_yes > min_edge:
                side = "YES"
                edge = edge_yes
            elif edge_no > min_edge:
                side = "NO"
                edge = edge_no
            else:
                continue

            confidence = _estimate_confidence(rm, idx)
            frac = dynamic_kelly_fraction(confidence)

            kelly_f, bet_amt = _kelly_size(
                fair_val, current_price, side,
                bankroll, frac, max_pos,
            )
            bet_amt *= confidence
            kelly_f *= confidence

            if bet_amt <= 0:
                continue

            if side == "YES":
                won = rm.resolved_yes == 1.0
                payout = bet_amt / current_price if won else 0.0
            else:
                won = rm.resolved_yes == 0.0
                payout = bet_amt / (1.0 - current_price) if won else 0.0

            all_trades.append(BacktestTrade(
                question=rm.question,
                entry_date=entry_date,
                side=side,
                entry_price=current_price if side == "YES" else 1.0 - current_price,
                fair_value=fair_val if side == "YES" else 1.0 - fair_val,
                edge=edge,
                kelly_fraction=kelly_f,
                bet_amount=round(bet_amt, 2),
                outcome=1.0 if won else 0.0,
                pnl=round(payout - bet_amt, 2),
                days_to_resolution=n - idx,
            ))

    return all_trades


# =========================================================================
# 4. CALIBRATION TRACKER
# =========================================================================

@dataclass
class CalibrationBucket:
    """Tracks accuracy within a probability range."""
    range_lo: float
    range_hi: float
    predicted_avg: float
    actual_avg: float
    count: int
    overconfidence: float   # positive = overconfident, negative = underconfident


def compute_calibration(trades):
    """
    Measure how well-calibrated our probability estimates are.
    Groups trades into probability buckets and compares predicted vs actual.
    """
    buckets_def = [
        (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0),
    ]

    buckets = []
    for lo, hi in buckets_def:
        bucket_trades = [t for t in trades if lo <= t.fair_value < hi]
        if not bucket_trades:
            buckets.append(CalibrationBucket(lo, hi, 0, 0, 0, 0))
            continue

        predicted = sum(t.fair_value for t in bucket_trades) / len(bucket_trades)
        actual = sum(t.outcome for t in bucket_trades) / len(bucket_trades)

        buckets.append(CalibrationBucket(
            range_lo=lo,
            range_hi=hi,
            predicted_avg=round(predicted, 3),
            actual_avg=round(actual, 3),
            count=len(bucket_trades),
            overconfidence=round(predicted - actual, 3),
        ))

    return buckets


def calibration_adjustment(calibration_buckets):
    """
    Compute a global adjustment factor based on calibration.
    If we're systematically overconfident, reduce the Kelly fraction.
    """
    total_weight = 0
    weighted_overconf = 0

    for b in calibration_buckets:
        if b.count == 0:
            continue
        weighted_overconf += b.overconfidence * b.count
        total_weight += b.count

    if total_weight == 0:
        return 1.0

    avg_overconf = weighted_overconf / total_weight

    # If overconfident by X%, reduce Kelly fraction by 2X%
    # (aggressive correction because overconfidence compounds)
    adjustment = max(0.3, min(1.5, 1.0 - 2.0 * avg_overconf))
    return round(adjustment, 3)


# =========================================================================
# VISUALIZATION
# =========================================================================

def generate_optimizer_charts(
    sweep_results,
    static_result,
    dynamic_result,
    correlated_result,
    calibration,
    output_dir=".",
):
    """Generate the full optimizer comparison dashboard."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.suptitle(
        "Kelly Criterion Optimization Dashboard",
        fontsize=18, fontweight="bold", y=0.98,
    )

    # --- 1. Fraction Sweep: ROI vs Fraction (top left) ---
    ax1 = axes[0][0]
    fracs = [r["fraction"] for r in sweep_results]
    rois = [r["roi"] * 100 for r in sweep_results]
    dds = [r["max_drawdown"] for r in sweep_results]

    color1 = "tab:blue"
    ax1.bar(range(len(fracs)), rois, color=color1, alpha=0.7, width=0.4)
    ax1.set_xticks(range(len(fracs)))
    ax1.set_xticklabels(["{:.0f}%".format(f * 100) for f in fracs], fontsize=9)
    ax1.set_xlabel("Kelly Fraction")
    ax1.set_ylabel("ROI (%)", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_title("Fraction Sweep: ROI & Drawdown", fontsize=13, fontweight="bold")

    ax1b = ax1.twinx()
    color2 = "tab:red"
    ax1b.plot(range(len(fracs)), dds, color=color2, marker="o", linewidth=2)
    ax1b.set_ylabel("Max Drawdown ($)", color=color2)
    ax1b.tick_params(axis="y", labelcolor=color2)
    ax1.grid(True, alpha=0.3)

    # Mark optimal
    best = find_optimal_fraction(sweep_results)
    best_idx = fracs.index(best["fraction"])
    ax1.bar(best_idx, rois[best_idx], color="gold", alpha=0.9, width=0.4,
            label="Optimal: {:.0f}%".format(best["fraction"] * 100))
    ax1.legend(loc="upper left")

    # --- 2. Fraction Sweep: Sharpe-like & ROI/DD ratio (top center) ---
    ax2 = axes[0][1]
    sharpes = [r["sharpe"] for r in sweep_results]
    ratios = [r["roi_dd_ratio"] for r in sweep_results]

    ax2.plot(fracs, sharpes, marker="s", color="purple", linewidth=2, label="Sharpe-like")
    ax2.plot(fracs, ratios, marker="^", color="orange", linewidth=2, label="ROI/DD Ratio")
    ax2.set_xlabel("Kelly Fraction")
    ax2.set_ylabel("Score")
    ax2.set_title("Risk-Adjusted Metrics by Fraction", fontsize=13, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=best["fraction"], color="gold", linestyle="--", alpha=0.7)

    # --- 3. Strategy Comparison: equity curves (top right) ---
    ax3 = axes[0][2]
    strategies = [
        ("Fixed 25% Kelly", static_result, "tab:blue"),
        ("Dynamic Kelly", dynamic_result, "tab:green"),
        ("Correlated Kelly", correlated_result, "tab:purple"),
    ]
    for label, result, color in strategies:
        if result.total_trades == 0:
            continue
        pnls = [e[1] for e in result.equity_curve]
        ax3.plot(range(len(pnls)), pnls, label=label, linewidth=2, color=color)

    ax3.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax3.set_title("Strategy Comparison: Equity Curves", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Trade #")
    ax3.set_ylabel("Cumulative P&L ($)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # --- 4. Strategy Comparison: bar chart (bottom left) ---
    ax4 = axes[1][0]
    labels = ["Fixed\n25% Kelly", "Dynamic\nKelly", "Correlated\nKelly"]
    results = [static_result, dynamic_result, correlated_result]

    roi_vals = [r.roi * 100 for r in results]
    dd_vals = [r.max_drawdown for r in results]
    trade_counts = [r.total_trades for r in results]

    x = range(len(labels))
    width = 0.35
    bars1 = ax4.bar([i - width / 2 for i in x], roi_vals, width, label="ROI (%)", color="steelblue")
    ax4.set_ylabel("ROI (%)")
    ax4.set_xticks(list(x))
    ax4.set_xticklabels(labels)
    ax4.set_title("Strategy Comparison: ROI", fontsize=13, fontweight="bold")
    ax4.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar, val in zip(bars1, roi_vals):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 "{:.1f}%".format(val), ha="center", fontweight="bold", fontsize=10)

    ax4b = ax4.twinx()
    bars2 = ax4b.bar([i + width / 2 for i in x], dd_vals, width, label="Max DD ($)", color="salmon", alpha=0.7)
    ax4b.set_ylabel("Max Drawdown ($)")
    ax4b.legend(loc="upper right")
    ax4.legend(loc="upper left")

    # --- 5. Calibration Plot (bottom center) ---
    ax5 = axes[1][1]
    # Perfect calibration line
    ax5.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")

    cal_x = [(b.range_lo + b.range_hi) / 2 for b in calibration if b.count > 0]
    cal_pred = [b.predicted_avg for b in calibration if b.count > 0]
    cal_actual = [b.actual_avg for b in calibration if b.count > 0]
    cal_counts = [b.count for b in calibration if b.count > 0]

    if cal_x:
        sizes = [max(50, c * 30) for c in cal_counts]
        ax5.scatter(cal_pred, cal_actual, s=sizes, c="steelblue", alpha=0.7,
                    edgecolors="white", linewidth=1, zorder=5)
        # Label each point with count
        for px, py, cnt in zip(cal_pred, cal_actual, cal_counts):
            ax5.annotate("n={}".format(cnt), (px, py), textcoords="offset points",
                         xytext=(8, 5), fontsize=9, color="gray")

    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    ax5.set_xlabel("Predicted Probability")
    ax5.set_ylabel("Actual Outcome Rate")
    ax5.set_title("Calibration: Predicted vs Actual", fontsize=13, fontweight="bold")
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_aspect("equal")

    # --- 6. Summary Table (bottom right) ---
    ax6 = axes[1][2]
    ax6.axis("off")

    cal_adj = calibration_adjustment(calibration)
    avg_overconf = sum(b.overconfidence * b.count for b in calibration if b.count > 0)
    total_cal = sum(b.count for b in calibration if b.count > 0)
    avg_overconf = avg_overconf / total_cal if total_cal > 0 else 0

    rows = [
        ["", "Fixed Kelly", "Dynamic", "Correlated"],
        ["Trades", str(static_result.total_trades), str(dynamic_result.total_trades), str(correlated_result.total_trades)],
        ["Hit Rate", "{:.1f}%".format(static_result.hit_rate * 100), "{:.1f}%".format(dynamic_result.hit_rate * 100), "{:.1f}%".format(correlated_result.hit_rate * 100)],
        ["Total P&L", "${:,.0f}".format(static_result.total_pnl), "${:,.0f}".format(dynamic_result.total_pnl), "${:,.0f}".format(correlated_result.total_pnl)],
        ["ROI", "{:.1f}%".format(static_result.roi * 100), "{:.1f}%".format(dynamic_result.roi * 100), "{:.1f}%".format(correlated_result.roi * 100)],
        ["Max DD", "${:,.0f}".format(static_result.max_drawdown), "${:,.0f}".format(dynamic_result.max_drawdown), "${:,.0f}".format(correlated_result.max_drawdown)],
        ["ROI/DD", "{:.2f}".format(static_result.roi / (static_result.max_drawdown / DEFAULT_BANKROLL) if static_result.max_drawdown > 0 else 0), "{:.2f}".format(dynamic_result.roi / (dynamic_result.max_drawdown / DEFAULT_BANKROLL) if dynamic_result.max_drawdown > 0 else 0), "{:.2f}".format(correlated_result.roi / (correlated_result.max_drawdown / DEFAULT_BANKROLL) if correlated_result.max_drawdown > 0 else 0)],
        ["", "", "", ""],
        ["Optimal Fraction", "{:.0f}%".format(best["fraction"] * 100), "", ""],
        ["Calibration Adj.", "{}x".format(cal_adj), "", ""],
        ["Avg Overconfidence", "{:+.1f}%".format(avg_overconf * 100), "", ""],
    ]

    table = ax6.table(
        cellText=rows[1:],
        colLabels=rows[0],
        loc="center",
        cellLoc="center",
        colWidths=[0.28, 0.24, 0.24, 0.24],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)

    for j in range(4):
        table[0, j].set_facecolor("#2c3e50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Highlight best ROI/DD
    roi_dds = [
        static_result.roi / (static_result.max_drawdown / DEFAULT_BANKROLL) if static_result.max_drawdown > 0 else 0,
        dynamic_result.roi / (dynamic_result.max_drawdown / DEFAULT_BANKROLL) if dynamic_result.max_drawdown > 0 else 0,
        correlated_result.roi / (correlated_result.max_drawdown / DEFAULT_BANKROLL) if correlated_result.max_drawdown > 0 else 0,
    ]
    best_col = roi_dds.index(max(roi_dds)) + 1
    for row_idx in [3, 4, 6]:  # P&L, ROI, ROI/DD rows
        table[row_idx, best_col].set_facecolor("#d4edda")

    ax6.set_title("Optimization Summary", fontsize=13, fontweight="bold", pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = "{}/optimizer_results.png".format(output_dir)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Dashboard saved to: {}".format(path), file=sys.stderr)
    return path


# =========================================================================
# MAIN
# =========================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimize Kelly criterion parameters")
    parser.add_argument("--markets", type=int, default=30)
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL)
    parser.add_argument("--min-edge", type=float, default=MIN_EDGE_THRESHOLD)
    parser.add_argument("--output-dir", default="/Users/danielcataldo/crypto-odds-pricer")
    args = parser.parse_args()

    # Fetch resolved markets
    resolved = fetch_resolved_crypto_markets(limit=args.markets)
    if not resolved:
        print("No resolved markets found.", file=sys.stderr)
        sys.exit(1)

    # --- 1. Fraction Sweep ---
    print("\n=== KELLY FRACTION SWEEP ===", file=sys.stderr)
    sweep = sweep_kelly_fractions(resolved, bankroll=args.bankroll, min_edge=args.min_edge)
    best = find_optimal_fraction(sweep)
    print("Optimal fraction: {:.0f}% Kelly (ROI/DD ratio: {:.3f})".format(
        best["fraction"] * 100, best["roi_dd_ratio"]), file=sys.stderr)

    print("\n  Frac   | Trades | Hit%  |   ROI   | Max DD   | Sharpe | ROI/DD", file=sys.stderr)
    print("  " + "-" * 68, file=sys.stderr)
    for r in sweep:
        marker = " <-- BEST" if r["fraction"] == best["fraction"] else ""
        print("  {:5.0f}% | {:5d}  | {:4.1f}% | {:+6.1f}% | ${:7,.0f} | {:5.3f}  | {:5.3f}{}".format(
            r["fraction"] * 100, r["total_trades"], r["hit_rate"] * 100,
            r["roi"] * 100, r["max_drawdown"], r["sharpe"], r["roi_dd_ratio"], marker,
        ), file=sys.stderr)

    # --- 2. Static baseline ---
    print("\n=== STATIC KELLY (25%) ===", file=sys.stderr)
    static_trades = simulate_strategy(resolved, bankroll=args.bankroll, kelly_frac=0.25, min_edge=args.min_edge)
    static_result = compute_backtest_results(static_trades, bankroll=args.bankroll)
    print("  Trades: {} | P&L: ${:,.0f} | ROI: {:.1f}% | DD: ${:,.0f}".format(
        static_result.total_trades, static_result.total_pnl,
        static_result.roi * 100, static_result.max_drawdown), file=sys.stderr)

    # --- 3. Dynamic Kelly ---
    print("\n=== DYNAMIC KELLY ===", file=sys.stderr)
    dynamic_trades = simulate_dynamic_kelly(resolved, bankroll=args.bankroll, min_edge=args.min_edge)
    dynamic_result = compute_backtest_results(dynamic_trades, bankroll=args.bankroll)
    print("  Trades: {} | P&L: ${:,.0f} | ROI: {:.1f}% | DD: ${:,.0f}".format(
        dynamic_result.total_trades, dynamic_result.total_pnl,
        dynamic_result.roi * 100, dynamic_result.max_drawdown), file=sys.stderr)

    # --- 4. Correlation-aware Kelly ---
    print("\n=== CORRELATED KELLY ===", file=sys.stderr)
    groups = group_correlated_markets(resolved)
    print("  Detected {} correlated groups:".format(len(groups)), file=sys.stderr)
    for stem, indices in groups.items():
        print("    '{}' ({} markets)".format(stem[:50], len(indices)), file=sys.stderr)

    corr_trades = simulate_correlated_kelly(resolved, bankroll=args.bankroll, min_edge=args.min_edge)
    corr_result = compute_backtest_results(corr_trades, bankroll=args.bankroll)
    print("  Trades: {} | P&L: ${:,.0f} | ROI: {:.1f}% | DD: ${:,.0f}".format(
        corr_result.total_trades, corr_result.total_pnl,
        corr_result.roi * 100, corr_result.max_drawdown), file=sys.stderr)

    # --- 5. Calibration ---
    print("\n=== CALIBRATION ===", file=sys.stderr)
    # Use the dynamic Kelly trades for calibration
    cal = compute_calibration(dynamic_trades)
    adj = calibration_adjustment(cal)
    print("  Calibration adjustment factor: {}x".format(adj), file=sys.stderr)
    print("  Bucket  | Predicted | Actual | Count | Overconf", file=sys.stderr)
    print("  " + "-" * 52, file=sys.stderr)
    for b in cal:
        if b.count == 0:
            continue
        print("  {:.0f}-{:.0f}%  |   {:.1f}%    | {:.1f}%  |  {:3d}  | {:+.1f}%".format(
            b.range_lo * 100, b.range_hi * 100,
            b.predicted_avg * 100, b.actual_avg * 100,
            b.count, b.overconfidence * 100,
        ), file=sys.stderr)

    # --- 6. Generate dashboard ---
    print("\n=== GENERATING DASHBOARD ===", file=sys.stderr)
    generate_optimizer_charts(
        sweep, static_result, dynamic_result, corr_result, cal,
        output_dir=args.output_dir,
    )

    print("\nDone.", file=sys.stderr)
