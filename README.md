# Crypto Prediction Market Fair Value Pricer

Fair value odds pricer for crypto prediction markets with fractional Kelly sizing and trade recommendations. Focuses on **Polymarket** as the primary venue (Kalshi crypto books are currently empty). Uses **Deribit** options as an independent pricing signal instead of circular midpoint-based estimates.

## What This Does vs. Order-Flow Bots

Most prediction market bots predict *direction* from order flow (whale trades, volume spikes, signal agreement). This system predicts *fair value* from derivatives markets:

| Your Friend's Approach (Order Flow) | This System (Fair Value) |
|-------------------------------------|--------------------------|
| "Is a whale buying?" | "What does the options market imply?" |
| Volume Z-score anomalies | Deribit implied vol surface |
| Directional strength of trade flow | VRP (Volatility Risk Premium) |
| Signal agreement (whale + flow) | Structural arb (tier sums >100%) |
| Gates: confidence, spread, depth | Gates: edge threshold, Kelly cap |
| Kalshi-native | Polymarket-primary, Kalshi-aware |

The two approaches are **complementary**. Combining them would be more powerful than either alone.

## Signal Hierarchy

Recommendations are weighted by signal quality:

1. **Deribit IV** (weight 3.0) — Options market prices the exact question we're trading. Highest confidence.
2. **Structural Arbitrage** (weight 2.0) — Tier probability violations (e.g., 8 OpenSea FDV tiers summing to 249%).
3. **Cross-Platform Locked Arb** (weight 1.5) — Same question priced differently on Polymarket vs Kalshi. Near-riskless.
4. **Cross-Platform Consensus** (weight 1.0) — Weighted average across venues.
5. **Spread-Adjusted Midpoint** (weight 0.5) — Fallback, no real edge.

## API & Data Connection Status

| Source | Status | Auth | Role |
|--------|--------|------|------|
| Polymarket Gamma | **LIVE** | Public | Primary market fetcher (50+ active crypto markets) |
| Polymarket CLOB | **LIVE** | Public | Order book midpoints + spreads (top 15 enriched) |
| Kalshi | **AUTHED, empty books** | RSA-PSS | Ready for arb detection when liquidity arrives |
| Deribit | **LIVE** | Public | BTC/ETH/SOL options vol surface (878 active BTC options) |
| CoinGecko | **LIVE** | Public | Spot prices + historical vol (rate-limited fallback) |

## Paper-Inspired Enhancements

Integrations from Kakushadze & Serur's *151 Trading Strategies*:

| Strategy | Section | Implementation |
|----------|---------|----------------|
| Volatility Risk Premium | §7.4 | IV - RV tracked per asset, used as confidence multiplier (1.20x when options rich, 0.70x during fear spikes) |
| Put-Call Skew | §7.5 | Compares IV at 0.8× vs 1.2× spot to detect directional bias |
| Triangular Arbitrage | §8.5 | Applied to cross-platform prediction market pricing |
| Spread-Adjusted Kelly | §17.3 | `effective_kelly = kelly * (1 - spread/2)` prevents oversizing in illiquid markets |
| Dynamic Kelly | §3.18 | 6 confidence tiers from 0.10× (low) to 0.65× (high) |

## File Structure

```
crypto-odds-pricer/
├── config.py              # Central configuration
├── data_pipeline.py       # Polymarket Gamma + CLOB fetchers
├── kalshi_client.py       # Authenticated Kalshi client (RSA-PSS)
├── deribit_vol.py         # Implied vol surface, VRP, skew, option-implied probability
├── barrier_pricer.py      # GBM barrier model (CoinGecko-based fallback)
├── estimator.py           # Fair value aggregator with signal hierarchy
├── structural_arb.py      # Multi-tier constraint violation detector
├── kelly.py               # Dynamic fractional Kelly with spread discount
├── recommender.py         # Trade ranking with correlation grouping
├── persistence.py         # SQLite logging (recs, snapshots, calibration)
├── scheduler.py           # Cron-style runner with alerts
├── backtester.py          # Historical replay using Polymarket price history
├── optimizer.py           # Kelly fraction sweeps + calibration analysis
├── main.py                # CLI entry point
└── .secrets/              # Kalshi private key (gitignored)
```

## One-Command Setup

```bash
cd /Users/danielcataldo/crypto-odds-pricer
./run.sh          # opens interactive menu
./run.sh setup    # install deps, verify env
./run.sh paper    # run a paper trading cycle
./run.sh dashboard  # open web UI at http://localhost:8080
./run.sh help     # see all commands
```

## Manual Setup (alternative)

```bash
# 1. Install dependencies
pip3 install requests cryptography matplotlib flask

# 2. (Optional) Set Kalshi credentials
export KALSHI_API_KEY="your-key-id"
export KALSHI_PRIVATE_KEY_PATH="/path/to/private-key.pem"

# 3. Run
python3 main.py              # Full pipeline with Deribit
python3 main.py --fast       # Skip Deribit (faster, no edge signal)
python3 main.py --arb-only   # Only structural arb scan
python3 main.py --json       # Machine-readable output
python3 main.py --paper      # Paper-trade top recommendations and mark to market
python3 main.py --paper-status   # Show paper trading status

# 4. Dashboard (in another terminal)
python3 dashboard.py --port 8080
# Open http://localhost:8080
```

## Paper Trading Mode

Mirrors your friend's Kalshi bot simulation loop: simulates entering positions, marks them to market each cycle using live Polymarket CLOB best-bid data, tracks unrealized + realized P&L, closes expired markets, and reports win rate / Sharpe / max drawdown.

```
python3 main.py --paper                    # run 1 cycle (enters + marks)
python3 main.py --paper-status             # snapshot of current account
python3 paper_trader.py --history          # cycle-by-cycle log
python3 paper_trader.py --reset            # wipe and start over
```

Each cycle: (1) marks all open positions to best-bid, (2) closes expired markets, (3) enters up to N new positions from top recommendations, (4) snapshots account state. Starting bankroll: $1,000.

## Dashboard

`python3 dashboard.py` serves a web UI at `http://localhost:8080` with:

- Account value over time (line chart with starting-value reference)
- Total / cash / deployed / win rate / Sharpe / max drawdown metric cards
- Open positions table with mark-to-market unrealized P&L
- **Performance by signal source** — which signal types (Deribit, structural, cross-platform arb) are actually making money
- Closed positions with realized P&L
- Auto-refreshes every 10 seconds via `/api/*` JSON endpoints

Uses Flask + vanilla JS (no build step). API endpoints: `/api/metrics`, `/api/positions/open`, `/api/positions/closed`, `/api/signals`, `/api/history`.

## Order Book Depth Gate

`order_book.fetch_book_depth(token_id)` fetches the Polymarket CLOB book and returns top-of-book size, depth within 1%/3% of mid, spread, and total bid/ask size. Pass `check_book_depth=True` to `generate_recommendations()` to apply Gate 9 (your friend's bot — minimum 50 contracts top-of-book). Sizes the bet down proportionally if book is thinner than 3× target contracts, skips entirely below the floor.

## Example Output

```
--- Structural Arbitrage Scan ---
#1 [DISTRIBUTION_GAP] OpenSea FDV above one day after launch
   $100M tier at 65.8% but interpolation suggests 56.0%
   Implied edge: 4.9% | Confidence: 60%

--- Deribit IV ---
BITCOIN above $150,000: IV=47% model=4.8% mkt=9.5% edge=-4.7% VRP=+12pp

--- Trade Recommendations ---
#1 [polymarket] Will BTC hit $150k by Dec 2026?
   SELL YES @ 0.095 | Fair value: 0.048 | Edge: -4.7%
   Bet: $234 (2.3% of bankroll) | Confidence: 78%
   [DERIBIT IV] options-implied: 4.8% (IV=47%) | VRP=+12pp (options rich)
```

## Bankroll Management Gates

Every trade must pass:

- Edge threshold: |edge| ≥ 2.0%
- Kelly cap: ≤ 10% of bankroll per single market
- Group correlation cap: ≤ 15% of bankroll across correlated markets
- Confidence floor: signal confidence > 0
- Spread discount: position sized down as `1 - spread/2`
- Liquidity floor: market liquidity ≥ $5k

## Known Limitations

1. **Kalshi liquidity** — Their crypto markets (KXBTC, KXETH) have 365 listed contracts with 0 volume. Auth works, pipeline ready, just waiting on books to fill.
2. **Drift estimation** — Historical drift is unstable (90-day trailing can show -98%). Deribit IV sidesteps this, but non-BTC/ETH/SOL markets fall back to noisy GBM.
3. **Non-price questions** — "Will X happen?" markets (token launches, FDV, election-style) can't be priced by Deribit. System falls back to cross-market consensus or skips them.
4. **CoinGecko rate limits** — Free tier hits 429s under load. Batched via `prefetch_spot_prices()`.

## What Could Be Built Next

From the 151 Strategies paper, Tier 2 items not yet implemented:

- **Momentum confirmation filter** (§3.19 market-making) — Don't enter when short-horizon price movement disagrees with fair value signal
- **ANN drift estimator** (§18.2) — Replace broken historical drift with technical-indicator-based model
- **Dispersion-style paired tier trades** (§6.3) — Auto-execute the most overpriced/underpriced tier pair in a group
- **Sentiment signal** (§18.3) — Twitter Naive Bayes on crypto keywords as a tiebreaker

## For Handoff

If you're building Polymarket infrastructure separately, the immediately useful pieces from this repo:

1. `data_pipeline.fetch_polymarket_crypto_markets()` + `enrich_polymarket_clob()` — battle-tested Polymarket data fetcher with proper `clobTokenIds` parsing, spread/midpoint enrichment, and liquidity sorting
2. `deribit_vol.py` — full Deribit IV surface builder with VRP and skew (no auth needed)
3. `structural_arb.py` — detects tier sum violations (real edge, not directional guessing)
4. `estimator.detect_cross_platform_arbs()` — locked arb detector between venues
5. `kelly.py` — dynamic Kelly with confidence tiers and spread discount

All public APIs, no proprietary data sources.
