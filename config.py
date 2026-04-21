"""
Configuration for the crypto prediction market pricer.
"""

# --- API Endpoints ---
POLYMARKET_GAMMA_API = "https://gamma-api.polymarket.com"
POLYMARKET_CLOB_API = "https://clob.polymarket.com"

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"

# --- Crypto Tags / Filters ---
# Polymarket uses tag-based filtering; these are common crypto-related tags
POLYMARKET_CRYPTO_TAGS = ["crypto", "bitcoin", "ethereum", "solana", "defi"]

# Kalshi uses KXBTC/KXETH series tickers for crypto price markets
KALSHI_CRYPTO_CATEGORIES = ["KXBTC", "KXETH", "KXSOL", "KXDOGE", "KXBNB"]

# --- Kelly Criterion ---
KELLY_FRACTION = 0.25          # Quarter Kelly (conservative default)
MIN_EDGE_THRESHOLD = 0.02      # Only recommend trades with >= 2% edge
MIN_LIQUIDITY_USD = 5_000      # Skip illiquid markets
MAX_POSITION_PCT = 0.10        # Never risk more than 10% of bankroll on one market

# --- Bankroll ---
DEFAULT_BANKROLL = 10_000      # USD starting bankroll for sizing calculations

# --- Request Settings ---
REQUEST_TIMEOUT = 15           # seconds
MAX_RETRIES = 3
