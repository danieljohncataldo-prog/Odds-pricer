"""
Kalshi authenticated API client.

Kalshi requires RSA-PSS signed requests. To set up:
  1. Generate an RSA key pair:
     openssl genrsa -out kalshi_private.pem 4096
     openssl rsa -in kalshi_private.pem -pubout -out kalshi_public.pem
  2. Upload the public key to your Kalshi account (Settings -> API Keys)
  3. Set environment variables:
     export KALSHI_API_KEY="your-api-key-id"
     export KALSHI_PRIVATE_KEY_PATH="/path/to/kalshi_private.pem"

This module gracefully degrades — if credentials are missing,
it returns empty results instead of crashing.
"""

import os
import sys
import time
import hashlib
import base64
import requests
from datetime import datetime, timezone

from config import KALSHI_API, KALSHI_CRYPTO_CATEGORIES, REQUEST_TIMEOUT
from data_pipeline import MarketData

# Try to import cryptography for RSA signing
try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False


class KalshiClient:
    """Authenticated Kalshi API client with RSA-PSS request signing."""

    def __init__(self):
        self.api_key = os.environ.get("KALSHI_API_KEY", "")
        self.private_key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
        self.base_url = KALSHI_API
        self._private_key = None
        self._authenticated = False

        if self.api_key and self.private_key_path and HAS_CRYPTO:
            try:
                with open(self.private_key_path, "rb") as f:
                    self._private_key = serialization.load_pem_private_key(f.read(), password=None)
                self._authenticated = True
            except Exception as e:
                print("  Kalshi: could not load private key: {}".format(e), file=sys.stderr)

    @property
    def is_authenticated(self):
        return self._authenticated

    def _sign_request(self, method, path, timestamp_ms):
        """Generate RSA-PSS signature for Kalshi API request."""
        if not self._private_key:
            return None

        message = "{}{}{}".format(timestamp_ms, method.upper(), path)
        signature = self._private_key.sign(
            message.encode("utf-8"),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(signature).decode("utf-8")

    def _request(self, method, path, params=None):
        """Make an authenticated request to Kalshi API."""
        url = "{}{}".format(self.base_url, path)
        timestamp_ms = str(int(time.time() * 1000))

        headers = {}
        if self._authenticated:
            sig = self._sign_request(method, "/trade-api/v2" + path, timestamp_ms)
            headers = {
                "KALSHI-ACCESS-KEY": self.api_key,
                "KALSHI-ACCESS-SIGNATURE": sig,
                "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
                "Content-Type": "application/json",
            }

        try:
            resp = requests.request(
                method, url,
                params=params if method == "GET" else None,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            return {}

    def get_crypto_markets(self, limit=100):
        """Fetch open crypto markets from Kalshi."""
        markets = []

        for category in KALSHI_CRYPTO_CATEGORIES:
            data = self._request("GET", "/markets", params={
                "limit": min(200, limit),
                "status": "open",
                "series_ticker": category,
            })

            for mkt in data.get("markets", []):
                yes_ask = mkt.get("yes_ask") or mkt.get("last_price") or 0
                if isinstance(yes_ask, (int, float)):
                    yes_price = float(yes_ask) / 100.0
                else:
                    continue

                if yes_price <= 0.01 or yes_price >= 0.99:
                    continue

                no_price = 1.0 - yes_price

                # Spread
                bid = mkt.get("yes_bid")
                ask = mkt.get("yes_ask")
                spread = None
                if bid is not None and ask is not None:
                    spread = (float(ask) - float(bid)) / 100.0

                md = MarketData(
                    source="kalshi",
                    market_id=mkt.get("ticker", ""),
                    question=mkt.get("title", ""),
                    yes_price=yes_price,
                    no_price=no_price,
                    midpoint=yes_price,
                    spread=spread,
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

    def get_orderbook(self, ticker, depth=10):
        """Get order book for a specific market."""
        data = self._request("GET", "/markets/{}/orderbook".format(ticker), params={"depth": depth})
        return data

    def get_market(self, ticker):
        """Get details for a specific market."""
        data = self._request("GET", "/markets/{}".format(ticker))
        return data.get("market", {})


# Singleton instance
_client = None


def get_kalshi_client():
    """Get or create the Kalshi client singleton."""
    global _client
    if _client is None:
        _client = KalshiClient()
    return _client
