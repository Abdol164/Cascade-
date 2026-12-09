"""Async CoinGecko client for the endpoints Cascade depends on.

Endpoint map
------------
=========================================  ==================================
Purpose                                    Endpoint
=========================================  ==================================
Discover the graph                         ``/onchain/pools/megafilter``
Discover without an Analyst key            ``/onchain/networks/{n}/pools``
Expand a token's neighbourhood             ``/onchain/networks/{n}/tokens/{a}/pools``
Calibrate against history                  ``/onchain/networks/{n}/pools/{a}/ohlcv/{tf}``
Reconstruct a specific cascade             ``/onchain/networks/{n}/pools/{a}/trades``
Track depth leaving a pool                 ``/onchain/networks/{n}/pools/{a}/liquidity_events``
Mark a portfolio to market                 ``/onchain/simple/networks/{n}/token_price/{a}``
SOL's own USD history                      ``/coins/{id}/market_chart``
=========================================  ==================================

Operational notes that shaped this module
-----------------------------------------
* **The megafilter pages 20 at a time.** Building a few thousand pools is
  therefore a hundred-plus sequential requests, which is why pagination,
  rate-limiting and caching all live here rather than being sprinkled over the
  callers.
* **Rate limits are enforced client-side.** A 429 halfway through pagination
  leaves a partially built graph, and a partially built graph is worse than no
  graph: it silently omits edges, and every missing edge makes a portfolio look
  better diversified than it is. Staying under the ceiling is cheaper than
  detecting the damage afterwards.
* **Offline is the default.** With ``CASCADE_OFFLINE=true`` the client refuses to
  touch the network and serves recorded snapshots instead, so the engine, the
  tests and the demo all run without a key.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any

import httpx

from cascade.config import Settings, settings
from cascade.data.cache import DiskCache

__all__ = ["CoinGeckoClient", "OfflineError", "RateLimiter"]


class OfflineError(RuntimeError):
    """Raised when offline mode is on and no recorded response is available."""


class RateLimiter:
    """Simple async token bucket.

    Refills continuously rather than in discrete windows, so a burst at the start
    of a minute cannot exhaust the allowance and stall the next hundred requests.
    """

    def __init__(self, per_minute: int) -> None:
        self.capacity = max(1.0, float(per_minute))
        self.tokens = self.capacity
        self.refill_per_sec = self.capacity / 60.0
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                self.tokens = min(
                    self.capacity, self.tokens + (now - self.updated) * self.refill_per_sec
                )
                self.updated = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                await asyncio.sleep((1.0 - self.tokens) / self.refill_per_sec)


class CoinGeckoClient:
    """Thin, cached, rate-limited wrapper over the endpoints Cascade uses.

    Use as an async context manager::

        async with CoinGeckoClient() as cg:
            pools = await cg.megafilter_page(networks="solana", page=1)
    """

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or settings()
        self.cache = DiskCache(self.config.cache_dir, self.config.cascade_cache_ttl)
        self.limiter = RateLimiter(self.config.cascade_rpm)
        self._client: httpx.AsyncClient | None = None
        self.request_count = 0

    async def __aenter__(self) -> CoinGeckoClient:
        if not self.config.cascade_offline:
            self._client = httpx.AsyncClient(
                base_url=self.config.base_url,
                headers={"Accept": "application/json", **self.config.auth_header},
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=True,
            )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- transport ----------------------------------------------------------

    async def _get(
        self, path: str, params: dict[str, Any] | None = None, *, retries: int = 4
    ) -> dict[str, Any]:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        key = DiskCache.key_for(path, params)

        cached = self.cache.get(key)
        if cached is not None:
            return cached

        if self.config.cascade_offline:
            raise OfflineError(
                f"offline mode: no cached response for {path} {params}. "
                "Record a snapshot with `cascade snapshot`, or set "
                "CASCADE_OFFLINE=false once COINGECKO_API_KEY is configured."
            )
        if self._client is None:
            raise RuntimeError("CoinGeckoClient must be used as an async context manager")

        delay = 1.0
        last_error: Exception | None = None
        for attempt in range(retries):
            await self.limiter.acquire()
            try:
                response = await self._client.get(path, params=params)
                self.request_count += 1
            except httpx.HTTPError as exc:  # transport-level
                last_error = exc
            else:
                if response.status_code == 200:
                    body = response.json()
                    self.cache.set(key, body)
                    return body
                # 429 and 5xx are worth waiting out; 4xx otherwise is not.
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("retry-after")
                    wait = float(retry_after) if retry_after else delay
                    last_error = httpx.HTTPStatusError(
                        f"{response.status_code} from {path}",
                        request=response.request,
                        response=response,
                    )
                    await asyncio.sleep(min(wait, 30.0))
                    delay *= 2
                    continue
                response.raise_for_status()
            if attempt < retries - 1:
                await asyncio.sleep(delay)
                delay *= 2

        raise RuntimeError(f"GET {path} failed after {retries} attempts: {last_error}")

    # -- discovery ----------------------------------------------------------

    async def megafilter_page(
        self,
        *,
        networks: str = "solana",
        page: int = 1,
        sort: str = "reserve_in_usd_desc",
        reserve_in_usd_min: float | None = None,
        reserve_in_usd_max: float | None = None,
        h24_volume_usd_min: float | None = None,
        h24_volume_usd_max: float | None = None,
        dexes: str | None = None,
        include: str = "base_token,quote_token,dex,network",
    ) -> dict[str, Any]:
        """One page of ``/onchain/pools/megafilter`` (20 pools).

        ``reserve_in_usd_max`` is the key to getting past the endpoint's page
        ceiling: see :func:`cascade.data.discover.discover_pools`.
        """
        return await self._get(
            "/onchain/pools/megafilter",
            {
                "networks": networks,
                "page": page,
                "sort": sort,
                "reserve_in_usd_min": reserve_in_usd_min,
                "reserve_in_usd_max": reserve_in_usd_max,
                "h24_volume_usd_min": h24_volume_usd_min,
                "h24_volume_usd_max": h24_volume_usd_max,
                "dexes": dexes,
                "include": include,
            },
        )

    async def top_pools(
        self,
        *,
        network: str = "solana",
        page: int = 1,
        sort: str = "h24_volume_usd_desc",
        include: str = "base_token,quote_token,dex",
    ) -> dict[str, Any]:
        """``/onchain/networks/{network}/pools`` -- the demo-tier fallback."""
        return await self._get(
            f"/onchain/networks/{network}/pools",
            {"page": page, "sort": sort, "include": include},
        )

    async def token_pools(
        self,
        token_address: str,
        *,
        network: str = "solana",
        page: int = 1,
        include: str = "base_token,quote_token,dex",
    ) -> dict[str, Any]:
        """Every pool holding a token -- how the graph grows outward.

        This is the endpoint that finds the thin pairs the megafilter's TVL floor
        excludes, and those are exactly the edges a contagion model must not
        miss.
        """
        return await self._get(
            f"/onchain/networks/{network}/tokens/{token_address}/pools",
            {"page": page, "include": include},
        )

    # -- history ------------------------------------------------------------

    async def pool_ohlcv(
        self,
        pool_address: str,
        *,
        network: str = "solana",
        timeframe: str = "hour",
        aggregate: str = "1",
        before_timestamp: int | None = None,
        limit: int = 1000,
        currency: str = "usd",
        token: str = "base",
    ) -> dict[str, Any]:
        """OHLCV for a pool, in USD or denominated in the pool's own quote token.

        ``currency="token"`` is the one that makes calibration rigorous. It
        returns the **pool-internal ratio** rather than a USD price, which
        separates the two things a USD series confounds:

        * the quote token's own USD move, which the pool transmits mechanically,
        * the ratio move, which is what arbitrage actually did about it.

        A TOKEN/SOL pool whose ratio held flat through a 20% SOL drawdown
        transmitted the full shock -- pass-through 1.0 -- and one whose ratio rose
        20% absorbed all of it. Measuring that directly is far better than trying
        to infer transmission from two separate USD series, and it is what
        :mod:`cascade.calibrate` fits against.
        """
        return await self._get(
            f"/onchain/networks/{network}/pools/{pool_address}/ohlcv/{timeframe}",
            {
                "aggregate": aggregate,
                "before_timestamp": before_timestamp,
                "limit": limit,
                "currency": currency,
                "token": token,
            },
        )

    async def pool_trades(
        self,
        pool_address: str,
        *,
        network: str = "solana",
        trade_volume_in_usd_greater_than: float | None = None,
    ) -> dict[str, Any]:
        """Recent trades -- used to reconstruct how a specific cascade spread."""
        return await self._get(
            f"/onchain/networks/{network}/pools/{pool_address}/trades",
            {"trade_volume_in_usd_greater_than": trade_volume_in_usd_greater_than},
        )

    async def liquidity_events(
        self,
        pool_address: str,
        *,
        network: str = "solana",
        kind: str | None = None,
        volume_in_usd_greater_than: float | None = None,
        per_page: int = 100,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Mints and burns of liquidity.

        When LPs pull out, an edge's depth falls and everything downstream of it
        transmits harder. This is what pins down the ``lp_flight`` term in
        :func:`cascade.sim.cascade.simulate` from observation rather than
        assumption.
        """
        return await self._get(
            f"/onchain/networks/{network}/pools/{pool_address}/liquidity_events",
            {
                "kind": kind,
                "volume_in_usd_greater_than": volume_in_usd_greater_than,
                "per_page": per_page,
                "cursor": cursor,
            },
        )

    async def token_prices(
        self, addresses: Sequence[str], *, network: str = "solana"
    ) -> dict[str, Any]:
        """Spot USD prices for up to 100 mints in one call."""
        joined = ",".join(addresses)
        return await self._get(
            f"/onchain/simple/networks/{network}/token_price/{joined}",
            {"include_market_cap": "true", "include_24hr_vol": "true"},
        )

    async def coin_market_chart(
        self, coin_id: str = "solana", *, days: str = "90", vs_currency: str = "usd"
    ) -> dict[str, Any]:
        """``/coins/{id}/market_chart`` -- the clean reference series for SOL.

        Used to locate historical drawdown events. CoinGecko's aggregated price
        is a better event detector than any single pool, which carries its own
        idiosyncratic noise.
        """
        return await self._get(
            f"/coins/{coin_id}/market_chart",
            {"vs_currency": vs_currency, "days": days},
        )

    # -- snapshots ----------------------------------------------------------

    def save_snapshot(self, name: str, payload: Any) -> None:
        """Persist a payload under ``data/snapshots`` for offline replay."""
        self.config.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.snapshot_dir / f"{name}.json"
        path.write_text(json.dumps(payload))

    def load_snapshot(self, name: str) -> Any:
        path = self.config.snapshot_dir / f"{name}.json"
        if not path.exists():
            raise OfflineError(f"no snapshot named {name!r} in {self.config.snapshot_dir}")
        return json.loads(path.read_text())

    def stats(self) -> dict[str, Any]:
        return {
            "requests": self.request_count,
            "offline": self.config.cascade_offline,
            **self.cache.stats(),
        }
