"""Live cascade detection over CoinGecko's WebSocket feed.

The real-time budget
--------------------
A tick arrives roughly every second per actively traded token. Re-running the
non-linear cascade on every tick is not possible and not necessary: what matters
in real time is *detecting* that a cascade has started and projecting it across
the portfolio, which the linear all-orders solve does in a single sparse
factorisation. The non-linear simulation is for scenario work, where a hundred
iterations costing a tenth of a second is free.

So the monitor runs two speeds:

* **Every tick** -- update prices and pool depth, cheaply. No solve.
* **On a trigger** -- when SOL has moved past a threshold since the reference, or
  when a watched pool's depth has dropped materially, re-solve the graph and emit
  a projection. Debounced, so a burst of ticks produces one projection rather
  than fifty.

Using the depth field
---------------------
``OnchainSimpleTokenPrice`` carries ``tr``, the token's total reserve across all
pools. That is more useful than it first appears: when liquidity providers pull
out mid-drawdown, ``tr`` falls, every edge touching that token thins, and
everything downstream transmits harder. Feeding it back into the graph means the
monitor is watching the thing that actually makes cascades accelerate, rather
than prices alone. A 20% SOL move into a graph that has just lost a third of its
depth is a different event from the same move yesterday.

Transport
---------
The connection is injected rather than constructed here, so the whole monitor can
be driven from a recorded or synthetic tick stream with no key and no network --
which is how it is tested. :class:`WebSocketFeed` is the real implementation.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from cascade.amm import CurveParams
from cascade.config import Settings, settings
from cascade.graph.model import TokenGraph
from cascade.sim import transmission as tx
from cascade.types import SOL_MINT

__all__ = [
    "Alert",
    "LiveMonitor",
    "Tick",
    "TickFeed",
    "WebSocketFeed",
    "parse_tick",
]


@dataclass(slots=True, frozen=True)
class Tick:
    """One price update from the ``OnchainSimpleTokenPrice`` channel."""

    network: str
    token_address: str
    price_usd: float
    total_reserve_usd: float | None = None
    timestamp: int = 0
    volume_24h_usd: float | None = None


def parse_tick(message: dict) -> Tick | None:
    """Decode a channel payload. Keys are the feed's short form.

    Returns ``None`` for control frames -- welcome, subscription confirmations,
    ping -- which share the socket with data.

    >>> parse_tick({"c": "G1", "n": "solana", "ta": "So111", "p": 205.4,
    ...             "tr": 1.2e9, "t": 1780840630})
    Tick(network='solana', token_address='So111', price_usd=205.4, total_reserve_usd=1200000000.0, timestamp=1780840630, volume_24h_usd=None)
    >>> parse_tick({"type": "welcome", "sid": "abc"}) is None
    True
    >>> parse_tick({"code": 2000, "message": "Subscription successful"}) is None
    True
    """
    if not isinstance(message, dict) or "ta" not in message or "p" not in message:
        return None
    try:
        price = float(message["p"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    reserve = message.get("tr")
    volume = message.get("v")
    return Tick(
        network=str(message.get("n") or "solana"),
        token_address=str(message["ta"]),
        price_usd=price,
        total_reserve_usd=float(reserve) if isinstance(reserve, (int, float)) else None,
        timestamp=int(message.get("t") or 0),
        volume_24h_usd=float(volume) if isinstance(volume, (int, float)) else None,
    )


class TickFeed(Protocol):
    """A source of ticks. Implemented by the real socket and by test doubles."""

    def stream(self, subscriptions: list[str]) -> AsyncIterator[Tick]:
        ...


@dataclass(slots=True)
class Alert:
    """A projected cascade, emitted when a trigger fires."""

    at: float
    reason: str
    sol_move_pct: float
    delta_pct: np.ndarray
    """Projected price move for every token in the graph."""

    depth_change_pct: float = 0.0
    """Change in watched tokens' total reserve since the reference, if observed."""

    worst: list[tuple[str, float]] = field(default_factory=list)
    portfolio_loss_pct: float | None = None
    solve_ms: float = 0.0

    def __str__(self) -> str:  # pragma: no cover - display only
        head = f"[{self.reason}] SOL {self.sol_move_pct:+.2f}%"
        if self.portfolio_loss_pct is not None:
            head += f" -> portfolio {self.portfolio_loss_pct:+.2f}%"
        tail = ", ".join(f"{s} {p:+.1f}%" for s, p in self.worst[:4])
        return f"{head}  ({self.solve_ms:.0f} ms)  {tail}"


class WebSocketFeed:
    """The real ``wss://stream.coingecko.com/v1`` connection.

    Protocol is ActionCable-style: subscribe to the channel, then send a
    ``set_tokens`` message naming ``network:address`` pairs. The server pings
    every 10 seconds and closes the connection if it goes 20 without a pong,
    which the ``websockets`` library answers automatically -- but reconnection is
    ours to handle, with backoff, because deployments drop every client at once
    and a tight retry loop from every client is how a reconnect storm starts.
    """

    CHANNEL = "OnchainSimpleTokenPrice"
    MAX_SUBSCRIPTIONS = 100

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or settings()

    async def stream(self, subscriptions: list[str]) -> AsyncIterator[Tick]:
        import websockets

        # Argument validation before environment: too many subscriptions is a
        # caller bug and should surface as one whether or not a key is present.
        if len(subscriptions) > self.MAX_SUBSCRIPTIONS:
            raise ValueError(
                f"{len(subscriptions)} subscriptions exceeds the per-channel "
                f"limit of {self.MAX_SUBSCRIPTIONS}; watch the portfolio's own "
                "tokens and its immediate counterparties, not the whole graph"
            )
        if not self.config.has_key:
            raise RuntimeError(
                "the WebSocket feed needs COINGECKO_API_KEY (Basic plan or above)"
            )

        url = f"{self.config.ws_url}?x_cg_pro_api_key={self.config.coingecko_api_key}"
        identifier = json.dumps({"channel": self.CHANNEL})
        backoff = 1.0

        while True:
            try:
                async with websockets.connect(url, ping_interval=None) as socket:
                    await socket.send(
                        json.dumps({"command": "subscribe", "identifier": identifier})
                    )
                    await socket.send(
                        json.dumps(
                            {
                                "command": "message",
                                "identifier": identifier,
                                "data": json.dumps(
                                    {
                                        "network_id:token_addresses": subscriptions,
                                        "action": "set_tokens",
                                    }
                                ),
                            }
                        )
                    )
                    backoff = 1.0
                    async for raw in socket:
                        try:
                            message = json.loads(raw)
                        except (TypeError, ValueError):
                            continue
                        tick = parse_tick(message)
                        if tick is not None:
                            yield tick
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(min(backoff, 60.0))
                backoff *= 2


class LiveMonitor:
    """Watch a graph, and project contagion the moment a shock arrives."""

    def __init__(
        self,
        graph: TokenGraph,
        *,
        params: CurveParams | None = None,
        positions: dict[str, float] | None = None,
        trigger_pct: float = 2.0,
        depth_trigger_pct: float = 10.0,
        debounce_seconds: float = 1.0,
    ) -> None:
        self.graph = graph
        self.params = params or CurveParams()
        self.positions = positions or {}
        self.trigger_pct = trigger_pct
        self.depth_trigger_pct = depth_trigger_pct
        self.debounce_seconds = debounce_seconds

        self.system = tx.build_system(graph, self.params)
        self.reference_price: dict[str, float] = {}
        self.latest_price: dict[str, float] = {}
        self.reference_reserve: dict[str, float] = {}
        self.latest_reserve: dict[str, float] = {}
        self._last_alert = 0.0
        self.ticks_seen = 0
        self.alerts_emitted = 0

    # -- subscriptions ------------------------------------------------------

    def subscriptions(self, network: str = "solana", limit: int = 100) -> list[str]:
        """``network:address`` strings to subscribe to, within the channel cap.

        SOL first -- it is the shock source and the one token that must never be
        dropped -- then held positions, then their highest-depth counterparties,
        which are the intermediaries second-order contagion travels through.
        """
        wanted: list[str] = [SOL_MINT]
        wanted += [m for m in self.positions if m not in wanted]

        neighbours: dict[str, float] = {}
        for mint in list(self.positions):
            try:
                tid = self.graph.id_of(mint)
            except KeyError:
                continue
            for e in self.graph.incident[tid]:
                other = self.graph.tokens[self.graph.counterparty_id(e, tid)]
                if other.address in wanted:
                    continue
                neighbours[other.address] = max(
                    neighbours.get(other.address, 0.0), self.graph.pools[e].reserve_usd
                )
        for address, _ in sorted(neighbours.items(), key=lambda kv: -kv[1]):
            if len(wanted) >= limit:
                break
            wanted.append(address)

        return [f"{network}:{a}" for a in wanted[:limit]]

    # -- state --------------------------------------------------------------

    def observe(self, tick: Tick) -> None:
        """Fold one tick into the monitor's state. No solve; this is the hot path."""
        self.ticks_seen += 1
        self.reference_price.setdefault(tick.token_address, tick.price_usd)
        self.latest_price[tick.token_address] = tick.price_usd
        if tick.total_reserve_usd is not None and tick.total_reserve_usd > 0:
            self.reference_reserve.setdefault(
                tick.token_address, tick.total_reserve_usd
            )
            self.latest_reserve[tick.token_address] = tick.total_reserve_usd

    def move_pct(self, address: str) -> float:
        base = self.reference_price.get(address)
        now = self.latest_price.get(address)
        if not base or not now:
            return 0.0
        return 100.0 * (now / base - 1.0)

    def depth_change_pct(self) -> float:
        """Weighted change in watched tokens' total reserve since the reference."""
        base = sum(self.reference_reserve.get(a, 0.0) for a in self.latest_reserve)
        now = sum(self.latest_reserve.values())
        if base <= 0:
            return 0.0
        return 100.0 * (now / base - 1.0)

    def rescale_depth(self) -> None:
        """Push observed reserve changes into the graph and rebuild the operator.

        This is what turns the monitor from a price watcher into a contagion
        watcher: when depth leaves the graph, the same price move transmits
        further, and the projection should reflect the graph as it is now rather
        than as it was at startup.
        """
        changed = False
        for address, now in self.latest_reserve.items():
            base = self.reference_reserve.get(address, 0.0)
            if base <= 0 or abs(now / base - 1.0) < 0.02:
                continue
            try:
                tid = self.graph.id_of(address)
            except KeyError:
                continue
            ratio = now / base
            for e in self.graph.incident[tid]:
                pool = self.graph.pools[e]
                # The token is one of two legs, so its reserve change moves
                # roughly half the pool's value.
                pool.reserve_usd *= 0.5 * (1.0 + ratio)
                changed = True
            self.reference_reserve[address] = now
        if changed:
            self.system = tx.build_system(self.graph, self.params)

    # -- triggers -----------------------------------------------------------

    def should_alert(self, now: float | None = None) -> str | None:
        now = now if now is not None else time.monotonic()
        if now - self._last_alert < self.debounce_seconds:
            return None
        sol_move = self.move_pct(SOL_MINT)
        if abs(sol_move) >= self.trigger_pct:
            return f"SOL moved {sol_move:+.2f}%"
        depth = self.depth_change_pct()
        if depth <= -self.depth_trigger_pct:
            return f"watched depth fell {depth:+.1f}%"
        return None

    def project(self, reason: str) -> Alert:
        """Re-solve the graph and project the move across every token."""
        started = time.perf_counter()
        self.rescale_depth()

        sol_move = self.move_pct(SOL_MINT)
        sol_id = self.graph.id_of(SOL_MINT)
        delta_log = tx.solve(self.system, {sol_id: math.log1p(sol_move / 100.0)})
        delta_pct = (np.exp(delta_log) - 1.0) * 100.0

        order = np.argsort(delta_log)
        worst = [
            (self.graph.tokens[i].symbol, float(delta_pct[i]))
            for i in order[:8]
        ]

        loss = None
        if self.positions:
            total = sum(self.positions.values())
            if total > 0:
                after = 0.0
                for mint, value in self.positions.items():
                    try:
                        tid = self.graph.id_of(mint)
                    except KeyError:
                        after += value
                        continue
                    after += value * (1.0 + delta_pct[tid] / 100.0)
                loss = 100.0 * (after / total - 1.0)

        self._last_alert = time.monotonic()
        self.alerts_emitted += 1
        return Alert(
            at=time.time(),
            reason=reason,
            sol_move_pct=sol_move,
            delta_pct=delta_pct,
            depth_change_pct=self.depth_change_pct(),
            worst=worst,
            portfolio_loss_pct=loss,
            solve_ms=1000.0 * (time.perf_counter() - started),
        )

    # -- the loop -----------------------------------------------------------

    async def run(
        self,
        feed: TickFeed,
        *,
        network: str = "solana",
        on_alert: Callable[[Alert], None] | None = None,
        max_ticks: int | None = None,
    ) -> list[Alert]:
        """Consume ticks and emit projections. Returns every alert raised.

        ``max_ticks`` bounds the run, which is what makes this testable against a
        finite recorded stream.
        """
        alerts: list[Alert] = []
        stream = feed.stream(self.subscriptions(network=network))
        try:
            async for tick in stream:
                self.observe(tick)
                reason = self.should_alert()
                if reason:
                    alert = self.project(reason)
                    alerts.append(alert)
                    if on_alert:
                        on_alert(alert)
                if max_ticks is not None and self.ticks_seen >= max_ticks:
                    break
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
        return alerts
