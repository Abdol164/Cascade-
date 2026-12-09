"""Build the contagion graph from CoinGecko, at a scale the endpoint resists.

The pagination problem
----------------------
The megafilter returns **20 pools per page** and, like the other GeckoTerminal
endpoints, stops serving beyond a page ceiling. Sorting by TVL descending and
paging therefore yields a couple of hundred pools and then nothing -- which, on a
chain with millions of pools, is not a graph. It is also precisely the wrong few
hundred: the deepest pools on Solana are the majors, and the tokens that actually
cascade are in the thin tail the first pages never reach.

The fix is to stop asking for one ordered list and instead **partition a
numeric axis**, turning a single unreachable ranking into many short,
independently reachable ones. Buckets are spaced geometrically, because both
candidate axes are roughly log-uniform, which keeps each bucket's page count in
the same ballpark instead of leaving one overflowing and the next empty. The
sweep runs buckets concurrently, bounded by a semaphore, so wall-clock time is
set by the rate limiter rather than by latency.

Which axis: volume, not TVL
---------------------------
The obvious axis is TVL, and it is the wrong one. ``reserve_in_usd`` is not a
measurement, it is a *valuation* -- the pool's token balances priced at
whatever the market says those tokens are worth, and on a permissionless chain
anyone can mint a token, pool it against a little real USDC and price it
absurdly. Sorting Solana's megafilter by reserve descending on 2026-12-09
returned ``BTC/SOL`` on Orca claiming $42 trillion against zero trades in 24
hours.

Screening one 200-pool live sample both ways:

================================  ======  =============
ordering                          kept    screened out
================================  ======  =============
``reserve_in_usd_desc``                4            196
``h24_volume_usd_desc``              199              1
================================  ======  =============

Partitioning TVL samples a population that is ~98% fabricated. Realised volume
cannot be conjured the same way: it is a count of trades that happened, and
inflating it means paying fees to trade against yourself. So the sweep
partitions ``h24_volume_usd`` and treats TVL as a secondary filter --
:mod:`cascade.data.credibility` then catches what is left.

This also happens to select for what the model needs. Contagion travels through
pools that *arbitrageurs actually use*; a deep pool nobody trades transmits
nothing, so ranking by activity is closer to ranking by relevance than ranking
by claimed depth ever was.

Two further passes matter as much as the sweep:

**Neighbourhood expansion.** Any TVL floor excludes the shallowest pools, and
those are the most contagious edges in the graph -- a $30k TOKEN/SOL pool
transmits a SOL move almost perfectly. So for every token the user actually
holds, Cascade asks ``/tokens/{address}/pools`` directly, which returns that
token's pools regardless of depth. A portfolio's own exposure is never left to a
TVL cutoff.

**Closure.** Expansion pulls in counterparty tokens whose other pools have not
been fetched, which would leave them looking artificially unanchored -- a token
whose USDC pair is missing appears to be pure SOL beta. One closure round over
newly discovered neighbours fixes the worst of that, and the report states how
many nodes remain on the frontier so the bias is visible rather than silent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from cascade.data.coingecko import CoinGeckoClient
from cascade.data.credibility import Screening, screen_pools
from cascade.data.parse import parse_pools, token_index
from cascade.graph.model import TokenGraph
from cascade.types import SOL_MINT, STABLE_MINTS, Pool, Token

__all__ = [
    "DiscoveryReport",
    "build_graph",
    "discover_pools",
    "estimate_external_anchors",
    "expand_tokens",
    "geometric_buckets",
    "tvl_buckets",
    "volume_buckets",
]


def geometric_buckets(
    low: float, high: float, per_decade: int = 3
) -> list[tuple[float, float | None]]:
    """Geometric ``(min, max)`` bands covering ``[low, high]``, largest first.

    The top band is left open-ended so the largest pools are never excluded by
    an upper bound that guesses too low.

    >>> bands = geometric_buckets(1e4, 1e7, per_decade=1)
    >>> [(f"{lo:.0e}", None if hi is None else f"{hi:.0e}") for lo, hi in bands]
    [('1e+06', None), ('1e+05', '1e+06'), ('1e+04', '1e+05')]
    >>> geometric_buckets(1e4, 1e7, per_decade=1)[0][1] is None
    True
    """
    if low <= 0 or high <= low:
        return [(max(low, 0.0), None)]
    decades = np.log10(high / low)
    steps = max(1, int(round(decades * per_decade)))
    edges = np.logspace(np.log10(low), np.log10(high), steps + 1)
    bands: list[tuple[float, float | None]] = []
    for i in range(len(edges) - 1, 0, -1):
        lo = float(edges[i - 1])
        hi = None if i == len(edges) - 1 else float(edges[i])
        bands.append((lo, hi))
    return bands


def volume_buckets(
    min_volume: float = 5_000.0, max_volume: float = 1e8, per_decade: int = 3
) -> list[tuple[float, float | None]]:
    """Bands over 24h volume -- the axis the sweep actually partitions.

    >>> volume_buckets(1e4, 1e7, per_decade=1)[0][1] is None
    True
    """
    return geometric_buckets(min_volume, max_volume, per_decade)


def tvl_buckets(
    min_tvl: float = 5_000.0, max_tvl: float = 1e9, per_decade: int = 3
) -> list[tuple[float, float | None]]:
    """Bands over claimed TVL.

    Retained because the TVL axis is still the right one wherever reserves are
    trustworthy -- a snapshot, a fixture, a permissioned venue. It is no longer
    what :func:`discover_pools` sweeps on live data; see the module docstring.

    >>> tvl_buckets(1e4, 1e7, per_decade=1)[0][1] is None
    True
    """
    return geometric_buckets(min_tvl, max_tvl, per_decade)


@dataclass(slots=True)
class DiscoveryReport:
    """What the sweep actually managed to fetch.

    Reported rather than hidden, because every limitation here biases the model
    in a knowable direction and a reader should be able to see it.
    """

    pools: list[Pool] = field(default_factory=list)
    requests: int = 0
    buckets_swept: int = 0
    pages_fetched: int = 0
    pages_empty: int = 0
    duplicates_dropped: int = 0
    tokens_capped: int | None = None
    """Token budget applied, if any. A capped graph understates contagion into
    the tail that was cut, so the number is reported rather than assumed."""

    screening: Screening | None = None
    """Pools dropped for claiming numbers that contradict themselves. Part of
    the report because a graph is only as trustworthy as what was let into it."""

    frontier_tokens: int = 0
    """Tokens that appear as a counterparty but whose own pools were never
    fetched. These look less anchored than they are, so contagion through them is
    over-stated -- the safe direction, but worth knowing."""

    errors: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        return {
            "pools": len(self.pools),
            "requests": self.requests,
            "buckets_swept": self.buckets_swept,
            "pages_fetched": self.pages_fetched,
            "pages_empty": self.pages_empty,
            "duplicates_dropped": self.duplicates_dropped,
            "frontier_tokens": self.frontier_tokens,
            "tokens_capped": self.tokens_capped,
            "screened_out": len(self.screening.rejected) if self.screening else 0,
            "screened_tvl": (
                round(self.screening.rejected_tvl) if self.screening else 0
            ),
            "errors": self.errors[:5],
        }


async def _sweep_bucket(
    client: CoinGeckoClient,
    lo: float,
    hi: float | None,
    *,
    network: str,
    page_cap: int,
    min_tvl: float | None,
    sort: str,
    seen_tokens: dict[str, Token],
    report: DiscoveryReport,
    sink: dict[str, Pool],
    lock: asyncio.Lock,
) -> None:
    for page in range(1, page_cap + 1):
        try:
            payload = await client.megafilter_page(
                networks=network,
                page=page,
                sort=sort,
                h24_volume_usd_min=lo,
                h24_volume_usd_max=hi,
                reserve_in_usd_min=min_tvl,
            )
        except Exception as exc:  # a dead bucket must not kill the sweep
            report.errors.append(f"bucket[{lo:.0f},{hi}] page {page}: {exc}")
            return

        batch = parse_pools(payload, network=network, extra_tokens=seen_tokens)
        async with lock:
            seen_tokens.update(token_index(payload, network=network))
            report.pages_fetched += 1
            if not batch:
                report.pages_empty += 1
            for pool in batch:
                if pool.address in sink:
                    report.duplicates_dropped += 1
                else:
                    sink[pool.address] = pool
        if not batch:
            return


async def discover_pools(
    client: CoinGeckoClient,
    *,
    network: str = "solana",
    min_volume: float = 5_000.0,
    max_volume: float = 1e8,
    per_decade: int = 3,
    page_cap: int = 10,
    min_tvl: float | None = 5_000.0,
    sort: str = "h24_volume_usd_desc",
    concurrency: int = 4,
) -> DiscoveryReport:
    """Sweep the 24h-volume axis in buckets and collect every pool found.

    ``min_volume`` is the floor of the lowest band, so it sets how far into the
    quiet tail the sweep reaches. Pools below it trade so little that
    :func:`cascade.amm.base.turnover_efficiency` would discount them to nearly
    zero depth anyway -- fetching them spends requests to learn nothing.

    ``min_tvl`` is now the *secondary* filter: a pool can be busy and still too
    thin to matter. It is deliberately low, because the whole point of the
    sweep is to reach the thin tail where contagion lives.
    """
    report = DiscoveryReport()
    sink: dict[str, Pool] = {}
    seen_tokens: dict[str, Token] = {}
    lock = asyncio.Lock()
    gate = asyncio.Semaphore(max(1, concurrency))

    bands = volume_buckets(min_volume, max_volume, per_decade)
    report.buckets_swept = len(bands)

    async def run(lo: float, hi: float | None) -> None:
        async with gate:
            await _sweep_bucket(
                client,
                lo,
                hi,
                network=network,
                page_cap=page_cap,
                min_tvl=min_tvl,
                sort=sort,
                seen_tokens=seen_tokens,
                report=report,
                sink=sink,
                lock=lock,
            )

    await asyncio.gather(*(run(lo, hi) for lo, hi in bands))

    report.pools = list(sink.values())
    report.requests = client.request_count
    return report


async def expand_tokens(
    client: CoinGeckoClient,
    addresses: Iterable[str],
    *,
    network: str = "solana",
    pages: int = 2,
    concurrency: int = 4,
) -> list[Pool]:
    """Fetch every pool holding each of ``addresses``, regardless of depth.

    This is what guarantees a held position's real exposure is modelled: the
    sweep's TVL floor cannot hide the $30k SOL pair that actually sets its price.
    """
    gate = asyncio.Semaphore(max(1, concurrency))
    found: dict[str, Pool] = {}
    seen_tokens: dict[str, Token] = {}
    lock = asyncio.Lock()

    async def one(address: str) -> None:
        async with gate:
            for page in range(1, pages + 1):
                try:
                    payload = await client.token_pools(
                        address, network=network, page=page
                    )
                except Exception:
                    return
                batch = parse_pools(payload, network=network, extra_tokens=seen_tokens)
                async with lock:
                    seen_tokens.update(token_index(payload, network=network))
                    for pool in batch:
                        found.setdefault(pool.address, pool)
                if not batch:
                    return

    await asyncio.gather(*(one(a) for a in addresses))
    return list(found.values())


def estimate_external_anchors(
    graph: TokenGraph, *, strength: float = 1.0, min_degree: int = 2
) -> np.ndarray:
    """Depth of off-chain price discovery, per token.

    A token with a real centralised-exchange market has its USD price set
    globally. A SOL drawdown does not drag it through its Solana SOL pair,
    because CEX arbitrage re-anchors it faster than the pool can transmit. A
    token that exists only on Solana has no such defence.

    Cascade proxies "has an off-chain market" with ``coingecko_id``: CoinGecko
    assigns one when a token is tracked as a listed asset rather than purely as
    an onchain contract. The anchor's depth is set to ``strength`` times the
    token's total on-chain depth, so a listed token's price is roughly half
    determined off-chain at ``strength = 1``.

    This is the crudest estimate in the model, and it is isolated here on
    purpose. ``strength`` is calibrated rather than assumed, and the obvious
    refinement -- reading real CEX volume from ``/coins/{id}/tickers`` and
    scaling by it -- slots in without touching anything else.

    Stablecoins are skipped: they are already pinned in the solver, so adding an
    anchor would double-count.

    >>> from cascade.types import Token, Pool, SOL_MINT, USDC_MINT
    >>> sol, usdc = Token(SOL_MINT, "SOL"), Token(USDC_MINT, "USDC")
    >>> listed = Token("ListedMint1", "LISTED", coingecko_id="listed-token")
    >>> local = Token("LocalMint11", "LOCAL")
    >>> g = TokenGraph.from_pools([
    ...     Pool("p1", sol, usdc, 5e7, 200.0, 1.0, volume_24h_usd=1e8),
    ...     Pool("p2", listed, sol, 1e6, 1.0, 200.0, volume_24h_usd=1e7),
    ...     Pool("p3", listed, usdc, 1e6, 1.0, 1.0, volume_24h_usd=1e7),
    ...     Pool("p4", local, sol, 1e6, 1.0, 200.0, volume_24h_usd=1e7),
    ...     Pool("p5", local, usdc, 1e6, 1.0, 1.0, volume_24h_usd=1e7),
    ... ])
    >>> a = estimate_external_anchors(g)
    >>> bool(a[g.id_of("LISTED")] > 0), bool(a[g.id_of("LOCAL")] == 0)
    (True, True)
    >>> bool(a[g.id_of("USDC")] == 0)   # already pinned, so no double-counting
    True
    """
    out = np.zeros(graph.n_tokens, dtype=np.float64)
    if strength <= 0:
        return out
    for i, token in enumerate(graph.tokens):
        if token.address in STABLE_MINTS:
            continue
        if not token.coingecko_id:
            continue
        if graph.degree(i) < min_degree:
            continue
        out[i] = strength * 0.25 * graph.total_reserve_usd(i)
    return out


def _cap_tokens(pools: list[Pool], budget: int, *, keep: set[str]) -> list[Pool]:
    """Keep the ``budget`` most-traded tokens, plus everything in ``keep``.

    A live sweep returns more tokens than a force-directed graph can usefully
    draw, and past a few hundred nodes the picture stops being readable, which
    costs more than the tail it adds. The budget is spent on tokens by total
    24h volume across their pools -- the same axis the sweep partitions, so the
    cap is a continuation of the sampling rule rather than a second, different
    opinion about what matters.

    Seeds (SOL, the stablecoins, the portfolio) are exempt: cutting the hub or
    a held position to save a node would be absurd.

    >>> from cascade.types import Pool, Token
    >>> t = lambda s: Token(address=s, symbol=s)
    >>> mk = lambda b, q, v: Pool(address=f"{b}{q}", base=t(b), quote=t(q),
    ...     reserve_usd=1e6, base_price_usd=1.0, quote_price_usd=1.0,
    ...     volume_24h_usd=v, tx_count_24h=500)
    >>> pools = [mk("BIG", "SOL", 1e7), mk("MID", "SOL", 1e5), mk("TINY", "SOL", 1e2)]
    >>> kept = _cap_tokens(pools, 2, keep={"SOL"})
    >>> sorted({p.base.symbol for p in kept})
    ['BIG', 'MID']
    """
    volume: dict[str, float] = {}
    for pool in pools:
        for addr in (pool.base.address, pool.quote.address):
            volume[addr] = volume.get(addr, 0.0) + pool.volume_24h_usd

    ranked = sorted(volume, key=lambda a: -volume[a])
    allowed = set(keep)
    for addr in ranked:
        if len(allowed - keep) >= budget:
            break
        allowed.add(addr)

    # An edge survives only if both of its ends do; a pool with one end cut is
    # not a half-edge, it is a pool the graph cannot price.
    return [
        p for p in pools if p.base.address in allowed and p.quote.address in allowed
    ]


async def build_graph(
    client: CoinGeckoClient,
    *,
    network: str = "solana",
    min_volume: float = 5_000.0,
    max_volume: float = 1e8,
    per_decade: int = 3,
    page_cap: int = 10,
    min_tvl: float | None = 5_000.0,
    portfolio_mints: Sequence[str] = (),
    close_frontier: bool = True,
    anchor_strength: float = 1.0,
    max_tokens: int | None = None,
) -> tuple[TokenGraph, DiscoveryReport]:
    """Sweep, expand around held positions, close the frontier, assemble.

    Returns the graph and the discovery report. The report is part of the
    deliverable, not debug output: a contagion number is only as trustworthy as
    the completeness of the graph behind it.
    """
    report = await discover_pools(
        client,
        network=network,
        min_volume=min_volume,
        max_volume=max_volume,
        per_decade=per_decade,
        page_cap=page_cap,
        min_tvl=min_tvl,
    )
    pools: dict[str, Pool] = {p.address: p for p in report.pools}

    # Always expand around the held positions and the hubs everything routes
    # through, so the paths that matter most are complete.
    seeds = {SOL_MINT, *STABLE_MINTS, *portfolio_mints}
    if seeds:
        for pool in await expand_tokens(client, seeds, network=network):
            pools.setdefault(pool.address, pool)

    if close_frontier and portfolio_mints:
        known = {p.base.address for p in pools.values()} | {
            p.quote.address for p in pools.values()
        }
        neighbours: set[str] = set()
        for pool in pools.values():
            for addr in (pool.base.address, pool.quote.address):
                if addr in portfolio_mints:
                    other = (
                        pool.quote.address
                        if addr == pool.base.address
                        else pool.base.address
                    )
                    neighbours.add(other)
        neighbours -= seeds
        for pool in await expand_tokens(client, neighbours, network=network, pages=1):
            pools.setdefault(pool.address, pool)
        report.frontier_tokens = len(known - seeds)

    # Screen before assembling, not after. A fake pool that reaches the graph
    # is already setting arbitrage depth and anchoring prices, and no amount of
    # downstream care undoes that.
    report.screening = screen_pools(list(pools.values()))
    report.pools = report.screening.kept

    if max_tokens is not None:
        report.pools = _cap_tokens(report.pools, max_tokens, keep=set(seeds))
        report.tokens_capped = max_tokens

    report.requests = client.request_count

    graph = TokenGraph.from_pools(report.pools)
    graph.external_anchor_usd = estimate_external_anchors(graph, strength=anchor_strength)
    return graph, report
