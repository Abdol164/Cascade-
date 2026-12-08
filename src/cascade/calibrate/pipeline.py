"""Gather calibration observations -- from CoinGecko, or synthetically.

Two paths into the same :class:`~cascade.calibrate.measure.ObservationSet`:

:func:`collect_observations`
    The real one. Detects SOL drawdowns from the aggregated price series, then
    pulls each pool's ratio series around each event and measures realised
    pass-through. Needs a key.

:func:`synthetic_observations`
    Generates observations from the model itself under a *known* parameter set,
    with noise. This is how the fitter is validated without any network access:
    if the optimiser cannot recover parameters it generated the data from, it
    will certainly not recover them from the market, and knowing which of those
    two failed matters. It also exposes identifiability -- some parameters simply
    cannot be pinned down by pass-through data alone, and it is better to find
    that out from a controlled experiment than to report a confident fitted
    value that the data never constrained.
"""

from __future__ import annotations

import asyncio
import math

import numpy as np

from cascade.amm import CurveParams
from cascade.calibrate.events import Drawdown, detect_drawdowns
from cascade.calibrate.fit import predicted_betas
from cascade.calibrate.measure import (
    Observation,
    ObservationSet,
    observation_weight,
    ohlcv_to_series,
    pass_through,
    window_log_change,
)
from cascade.data.coingecko import CoinGeckoClient
from cascade.graph.model import TokenGraph
from cascade.types import SOL_MINT, STABLE_MINTS

__all__ = ["collect_observations", "sol_reference_series", "synthetic_observations"]


async def sol_reference_series(
    client: CoinGeckoClient, *, days: str = "90", coin_id: str = "solana"
) -> tuple[np.ndarray, np.ndarray]:
    """SOL's aggregated USD series, as ``(timestamps_seconds, prices)``."""
    payload = await client.coin_market_chart(coin_id, days=days)
    rows = payload.get("prices") or []
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    return (arr[:, 0] / 1000.0).astype(np.int64), arr[:, 1]


async def collect_observations(
    client: CoinGeckoClient,
    graph: TokenGraph,
    *,
    network: str = "solana",
    days: str = "90",
    min_drop_pct: float = 8.0,
    max_events: int = 6,
    max_pools: int = 250,
    min_pool_volume: float = 25_000.0,
    concurrency: int = 6,
) -> ObservationSet:
    """Measure realised pass-through for SOL-paired pools across past drawdowns.

    Only pools whose counterparty is SOL are used. The measurement identity
    ``β = 1 + δ_R/δ_SOL`` needs the pool's ratio to be denominated in the shocked
    asset, so a TOKEN/USDC pool tells us nothing directly about SOL transmission
    -- its contribution shows up through the graph, in the *model's* prediction,
    which is precisely the structure being tested.

    Pools are prioritised by traded volume: the measurement rests on candle
    closes, and a pool with a handful of trades a day produces candles that
    reflect staleness rather than arbitrage.
    """
    out = ObservationSet()

    ts, px = await sol_reference_series(client, days=days)
    if ts.size == 0:
        return out
    events = detect_drawdowns(ts, px, min_drop_pct=min_drop_pct)[:max_events]
    out.events = events
    if not events:
        return out

    candidates = [
        (e, graph.pools[e])
        for e in range(graph.n_pools)
        if (
            SOL_MINT in (graph.pools[e].base.address, graph.pools[e].quote.address)
            and graph.pools[e].volume_24h_usd >= min_pool_volume
            and graph.pools[e].base.address not in STABLE_MINTS
            and graph.pools[e].quote.address not in STABLE_MINTS
        )
    ]
    candidates.sort(key=lambda pair: pair[1].volume_24h_usd, reverse=True)
    candidates = candidates[:max_pools]

    gate = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def measure(pool_index: int) -> None:
        pool = graph.pools[pool_index]
        # The non-SOL side is the token whose transmission we are measuring, and
        # `token=` selects which leg the ratio is quoted for.
        sol_is_quote = pool.quote.address == SOL_MINT
        subject = pool.base if sol_is_quote else pool.quote
        leg = "base" if sol_is_quote else "quote"

        async with gate:
            newest = max(e.end_ts for e in events)
            oldest = min(e.start_ts for e in events)
            span_hours = (newest - oldest) / 3600.0
            try:
                payload = await client.pool_ohlcv(
                    pool.address,
                    network=network,
                    timeframe="hour",
                    aggregate="1",
                    before_timestamp=newest + 3600,
                    limit=min(1000, int(span_hours) + 48),
                    currency="token",
                    token=leg,
                )
            except Exception:
                async with lock:
                    out.skipped_no_data += 1
                return

        series_ts, series_ratio = ohlcv_to_series(payload)
        for event in events:
            ratio_change = window_log_change(
                series_ts, series_ratio, event.start_ts, event.end_ts
            )
            if ratio_change is None:
                async with lock:
                    out.skipped_no_data += 1
                continue
            beta = pass_through(ratio_change, event.log_move)
            if beta is None:
                async with lock:
                    out.skipped_small_move += 1
                continue
            async with lock:
                out.observations.append(
                    Observation(
                        token_address=subject.address,
                        token_symbol=subject.symbol,
                        pool_address=pool.address,
                        event=event,
                        beta_observed=beta,
                        ratio_log_change=ratio_change,
                        weight=observation_weight(event, pool.volume_24h_usd),
                    )
                )

    await asyncio.gather(*(measure(i) for i, _ in candidates))
    return out


def synthetic_observations(
    graph: TokenGraph,
    true_params: CurveParams,
    *,
    events: list[Drawdown] | None = None,
    noise_sd: float = 0.05,
    max_tokens: int = 200,
    seed: int = 7,
) -> ObservationSet:
    """Observations generated by the model itself, for validating the fitter.

    Pass-through is computed under ``true_params``, perturbed by Gaussian noise,
    and returned as if measured. A fit on this set should land near
    ``true_params``; where it does not, the parameter is not identifiable from
    pass-through data and the report should say so rather than quote it.

    >>> from cascade.data.fixtures import synthetic_pools
    >>> from cascade.graph.model import TokenGraph
    >>> g = TokenGraph.from_pools(synthetic_pools())
    >>> obs = synthetic_observations(g, CurveParams(), noise_sd=0.0, max_tokens=40)
    >>> len(obs) > 20
    True
    >>> # With no noise, the generating parameters reproduce the data exactly.
    >>> from cascade.calibrate.fit import predicted_betas, score
    >>> import numpy as np
    >>> addr = [o.token_address for o in obs.observations]
    >>> pred = predicted_betas(g, CurveParams(), addr)
    >>> s = score(obs.betas(), pred, obs.weights())
    >>> round(s.mae, 9)
    0.0
    """
    rng = np.random.default_rng(seed)
    events = events or [Drawdown(0, 6 * 3600, 200.0, 200.0 * math.exp(-0.18))]

    tokens = [
        (i, tok)
        for i, tok in enumerate(graph.tokens)
        if tok.address != SOL_MINT and tok.address not in STABLE_MINTS
    ]
    tokens.sort(key=lambda pair: graph.total_reserve_usd(pair[0]), reverse=True)
    tokens = tokens[:max_tokens]
    addresses = [tok.address for _, tok in tokens]

    truth = predicted_betas(graph, true_params, addresses)

    out = ObservationSet(events=list(events))
    for event in events:
        for k, (i, tok) in enumerate(tokens):
            beta = truth[k]
            if not np.isfinite(beta):
                out.skipped_no_data += 1
                continue
            noisy = float(beta + rng.normal(0.0, noise_sd))
            # Invert the measurement identity so the record looks like a real
            # observation rather than a bare beta.
            ratio_change = (noisy - 1.0) * event.log_move
            out.observations.append(
                Observation(
                    token_address=tok.address,
                    token_symbol=tok.symbol,
                    pool_address=f"synthetic-{i}",
                    event=event,
                    beta_observed=noisy,
                    ratio_log_change=ratio_change,
                    weight=observation_weight(
                        event, max(graph.total_reserve_usd(i), 1.0)
                    ),
                )
            )
    return out
