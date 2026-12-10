"""The graph the server answers from, built once and reused.

Building a graph is the expensive step (a live discovery sweep is hundreds of
paged requests); solving a cascade on one is milliseconds. So the graph is a
process-level singleton and every scenario is solved on demand -- which is also
what lets the live monitor re-project inside its one-second budget.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from cascade.amm.base import CurveParams
from cascade.config import settings
from cascade.data.coingecko import CoinGeckoClient
from cascade.data.discover import build_graph, estimate_external_anchors
from cascade.data.fixtures import FIXTURE_NOTE, synthetic_pools, synthetic_portfolio
from cascade.data.portfolios import live_demo_mints, live_demo_portfolio
from cascade.graph.model import TokenGraph
from cascade.sim import transmission as tx
from cascade.types import LST_MINTS, SOL_MINT, STABLE_MINTS


@dataclass(slots=True)
class EngineState:
    """A loaded graph plus the derived values the view needs on every frame."""

    graph: TokenGraph
    params: CurveParams
    source: str
    note: str
    built_at: float
    hop_from_sol: np.ndarray
    """BFS distance from SOL, in pools. The view lays nodes out on these rings,
    so the picture's geometry is the graph's own topology rather than whatever a
    force simulation happens to settle on."""

    base_sol_beta: np.ndarray
    """Pre-shock pass-through of a SOL move, per token."""

    sol_id: int | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def stale_seconds(self) -> float:
        return time.time() - self.built_at


def _hop_distance(graph: TokenGraph, root: int | None) -> np.ndarray:
    """Pools between each token and the root, or -1 where unreachable."""
    dist = np.full(graph.n_tokens, -1, dtype=np.int32)
    if root is None:
        return dist
    dist[root] = 0
    frontier = [root]
    while frontier:
        nxt: list[int] = []
        for node in frontier:
            for edge in graph.incident[node]:
                other = graph.counterparty_id(edge, node)
                if dist[other] < 0:
                    dist[other] = dist[node] + 1
                    nxt.append(other)
        frontier = nxt
    return dist


LIVE_NOTE = (
    "Live Solana liquidity from CoinGecko. Pools whose reported numbers "
    "contradict themselves are screened out before the graph is assembled; "
    "see the discovery report for how many and why."
)


def _fixture_graph() -> tuple[TokenGraph, str, str]:
    graph = TokenGraph.from_pools(synthetic_pools())
    graph.external_anchor_usd = estimate_external_anchors(graph)
    return graph, "fixture", FIXTURE_NOTE


async def _live_graph(max_tokens: int) -> tuple[TokenGraph, str, str]:
    config = settings()
    async with CoinGeckoClient(config) as client:
        graph, report = await build_graph(
            client,
            portfolio_mints=live_demo_mints(),
            max_tokens=max_tokens,
        )
    note = LIVE_NOTE
    if report.screening and report.screening.rejected:
        note = f"{LIVE_NOTE} This build: {report.screening.describe()}."
    return graph, "coingecko", note


def _build(*, live: bool | None = None, max_tokens: int = 400) -> EngineState:
    config = settings()
    if live is None:
        live = config.has_key and not config.cascade_offline

    if live:
        graph, source, note = asyncio.run(_live_graph(max_tokens))
    else:
        graph, source, note = _fixture_graph()
    params = CurveParams()

    try:
        sol_id: int | None = graph.id_of(SOL_MINT)
    except KeyError:
        sol_id = None

    # Pre-shock SOL beta: one unit log move on SOL, read off the linear operator.
    # The linear solve is the all-orders answer, so these betas already include
    # every indirect path, not just the SOL pairs.
    system = tx.build_system(graph, params)
    beta = (
        np.zeros(graph.n_tokens) if sol_id is None else tx.solve(system, {sol_id: 1.0})
    )

    return EngineState(
        graph=graph,
        params=params,
        source=source,
        note=note,
        built_at=time.time(),
        hop_from_sol=_hop_distance(graph, sol_id),
        base_sol_beta=beta,
        sol_id=sol_id,
    )


_STATE: EngineState | None = None
_BUILD_LOCK = threading.Lock()


def engine(
    *, rebuild: bool = False, live: bool | None = None, max_tokens: int = 400
) -> EngineState:
    """The process-wide engine state, built on first use.

    ``live`` defaults to whatever the environment supports: a key present and
    offline mode off. Passing it explicitly is for the exporter and for tests,
    which must not depend on an untracked ``.env``.
    """
    global _STATE
    with _BUILD_LOCK:
        if _STATE is None or rebuild:
            _STATE = _build(live=live, max_tokens=max_tokens)
        return _STATE


def default_positions(state: EngineState | None = None) -> dict[str, float]:
    """The demo wallet, so the view has something to stress on first load.

    The synthetic wallet's mints exist only in the fixture, so a live graph
    needs the live one -- otherwise every position resolves to nothing and the
    portfolio panel reports a $50,000 book that lost exactly zero.
    """
    if state is not None and state.source != "fixture":
        return live_demo_portfolio()
    return synthetic_portfolio()


def token_role(state: EngineState, token_id: int) -> str:
    """A single structural label, for the one distinction worth a mark shape.

    Hue is spent on the data; shape carries whether a node is the hub, a dollar
    anchor, a SOL wrapper, or an ordinary token.
    """
    token = state.graph.tokens[token_id]
    if token.address == SOL_MINT:
        return "hub"
    if token.address in STABLE_MINTS:
        return "anchor"
    if token.address in LST_MINTS:
        return "wrapper"
    return "token"
