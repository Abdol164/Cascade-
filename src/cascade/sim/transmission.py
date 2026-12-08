"""Turn the pool graph into a sparse linear operator, then solve it exactly.

The equation
------------
:mod:`cascade.amm.base` derives, from arbitrage-cost minimisation, that a token's
log price move is the depth-weighted average of the moves arriving through its
pools:

.. math:: \\delta_i = \\sum_{j \\in \\text{pools}(i)} \\frac{L_j \\pi_j}{D_i} \\, \\delta_{c(j)},
          \\qquad D_i = \\sum_j L_j + A_i

with ``L_j`` the pool's arbitrage depth, ``π_j`` its pass-through, ``c(j)`` the
counterparty token and ``A_i`` the depth of any off-chain market that prices the
token independently. Collecting the coefficients into a sparse matrix ``W`` turns
the whole graph into

.. math:: \\delta = W \\delta

subject to the shocked and anchored nodes being held fixed. Splitting nodes into
pinned ``S`` and free ``F``:

.. math:: (I - W_{FF}) \\, \\delta_F = W_{FS} \\, \\delta_S

Why this beats hop-by-hop iteration
-----------------------------------
A naive simulator walks outward from SOL: one hop, two hops, stop somewhere. That
is a truncation, and the place it stops is arbitrary. The identity

.. math:: (I - W_{FF})^{-1} = I + W_{FF} + W_{FF}^2 + W_{FF}^3 + \\cdots

says the linear solve *is* the sum over all hop counts, including the cycles that
hop-counting cannot represent at all -- TOKEN_A to TOKEN_B and back again, which
is a real feedback path whenever two long-tail tokens share a pool. So the solve
is both more correct and faster than the iteration it replaces: one sparse
factorisation instead of an unbounded walk.

Two things the linear system deliberately does *not* model -- shock-size
convexity, and liquidity drained by the arbitrage itself -- are what
:mod:`cascade.sim.cascade` adds on top. The linear solution is the
small-shock limit and a strict lower bound on damage; it is also what runs on
every WebSocket tick, because it is the version that fits in the time budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from cascade.amm import CurveParams
from cascade.amm import registry as amm
from cascade.graph.model import TokenGraph

__all__ = [
    "TransmissionSystem",
    "assemble",
    "build_system",
    "edge_depths",
    "response_matrix",
    "solve",
    "solve_by_hop",
]


@dataclass(slots=True)
class TransmissionSystem:
    """The assembled sparse operator for one graph and one parameter set."""

    graph: TokenGraph
    weights: sp.csr_matrix
    """``W[i, c]``: the fraction of token ``c``'s log move that reaches token
    ``i``. Rows sum to at most 1; the shortfall is the share of ``i``'s price
    discovery that is anchored rather than conducted."""

    edge_depth: np.ndarray
    """Arbitrage depth ``L`` per pool, in USD per unit of log price."""

    node_depth: np.ndarray
    """``D_i``: total depth defending token ``i``, including off-chain anchors."""

    params: CurveParams

    @property
    def anchored_share(self) -> np.ndarray:
        """Per token, the share of price discovery that cannot conduct shock.

        This is the row deficiency of ``W``: depth that sits in the denominator
        ``D_i`` but contributes no shock to the numerator. It comes from
        oracle-quoted venues and off-chain markets, so a token that trades only
        on Lifinity scores near 1 and a token with nothing but constant-product
        SOL pairs scores 0 -- the signature of a pure conduit.

        Stablecoins score 0 here despite being the model's main anchors, because
        their anchoring works by being *pinned* in :func:`solve` rather than by
        row deficiency. The two mechanisms are complementary and this property
        only measures the second.
        """
        conducted = np.asarray(self.weights.sum(axis=1)).ravel()
        return np.clip(1.0 - conducted, 0.0, 1.0)


def build_system(graph: TokenGraph, params: CurveParams | None = None) -> TransmissionSystem:
    """Assemble ``W`` for ``graph``.

    Built directly in COO triplet form and summed on conversion, which handles
    parallel pools between the same pair for free: their depths add, exactly as
    the derivation requires.

    >>> from cascade.types import Token, Pool, SOL_MINT, USDC_MINT
    >>> sol, usdc = Token(SOL_MINT, "SOL"), Token(USDC_MINT, "USDC")
    >>> meme = Token("MemeMint1111", "MEME")
    >>> g = TokenGraph.from_pools([
    ...     Pool("p1", sol, usdc, 5e7, 200.0, 1.0, volume_24h_usd=1e8),
    ...     Pool("p2", meme, sol, 2e5, 0.01, 200.0, volume_24h_usd=1e6),
    ... ])
    >>> sys = build_system(g)
    >>> i = g.id_of("MEME")
    >>> # MEME's only pool is against SOL, so it inherits SOL in full.
    >>> round(float(sys.weights[i, g.id_of("SOL")]), 6)
    1.0
    """
    params = params or CurveParams()
    depth, passthrough = edge_depths(graph, params)
    return assemble(graph, depth, passthrough, params)


def edge_depths(
    graph: TokenGraph, params: CurveParams
) -> tuple[np.ndarray, np.ndarray]:
    """Marginal depth and pass-through for every pool, as parallel arrays."""
    m = graph.n_pools
    depth = np.zeros(m, dtype=np.float64)
    passthrough = np.zeros(m, dtype=np.float64)
    for e, pool in enumerate(graph.pools):
        depth[e] = amm.depth_usd(pool, params)
        passthrough[e] = amm.pass_through(pool, params)
    return depth, passthrough


def assemble(
    graph: TokenGraph,
    depth: np.ndarray,
    passthrough: np.ndarray,
    params: CurveParams,
) -> TransmissionSystem:
    """Build ``W`` from explicit per-edge depths.

    Separated from :func:`build_system` so the non-linear solver can re-assemble
    the operator with *effective* depths -- depths that already account for the
    size of the gap each pool is being asked to absorb, and for liquidity drained
    out of it -- without duplicating the normalisation logic.
    """
    n = graph.n_tokens

    # D_i: every dollar of depth that has a say in token i's price, whether it
    # conducts shock or absorbs it.
    node_depth = np.zeros(n, dtype=np.float64)
    np.add.at(node_depth, graph.edge_base, depth)
    np.add.at(node_depth, graph.edge_quote, depth)
    if graph.external_anchor_usd.size == n:
        node_depth += graph.external_anchor_usd

    rows = np.concatenate([graph.edge_base, graph.edge_quote])
    cols = np.concatenate([graph.edge_quote, graph.edge_base])
    vals = np.concatenate([depth * passthrough, depth * passthrough])

    safe = node_depth[rows]
    nz = safe > 0.0
    weights = sp.coo_matrix(
        (vals[nz] / safe[nz], (rows[nz], cols[nz])), shape=(n, n)
    ).tocsr()
    weights.sum_duplicates()

    return TransmissionSystem(
        graph=graph,
        weights=weights,
        edge_depth=depth,
        node_depth=node_depth,
        params=params,
    )


def _pinned_and_reachable(
    system: TransmissionSystem, shocks: dict[int, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Classify nodes into pinned and solvable-free.

    Nodes with no path to any pinned node are left out of the solve entirely.
    Their rows of ``I - W`` sum to exactly zero deficiency, which makes the
    system singular -- and rightly so: a component with neither a shock nor an
    anchor has no price level at all, only relative prices. Returning zero for
    those nodes is the correct reading and keeps the factorisation well posed.
    """
    n = system.graph.n_tokens
    pinned = np.zeros(n, dtype=bool)
    for i in shocks:
        pinned[i] = True
    for i in system.graph.anchor_ids:
        pinned[i] = True

    # Reachability over the undirected support of W.
    support = (system.weights != 0).astype(np.int8)
    support = support + support.T
    reachable = pinned.copy()
    frontier = pinned.copy()
    while frontier.any():
        nxt = (support @ frontier.astype(np.int8)) > 0
        nxt &= ~reachable
        reachable |= nxt
        frontier = nxt
    return pinned, reachable


def solve(system: TransmissionSystem, shocks: dict[int, float]) -> np.ndarray:
    """Exact all-orders transmission for a set of pinned log shocks.

    Arbitrage efficiency
    --------------------
    ``params.arb_efficiency`` enters here, as ``(I - ηW_FF) δ_F = η W_FS δ_S``:
    each hop transmits only a fraction ``η`` of the gap it faces. Applying it per
    hop rather than once at the end is both more physical -- gas, priority fees
    and inventory limits are paid at every hop, so the shortfall compounds along
    a path -- and what makes the parameter identifiable from pass-through data in
    :mod:`cascade.calibrate`. An ``η`` applied only as a final scaling would be
    invisible to any fit built on the linear solution.

    Parameters
    ----------
    shocks:
        Token id to log price move. ``-0.1625`` is a 15% drop
        (``log(0.85)``). Anchors not listed here are pinned at zero, so a
        stablecoin depeg is expressed by listing it with a non-zero move.

    Returns
    -------
    Log price move for every token in the graph.

    >>> from cascade.types import Token, Pool, SOL_MINT, USDC_MINT
    >>> import math
    >>> sol, usdc = Token(SOL_MINT, "SOL"), Token(USDC_MINT, "USDC")
    >>> # THIN trades only against SOL. SAFE has a deep USDC pair as a floor.
    >>> thin, safe = Token("ThinMint111", "THIN"), Token("SafeMint111", "SAFE")
    >>> g = TokenGraph.from_pools([
    ...     Pool("p1", sol, usdc, 5e7, 200.0, 1.0, volume_24h_usd=1e8),
    ...     Pool("p2", thin, sol, 1e5, 0.01, 200.0, volume_24h_usd=1e6),
    ...     Pool("p3", safe, sol, 1e5, 0.01, 200.0, volume_24h_usd=1e6),
    ...     Pool("p4", safe, usdc, 9e5, 0.01, 1.0, volume_24h_usd=5e6),
    ... ])
    >>> sysm = build_system(g)
    >>> d = solve(sysm, {g.id_of("SOL"): math.log(0.85)})
    >>> # THIN takes the whole 15%; SAFE is mostly held up by its USDC pool.
    >>> round(100 * (math.exp(d[g.id_of("THIN")]) - 1), 1)
    -15.0
    >>> round(100 * (math.exp(d[g.id_of("SAFE")]) - 1), 1)
    -1.6
    """
    n = system.graph.n_tokens
    out = np.zeros(n, dtype=np.float64)
    if not shocks:
        return out

    pinned, reachable = _pinned_and_reachable(system, shocks)
    for i, v in shocks.items():
        out[i] = v

    free = reachable & ~pinned
    if not free.any():
        return out

    free_ids = np.flatnonzero(free)
    pin_ids = np.flatnonzero(pinned)

    eta = float(np.clip(system.params.arb_efficiency, 1e-6, 1.0))
    w_ff = system.weights[free_ids][:, free_ids] * eta
    w_fs = system.weights[free_ids][:, pin_ids] * eta

    rhs = w_fs @ out[pin_ids]
    lhs = sp.eye(free_ids.size, format="csc") - w_ff.tocsc()

    solution = spsolve(lhs, rhs)
    out[free_ids] = np.nan_to_num(np.atleast_1d(solution), nan=0.0)
    return out


def solve_by_hop(
    system: TransmissionSystem, shocks: dict[int, float], max_hops: int = 8
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Decompose the exact solution into its per-hop contributions.

    Uses the Neumann expansion ``δ_F = Σ_n W_FF^n W_FS δ_S`` term by term:

    * ``per_hop[0]`` -- the imposed shock itself, non-zero only on pinned nodes.
      Holding a shocked token is direct exposure, not contagion, and keeping it
      as its own term is what makes the parts sum to the whole.
    * ``per_hop[1]`` -- what arrives through a pool shared directly with a
      shocked token.
    * ``per_hop[2]`` and beyond -- what arrives via one or more intermediate
      tokens. This is contagion proper, and the part no single-pool analysis
      finds.

    This is the answer to "how much of my loss is contagion rather than direct
    exposure" -- and the honest version of it, since the terms sum back to the
    exact all-orders result rather than replacing it.

    Returns ``(total, per_hop)`` with ``sum(per_hop) == total`` to solver
    tolerance.
    """
    n = system.graph.n_tokens
    pinned, reachable = _pinned_and_reachable(system, shocks)
    pin_vec = np.zeros(n, dtype=np.float64)
    for i, v in shocks.items():
        pin_vec[i] = v

    free = reachable & ~pinned
    free_ids = np.flatnonzero(free)
    total = np.zeros(n, dtype=np.float64)
    total[np.flatnonzero(pinned)] = pin_vec[np.flatnonzero(pinned)]

    imposed = np.zeros(n, dtype=np.float64)
    imposed[np.flatnonzero(pinned)] = pin_vec[np.flatnonzero(pinned)]

    if free_ids.size == 0:
        return total, [imposed]

    eta = float(np.clip(system.params.arb_efficiency, 1e-6, 1.0))
    w_ff = system.weights[free_ids][:, free_ids] * eta
    pin_ids = np.flatnonzero(pinned)
    term = (system.weights[free_ids][:, pin_ids] * eta) @ pin_vec[pin_ids]

    per_hop: list[np.ndarray] = [imposed]
    accumulated = np.zeros(free_ids.size, dtype=np.float64)
    for _ in range(max_hops):
        hop = np.zeros(n, dtype=np.float64)
        hop[free_ids] = term
        per_hop.append(hop)
        accumulated += term
        if np.abs(term).max() < 1e-12:
            break
        term = w_ff @ term

    total[free_ids] = accumulated
    return total, per_hop


def response_matrix(
    system: TransmissionSystem, sources: list[int], unit: float = -0.01
) -> np.ndarray:
    """Columns of the transmission matrix for a chosen set of shock sources.

    ``T[i, k] = δ_i / δ_{sources[k]}``: how much of a move in source ``k`` lands
    on token ``i``. Each column is one sparse solve, so this is cheap for the
    handful of sources that matter (SOL, USDC, a few majors) and is what the
    portfolio layer uses to work out how many independent bets a wallet really
    holds.
    """
    cols = []
    for src in sources:
        delta = solve(system, {src: unit})
        cols.append(delta / unit)
    return np.column_stack(cols) if cols else np.zeros((system.graph.n_tokens, 0))
