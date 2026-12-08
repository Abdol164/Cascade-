"""Non-linear cascade: regime breaks and liquidity drain, solved to self-consistency.

What this adds to the linear solve
----------------------------------
:mod:`cascade.sim.transmission` solves the graph exactly in the small-shock
limit. Two effects it cannot express are the ones that turn a repricing into a
cascade.

**1. Regime breaks.** A concentrated-liquidity pool is ~26x deeper than its TVL
suggests while the price stays inside its active range, and roughly as deep as a
constant-product pool once it does not. A 3% shock meets the deep version; a 25%
shock meets the shallow one. The effective depth therefore depends on the size of
the gap the pool is being asked to absorb, which makes the system non-linear in
the shock. This is why a model fitted on quiet days under-predicts drawdowns: it
measured the pool in the wrong regime.

**2. Liquidity drain.** The arbitrage that transmits the shock also changes the
pool. For a constant-product pool there is a closed form: with ``k`` invariant,
pool value is ``2√(k·P)·S_q``, so after the two tokens move by ``δ_b`` and
``δ_q``,

.. math:: \\frac{R_{\\text{new}}}{R_{\\text{old}}} = \\sqrt{(1+\\delta_b)(1+\\delta_q)}

TVL follows the **geometric mean** of its two tokens' price moves. A TOKEN/SOL
pool where both legs fall 15% is left 15% thinner -- so it transmits the *next*
increment of shock harder. No fudge factor is involved; it is the same invariant
that gives impermanent loss.

Drain and transmission are simultaneous, not sequential, so the simulator solves
for a fixed point in both at once: depths set prices, prices set drain, drain
sets depths. Iterating to self-consistency is what distinguishes this from
counting hops and stopping.

**When it does not converge, that is the result.** If each round of drain
produces more transmission than the last, the feedback gain exceeds 1 and there
is no equilibrium -- which is the formal signature of a cascade that does not
settle. Cascade reports that as ``runaway`` rather than silently returning
whatever the iteration cap happened to leave behind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cascade.amm import CurveParams
from cascade.amm import registry as amm
from cascade.graph.model import TokenGraph
from cascade.sim import transmission as tx

__all__ = ["CascadeResult", "simulate", "shock_from_pct"]


def shock_from_pct(pct: float) -> float:
    """Convert a percentage price move to the log move the solver uses.

    >>> round(shock_from_pct(-15.0), 6)
    -0.162519
    >>> round(shock_from_pct(0.0), 6)
    0.0
    """
    return math.log1p(pct / 100.0)


@dataclass(slots=True)
class CascadeResult:
    """Outcome of one scenario, with the diagnostics needed to trust it."""

    graph: TokenGraph
    delta_log: np.ndarray
    """Final log price move per token."""

    linear_delta_log: np.ndarray
    """The small-shock baseline, kept for comparison. The gap between the two is
    the part of the damage that only a non-linear model finds."""

    reserve_scale: np.ndarray
    """Per pool, surviving TVL as a fraction of its pre-shock value."""

    exhausted: np.ndarray
    """Per pool, whether the shock pushed it out of its usable range -- a
    snapped edge, and the mechanism by which contagion accelerates."""

    iterations: int
    converged: bool
    runaway: bool
    params: CurveParams
    shocks: dict[int, float] = field(default_factory=dict)

    system: tx.TransmissionSystem | None = None
    """The transmission operator as it stood at the converged state -- built from
    *effective* depths, so it already reflects regime breaks and liquidity drain.

    This is the operator to use for anything derived from the cascade, such as
    SOL betas or the diversification measure: a token whose stablecoin floor
    broke during the shock has a genuinely higher beta afterwards, and reading
    that off the pre-shock operator would report the portfolio as better
    diversified in a crash than it actually is."""

    residual_rms: float = 0.0
    """Root-mean-square change in the last iterate, over all tokens. The
    convergence criterion."""

    residual_max: float = 0.0
    """Largest single-token change in the last iterate.

    Reported separately because it is usually dominated by one or two pools
    sitting exactly on a CLMM range boundary, which chatter between the deep and
    shallow branch indefinitely. That is a property of a non-smooth model, not a
    numerical failure: the true solution lies between the branches, and the
    iterate is already there to within this residual. Judging convergence on the
    maximum instead would let two knife-edge pools declare a well-solved graph
    unsolved."""

    # -- views --------------------------------------------------------------

    @property
    def delta_pct(self) -> np.ndarray:
        """Price moves as percentages."""
        return (np.exp(self.delta_log) - 1.0) * 100.0

    @property
    def linear_delta_pct(self) -> np.ndarray:
        return (np.exp(self.linear_delta_log) - 1.0) * 100.0

    def amplification(self, threshold_pct: float = 1.0) -> float:
        """Mean ratio of non-linear to linear damage among affected tokens.

        Above 1 means regime breaks and drain made the cascade worse than a
        linear reading of the same graph would suggest. Restricted to tokens that
        actually moved, so the figure is not diluted by the thousands of nodes a
        given shock never reaches.
        """
        mask = np.abs(self.linear_delta_pct) >= threshold_pct
        if not mask.any():
            return 1.0
        return float(
            np.mean(np.abs(self.delta_log[mask]) / np.abs(self.linear_delta_log[mask]))
        )

    def worst(self, n: int = 10) -> list[tuple[str, float, float]]:
        """``(symbol, pct_move, linear_pct_move)`` for the hardest-hit tokens."""
        order = np.argsort(self.delta_log)
        out = []
        for i in order[:n]:
            out.append(
                (
                    self.graph.tokens[i].symbol,
                    float(self.delta_pct[i]),
                    float(self.linear_delta_pct[i]),
                )
            )
        return out

    def snapped_edges(self) -> list[str]:
        """Pools that left their usable range during the cascade."""
        return [str(self.graph.pools[e]) for e in np.flatnonzero(self.exhausted)]


def _effective_depths(
    graph: TokenGraph,
    delta: np.ndarray,
    scale: np.ndarray,
    params: CurveParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Depth each pool actually offers against the gap it faces.

    The gap pool ``j`` must absorb is ``δ_i - π_j δ_{c(j)}``: the difference
    between what the token's price did and what the pool's counterparty implies
    it should have done. Feeding that gap back into the curve's own cost function
    gives an *average* depth over the move rather than the marginal depth at
    zero, which is what makes regime breaks visible.

    The curve models are called directly here, bypassing the no-arbitrage fee
    band applied by :func:`cascade.amm.registry.quote`. That is deliberate. The
    fee band is a soft threshold on the *residual* of the arbitrage objective,
    not a change in depth, and expressing it as one creates a discontinuity:
    average depth falls to zero as the gap approaches the band, the token is
    briefly unconstrained, the gap reopens, and the iteration limit-cycles across
    the boundary instead of settling on it. Since the band is bounded by twice
    the swap fee -- 10 bps on a CLMM, 200 bps on the widest bonding curve --
    against the 15-30% shocks Cascade simulates, dropping it from the fixed point
    costs little and buys unconditional stability. It still applies in
    :func:`cascade.amm.registry.quote`, which is what the exit-liquidity
    calculation in :mod:`cascade.portfolio` uses, and where gaps genuinely are
    small enough for it to decide the answer.
    """
    m = graph.n_pools
    depth = np.zeros(m, dtype=np.float64)
    passthrough = np.zeros(m, dtype=np.float64)
    exhausted = np.zeros(m, dtype=bool)

    for e, pool in enumerate(graph.pools):
        pi = amm.pass_through(pool, params)
        passthrough[e] = pi
        b = int(graph.edge_base[e])
        q = int(graph.edge_quote[e])

        # Drain is applied by temporarily rescaling the pool's reserves; the
        # curve models read reserve_usd, so this is the one place state changes.
        original = pool.reserve_usd
        pool.reserve_usd = original * scale[e]
        try:
            gap = max(
                abs(delta[b] - pi * delta[q]),
                abs(delta[q] - pi * delta[b]),
            )
            if gap < 1e-9:
                depth[e] = amm.depth_usd(pool, params)
            else:
                quote = amm.model_for(pool).quote(pool, -gap, params)
                depth[e] = quote.notional_usd / gap
                exhausted[e] = quote.exhausted
        finally:
            pool.reserve_usd = original

    return depth, passthrough, exhausted


def _drain_scale(graph: TokenGraph, delta: np.ndarray, lp_flight: float) -> np.ndarray:
    """Surviving TVL fraction per pool: the geometric mean of its legs' moves.

    ``lp_flight`` adds an optional behavioural term on top of the mechanical
    result: liquidity providers withdrawing during a drawdown. It is expressed as
    the fraction of TVL pulled per unit of pool-level price decline, so 0 gives
    the pure arbitrage-only answer and larger values model panic. CoinGecko's
    liquidity-events endpoint is what pins this down empirically
    (see :mod:`cascade.calibrate`).
    """
    db = delta[graph.edge_base]
    dq = delta[graph.edge_quote]
    # exp((db + dq)/2) is sqrt((1+δ_b)(1+δ_q)) written in log space.
    mechanical = np.exp(0.5 * (db + dq))
    if lp_flight > 0.0:
        decline = np.clip(1.0 - mechanical, 0.0, 1.0)
        mechanical = mechanical * (1.0 - lp_flight * decline)
    return np.clip(mechanical, 1e-6, 1.0)


def simulate(
    graph: TokenGraph,
    shocks: dict[int, float],
    params: CurveParams | None = None,
    *,
    max_iter: int = 200,
    tol: float = 1e-5,
    damping: float = 0.5,
    lp_flight: float = 0.0,
) -> CascadeResult:
    """Solve the cascade to self-consistency in prices and pool state.

    Parameters
    ----------
    shocks:
        Token id to log price move; use :func:`shock_from_pct`.
    damping:
        Starting weight on the new iterate. Under-relaxation keeps the fixed
        point stable when CLMM pools flip regime between iterations, which
        otherwise makes the iteration oscillate between the deep and shallow
        branches rather than settle between them. The weight then adapts: it is
        relaxed upward while the residual falls monotonically and cut back
        sharply when it does not, which turns a ~0.85-per-iteration contraction
        into convergence in well under thirty solves without giving up
        stability near a regime boundary.
    lp_flight:
        Behavioural LP withdrawal, 0 for arbitrage-only.

        Note that raising this does not simply make losses larger, and the
        reason is worth understanding. A departing LP drains the pool whose legs
        fell furthest, which on a TOKEN/SOL pair is the SOL conduit -- its
        geometric-mean decline dwarfs that of a TOKEN/USDC pair with one pinned
        leg. The conduit therefore thins faster than the floor, the token's SOL
        beta falls, and the modelled price move can come out *smaller* under
        panic. What unambiguously worsens is the ability to exit, which is why
        :mod:`cascade.portfolio` reports slippage beside every price move. A
        price that looks better because nobody can trade it is not good news.

    Notes
    -----
    Warm-started from the linear solution, which is both the right small-shock
    answer and close enough to the non-linear one that convergence usually takes
    a handful of iterations rather than dozens.

    >>> from cascade.types import Token, Pool, DexFamily, SOL_MINT, USDC_MINT
    >>> sol, usdc = Token(SOL_MINT, "SOL"), Token(USDC_MINT, "USDC")
    >>> tok = Token("TrapMint111", "TOK")
    >>> # The characteristic long-tail shape: a constant-product SOL pair that
    >>> # conducts, plus a concentrated-liquidity USDC pair that looks like a
    >>> # deep floor because its TVL is defended 26x over -- while in range.
    >>> g = TokenGraph.from_pools([
    ...     Pool("p1", sol, usdc, 5e7, 200.0, 1.0, volume_24h_usd=1e8),
    ...     Pool("p2", tok, sol, 1e6, 1.0, 200.0, dex_id="raydium",
    ...          volume_24h_usd=5e6),
    ...     Pool("p3", tok, usdc, 3e5, 1.0, 1.0, dex_id="orca-whirlpool",
    ...          family=DexFamily.CLMM, volume_24h_usd=3e6),
    ... ])
    >>> i = g.id_of("TOK")
    >>> mild = simulate(g, {g.id_of("SOL"): shock_from_pct(-5)})
    >>> severe = simulate(g, {g.id_of("SOL"): shock_from_pct(-45)})
    >>> mild.converged and severe.converged
    True
    >>> # While the floor holds, only ~17% of SOL's move reaches TOK.
    >>> round(float(mild.delta_pct[i]) / -5, 3)
    0.175
    >>> bool(mild.exhausted[2])
    False
    >>> # Past the range, the floor is gone and pass-through jumps by two thirds.
    >>> round(float(severe.delta_pct[i]) / -45, 3)
    0.291
    >>> bool(severe.exhausted[2])
    True
    >>> # A linear model reads the same graph and under-states the loss by a third.
    >>> round(float(severe.delta_pct[i]), 2), round(float(severe.linear_delta_pct[i]), 2)
    (-13.09, -9.62)
    >>> round(severe.amplification(), 2)
    1.19
    """
    params = params or CurveParams()
    base_depth, base_pass = tx.edge_depths(graph, params)
    linear_system = tx.assemble(graph, base_depth, base_pass, params)
    linear_delta = tx.solve(linear_system, shocks)

    delta = linear_delta.copy()
    scale = np.ones(graph.n_pools, dtype=np.float64)
    exhausted = np.zeros(graph.n_pools, dtype=bool)

    converged = False
    runaway = False
    prev_norm = float(np.abs(delta).sum())
    prev_rms = float("inf")
    relax = min(max(damping, 0.05), 1.0)
    improving = 0
    iterations = 0
    shift_rms = 0.0
    shift_max = 0.0

    system = linear_system
    for iterations in range(1, max_iter + 1):
        depth, passthrough, exhausted = _effective_depths(graph, delta, scale, params)
        system = tx.assemble(graph, depth, passthrough, params)
        # Arbitrage efficiency is applied inside tx.solve, per hop, so it is not
        # re-applied here -- doing both would compound it twice.
        candidate = tx.solve(system, shocks)

        updated = (1.0 - relax) * delta + relax * candidate
        step = np.abs(updated - delta)
        shift_rms = float(np.sqrt(np.mean(step**2)))
        shift_max = float(step.max())
        delta = updated
        scale = _drain_scale(graph, delta, lp_flight)

        # Adaptive relaxation, driven by the RMS residual rather than the
        # maximum. A few pools balanced on a range boundary flip branch on every
        # iteration, so the maximum residual rises constantly and a max-driven
        # rule drives relaxation to its floor and stalls -- punishing the whole
        # graph for two knife-edge nodes. The RMS falls almost monotonically, so
        # it is the signal worth steering by.
        if shift_rms < prev_rms:
            improving += 1
            if improving >= 2:
                relax = min(relax * 1.3, 0.95)
        else:
            improving = 0
            relax = max(relax * 0.6, 0.25)
        prev_rms = shift_rms

        norm = float(np.abs(delta).sum())
        if norm > max(prev_norm, 1e-12) * 1.5 and iterations > 3:
            runaway = True
            break
        prev_norm = norm

        if shift_rms < tol:
            converged = True
            break

    return CascadeResult(
        graph=graph,
        delta_log=delta,
        linear_delta_log=linear_delta,
        reserve_scale=scale,
        exhausted=exhausted,
        iterations=iterations,
        converged=converged,
        runaway=runaway,
        params=params,
        shocks=dict(shocks),
        system=system,
        residual_rms=shift_rms,
        residual_max=shift_max,
    )
