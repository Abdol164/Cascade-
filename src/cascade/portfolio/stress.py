"""Portfolio stress testing: loss attribution, exit liquidity, and real diversification.

Three questions, three different pieces of maths
------------------------------------------------
**"How much do I lose?"** is the easy one: run the cascade, mark each position to
its new price. The useful part is the attribution -- splitting the loss into the
shock you knowingly took, the contagion that arrived through a pool you share
with the shocked token, and the higher-order contagion that arrived via
intermediaries you may not know you are exposed to. The hop decomposition in
:func:`cascade.sim.transmission.solve_by_hop` gives that split exactly, because
the per-hop terms sum back to the all-orders solution rather than approximating
it.

**"Can I get out?"** is a liquidity question, not a price question, and it is the
one most stress tests skip. Cascade answers it from the post-cascade pool state,
which is the only state that matters: the drawdown has already drained the pools
you would be selling into. Selling size ``V`` across a token's pools must leave
every pool at the same price -- otherwise there is an arbitrage -- so the exit
impact is the single ``g`` solving

.. math:: \\sum_j V_j(g) = V

over the token's pools, with each ``V_j`` the family's own cost curve. That is
monotone in ``g``, so a bisection finds it, and the answer is a real slippage
number rather than a depth heuristic.

**"Am I diversified?"** is the question the whole project exists for, and the
honest answer is usually no. Holding six tokens that all price through SOL is one
bet with six names on it. Cascade quantifies that by building the covariance the
*graph* implies -- each held token's response to SOL and to every other held
token's idiosyncratic shock -- and reporting the participation ratio of its
eigenvalues:

.. math:: N_{\\text{eff}} = \\frac{(\\sum_k \\lambda_k)^2}{\\sum_k \\lambda_k^2}

Six genuinely independent positions give ``N_eff = 6``. Six positions that are
all SOL beta give ``N_eff ≈ 1``. The number between is how much
diversification the wallet actually has.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from cascade.amm import CurveParams
from cascade.amm import registry as amm
from cascade.graph.model import TokenGraph
from cascade.sim import transmission as tx
from cascade.sim.cascade import CascadeResult
from cascade.types import LST_MINTS, STABLE_MINTS

#: Share of a token's dollar-anchored depth that must be exhausted before the
#: exit is called broken. A half is not a tuned number: below it, more dollar
#: depth survives than has failed, and the position can still leave.
FLOOR_BREAK_SHARE = 0.5

__all__ = [
    "Position",
    "PositionImpact",
    "PortfolioReport",
    "diversification",
    "exit_impact",
    "stress_test",
]

UNTRADEABLE_SLIPPAGE = 0.25
"""Exit slippage above which a position is reported as untradeable.

A quarter of the position's value lost to slippage is not a position you can
exit; it is a position you can only abandon. The threshold is a reporting
convention, and the underlying slippage figure is always given alongside it so a
reader can apply their own.
"""


@dataclass(slots=True, frozen=True)
class Position:
    """A holding, by mint and USD value."""

    mint: str
    usd_value: float
    symbol: str = ""


@dataclass(slots=True)
class PositionImpact:
    """Per-position result of one scenario."""

    symbol: str
    mint: str
    usd_before: float
    price_change_pct: float

    direct_pct: float
    """Share of the move attributable to holding the shocked asset itself.

    Expressed in **percentage points of** ``price_change_pct``, so the three
    attribution fields add up to it exactly. They are computed in log space,
    where contributions are genuinely additive, and then apportioned onto the
    percentage total -- reporting the log parts converted individually would give
    three numbers that compose multiplicatively and appear not to add up."""

    first_order_pct: float
    """Percentage points arriving through a pool shared directly with a shocked
    token."""

    higher_order_pct: float
    """Percentage points arriving via one or more intermediate tokens --
    contagion proper, and the part no single-pool analysis would find."""

    exit_slippage_pct: float
    """Extra loss to exit the whole position into the *post-cascade* graph."""

    sol_beta: float
    """Fraction of a SOL move this position inherits. 1.0 means the position is
    SOL with extra steps."""

    pools: int
    has_usd_floor: bool
    floor_broke: bool
    """Whether a stablecoin pool that was anchoring this token left its usable
    range during the cascade."""

    @property
    def usd_after(self) -> float:
        return self.usd_before * (1.0 + self.price_change_pct / 100.0)

    @property
    def usd_loss(self) -> float:
        return self.usd_before - self.usd_after

    @property
    def untradeable(self) -> bool:
        return self.exit_slippage_pct / 100.0 >= UNTRADEABLE_SLIPPAGE


@dataclass(slots=True)
class PortfolioReport:
    """The full answer for one scenario."""

    scenario: str
    usd_before: float
    usd_after: float
    positions: list[PositionImpact] = field(default_factory=list)

    effective_bets: float = 0.0
    nominal_bets: int = 0
    components: int = 0
    """Independent connected components the positions fall into. A topological
    upper bound on diversification: positions in the same component are linked by
    *some* path, whatever its strength."""

    sol_beta: float = 0.0
    """Portfolio-level SOL beta, USD-weighted."""

    lst_overlap_usd: float = 0.0
    """Value held in SOL and its liquid-staking wrappers, which are the same
    exposure under different tickers."""

    converged: bool = True
    runaway: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def usd_loss(self) -> float:
        return self.usd_before - self.usd_after

    @property
    def loss_pct(self) -> float:
        return (
            100.0 * self.usd_loss / self.usd_before if self.usd_before > 0 else 0.0
        )

    def untradeable(self) -> list[PositionImpact]:
        return [p for p in self.positions if p.untradeable]

    def over_threshold(self, pct: float = 30.0) -> list[PositionImpact]:
        """Positions losing more than ``pct`` -- the brief's headline question."""
        return [p for p in self.positions if -p.price_change_pct > pct]


# --------------------------------------------------------------------------
# Exit liquidity
# --------------------------------------------------------------------------


def exit_impact(
    graph: TokenGraph,
    token_id: int,
    usd_size: float,
    params: CurveParams,
    *,
    reserve_scale: np.ndarray | None = None,
    max_log_move: float = 4.0,
) -> float:
    """Log price impact of selling ``usd_size`` of a token into the graph.

    Solved as the single price move that every pool holding the token must make,
    since leaving two pools at different prices would itself be an arbitrage. The
    total absorbed across pools is monotone in that move, so a bisection on

    .. math:: \\sum_j V_j(g) = V

    converges reliably even when one of the pools changes regime partway.

    Pools are read at their post-cascade reserves when ``reserve_scale`` is
    supplied, which is the whole point: exit liquidity measured on pre-shock
    depth is the number that makes people think they can get out.

    Returns a non-negative log move, 0 if the token has no usable pools, and
    ``max_log_move`` when the size simply cannot be absorbed.

    >>> from cascade.types import Token, Pool, SOL_MINT
    >>> sol = Token(SOL_MINT, "SOL")
    >>> tok = Token("ExitMint111", "EXIT")
    >>> g = TokenGraph.from_pools([
    ...     Pool("p", tok, sol, 1e6, 1.0, 200.0, volume_24h_usd=5e6, fee_bps=0.0),
    ... ])
    >>> i = g.id_of("EXIT")
    >>> params = CurveParams()
    >>> # $10k out of a $1M constant-product pool. Matches the closed form
    >>> # 1 - (1 + V/side)^-2 exactly, which is the check that the bisection
    >>> # and the curve model agree.
    >>> round(100 * (1 - math.exp(-exit_impact(g, i, 1e4, params))), 2)
    3.88
    >>> round(100 * (1 - 1 / (1 + 1e4 / 5e5) ** 2), 2)
    3.88
    >>> # $400k out of the same pool is not an exit, it is a liquidation.
    >>> round(100 * (1 - math.exp(-exit_impact(g, i, 4e5, params))), 1)
    69.1
    """
    edges = graph.incident[token_id]
    if not edges or usd_size <= 0:
        return 0.0

    def absorbed(g_move: float) -> float:
        total = 0.0
        for e in edges:
            pool = graph.pools[e]
            original = pool.reserve_usd
            if reserve_scale is not None:
                pool.reserve_usd = original * float(reserve_scale[e])
            try:
                total += amm.quote(pool, -g_move, params).notional_usd
            finally:
                pool.reserve_usd = original
        return total

    if absorbed(max_log_move) < usd_size:
        return max_log_move

    lo, hi = 0.0, max_log_move
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if absorbed(mid) < usd_size:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Diversification
# --------------------------------------------------------------------------


def diversification(
    system: tx.TransmissionSystem,
    token_ids: list[int],
    weights: np.ndarray,
    *,
    sol_id: int | None = None,
) -> tuple[float, int]:
    """Effective number of independent bets, and connected-component count.

    Model
    -----
    One systematic factor -- SOL -- plus one idiosyncratic factor per position.
    Each position's SOL loading ``β_i`` comes from the graph itself: it is the
    column of the transmission matrix for a unit SOL shock, so it already
    accounts for every hop and every anchor. Because ``δ`` is a weighted average
    of neighbours' moves, ``|β| ≤ 1`` always holds, which lets the remaining
    variance be assigned to an idiosyncratic factor of weight
    ``√(1 - β_i²)``. Each row of the loading matrix is then a unit vector, and a
    position is decomposed into "how much of this is SOL" and "how much of this
    is its own story".

    Stacking those rows, weighted by USD, gives the covariance the graph implies,
    and its eigenvalue participation ratio

    .. math:: N_{\\text{eff}} = \\frac{(\\sum_k \\lambda_k)^2}{\\sum_k \\lambda_k^2}

    is the effective number of bets. Covariance rather than correlation, so that
    position *size* counts: a 1% position is not a full bet however independent
    it is.

    Why a single factor
    -------------------
    Adding hub tokens such as BONK or JUP as extra factors is tempting and
    wrong without more work: those hubs are themselves largely SOL beta, so
    treating them as independent axes double-counts the exposure and inflates the
    answer. Orthogonalising them against SOL first would fix that, and is the
    natural extension; with one factor the arithmetic is unambiguous and errs
    toward reporting *less* diversification, which is the safe direction for a
    stress test.

    The unit-variance normalisation is the other assumption worth naming. It
    treats a drawdown in SOL and a token's own idiosyncratic move as comparably
    sized. Real idiosyncratic volatilities differ, and :mod:`cascade.calibrate`
    measures them from OHLCV -- slotting them in here is a one-line change to the
    idiosyncratic weight.

    Returns ``(effective_bets, components)``.

    >>> import numpy as np
    >>> from cascade.types import Token, Pool, SOL_MINT, USDC_MINT
    >>> sol, usdc = Token(SOL_MINT, "SOL"), Token(USDC_MINT, "USDC")
    >>> # Four tail tokens, each with nothing but a SOL pool: one bet, four names.
    >>> pools = [Pool("p0", sol, usdc, 5e7, 200.0, 1.0, volume_24h_usd=1e8)]
    >>> for n in range(4):
    ...     t = Token(f"Clone{n}", f"C{n}")
    ...     pools.append(Pool(f"q{n}", t, sol, 2e5, 1.0, 200.0, volume_24h_usd=1e6))
    >>> g = TokenGraph.from_pools(pools)
    >>> sysm = tx.build_system(g)
    >>> ids = [g.id_of(f"C{n}") for n in range(4)]
    >>> w = np.full(4, 2500.0)
    >>> eff, comp = diversification(sysm, ids, w, sol_id=g.id_of("SOL"))
    >>> round(eff, 3)
    1.0
    >>> # Now four tokens priced only against stablecoins: four real bets.
    >>> pools = [Pool("p0", sol, usdc, 5e7, 200.0, 1.0, volume_24h_usd=1e8)]
    >>> for n in range(4):
    ...     t = Token(f"Indie{n}", f"I{n}")
    ...     pools.append(Pool(f"r{n}", t, usdc, 2e6, 1.0, 1.0, volume_24h_usd=1e7))
    >>> g2 = TokenGraph.from_pools(pools)
    >>> s2 = tx.build_system(g2)
    >>> eff2, _ = diversification(s2, [g2.id_of(f"I{n}") for n in range(4)], w,
    ...                           sol_id=g2.id_of("SOL"))
    >>> round(eff2, 3)
    4.0
    """
    if not token_ids:
        return 0.0, 0

    n = len(token_ids)
    if sol_id is not None:
        beta_all = tx.response_matrix(system, [sol_id])[:, 0]
        beta = np.clip(np.abs(beta_all[token_ids]), 0.0, 1.0)
    else:
        beta = np.zeros(n, dtype=np.float64)

    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)

    # Row i is w_i * [beta_i, 0..1..0]: its systematic loading, then its own
    # idiosyncratic axis carrying whatever variance SOL does not explain.
    loadings = np.zeros((n, 1 + n), dtype=np.float64)
    loadings[:, 0] = beta
    idio = np.sqrt(np.clip(1.0 - beta**2, 0.0, 1.0))
    loadings[np.arange(n), 1 + np.arange(n)] = idio
    scaled = loadings * w[:, None]

    cov = scaled @ scaled.T
    eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    total = float(eig.sum())
    sq = float(np.sum(eig**2))
    effective = total**2 / sq if sq > 0 else 0.0

    # Topological components over the held tokens' positions in the graph.
    support = (system.weights != 0).astype(np.int8)
    support = support + support.T
    _, labels = sp.csgraph.connected_components(support, directed=False)
    components = len({int(labels[i]) for i in token_ids})

    return float(effective), components


# --------------------------------------------------------------------------
# The headline routine
# --------------------------------------------------------------------------


def stress_test(
    graph: TokenGraph,
    positions: list[Position],
    result: CascadeResult,
    *,
    scenario: str = "scenario",
    system: tx.TransmissionSystem | None = None,
) -> PortfolioReport:
    """Mark a portfolio to a cascade result and attribute the damage.

    ``result`` is a finished :func:`cascade.sim.cascade.simulate` run, so the
    non-linear price moves and the drained pool state are both already available
    -- which is what lets exit liquidity be measured on the graph as the shock
    leaves it rather than as it was before.
    """
    params = result.params
    # Prefer the operator as it stood at the end of the cascade: it carries the
    # regime breaks and drained depth that the shock caused, so betas and
    # diversification describe the portfolio *in* the crash rather than before
    # it. Falling back to a fresh pre-shock operator only when a caller hands in
    # a result that predates this field.
    system = result.system or system or tx.build_system(graph, params)
    _, hops = tx.solve_by_hop(system, result.shocks)

    sol_id: int | None
    try:
        sol_id = graph.id_of("So11111111111111111111111111111111111111112")
    except KeyError:
        sol_id = None

    sol_response = (
        tx.response_matrix(system, [sol_id])[:, 0] if sol_id is not None else None
    )

    resolved: list[tuple[Position, int]] = []
    notes: list[str] = []
    for pos in positions:
        try:
            resolved.append((pos, graph.id_of(pos.mint)))
        except KeyError:
            notes.append(
                f"{pos.symbol or pos.mint[:8]}: not in the graph; no pool above the "
                "discovery floor holds it, so its exposure is unmodelled."
            )

    impacts: list[PositionImpact] = []
    lst_mints = set(LST_MINTS.values()) | {
        "So11111111111111111111111111111111111111112"
    }
    lst_overlap = 0.0

    for pos, tid in resolved:
        token = graph.tokens[tid]
        pct = float(result.delta_pct[tid])

        # Attribution. A position in a shocked token takes the shock directly;
        # everything else is contagion, split by how many hops it travelled.
        if tid in result.shocks:
            direct, first, higher = pct, 0.0, 0.0
        else:
            # hops[0] is the imposed shock, which lands only on pinned nodes;
            # hops[1] is the first transmitted hop, hops[2:] the rest.
            first_log = float(hops[1][tid]) if len(hops) > 1 else 0.0
            higher_log = sum(float(h[tid]) for h in hops[2:]) if len(hops) > 2 else 0.0
            linear_total = first_log + higher_log
            if abs(linear_total) > 1e-15:
                # Apportion the non-linear total across the linear hop shares.
                # Shares sum to 1 by construction, so the parts sum to `pct`.
                first = pct * (first_log / linear_total)
                higher = pct * (higher_log / linear_total)
            else:
                first, higher = 0.0, 0.0
            direct = 0.0

        slip_log = exit_impact(
            graph, tid, pos.usd_value, params, reserve_scale=result.reserve_scale
        )

        stable_edges = [
            e
            for e in graph.incident[tid]
            if graph.pools[e].base.address in STABLE_MINTS
            or graph.pools[e].quote.address in STABLE_MINTS
        ]
        # Not "did any dollar route run out" -- on a live graph SOL touches
        # 883 stable pools and some tiny one is always exhausted, so that test
        # flags the most liquid asset in the system and stays silent on the
        # illiquid ones. What matters is whether the dollar exit is still
        # *there*, so weight each route by the depth it actually carries and
        # call the floor broken only when most of that depth is gone.
        stable_depth = {e: amm.depth_usd(graph.pools[e], params) for e in stable_edges}
        total_floor = sum(stable_depth.values())
        broken_floor = sum(
            d for e, d in stable_depth.items() if bool(result.exhausted[e])
        )
        floor_broke = total_floor > 0.0 and broken_floor > FLOOR_BREAK_SHARE * total_floor

        if token.address in lst_mints:
            lst_overlap += pos.usd_value

        impacts.append(
            PositionImpact(
                symbol=pos.symbol or token.symbol,
                mint=pos.mint,
                usd_before=pos.usd_value,
                price_change_pct=pct,
                direct_pct=direct,
                first_order_pct=first,
                higher_order_pct=higher,
                exit_slippage_pct=100.0 * (1.0 - math.exp(-slip_log)),
                sol_beta=float(sol_response[tid]) if sol_response is not None else 0.0,
                pools=graph.degree(tid),
                has_usd_floor=bool(stable_edges),
                floor_broke=floor_broke,
            )
        )

    before = sum(i.usd_before for i in impacts)
    after = sum(i.usd_after for i in impacts)

    ids = [tid for _, tid in resolved]
    w = np.array([pos.usd_value for pos, _ in resolved], dtype=np.float64)
    effective, components = diversification(system, ids, w, sol_id=sol_id)

    portfolio_beta = (
        float(np.sum(w * np.array([i.sol_beta for i in impacts])) / w.sum())
        if w.size and w.sum() > 0
        else 0.0
    )

    return PortfolioReport(
        scenario=scenario,
        usd_before=before,
        usd_after=after,
        positions=impacts,
        effective_bets=effective,
        nominal_bets=len(impacts),
        components=components,
        sol_beta=portfolio_beta,
        lst_overlap_usd=lst_overlap,
        converged=result.converged,
        runaway=result.runaway,
        notes=notes,
    )
