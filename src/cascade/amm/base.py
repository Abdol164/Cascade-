"""Arbitrage depth: the single quantity that governs how a pool transmits shock.

Why depth, and why this definition
----------------------------------
A pool does not reprice anything by itself. When SOL's USD price falls, a
TOKEN/SOL pool's *internal* ratio is untouched -- no one has traded yet -- so the
pool momentarily implies a TOKEN price that is 15% lower in USD terms. What
happens next is arbitrage, and how far it gets is a question about cost.

Let ``a = ln S_A`` be the log USD price of token A and ``q_j = ln p_j`` the log
internal price of pool *j*. Arbitrage enforces ``a = q_j + b_{c(j)}`` for every
pool *j* that holds A, where ``c(j)`` is the counterparty token. Moving pool
*j*'s log price by ``Δq`` costs approximately

.. math:: C_j = \\tfrac{1}{2} L_j \\, (\\Delta q)^2

which is just the price-impact integral, and defines

.. math:: L_j = \\left| \\frac{dV}{d \\ln p} \\right|_{\\text{USD}}

the USD notional required to move the pool's log price by one unit. Arbitrageurs
compete the gaps away, which to first order minimises total cost across A's
pools. Writing ``Δa`` for A's log price move and ``δ_{c(j)}`` for the
counterparty's, pool *j* must absorb ``Δq_j = Δa - δ_{c(j)}``, so

.. math:: \\min_{\\Delta a} \\sum_j \\tfrac{1}{2} L_j (\\Delta a - \\delta_{c(j)})^2

whose stationary point is

.. math:: \\Delta a = \\frac{\\sum_j L_j \\, \\delta_{c(j)}}{\\sum_j L_j}

A **depth-weighted average of the shocks arriving through each pool** -- derived,
not assumed. This is the backbone of :mod:`cascade.transmission`, and the reason
every AMM family only has to answer one question: *what is your L?*

Two consequences worth noting up front:

* A token whose only pool is a thin SOL pair has one term in the sum, so its
  weight is 1 and it inherits SOL's move in full. That is the mechanical
  pass-through the simulator is built to find.
* A token with a deep USDC pool gets a large ``L`` attached to a counterparty
  whose shock is zero, which drags ``Δa`` toward zero. That is the "floor"
  in the spec's language, and it falls straight out of the same formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from cascade.types import Pool

__all__ = [
    "ArbQuote",
    "CurveModel",
    "fee_deadband",
    "turnover_efficiency",
]


@dataclass(slots=True, frozen=True)
class ArbQuote:
    """What it takes to push a pool's price by a given log amount.

    Attributes
    ----------
    depth_usd:
        Marginal arbitrage depth ``L`` in USD per unit of log price. Valid in the
        small-shock limit.
    notional_usd:
        Exact USD notional needed to realise the requested log-price move, using
        the family's full non-linear curve. Larger than ``depth_usd * |g|`` for
        convex curves, which is why big shocks hurt more than proportionally.
    achieved_log_move:
        The log move actually attainable. Equals the request unless the pool runs
        out of usable liquidity first -- a CLMM leaving its active range, or a
        stable pool losing its peg. When this falls short of the request, the
        pool has stopped defending its price and the edge has effectively
        snapped.
    exhausted:
        True when the curve could not deliver the requested move.
    """

    depth_usd: float
    notional_usd: float
    achieved_log_move: float
    exhausted: bool = False


class CurveModel(Protocol):
    """The contract every AMM family implements.

    Deliberately narrow. Families differ enormously in their internals -- ticks,
    bins, amplification coefficients -- but the contagion solver only ever needs
    arbitrage depth and the point at which a pool gives up.
    """

    family_name: str

    def depth_usd(self, pool: Pool, params: CurveParams) -> float:
        """Marginal arbitrage depth ``L`` in USD per unit of log price."""
        ...

    def quote(self, pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
        """Exact cost of moving the pool's log price by ``log_move``."""
        ...

    def pass_through(self, pool: Pool, params: CurveParams) -> float:
        """Fraction of the counterparty's shock this pool conducts, in ``[0, 1]``.

        Normally 1: the internal ratio is sticky, so the counterparty's USD move
        arrives undiminished and is then resisted by depth. The exception is
        oracle-quoting venues, which re-price from an external feed instead of
        passing the counterparty's move along at all -- see
        :mod:`cascade.amm.quoted`.
        """
        ...


@dataclass(slots=True)
class CurveParams:
    """Calibratable parameters shared by the curve models.

    Every field here is a knob that :mod:`cascade.calibrate` fits against real
    drawdowns rather than a number chosen to look plausible. Defaults are
    starting points for the optimiser, and each is documented with its rationale
    so a reviewer can tell a modelling assumption from a fudge factor.
    """

    clmm_band: float = 0.08
    """Typical half-width of a CLMM position's active range, as a fraction of
    price. 8% is a deliberately wide starting guess for volatile Solana pairs;
    majors concentrate far tighter and the fitter pulls this down when the data
    says so."""

    dlmm_band: float = 0.05
    """Same idea for Meteora DLMM bins, which tend to be tighter and actively
    managed."""

    stable_band: float = 0.015
    """Half-width over which a stableswap pool behaves as if pegged. Beyond this
    the invariant degrades toward constant product -- the depeg regime."""

    turnover_tau: float = 0.05
    """Turnover (24h volume / TVL) at which a pool is considered half as
    arbitraged as a highly active one. Deep but dormant pools do not actually
    defend their prices, and without this term the model systematically
    under-predicts contagion in long-tail pairs."""

    orderbook_kappa: float = 0.5
    """CLOB depth is in resting orders Cascade cannot observe, so its TVL proxy
    is discounted rather than trusted."""

    bonding_kappa: float = 0.35
    """Launch curves hold one-sided liquidity, so far less is available to defend
    a falling price than the TVL figure suggests."""

    oracle_kappa: float = 4.0
    """Oracle market makers quote tightly around an external price, so they act
    as a firm anchor for their size."""

    arb_efficiency: float = 1.0
    """Global multiplier on how completely arbitrage closes gaps. 1.0 is the
    frictionless ideal; the fitted value is expected to land below it, absorbing
    gas, priority fees, inventory limits and the simple fact that not every gap
    finds a taker. The headline free parameter of the model."""

    def band_for(self, family_name: str) -> float:
        return {
            "clmm": self.clmm_band,
            "dlmm": self.dlmm_band,
            "stable": self.stable_band,
        }.get(family_name, self.clmm_band)

    def as_vector(self) -> list[float]:
        """Flatten to the vector the optimiser works on."""
        return [
            self.clmm_band,
            self.dlmm_band,
            self.stable_band,
            self.turnover_tau,
            self.arb_efficiency,
        ]

    @classmethod
    def from_vector(cls, v: list[float] | tuple[float, ...], **fixed: float) -> CurveParams:
        return cls(
            clmm_band=v[0],
            dlmm_band=v[1],
            stable_band=v[2],
            turnover_tau=v[3],
            arb_efficiency=v[4],
            **fixed,
        )


# --------------------------------------------------------------------------
# Shared physical effects
# --------------------------------------------------------------------------


def turnover_efficiency(pool: Pool, params: CurveParams) -> float:
    """How much of a pool's nominal depth actually resists a shock.

    Reserves only defend a price if someone is trading against them. A pool with
    $10M of TVL and $2k of daily volume is not a wall, it is a parked position:
    the gap opens and simply stays open until someone notices. This returns a
    saturating factor in ``(0, 1]``,

    .. math:: \\eta = \\frac{\\tau}{\\tau + \\tau_0}

    with ``tau`` the pool's turnover. Active pools approach 1 and leave the
    physics untouched; dormant ones are discounted hard.

    >>> from cascade.types import Pool, Token
    >>> t = lambda s: Token(address=s, symbol=s)
    >>> busy = Pool("p", t("A"), t("B"), 1e6, 1.0, 1.0, volume_24h_usd=1e6)
    >>> idle = Pool("p", t("A"), t("B"), 1e6, 1.0, 1.0, volume_24h_usd=0.0)
    >>> round(turnover_efficiency(busy, CurveParams()), 3)
    0.952
    >>> turnover_efficiency(idle, CurveParams())
    0.0
    """
    tau = pool.turnover()
    tau0 = max(params.turnover_tau, 1e-9)
    return tau / (tau + tau0)


def fee_deadband(pool: Pool, log_gap: float) -> float:
    """Shrink a price gap by the round-trip fee that makes closing it unprofitable.

    Arbitrage is not free. A gap smaller than the cost of trading through it is
    never closed, so a pool permanently carries a small amount of unarbitraged
    error. Modelling this matters for the long tail, where 100 bps bonding-curve
    fees are wide enough that modest shocks simply never propagate.

    Returns the gap that arbitrage will actually act on, preserving sign.

    >>> from cascade.types import Pool, Token
    >>> t = lambda s: Token(address=s, symbol=s)
    >>> p = Pool("p", t("A"), t("B"), 1e6, 1.0, 1.0, fee_bps=30.0)
    >>> round(fee_deadband(p, 0.10), 4)   # 10% gap, 30bps fee -> mostly actionable
    0.094
    >>> fee_deadband(p, 0.002)            # 20bps gap is inside the fee band
    0.0
    """
    threshold = 2.0 * pool.fee  # round trip: pay the fee in and out
    magnitude = abs(log_gap)
    if magnitude <= threshold:
        return 0.0
    return math.copysign(magnitude - threshold, log_gap)
