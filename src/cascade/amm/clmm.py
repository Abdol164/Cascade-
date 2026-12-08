"""Concentrated liquidity: Orca Whirlpool, Raydium CLMM, Invariant, Meteora DLMM.

Why this family changes the answer
----------------------------------
A naive contagion model treats every pool as a pile of TVL and concludes that a
$5M pool resists a shock five times better than a $1M one. Concentrated
liquidity breaks that, in both directions at once:

* **Inside its range it is enormously deeper than its TVL suggests.** A position
  spread over ±1% is roughly 200x more capital-efficient than a full-range
  constant-product pool of the same size, so small shocks barely move it.
* **Its capacity is unchanged.** Concentration buys depth, not inventory. A
  symmetric range still holds exactly half its TVL on each side, so the pool can
  absorb the same dollar amount of one-directional flow either way -- it simply
  runs out at a much *smaller* price move.

Put together: a CLMM pool shrugs off a 2% SOL wobble and then falls off a cliff
in a 20% drawdown. That regime change is precisely the behaviour a cascade
simulator exists to capture, and a model that linearises it will call a portfolio
safe right up until it isn't.

Derivation
----------
Within an active range, Uniswap-v3-style liquidity ``L`` is constant and the
reserves satisfy ``y = L(√P - √P_a)`` and ``x = L(1/√P - 1/√P_b)``. The USD
actually paid into the pool to move its log price by ``g`` is the same in both
directions,

.. math:: V(g) = L \\, S_q \\sqrt{P} \\left( e^{|g|/2} - 1 \\right)

For a range ``[P/(1+b),\\, P(1+b)]`` the pool's TVL works out to
``R = 2 L S_q √P (1 - 1/√{1+b})``, which pins the prefactor and yields a
concentration factor relative to constant product of

.. math:: \\kappa(b) = \\frac{1}{1 - 1/\\sqrt{1+b}}

so the in-range marginal depth is ``κ(b) · R/4``. Note ``κ(b) → 1`` as
``b → ∞``: a full-range CLMM position *is* a constant-product pool, which is the
right consistency check for the formula.

The range breaks at ``|g| = ln(1+b)``. Beyond that, Cascade falls back to the
share of TVL sitting in other ranges, modelled as constant product -- a soft
cliff rather than a vertical one, which is both more realistic and better
behaved numerically.
"""

from __future__ import annotations

import math

from cascade.amm.base import ArbQuote, CurveParams, turnover_efficiency
from cascade.types import Pool

__all__ = ["CLMMModel", "concentration_factor"]


def concentration_factor(band: float) -> float:
    """Capital efficiency of a ``±band`` range versus full-range constant product.

    ``band`` is a fraction of price, so 0.01 means ±1%.

    >>> round(concentration_factor(0.01), 1)      # the familiar ~200x figure
    201.5
    >>> round(concentration_factor(0.08), 2)
    26.49
    >>> round(concentration_factor(1e9), 4)       # full range collapses to CPMM
    1.0
    """
    if band <= 0.0:
        return 1.0
    u = math.sqrt(1.0 + band)
    denom = 1.0 - 1.0 / u
    if denom <= 1e-12:
        return 1.0
    return 1.0 / denom


class CLMMModel:
    """Two-regime arbitrage cost: deep inside the range, constant product outside.

    Parameters
    ----------
    in_range_share:
        Fraction of the pool's TVL sitting in the active range. Never 1 in
        practice -- positions drift out of range and are not always rebalanced --
        and the remainder is what cushions the fall once the active range breaks.
    family_name:
        Selects which calibrated band to read from :class:`CurveParams`, so the
        same class serves CLMM, DLMM and stableswap pools with different fitted
        widths.
    """

    def __init__(self, in_range_share: float = 0.6, family_name: str = "clmm") -> None:
        self.in_range_share = min(max(in_range_share, 0.0), 1.0)
        self.family_name = family_name

    # -- geometry -----------------------------------------------------------

    def _sides(self, pool: Pool, params: CurveParams) -> tuple[float, float, float]:
        """Return ``(in_range_side_usd, tail_side_usd, break_log_move)``."""
        band = params.band_for(self.family_name)
        kappa = concentration_factor(band)
        s = self.in_range_share
        in_side = kappa * s * pool.side_usd
        tail_side = (1.0 - s) * pool.side_usd
        return in_side, tail_side, math.log1p(band)

    def depth_usd(self, pool: Pool, params: CurveParams) -> float:
        """Marginal depth: ``(κ·s + (1-s)) · R/4``, damped by turnover.

        >>> from cascade.types import Pool, Token
        >>> t = lambda s: Token(address=s, symbol=s)
        >>> p = Pool("p", t("A"), t("B"), 1e6, 1.0, 1.0, volume_24h_usd=1e9)
        >>> clmm = CLMMModel().depth_usd(p, CurveParams())
        >>> from cascade.amm.constant_product import ConstantProductModel
        >>> cpmm = ConstantProductModel().depth_usd(p, CurveParams())
        >>> round(clmm / cpmm, 1)    # ~16x deeper than its TVL implies
        16.3
        """
        if not pool.is_priced:
            return 0.0
        in_side, tail_side, _ = self._sides(pool, params)
        # Marginal depth is half the effective side value (d/dg of expm1(g/2)).
        return 0.5 * (in_side + tail_side) * turnover_efficiency(pool, params)

    def quote(self, pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
        """Exact notional, switching regime when the active range is exhausted.

        >>> from cascade.types import Pool, Token
        >>> t = lambda s: Token(address=s, symbol=s)
        >>> p = Pool("p", t("A"), t("B"), 1e6, 1.0, 1.0, fee_bps=0.0,
        ...          volume_24h_usd=1e9)
        >>> m = CLMMModel()
        >>> inside = m.quote(p, -0.02, CurveParams())    # within the +/-8% band
        >>> inside.exhausted
        False
        >>> outside = m.quote(p, -0.35, CurveParams())   # range long gone
        >>> outside.exhausted
        True
        >>> # Cost per unit of shock *collapses* once the range breaks: the pool
        >>> # stops defending and the shock passes through almost unresisted.
        >>> round((inside.notional_usd / 0.02) / (outside.notional_usd / 0.35), 1)
        4.1
        """
        depth = self.depth_usd(pool, params)
        if depth <= 0.0 or log_move == 0.0:
            return ArbQuote(depth_usd=depth, notional_usd=0.0, achieved_log_move=0.0)

        in_side, tail_side, break_g = self._sides(pool, params)
        fee_gross = 1.0 - min(pool.fee, 0.5)
        magnitude = abs(log_move)

        within = min(magnitude, break_g)
        notional = in_side * math.expm1(within / 2.0)

        exhausted = magnitude > break_g
        if exhausted:
            # Past the range edge only the out-of-range TVL is left to resist,
            # and it does so on a plain constant-product curve.
            notional += tail_side * math.expm1((magnitude - break_g) / 2.0)

        return ArbQuote(
            depth_usd=depth,
            notional_usd=notional / fee_gross,
            achieved_log_move=log_move,
            exhausted=exhausted,
        )

    def pass_through(self, pool: Pool, params: CurveParams) -> float:
        return 1.0
