"""Constant-product pools: ``x * y = k``.

The workhorse of Solana's long tail -- Raydium v4/CPMM, PumpSwap, FluxBeam and
the many forks -- and the family against which every other is compared.

Derivation
----------
With reserves ``x`` of base and ``y`` of quote, the marginal price is ``p = y/x``
and the invariant is ``k = xy``. Selling ``Δx`` of base into the pool leaves
``x' = x + Δx`` and ``y' = k/x'``, so

.. math:: \\frac{p'}{p} = \\frac{y'/x'}{y/x} = \\left(\\frac{x}{x+\\Delta x}\\right)^2

Taking logs, a target log move ``g`` requires

.. math:: \\frac{\\Delta x}{x} = e^{-g/2} - 1

and therefore a USD notional of ``(R/2)(e^{-g/2} - 1)`` where ``R`` is the pool's
total reserve in USD and ``R/2`` is one balanced side of it. Differentiating at
``g = 0`` gives the marginal arbitrage depth

.. math:: L = \\frac{R}{4}

A quarter of the pool's TVL moves its log price by one unit. That single number
is what the solver needs, and everything else in this module is the exact
non-linear version of it.

The quadratic exponent is what makes constant product such an efficient conduit
for contagion: halving a token's price only takes ``(√2 - 1) ≈ 41%`` of one side
of the pool, so a shallow SOL pair offers very little resistance before the
long-tail token has simply gone with SOL.
"""

from __future__ import annotations

import math

from cascade.amm.base import ArbQuote, CurveParams, turnover_efficiency
from cascade.types import Pool

__all__ = ["ConstantProductModel"]


class ConstantProductModel:
    """Closed-form arbitrage cost for an ``x*y=k`` pool."""

    family_name = "constant_product"

    def depth_usd(self, pool: Pool, params: CurveParams) -> float:
        """Marginal depth ``R/4``, damped by how actively the pool trades.

        >>> from cascade.types import Pool, Token
        >>> t = lambda s: Token(address=s, symbol=s)
        >>> # $4M pool with healthy turnover -> depth tends to R/4 = $1M
        >>> p = Pool("p", t("A"), t("B"), 4e6, 1.0, 1.0, volume_24h_usd=4e7)
        >>> round(ConstantProductModel().depth_usd(p, CurveParams()) / 1e6, 3)
        0.995
        """
        if not pool.is_priced:
            return 0.0
        return 0.25 * pool.reserve_usd * turnover_efficiency(pool, params)

    def quote(self, pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
        """Exact notional to move the log price by ``log_move``.

        Constant product never runs out of liquidity -- the curve is defined on
        all of ``(0, ∞)`` -- so ``exhausted`` is always False and the requested
        move is always achieved. What grows without bound is the cost, and that
        convexity is the whole point: a 40% shock is more than four times as
        expensive to resist as a 10% one.

        >>> from cascade.types import Pool, Token
        >>> t = lambda s: Token(address=s, symbol=s)
        >>> p = Pool("p", t("A"), t("B"), 2e6, 1.0, 1.0, fee_bps=0.0,
        ...          volume_24h_usd=1e9)
        >>> m = ConstantProductModel()
        >>> small = m.quote(p, -0.01, CurveParams()).notional_usd
        >>> big = m.quote(p, -0.04, CurveParams()).notional_usd
        >>> round(big / small, 3)        # convex, so more than 4x
        4.03
        >>> # halving the price costs (sqrt 2 - 1) of one side
        >>> round(m.quote(p, math.log(0.5), CurveParams()).notional_usd / 1e6, 4)
        0.4142
        """
        depth = self.depth_usd(pool, params)
        if depth <= 0.0 or log_move == 0.0:
            return ArbQuote(depth_usd=depth, notional_usd=0.0, achieved_log_move=0.0)

        side = pool.side_usd
        # Cost in USD actually paid into the pool. Pushing the price down means
        # selling base, which costs x(e^{|g|/2}-1) base tokens; pushing it up
        # means buying base, which costs y(e^{|g|/2}-1) quote tokens. Both sides
        # are worth R/2, so the two directions cost the same in USD and only the
        # magnitude of the move matters.
        ratio = math.expm1(abs(log_move) / 2.0)
        fee_gross = 1.0 - min(pool.fee, 0.5)
        notional = side * ratio / fee_gross
        return ArbQuote(
            depth_usd=depth,
            notional_usd=notional,
            achieved_log_move=log_move,
            exhausted=False,
        )

    def pass_through(self, pool: Pool, params: CurveParams) -> float:
        """A constant-product pool holds its ratio fixed, so it conducts in full."""
        return 1.0
