"""Launch bonding curves: pump.fun, Heaven, Boop, LaunchLab, Believe.

These matter out of proportion to their TVL because they are where Solana's
long tail actually lives, and they are the most efficient contagion conduits in
the graph for three compounding reasons:

* **One-sided inventory.** A pre-graduation curve holds the quote asset put in
  by buyers and mints base against it. There is no independent base-side
  inventory to defend the price on the way down.
* **No competing venue.** A token on a launch curve typically has exactly one
  pool, so the depth-weighted average in :mod:`cascade.amm.base` has a single
  term and its weight is 1. Whatever happens to SOL happens to the token, in
  full.
* **Wide fees.** Round-trip costs of ~100 bps mean small gaps are never
  arbitraged at all, so these pools drift rather than track -- modelled by the
  fee deadband, which makes them *less* responsive to small shocks and no less
  exposed to large ones.

The net effect is that the shallow end of the graph is where a SOL drawdown does
its real damage, which is exactly the region a TVL-weighted model ignores.
"""

from __future__ import annotations

import math

from cascade.amm.base import ArbQuote, CurveParams, turnover_efficiency
from cascade.types import Pool

__all__ = ["BondingCurveModel"]


class BondingCurveModel:
    """Constant-product geometry on a discounted, one-sided reserve base."""

    family_name = "bonding_curve"

    def depth_usd(self, pool: Pool, params: CurveParams) -> float:
        if not pool.is_priced:
            return 0.0
        return (
            0.25
            * params.bonding_kappa
            * pool.reserve_usd
            * turnover_efficiency(pool, params)
        )

    def quote(self, pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
        """Constant-product cost on the discounted reserve.

        >>> from cascade.types import Pool, Token
        >>> from cascade.amm.constant_product import ConstantProductModel
        >>> t = lambda s: Token(address=s, symbol=s)
        >>> p = Pool("p", t("MEME"), t("SOL"), 5e4, 1e-5, 200.0,
        ...          volume_24h_usd=1e6, fee_bps=0.0)
        >>> pr = CurveParams()
        >>> # A launch curve resists a 20% shock far less than a CPMM of equal TVL
        >>> round(BondingCurveModel().quote(p, -0.2, pr).notional_usd
        ...       / ConstantProductModel().quote(p, -0.2, pr).notional_usd, 2)
        0.35
        """
        depth = self.depth_usd(pool, params)
        if depth <= 0.0 or log_move == 0.0:
            return ArbQuote(depth_usd=depth, notional_usd=0.0, achieved_log_move=0.0)
        effective_side = 2.0 * depth  # side = 2L, matching the CPMM relation
        notional = effective_side * math.expm1(abs(log_move) / 2.0)
        return ArbQuote(
            depth_usd=depth,
            notional_usd=notional / (1.0 - min(pool.fee, 0.5)),
            achieved_log_move=log_move,
            exhausted=False,
        )

    def pass_through(self, pool: Pool, params: CurveParams) -> float:
        return 1.0
