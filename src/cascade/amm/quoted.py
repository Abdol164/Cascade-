"""Quote-driven venues: oracle market makers and central limit order books.

Oracle pools are the most important special case in the whole model, and the
easiest to get backwards.

Lifinity, SolFi and Obric do not price from reserves. They quote both legs from
an external feed -- Pyth, Switchboard, an internal CEX-linked price. So when
SOL's USD price falls 15%, a TOKEN/SOL pool on one of these venues does **not**
hand that 15% to TOKEN. It re-prices the pair so that TOKEN stays at TOKEN's own
oracle value. The pool's internal ratio, the very thing that makes constant
product a conduit, is not sticky here: it is actively reset.

The consequence inverts the usual intuition. For contagion purposes an oracle
pool behaves like a **USDC pair, not a SOL pair**: it is an anchor to the outside
world rather than a channel from SOL. Cascade expresses that with a
``pass_through`` of 0 while keeping the edge's depth, so the pool still pulls the
token's price toward stability -- it simply contributes zero shock to the
weighted average in :mod:`cascade.amm.base`.

Treating these venues as ordinary AMMs would be wrong twice over: it would
invent contagion that does not exist, and it would miss that they are among the
few genuine shock absorbers in the graph.

Order books are the opposite problem: their depth is in resting limit orders that
CoinGecko's pool-level TVL cannot see. Rather than guess, Cascade discounts the
TVL proxy and conducts shock in full -- the conservative reading, since
over-stating an unknown pool's resistance is the failure mode that makes a stress
test comforting instead of useful.
"""

from __future__ import annotations

import math

from cascade.amm.base import ArbQuote, CurveParams, turnover_efficiency
from cascade.types import Pool

__all__ = ["OracleModel", "OrderbookModel"]


class OracleModel:
    """A proactive market maker quoting from an external price feed."""

    family_name = "oracle"

    def depth_usd(self, pool: Pool, params: CurveParams) -> float:
        if not pool.is_priced:
            return 0.0
        # Quotes are tight for their size, so the TVL proxy is scaled up -- but
        # turnover damping still applies: a venue with no flow anchors nothing.
        return (
            0.25
            * params.oracle_kappa
            * pool.reserve_usd
            * turnover_efficiency(pool, params)
        )

    def quote(self, pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
        """Cost of dragging the venue away from its oracle.

        Modelled as locally linear -- a market maker's quoted spread widens
        roughly in proportion to size -- and exhausted once the move exceeds the
        venue's inventory tolerance, at which point it withdraws quotes rather
        than keep filling. That withdrawal is itself a contagion mechanism: the
        anchor disappears at exactly the moment it was needed.
        """
        depth = self.depth_usd(pool, params)
        if depth <= 0.0 or log_move == 0.0:
            return ArbQuote(depth_usd=depth, notional_usd=0.0, achieved_log_move=0.0)

        tolerance = 0.25  # ~25% before quotes are pulled
        magnitude = abs(log_move)
        capped = min(magnitude, tolerance)
        notional = depth * capped
        return ArbQuote(
            depth_usd=depth,
            notional_usd=notional / (1.0 - min(pool.fee, 0.5)),
            achieved_log_move=math.copysign(capped, log_move),
            exhausted=magnitude > tolerance,
        )

    def pass_through(self, pool: Pool, params: CurveParams) -> float:
        """Zero: the venue re-prices to its feed instead of conducting the shock.

        >>> from cascade.types import Pool, Token
        >>> t = lambda s: Token(address=s, symbol=s)
        >>> p = Pool("p", t("TOKEN"), t("SOL"), 1e6, 1.0, 200.0)
        >>> OracleModel().pass_through(p, CurveParams())
        0.0
        """
        return 0.0


class OrderbookModel:
    """OpenBook / Phoenix. Depth is unobservable, so assume little of it."""

    family_name = "orderbook"

    def depth_usd(self, pool: Pool, params: CurveParams) -> float:
        if not pool.is_priced:
            return 0.0
        return (
            0.25
            * params.orderbook_kappa
            * pool.reserve_usd
            * turnover_efficiency(pool, params)
        )

    def quote(self, pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
        depth = self.depth_usd(pool, params)
        if depth <= 0.0 or log_move == 0.0:
            return ArbQuote(depth_usd=depth, notional_usd=0.0, achieved_log_move=0.0)
        # Linear book: a uniform ladder of resting orders gives notional
        # proportional to the price move it clears.
        notional = depth * abs(log_move)
        return ArbQuote(
            depth_usd=depth,
            notional_usd=notional / (1.0 - min(pool.fee, 0.5)),
            achieved_log_move=log_move,
            exhausted=False,
        )

    def pass_through(self, pool: Pool, params: CurveParams) -> float:
        return 1.0
