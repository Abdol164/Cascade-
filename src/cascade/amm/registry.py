"""Dispatch from a pool's DEX family to the curve model that prices it."""

from __future__ import annotations

from cascade.amm.base import ArbQuote, CurveModel, CurveParams, fee_deadband
from cascade.amm.bonding import BondingCurveModel
from cascade.amm.clmm import CLMMModel
from cascade.amm.constant_product import ConstantProductModel
from cascade.amm.quoted import OracleModel, OrderbookModel
from cascade.types import DexFamily, Pool

__all__ = ["MODELS", "model_for", "depth_usd", "quote", "pass_through"]


MODELS: dict[DexFamily, CurveModel] = {
    DexFamily.CONSTANT_PRODUCT: ConstantProductModel(),
    DexFamily.CLMM: CLMMModel(in_range_share=0.6, family_name="clmm"),
    # DLMM bins are tighter and more actively managed, so a larger share of TVL
    # sits where it matters.
    DexFamily.DLMM: CLMMModel(in_range_share=0.75, family_name="dlmm"),
    # Stableswap is concentrated liquidity by another route: nearly flat near the
    # peg, then degrading sharply once the peg goes. Same two-regime geometry,
    # a much narrower band.
    DexFamily.STABLE: CLMMModel(in_range_share=0.9, family_name="stable"),
    DexFamily.ORACLE: OracleModel(),
    DexFamily.ORDERBOOK: OrderbookModel(),
    DexFamily.BONDING_CURVE: BondingCurveModel(),
}


def model_for(pool: Pool) -> CurveModel:
    return MODELS.get(pool.family, MODELS[DexFamily.CONSTANT_PRODUCT])


def depth_usd(pool: Pool, params: CurveParams) -> float:
    """Marginal arbitrage depth of ``pool`` in USD per unit of log price."""
    return model_for(pool).depth_usd(pool, params)


def quote(pool: Pool, log_move: float, params: CurveParams) -> ArbQuote:
    """Cost of moving ``pool``'s log price, after the no-arbitrage fee band.

    The deadband is applied here rather than inside each curve so that every
    family inherits it identically: a gap too small to pay for the round trip is
    simply not closed, whatever the shape of the curve behind it.
    """
    actionable = fee_deadband(pool, log_move)
    if actionable == 0.0:
        return ArbQuote(
            depth_usd=model_for(pool).depth_usd(pool, params),
            notional_usd=0.0,
            achieved_log_move=0.0,
        )
    return model_for(pool).quote(pool, actionable, params)


def pass_through(pool: Pool, params: CurveParams) -> float:
    """Fraction of the counterparty's shock this pool conducts."""
    return model_for(pool).pass_through(pool, params)
