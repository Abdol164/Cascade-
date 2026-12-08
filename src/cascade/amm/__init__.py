"""AMM price-impact models, reduced to the one quantity contagion depends on.

Every family answers the same question -- *how many dollars of arbitrage does it
take to move your price by 1%?* -- and :mod:`cascade.amm.base` explains why that
is the only question the solver needs to ask.
"""

from cascade.amm.base import ArbQuote, CurveModel, CurveParams, fee_deadband, turnover_efficiency
from cascade.amm.bonding import BondingCurveModel
from cascade.amm.clmm import CLMMModel, concentration_factor
from cascade.amm.constant_product import ConstantProductModel
from cascade.amm.quoted import OracleModel, OrderbookModel
from cascade.amm.registry import MODELS, depth_usd, model_for, pass_through, quote

__all__ = [
    "MODELS",
    "ArbQuote",
    "BondingCurveModel",
    "CLMMModel",
    "ConstantProductModel",
    "CurveModel",
    "CurveParams",
    "OracleModel",
    "OrderbookModel",
    "concentration_factor",
    "depth_usd",
    "fee_deadband",
    "model_for",
    "pass_through",
    "quote",
    "turnover_efficiency",
]
