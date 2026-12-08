"""Core domain types for the Cascade contagion engine.

Design notes
------------
These are plain slotted dataclasses rather than pydantic models: the cascade
solver touches every pool many times per simulation, so attribute access on the
hot path must stay cheap. Pydantic is used only at the HTTP boundary
(:mod:`cascade.api`) where validation actually buys something.

A note on reserves. CoinGecko's pool payloads expose ``reserve_in_usd`` -- the
*total* USD value locked in the pool -- but never the per-side token balances.
For a balanced constant-product pool the two sides are equal in value by
construction, so ``R/2`` per side is exact, not an approximation. For
concentrated-liquidity pools ``reserve_in_usd`` is still the correct total TVL,
but it is distributed unevenly across ticks; that difference is handled in the
AMM layer via a concentration factor (see :mod:`cascade.amm.clmm`) rather than
by distorting the reserves here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

# --------------------------------------------------------------------------
# DEX families
# --------------------------------------------------------------------------


class DexFamily(StrEnum):
    """How a pool's pricing curve behaves, which decides how it transmits shocks.

    The family -- not the brand -- is what the maths needs. Raydium runs both a
    constant-product AMM and a CLMM, and they transmit a SOL shock very
    differently, so the venue name alone is not enough.
    """

    CONSTANT_PRODUCT = "constant_product"
    """``x * y = k``. Price impact grows smoothly with trade size; depth is
    proportional to reserves. Raydium v4/CPMM, PumpSwap, FluxBeam, most forks."""

    CLMM = "clmm"
    """Concentrated liquidity in tick ranges (Orca Whirlpool, Raydium CLMM,
    Invariant). Very deep inside the active range, then a cliff once the range
    is exhausted -- so it resists small shocks and capitulates to large ones."""

    DLMM = "dlmm"
    """Discrete bins (Meteora DLMM). Behaves like CLMM but bins are uniform in
    price rather than in sqrt-price, and are often actively rebalanced."""

    STABLE = "stable"
    """Stableswap / Curve-style invariant (Saber, Stabble stable pools). Nearly
    flat price near the peg, so transmission is suppressed until the peg breaks."""

    ORACLE = "oracle"
    """Proactive market makers that quote from an external oracle (Lifinity,
    SolFi, Obric). Crucially these do *not* resist a shock at all: they reprice
    to the oracle, so pass-through is ~1 regardless of their TVL. Ignoring this
    is a common way to badly under-estimate contagion."""

    ORDERBOOK = "orderbook"
    """Central limit order book (OpenBook, Phoenix). Depth is in resting orders
    that Cascade cannot see from pool TVL; treated conservatively."""

    BONDING_CURVE = "bonding_curve"
    """One-sided launch curves (pump.fun pre-graduation, Heaven, Boop). Only one
    direction of liquidity exists, so these are near-pure shock conduits."""


_DEX_FAMILY_RULES: tuple[tuple[tuple[str, ...], DexFamily], ...] = (
    # Order matters: the first matching rule wins, so the narrow
    # "clmm"/"whirlpool" markers must be tested before the broad brand names.
    (("clmm", "whirlpool", "invariant", "concentrated"), DexFamily.CLMM),
    (("dlmm", "dbc"), DexFamily.DLMM),
    (("lifinity", "solfi", "obric", "tessera", "zerofi"), DexFamily.ORACLE),
    (("openbook", "phoenix", "serum"), DexFamily.ORDERBOOK),
    (("saber", "mercurial", "stabble-stable", "sanctum"), DexFamily.STABLE),
    (("pump-fun", "pumpfun", "heaven", "boop", "moonshot", "launchlab", "believe",
      "virtuals", "daos-fun"), DexFamily.BONDING_CURVE),
    (("raydium", "orca", "meteora", "pumpswap", "fluxbeam", "aldrin", "cropper",
      "goosefx", "bonkswap", "stabble", "dooar", "byreal"), DexFamily.CONSTANT_PRODUCT),
)


def classify_dex(dex_id: str | None) -> DexFamily:
    """Map a CoinGecko/GeckoTerminal ``dex`` id onto a :class:`DexFamily`.

    Unknown venues fall back to constant product. That is the deliberate choice:
    CPMM transmits *more* shock than a CLMM of the same TVL, so an unrecognised
    DEX produces a more pessimistic contagion estimate rather than a falsely
    reassuring one.

    >>> classify_dex("raydium-clmm") is DexFamily.CLMM
    True
    >>> classify_dex("raydium") is DexFamily.CONSTANT_PRODUCT
    True
    >>> classify_dex("lifinity-v2") is DexFamily.ORACLE
    True
    >>> classify_dex(None) is DexFamily.CONSTANT_PRODUCT
    True
    """
    if not dex_id:
        return DexFamily.CONSTANT_PRODUCT
    needle = dex_id.lower()
    for markers, family in _DEX_FAMILY_RULES:
        if any(marker in needle for marker in markers):
            return family
    return DexFamily.CONSTANT_PRODUCT


# Default swap fee per family, as a fraction. Used only when the pool payload
# carries no explicit fee. Fees matter because they create a no-arbitrage band:
# a price gap smaller than the round-trip fee is simply never closed.
DEFAULT_FEE_BPS: dict[DexFamily, float] = {
    DexFamily.CONSTANT_PRODUCT: 25.0,
    DexFamily.CLMM: 5.0,
    DexFamily.DLMM: 10.0,
    DexFamily.STABLE: 4.0,
    DexFamily.ORACLE: 10.0,
    DexFamily.ORDERBOOK: 2.0,
    DexFamily.BONDING_CURVE: 100.0,
}


# --------------------------------------------------------------------------
# Tokens and pools
# --------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Token:
    """A node in the contagion graph."""

    address: str
    """On-chain mint address. Lower-cased for EVM, case-preserved for Solana."""

    symbol: str
    name: str = ""
    decimals: int = 9
    network: str = "solana"
    coingecko_id: str | None = None
    """Set when the token is also listed on CoinGecko proper, which unlocks the
    richer ``/coins`` historical endpoints for calibration."""

    @property
    def key(self) -> str:
        """Graph-wide unique id, namespaced by network."""
        return f"{self.network}_{self.address}"

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.symbol or self.address[:8]


@dataclass(slots=True)
class Pool:
    """A weighted edge in the contagion graph.

    One pool connects exactly two tokens. Several pools may connect the same
    pair; they are kept separate rather than merged, because a shallow CPMM pool
    and a deep CLMM pool on the same pair transmit a shock quite differently and
    averaging them first would throw that away.
    """

    address: str
    base: Token
    quote: Token

    reserve_usd: float
    """Total USD value locked, from ``reserve_in_usd``."""

    base_price_usd: float
    quote_price_usd: float

    base_per_quote: float = 0.0
    """Pool-internal ratio: units of base per unit of quote
    (``quote_token_price_base_token``). This is the quantity that is *sticky*
    through a shock, and the reason contagion happens at all."""

    dex_id: str = ""
    family: DexFamily = DexFamily.CONSTANT_PRODUCT
    fee_bps: float | None = None

    volume_24h_usd: float = 0.0
    tx_count_24h: int = 0
    created_at: str | None = None
    network: str = "solana"

    price_change_pct: dict[str, float] = field(default_factory=dict)
    """Realised price moves by horizon (``m5``, ``h1``, ``h6``, ``h24``). Used by
    the live detector to recognise a cascade that is already under way."""

    def __post_init__(self) -> None:
        if self.fee_bps is None:
            self.fee_bps = DEFAULT_FEE_BPS.get(self.family, 25.0)

    # -- derived quantities -------------------------------------------------

    @property
    def key(self) -> str:
        return f"{self.network}_{self.address}"

    @property
    def fee(self) -> float:
        """Swap fee as a fraction (25 bps -> 0.0025)."""
        return (self.fee_bps or 0.0) / 10_000.0

    @property
    def side_usd(self) -> float:
        """USD value of one side of a balanced pool."""
        return self.reserve_usd / 2.0

    @property
    def base_reserve(self) -> float:
        """Base-token balance implied by TVL and price. Zero if unpriced."""
        return self.side_usd / self.base_price_usd if self.base_price_usd > 0 else 0.0

    @property
    def quote_reserve(self) -> float:
        return self.side_usd / self.quote_price_usd if self.quote_price_usd > 0 else 0.0

    @property
    def is_priced(self) -> bool:
        """Whether the pool carries enough information to model at all."""
        return (
            self.reserve_usd > 0
            and self.base_price_usd > 0
            and self.quote_price_usd > 0
        )

    def counterparty(self, token_key: str) -> Token:
        """The *other* token in this pool."""
        if token_key == self.base.key:
            return self.quote
        if token_key == self.quote.key:
            return self.base
        raise KeyError(f"{token_key} is not in pool {self.address}")

    def turnover(self) -> float:
        """24h volume divided by TVL.

        A proxy for how quickly arbitrage actually reaches this pool. A pool with
        deep reserves but no trading does not defend its price in practice, so
        turnover damps its effective depth in :mod:`cascade.transmission`.
        """
        return self.volume_24h_usd / self.reserve_usd if self.reserve_usd > 0 else 0.0

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.base}/{self.quote}@{self.dex_id}"


# --------------------------------------------------------------------------
# Well-known Solana anchors
# --------------------------------------------------------------------------

SOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"
PYUSD_MINT = "2b1kV6DkPAnxd5ixfnxCpjxmKwqjjaYmCZfHsFu24GXo"
USDS_MINT = "USDSwr9ApdHk5bvJKMjzff41FfuX8bSxdKcR81vTwcA"
FDUSD_MINT = "9zNQRsGLjNKwCUU5Gq5LR8beUCPzQMVMqKAi3SSZh54u"

STABLE_MINTS: frozenset[str] = frozenset(
    {USDC_MINT, USDT_MINT, PYUSD_MINT, USDS_MINT, FDUSD_MINT}
)
"""Mints treated as USD numeraire anchors.

These are the *floor* in the spec's sense: a token with a deep USDC pair has
somewhere for arbitrage to price it that does not move when SOL moves. In the
solver they are pinned at zero shock unless the scenario explicitly shocks them
(which is how a depeg scenario is expressed).
"""

# SOL liquid-staking tokens. They are not independent of SOL in any meaningful
# sense -- they are SOL with a yield wrapper -- so a portfolio holding both is
# not diversified. Flagged explicitly in the portfolio report.
LST_MINTS: dict[str, str] = {
    "mSoL": "mSoLzYCxHdYgdzU16g5QSh3i5K3z3KZK7ytfqcJm7So",
    "jitoSOL": "J1toso1uCk3RLmjorhTtrVwY9HJ7X8V9yYac6Y7kGCPn",
    "bSOL": "bSo13r4TkiE4KumL71LsHTPpL2euBYLFx6h9HP3piy1",
    "jupSOL": "jupSoLaHXQiZZTSfEWMTRRgpnyFm8f6sZdosWBjx93v",
    "INF": "5oVNBeEEQvYi1cX3ir8Dx5n1P7pdxydbGF2X4TxVusJm",
}
