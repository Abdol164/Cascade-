"""Screening pools whose reported numbers are not believable.

Discovery sorted by volume does not return the most important pools. It
returns the pools claiming the largest numbers, and on a permissionless chain
anyone can create a pool and claim anything in it. The first page of Solana's
megafilter, fetched 2026-12-09, opened with this:

    ՍЅᎠТ / ՍЅᎠТ    TVL $1,119,813,052    24h volume $954,481,001    16 trades

Two separate forgeries in one row. The symbol is a homoglyph of ``USDT`` built
from Armenian ``Ս`` (U+054D), Cyrillic ``Ѕ`` (U+0405), Cherokee ``Ꭰ`` (U+13A0)
and Cyrillic ``Т`` (U+0422) -- no Latin characters at all. And the reported
volume works out to $59.7 million *per trade* across twelve unique traders.

Left in, it is not a cosmetic blemish. Arbitrage depth is proportional to
reserves, so a fake $1.1 billion stable-stable pool becomes the deepest conduit
in the graph and the largest dollar anchor in it -- and every token that
touches it is reported as far better protected from a SOL drawdown than it is.
A contagion model that silently absorbs this produces confident, wrong numbers.

The screen is therefore economic first and typographic second. Trade size is
the primary test because it generalises: it costs an attacker nothing to pick
Latin characters, but inflating volume while also manufacturing a plausible
number of distinct trades is genuinely expensive.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

from cascade.types import Pool

# Measured, not guessed. Across the top 100 Solana pools by 24h volume
# (2026-12-09), dollars per trade ran:
#
#     p50 $420 · p75 $495 · p90 $548 · p95 $616 · p99 $14,797
#
# The largest legitimate value in that sample was syrupUSDC/USDC at $14,797.
# The threshold sits ~17x above it, so an unusual but real venue has a wide
# margin, and still rejects the forgery above by a factor of 238.
MAX_USD_PER_TRADE = 250_000.0

# Below this many trades the ratio is too noisy to judge: a genuinely new pool
# can show two trades and a large first fill. Those are caught by the TVL floor
# and by the liquidity model instead.
MIN_TRADES_TO_JUDGE = 10

# Reserves are reported in USD, which means they are reported at *somebody's*
# price. Mint a token, pool it against a little real USDC, and set the price so
# the token's notional value is astronomic: reserve_in_usd then reads in the
# trillions. Sorting Solana's megafilter by reserve descending on 2026-12-09
# returned BTC/SOL on Orca claiming $42 trillion with zero trades in 24 hours,
# and 98 of 196 sampled pools above $1M had no trades at all, between them
# claiming $53 trillion -- against a real Solana DEX TVL in the single-digit
# billions.
#
# The test that separates them is turnover, and it is not only a fraud test.
# A pool nothing trades through conducts no arbitrage, so it transmits no
# shock. Depth that never moves is not depth, and entering it in the graph as
# a conduit is wrong whether or not its reserves are honest.
#
# Measured over active Solana pools (TVL > $100k, at least 50 trades), turnover
# ran p50 7.6x, p25 1.85x, p10 0.33x daily. Every sampled pool below 0.01x was
# a fabricated-price pool claiming hundreds of millions or more; the lowest
# genuine one was PYUSD/USDC at 0.327x. The threshold sits in the gap: 3x above
# the worst fake seen and 16x below the quietest real pool.
MIN_TURNOVER = 0.02

#: Only applied above this claimed size. Small quiet pools are the business of
#: the discovery TVL floor, not of a fraud screen.
TURNOVER_TVL_FLOOR = 1_000_000.0

#: Above this, a pool with no trades at all in 24 hours is not a venue the
#: model should route contagion through.
IDLE_TVL_FLOOR = 250_000.0

# Turnover alone is not enough, and the reason is interesting. Raising the
# turnover floor far enough to drop the surviving fakes also drops real pools:
# measured on the same sweep, RAY/SOL trades at 0.032x and PENGU/SOL at 0.070x,
# while the fabricated MONERO/USDC claiming $111,914,152 trades at 0.033x. On
# the turnover axis the two are indistinguishable.
#
# What separates them is that CoinGecko has a token id for RAY and for PENGU
# and has none for the base asset of any of the surviving fakes. A token id is
# evidence from outside the pool: it means the asset is tracked independently,
# across venues, by a party with no stake in this pool's reported reserves. A
# pool can mint its own price; it cannot mint that.
#
# So the claim a pool is allowed to make scales with the corroboration it has.
# Measured over the 1,459-pool sweep of 2026-12-09, after the rules above:
#
#   * all 36 surviving pools over $10M with an unlisted side traded at or
#     below 0.112x -- the largest claimed $111.9M
#   * the largest *credibly* traded unlisted pool was RUMORS/USDC, $7,014,347
#     at 0.70x turnover
#   * the largest listed pool of any kind was USDG/USDC at $18,688,146
#
# The ceiling sits in the size gap between $7.0M and the $11.1M smallest pool
# it rejects, and the turnover escape sits 2.7x above the busiest pool it
# rejects. An unlisted token backed by real trading still enters the graph at
# any size; one whose only evidence is its own reserve field does not.
UNLISTED_TVL_CEILING = 10_000_000.0
UNLISTED_TURNOVER = 0.3

#: Symbols worth impersonating. A homoglyph attack only pays off against a
#: ticker people already trust.
IMPERSONATION_TARGETS = frozenset(
    {
        "USDT", "USDC", "SOL", "WSOL", "USDS", "PYUSD", "FDUSD", "DAI",
        "WBTC", "CBBTC", "BTC", "ETH", "WETH", "JITOSOL", "MSOL", "BSOL",
        "JUPSOL", "INF", "JUP", "BONK", "WIF", "RAY", "PYTH", "JTO",
    }
)

#: Characters that look like ASCII letters but are not, mapped to what they
#: imitate. Confined to the scripts actually seen in Solana symbol spoofs
#: (Cyrillic, Greek, Armenian, Cherokee, fullwidth, mathematical alphanumerics).
_CONFUSABLES: dict[str, str] = {
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X", "Ѕ": "S", "І": "I",
    "Ј": "J", "Ԁ": "D", "Ԍ": "G", "Ԝ": "W", "а": "a", "е": "e", "о": "o",
    "р": "p", "с": "c", "х": "x", "у": "y",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    "ο": "o", "ρ": "p", "ν": "v",
    "Ս": "U", "Տ": "S", "Ց": "g", "Օ": "O", "Ժ": "d", "Լ": "L", "Ի": "h",
    "Ꭰ": "D", "Ꭺ": "A", "Ꭼ": "E", "Ꮃ": "W", "Ꮋ": "H", "Ꮐ": "G", "Ꮖ": "I",
    "Ꮒ": "h", "Ꮓ": "Z", "Ꮪ": "S", "Ꮮ": "L", "Ꮯ": "C", "Ꮲ": "P", "Ꮳ": "C",
    "Ꮷ": "J", "Ꮸ": "G", "Ꮹ": "W", "Ꮺ": "W", "Ꮻ": "W", "Ꮾ": "V", "Ᏸ": "B",
    "Ᏻ": "G", "Ᏼ": "B",
}


def fold_confusables(symbol: str) -> str:
    """Reduce a symbol to the ASCII it is trying to look like.

    >>> fold_confusables("ՍЅᎠТ")
    'USDT'
    >>> fold_confusables("USDC")
    'USDC'
    """
    # NFKC first, which folds fullwidth and mathematical variants on its own.
    normalised = unicodedata.normalize("NFKC", symbol)
    return "".join(_CONFUSABLES.get(ch, ch) for ch in normalised)


def impersonates(symbol: str, targets: frozenset[str] = IMPERSONATION_TARGETS) -> str | None:
    """The trusted ticker ``symbol`` is dressed up as, if any.

    Only non-ASCII symbols can impersonate: a token legitimately called USDC is
    spelled in ASCII and is not the attack.

    >>> impersonates("ՍЅᎠТ")
    'USDT'
    >>> impersonates("USDT") is None
    True
    >>> impersonates("Ethereum") is None
    True
    """
    if symbol.isascii():
        return None
    folded = fold_confusables(symbol).upper().strip()
    return folded if folded in targets else None


def is_listed(pool: Pool) -> bool:
    """True when CoinGecko tracks both of the pool's tokens in their own right.

    A CoinGecko token id is the one piece of evidence about a pool that does
    not come from the pool. Both sides must have one: a forged token paired
    against real USDC is still a forged token.

    >>> from cascade.types import Pool, Token
    >>> usdc = Token(address="E", symbol="USDC", coingecko_id="usd-coin")
    >>> ray = Token(address="R", symbol="RAY", coingecko_id="raydium")
    >>> new = Token(address="N", symbol="OPCAT")
    >>> mk = lambda b: Pool(address="p", base=b, quote=usdc, reserve_usd=1.0,
    ...                     base_price_usd=1.0, quote_price_usd=1.0)
    >>> is_listed(mk(ray)), is_listed(mk(new))
    (True, False)
    """
    return bool(pool.base.coingecko_id) and bool(pool.quote.coingecko_id)


def usd_per_trade(pool: Pool) -> float:
    """Average dollars moved per trade over 24 hours, or 0 when unknowable.

    >>> from cascade.types import Pool, Token
    >>> t = lambda s: Token(address=s, symbol=s)
    >>> p = Pool(address="p", base=t("A"), quote=t("B"), reserve_usd=1e6,
    ...          base_price_usd=1.0, quote_price_usd=1.0,
    ...          volume_24h_usd=954_481_001.0, tx_count_24h=16)
    >>> round(usd_per_trade(p))
    59655063
    """
    if pool.tx_count_24h <= 0:
        return 0.0
    return pool.volume_24h_usd / pool.tx_count_24h


@dataclass(slots=True)
class Screening:
    """What the screen kept, what it dropped, and on what grounds."""

    kept: list[Pool] = field(default_factory=list)
    rejected: list[tuple[Pool, str]] = field(default_factory=list)

    @property
    def rejected_tvl(self) -> float:
        """Claimed TVL that did not survive -- the size of the lie avoided."""
        return sum(p.reserve_usd for p, _ in self.rejected)

    def reasons(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _, reason in self.rejected:
            counts[reason] = counts.get(reason, 0) + 1
        return counts

    def describe(self) -> str:
        if not self.rejected:
            return f"{len(self.kept)} pools, none screened out"
        parts = ", ".join(f"{n} {r}" for r, n in sorted(self.reasons().items()))
        return (
            f"{len(self.kept)} pools kept; {len(self.rejected)} screened out "
            f"({parts}) carrying ${self.rejected_tvl:,.0f} of claimed TVL"
        )


def screen_pools(
    pools: list[Pool],
    *,
    max_usd_per_trade: float = MAX_USD_PER_TRADE,
    min_trades_to_judge: int = MIN_TRADES_TO_JUDGE,
    min_turnover: float = MIN_TURNOVER,
    turnover_tvl_floor: float = TURNOVER_TVL_FLOOR,
    idle_tvl_floor: float = IDLE_TVL_FLOOR,
    unlisted_tvl_ceiling: float = UNLISTED_TVL_CEILING,
    unlisted_turnover: float = UNLISTED_TURNOVER,
) -> Screening:
    """Drop pools whose own reported numbers contradict each other.

    Every rejection is recorded with its reason rather than filtered silently,
    because dropping a real venue biases the graph just as surely as keeping a
    fake one, and a reader should be able to audit either direction.

    >>> from cascade.types import Pool, Token
    >>> t = lambda s: Token(address=s, symbol=s)
    >>> real = Pool(address="r", base=t("SOL"), quote=t("USDC"), reserve_usd=14_874_673,
    ...             base_price_usd=200.0, quote_price_usd=1.0,
    ...             volume_24h_usd=75_306_578.0, tx_count_24h=78_014)
    >>> fake = Pool(address="f", base=t("ՍЅᎠТ"), quote=t("ՍЅᎠТ"), reserve_usd=1_119_813_052,
    ...             base_price_usd=0.99, quote_price_usd=0.99,
    ...             volume_24h_usd=954_481_001.0, tx_count_24h=16)
    >>> s = screen_pools([real, fake])
    >>> [p.base.symbol for p in s.kept]
    ['SOL']
    >>> s.reasons()
    {'impersonated symbol': 1}

    A fabricated-price pool needs no homoglyph and may trade a little; it is
    caught by having almost no turnover against an enormous claimed reserve.

    >>> ghost = Pool(address="g", base=t("MONERO"), quote=t("SOL"),
    ...              reserve_usd=1_968_377_496.0, base_price_usd=1.0,
    ...              quote_price_usd=1.0, volume_24h_usd=3_176_902.0,
    ...              tx_count_24h=186)
    >>> screen_pools([ghost]).reasons()
    {'idle capital': 1}

    And a pool may trade enough to clear that floor and still be claiming a
    size nothing outside itself corroborates.

    >>> usdc = Token(address="E", symbol="USDC", coingecko_id="usd-coin")
    >>> opcat = Pool(address="o", base=t("OPCAT"), quote=usdc,
    ...              reserve_usd=12_952_385.0, base_price_usd=1.0,
    ...              quote_price_usd=1.0, volume_24h_usd=1_452_000.0,
    ...              tx_count_24h=4_100)
    >>> screen_pools([opcat]).reasons()
    {'unlisted outsized claim': 1}

    The same pool one tenth the size passes: it can no longer distort the
    graph, so there is nothing to protect against.

    >>> from dataclasses import replace
    >>> small = replace(opcat, reserve_usd=1_295_238.0, volume_24h_usd=145_200.0)
    >>> [p.base.symbol for p in screen_pools([small]).kept]
    ['OPCAT']
    """
    out = Screening()
    for pool in pools:
        target = impersonates(pool.base.symbol) or impersonates(pool.quote.symbol)
        if target is not None:
            out.rejected.append((pool, "impersonated symbol"))
            continue

        per_trade = usd_per_trade(pool)
        if pool.tx_count_24h >= min_trades_to_judge and per_trade > max_usd_per_trade:
            out.rejected.append((pool, "implausible trade size"))
            continue

        if pool.reserve_usd > idle_tvl_floor and pool.tx_count_24h == 0:
            out.rejected.append((pool, "no trades"))
            continue

        if pool.reserve_usd > turnover_tvl_floor and pool.turnover() < min_turnover:
            out.rejected.append((pool, "idle capital"))
            continue

        if (
            pool.reserve_usd > unlisted_tvl_ceiling
            and not is_listed(pool)
            and pool.turnover() < unlisted_turnover
        ):
            out.rejected.append((pool, "unlisted outsized claim"))
            continue

        out.kept.append(pool)
    return out
