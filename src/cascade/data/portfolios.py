"""Demo wallets.

The synthetic wallet is chosen by *structure*, against a graph whose shape is
known. The live wallet has to be chosen by name, which on Solana is a trap: a
scan of the busiest pools on 2026-12-09 turned up a token with the symbol
``bonk`` at mint ``SnsJYYnD...``, which is not BONK. Picking demo positions by
ticker would have walked straight into the same class of forgery the
credibility screen exists to catch.

So every mint here is taken from a pool payload that carried a CoinGecko token
id -- CoinGecko's own statement that the mint is the listed asset -- and the id
is recorded beside it so the claim is checkable rather than asserted.

That signal is used *only* to choose the demo wallet. It would be a poor graph
filter: most of the long tail is unlisted, and the long tail is the subject.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Holding:
    mint: str
    symbol: str
    coingecko_id: str
    usd: float
    rationale: str
    """Why a real holder would say they own this -- the belief the simulation
    is there to test."""


#: A wallet that looks diversified: a major, two bridged assets from other
#: chains, a yield token, a Solana-native mid-cap, and a dollar position.
#: Four of the six are things a holder would describe as "not a SOL bet".
LIVE_DEMO: tuple[Holding, ...] = (
    Holding(
        mint="So11111111111111111111111111111111111111112",
        symbol="SOL",
        coingecko_id="wrapped-solana",
        usd=12_000.0,
        rationale="the position the holder knows is SOL",
    ),
    Holding(
        mint="cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij",
        symbol="cbBTC",
        coingecko_id="coinbase-wrapped-btc",
        usd=9_000.0,
        rationale="'bitcoin exposure, uncorrelated to Solana'",
    ),
    Holding(
        mint="98sMhvDwXj1RQi5c5Mndm3vPe9cBqPrbLaufMXFNMh5g",
        symbol="HYPE",
        coingecko_id="wormhole-bridged-hype",
        usd=8_000.0,
        rationale="'a different L1 entirely'",
    ),
    Holding(
        mint="pumpCmXqMfrsAkQ5r49WcJnRayYRqmXz6ae8H7H9Dfn",
        symbol="PUMP",
        coingecko_id="pump-fun",
        usd=8_000.0,
        rationale="a Solana-native mid-cap, openly a SOL-beta bet",
    ),
    Holding(
        mint="27G8MtK7VtTcCHkpASjSDdkWWYfoqT6ggEuKidVJidD4",
        symbol="JLP",
        coingecko_id="jupiter-perpetuals-liquidity-provider-token",
        usd=7_000.0,
        rationale="'yield, not directional'",
    ),
    Holding(
        mint="2b1kV6DkPAnxd5ixfnxCpjxmKwqjjaYmCZfHsFu24GXo",
        symbol="PYUSD",
        coingecko_id="paypal-usd",
        usd=6_000.0,
        rationale="dollars -- the one position that should be independent",
    ),
)


def live_demo_portfolio() -> dict[str, float]:
    """Mint to USD, totalling $50,000 to match the synthetic wallet.

    >>> round(sum(live_demo_portfolio().values()))
    50000
    >>> len(live_demo_portfolio())
    6
    """
    return {h.mint: h.usd for h in LIVE_DEMO}


def live_demo_mints() -> tuple[str, ...]:
    """Seeds for discovery, so held positions are never cut by a budget.

    >>> "So11111111111111111111111111111111111111112" in live_demo_mints()
    True
    """
    return tuple(h.mint for h in LIVE_DEMO)
