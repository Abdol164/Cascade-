"""A synthetic but structurally faithful Solana liquidity graph.

Purpose
-------
Cascade's maths has to be testable and its demo reproducible without a key, a
network, or a particular day's market. This module generates a graph that
reproduces the *topology* that makes Solana contagious, with a fixed seed so
every run and every test sees the same numbers.

What it reproduces, and why each piece matters
----------------------------------------------
* **SOL as a near-universal hub.** Almost every long-tail token's deepest pool is
  against SOL, which is the single fact the whole project rests on.
* **A heavy TVL tail.** Pool depth is log-normal over four orders of magnitude,
  so the graph contains both $40M majors and $20k pairs. Models that only see the
  deep end conclude the chain is safe.
* **A realistic DEX mix.** Constant product for the tail, CLMM for majors, a few
  oracle venues and launch curves -- so the family-dependent transmission in
  :mod:`cascade.amm` is actually exercised rather than assumed.
* **Asymmetric USDC coverage.** Majors have deep USDC floors, mid-caps have thin
  ones, and the tail has none. This is what separates genuinely diversified
  positions from "long SOL with extra steps".
* **Token-to-token pairs.** MEME/BONK-style pools with no stablecoin leg, which
  are the only way second-order propagation can happen at all.
* **Liquid-staking tokens.** Structurally identical to SOL, so a portfolio
  holding SOL and two LSTs can be shown to be one position rather than three.
* **A deliberate trapdoor.** One mid-cap whose only USD floor is a tight CLMM
  range -- deep enough to look safe in a 5% move, gone in a 40% one.

The fixture is not a forecast of any real token and the mints are obvious
placeholders. It exists so the engine can be checked against a graph whose
correct qualitative answers are known in advance.
"""

from __future__ import annotations

import numpy as np

from cascade.types import (
    LST_MINTS,
    SOL_MINT,
    USDC_MINT,
    USDT_MINT,
    DexFamily,
    Pool,
    Token,
)

__all__ = ["synthetic_pools", "synthetic_portfolio", "FIXTURE_NOTE"]

FIXTURE_NOTE = (
    "Synthetic fixture graph. Mints are placeholders and prices are invented; "
    "the topology mirrors Solana's but no token here is real."
)

_SOL_USD = 205.0


def _tok(symbol: str, *, listed: bool = False, mint: str | None = None) -> Token:
    return Token(
        address=mint or f"Fx{symbol}{'1' * max(0, 11 - len(symbol))}",
        symbol=symbol,
        name=f"{symbol} (fixture)",
        decimals=6,
        coingecko_id=f"fixture-{symbol.lower()}" if listed else None,
    )


def synthetic_pools(seed: int = 20261208, tail_tokens: int = 120) -> list[Pool]:
    """Generate the fixture graph.

    Parameters
    ----------
    tail_tokens:
        How many long-tail tokens to create. The default gives a graph of roughly
        150 tokens and 300 pools -- small enough to simulate instantly, large
        enough that the sparse solver is doing real work.

    >>> pools = synthetic_pools()
    >>> len(pools) > 200
    True
    >>> # SOL is in the overwhelming majority of pools: that is the hub structure.
    >>> sol_pools = sum(1 for p in pools
    ...                 if SOL_MINT in (p.base.address, p.quote.address))
    >>> sol_pools / len(pools) > 0.5
    True
    >>> # Every family the AMM layer models is represented.
    >>> len({p.family for p in pools}) >= 5
    True
    >>> # Deterministic.
    >>> [p.reserve_usd for p in synthetic_pools()[:3]] == \\
    ...     [p.reserve_usd for p in synthetic_pools()[:3]]
    True
    """
    rng = np.random.default_rng(seed)
    pools: list[Pool] = []

    sol = Token(SOL_MINT, "SOL", "Wrapped SOL", 9, coingecko_id="solana")
    usdc = Token(USDC_MINT, "USDC", "USD Coin", 6, coingecko_id="usd-coin")
    usdt = Token(USDT_MINT, "USDT", "Tether", 6, coingecko_id="tether")

    def add(
        base: Token,
        quote: Token,
        tvl: float,
        base_usd: float,
        quote_usd: float,
        dex: str,
        family: DexFamily,
        turnover: float,
    ) -> Pool:
        pool = Pool(
            address=f"fxpool{len(pools):05d}",
            base=base,
            quote=quote,
            reserve_usd=float(tvl),
            base_price_usd=float(base_usd),
            quote_price_usd=float(quote_usd),
            base_per_quote=float(quote_usd / base_usd) if base_usd else 0.0,
            dex_id=dex,
            family=family,
            volume_24h_usd=float(tvl * turnover),
            tx_count_24h=int(max(1.0, tvl * turnover / 450.0)),
            price_change_pct={"h24": float(rng.normal(0.0, 4.0))},
        )
        pools.append(pool)
        return pool

    # -- the spine: SOL's own USD markets --------------------------------
    add(sol, usdc, 4.2e7, _SOL_USD, 1.0, "orca-whirlpool", DexFamily.CLMM, 3.1)
    add(sol, usdc, 2.8e7, _SOL_USD, 1.0, "raydium-clmm", DexFamily.CLMM, 2.4)
    add(sol, usdc, 9.5e6, _SOL_USD, 1.0, "raydium", DexFamily.CONSTANT_PRODUCT, 1.2)
    add(sol, usdt, 7.1e6, _SOL_USD, 1.0, "orca-whirlpool", DexFamily.CLMM, 1.8)
    add(usdc, usdt, 1.4e7, 1.0, 1.0, "saber", DexFamily.STABLE, 0.6)
    add(sol, usdc, 3.3e6, _SOL_USD, 1.0, "lifinity-v2", DexFamily.ORACLE, 4.0)

    # -- liquid-staking tokens: SOL wearing a hat -------------------------
    for symbol, mint in LST_MINTS.items():
        lst = Token(mint, symbol, f"{symbol} staked SOL", 9, coingecko_id=f"fixture-{symbol.lower()}")
        peg = _SOL_USD * float(rng.uniform(1.02, 1.14))
        add(lst, sol, float(rng.uniform(4e6, 1.6e7)), peg, _SOL_USD,
            "orca-whirlpool", DexFamily.CLMM, float(rng.uniform(0.3, 1.2)))
        if rng.random() < 0.6:
            add(lst, usdc, float(rng.uniform(4e5, 2.5e6)), peg, 1.0,
                "raydium-clmm", DexFamily.CLMM, float(rng.uniform(0.2, 0.9)))

    # -- majors: listed off-chain, deep USDC floors -----------------------
    majors = ["JUP", "JTO", "RAY", "PYTH", "WIF", "BONK", "ORCA", "DRIFT"]
    major_tokens: list[Token] = []
    for symbol in majors:
        tok = _tok(symbol, listed=True)
        major_tokens.append(tok)
        price = float(10 ** rng.uniform(-5.0, 0.8))
        add(tok, sol, float(10 ** rng.uniform(5.9, 7.1)), price, _SOL_USD,
            "raydium-clmm", DexFamily.CLMM, float(rng.uniform(0.8, 4.0)))
        add(tok, usdc, float(10 ** rng.uniform(5.6, 6.9)), price, 1.0,
            "orca-whirlpool", DexFamily.CLMM, float(rng.uniform(0.6, 3.0)))
        if rng.random() < 0.5:
            add(tok, sol, float(10 ** rng.uniform(5.0, 6.2)), price, _SOL_USD,
                "raydium", DexFamily.CONSTANT_PRODUCT, float(rng.uniform(0.3, 1.5)))

    # -- the trapdoor: a mid-cap whose only floor is a tight CLMM range ---
    trap = _tok("TRAPDOOR")
    add(trap, sol, 1.9e6, 0.42, _SOL_USD, "raydium", DexFamily.CONSTANT_PRODUCT, 2.2)
    add(trap, usdc, 2.6e5, 0.42, 1.0, "orca-whirlpool", DexFamily.CLMM, 5.5)

    # -- an honestly independent token, as a control ----------------------
    indie = _tok("INDIE", listed=True)
    add(indie, usdc, 6.5e6, 1.85, 1.0, "orca-whirlpool", DexFamily.CLMM, 1.4)
    add(indie, usdt, 1.8e6, 1.85, 1.0, "raydium", DexFamily.CONSTANT_PRODUCT, 0.7)

    # -- the long tail ----------------------------------------------------
    tail: list[Token] = []
    tail_families = [
        ("raydium", DexFamily.CONSTANT_PRODUCT, 0.46),
        ("pumpswap", DexFamily.CONSTANT_PRODUCT, 0.20),
        ("meteora-dlmm", DexFamily.DLMM, 0.12),
        ("orca-whirlpool", DexFamily.CLMM, 0.10),
        ("pump-fun", DexFamily.BONDING_CURVE, 0.08),
        ("lifinity-v2", DexFamily.ORACLE, 0.04),
    ]
    names = [f[0] for f in tail_families]
    weights = np.array([f[2] for f in tail_families], dtype=float)
    weights /= weights.sum()
    family_by_dex = {f[0]: f[1] for f in tail_families}

    for n in range(tail_tokens):
        tok = _tok(f"T{n:03d}")
        tail.append(tok)
        price = float(10 ** rng.uniform(-8.0, -1.0))
        dex = names[int(rng.choice(len(names), p=weights))]
        # Log-normal TVL across four orders of magnitude.
        tvl = float(10 ** rng.normal(4.9, 0.75))
        add(tok, sol, tvl, price, _SOL_USD, dex, family_by_dex[dex],
            float(rng.uniform(0.1, 6.0)))

        # Only a minority of the tail has any USD floor at all, and the ones
        # that do usually have a thin one.
        roll = rng.random()
        if roll < 0.18:
            add(tok, usdc, tvl * float(rng.uniform(0.05, 0.4)), price, 1.0,
                "raydium", DexFamily.CONSTANT_PRODUCT, float(rng.uniform(0.1, 2.0)))
        elif roll < 0.24:
            add(tok, usdc, tvl * float(rng.uniform(0.4, 1.3)), price, 1.0,
                "orca-whirlpool", DexFamily.CLMM, float(rng.uniform(0.3, 3.0)))

        # A second SOL pool on another venue, as is common after graduation.
        if rng.random() < 0.22:
            alt = names[int(rng.choice(len(names), p=weights))]
            add(tok, sol, tvl * float(rng.uniform(0.1, 0.7)), price, _SOL_USD,
                alt, family_by_dex[alt], float(rng.uniform(0.1, 3.0)))

    # -- token-to-token pairs: the second-order channel -------------------
    hubs = [t for t in major_tokens if t.symbol in {"BONK", "WIF", "JUP"}]
    for _ in range(26):
        a = tail[int(rng.integers(0, len(tail)))]
        b = hubs[int(rng.integers(0, len(hubs)))]
        if a.address == b.address:
            continue
        add(a, b, float(10 ** rng.normal(4.4, 0.6)), 1e-5, 1e-4,
            "raydium", DexFamily.CONSTANT_PRODUCT, float(rng.uniform(0.1, 2.0)))

    # A short token-token chain with no stablecoin leg anywhere on it, so a
    # third-order path exists and the hop decomposition has something to find.
    chain = tail[:4]
    for left, right in zip(chain, chain[1:], strict=False):
        add(left, right, float(10 ** rng.normal(4.2, 0.4)), 1e-6, 1e-6,
            "pumpswap", DexFamily.CONSTANT_PRODUCT, float(rng.uniform(0.2, 1.5)))

    return pools


def synthetic_portfolio(seed: int = 20261208) -> dict[str, float]:
    """A six-position wallet that looks diversified and is not.

    Positions are chosen by **structure** rather than by name, by inspecting the
    generated graph, so the fixture keeps its meaning if the generator changes.
    One of each shape that the brief asks about:

    * a long-tail token whose only pool is a constant-product SOL pair -- a pure
      conduit, which should take essentially all of any SOL move,
    * a long-tail token with a thin stablecoin floor -- partial protection,
    * ``TRAPDOOR``, whose only floor is a tight CLMM range that holds in a small
      shock and is gone in a large one,
    * a major with a deep stablecoin floor and many venues,
    * ``INDIE``, priced only against stablecoins, which is genuinely independent
      and exists so the report has a true negative to find,
    * ``jitoSOL``, which is SOL wearing a different ticker.

    Returns mint address to USD value.

    >>> p = synthetic_portfolio()
    >>> len(p), round(sum(p.values()))
    (6, 50000)
    >>> # Every chosen mint is actually present in the fixture graph.
    >>> mints = {q.base.address for q in synthetic_pools()} | \\
    ...         {q.quote.address for q in synthetic_pools()}
    >>> all(m in mints for m in p)
    True
    """
    pools = synthetic_pools(seed)

    by_token: dict[str, list[Pool]] = {}
    for pool in pools:
        for tok in (pool.base, pool.quote):
            by_token.setdefault(tok.address, []).append(pool)

    stables = {USDC_MINT, USDT_MINT}

    def is_tail(address: str) -> bool:
        pools_here = by_token[address]
        symbol = next(
            t.symbol
            for p in pools_here
            for t in (p.base, p.quote)
            if t.address == address
        )
        return symbol.startswith("T") and len(symbol) == 4

    def floor_tvl(address: str) -> float:
        return sum(
            p.reserve_usd
            for p in by_token[address]
            if p.base.address in stables or p.quote.address in stables
        )

    def sol_only_cpmm(address: str) -> bool:
        pools_here = by_token[address]
        return (
            len(pools_here) == 1
            and SOL_MINT in (pools_here[0].base.address, pools_here[0].quote.address)
            and pools_here[0].family is DexFamily.CONSTANT_PRODUCT
        )

    tail = sorted(a for a in by_token if is_tail(a))

    # A pure conduit: one constant-product SOL pool and nothing else.
    conduit = next((a for a in tail if sol_only_cpmm(a)), tail[0])

    # A tail token with a floor, but a thin one relative to its SOL depth.
    def thinness(address: str) -> float:
        floor = floor_tvl(address)
        total = sum(p.reserve_usd for p in by_token[address])
        return floor / total if total > 0 else 1.0

    floored = [a for a in tail if 0.0 < thinness(a) < 0.25 and a != conduit]
    thin_floor = min(floored, key=thinness) if floored else tail[1]

    return {
        conduit: 12_000.0,
        thin_floor: 9_000.0,
        _tok("TRAPDOOR").address: 11_000.0,
        _tok("BONK", listed=True).address: 8_000.0,
        _tok("INDIE", listed=True).address: 6_000.0,
        LST_MINTS["jitoSOL"]: 4_000.0,
    }
