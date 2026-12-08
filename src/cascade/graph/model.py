"""The token-pool graph, stored for fast repeated traversal.

Shape of the problem
--------------------
Solana has millions of pools. A usable contagion graph is a filtered subgraph --
typically a few thousand pools over a few thousand tokens -- but it is traversed
many times per simulation and re-solved on every WebSocket tick, so layout
matters more than it would for a one-shot analysis.

Three decisions drive the design:

* **Tokens are deduplicated by mint, pools are not.** The same pair may trade on
  six venues with different curves. Collapsing them early would destroy exactly
  the information the AMM layer exists to use, so parallel pools stay separate
  edges and are only combined inside the weighted average.
* **Edges are stored once, indexed twice.** Each pool appears in the incidence
  list of both its tokens, so "every pool touching token i" is a contiguous slice
  rather than a scan. This is what keeps a full re-solve inside the real-time
  budget.
* **The index is dense and stable.** Tokens get integer ids assigned once at
  build time, so the solver works on numpy arrays and scipy sparse matrices
  throughout and never touches a dict on the hot path.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from cascade.types import LST_MINTS, STABLE_MINTS, Pool, Token

__all__ = ["TokenGraph"]


@dataclass(slots=True)
class TokenGraph:
    """Tokens as nodes, pools as weighted edges.

    Attributes
    ----------
    tokens:
        Dense, stable ordering. ``tokens[i]`` is the token with integer id ``i``.
    pools:
        All edges. ``edge_base[e]`` and ``edge_quote[e]`` give the token ids of
        ``pools[e]``.
    incident:
        ``incident[i]`` lists the edge ids of every pool holding token ``i``.
    anchor_ids:
        Tokens treated as USD numeraire -- the stablecoins. Pinned at zero shock
        unless a scenario explicitly moves them, which is how a depeg is
        expressed.
    external_anchor_usd:
        Per-token depth of off-chain price discovery, in the same units as pool
        depth. A token with a deep Binance market has its USD price set globally,
        so a SOL move does not drag it through its SOL pool; a token that exists
        only on Solana has no such defence. Populated by
        :func:`cascade.graph.build.estimate_external_anchors` and zero by
        default.
    """

    tokens: list[Token] = field(default_factory=list)
    pools: list[Pool] = field(default_factory=list)
    index: dict[str, int] = field(default_factory=dict)

    edge_base: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    edge_quote: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    incident: list[list[int]] = field(default_factory=list)

    anchor_ids: set[int] = field(default_factory=set)
    external_anchor_usd: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )

    # -- construction -------------------------------------------------------

    @classmethod
    def from_pools(cls, pools: list[Pool]) -> TokenGraph:
        """Build a graph from an arbitrary, possibly redundant pool list.

        Pools that cannot be modelled -- missing prices, zero reserves, or a
        self-pair -- are dropped rather than carried as silent zeros, so the node
        and edge counts in a report always describe something real.

        >>> from cascade.types import Token, Pool, USDC_MINT, SOL_MINT
        >>> sol = Token(SOL_MINT, "SOL"); usdc = Token(USDC_MINT, "USDC")
        >>> meme = Token("MemeMint1111", "MEME")
        >>> g = TokenGraph.from_pools([
        ...     Pool("p1", sol, usdc, 5e7, 200.0, 1.0),
        ...     Pool("p2", meme, sol, 2e5, 0.01, 200.0),
        ... ])
        >>> len(g.tokens), len(g.pools)
        (3, 2)
        >>> sorted(g.tokens[i].symbol for i in g.anchor_ids)
        ['USDC']
        >>> [g.tokens[e].symbol for e in (g.edge_base[1], g.edge_quote[1])]
        ['MEME', 'SOL']
        """
        graph = cls()
        bases: list[int] = []
        quotes: list[int] = []

        for pool in pools:
            if not pool.is_priced:
                continue
            if pool.base.key == pool.quote.key:
                continue
            b = graph._intern(pool.base)
            q = graph._intern(pool.quote)
            eid = len(graph.pools)
            graph.pools.append(pool)
            bases.append(b)
            quotes.append(q)
            graph.incident[b].append(eid)
            graph.incident[q].append(eid)

        graph.edge_base = np.asarray(bases, dtype=np.int32)
        graph.edge_quote = np.asarray(quotes, dtype=np.int32)
        graph.external_anchor_usd = np.zeros(len(graph.tokens), dtype=np.float64)
        graph.anchor_ids = {
            i for i, tok in enumerate(graph.tokens) if tok.address in STABLE_MINTS
        }
        return graph

    def _intern(self, token: Token) -> int:
        existing = self.index.get(token.key)
        if existing is not None:
            # Keep the richer record: later pages often carry symbol and
            # CoinGecko id that the first sighting lacked.
            current = self.tokens[existing]
            if not current.coingecko_id and token.coingecko_id:
                self.tokens[existing] = token
            return existing
        idx = len(self.tokens)
        self.index[token.key] = idx
        self.tokens.append(token)
        self.incident.append([])
        return idx

    # -- queries ------------------------------------------------------------

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def n_pools(self) -> int:
        return len(self.pools)

    def id_of(self, token_or_address: str) -> int:
        """Resolve a mint address, namespaced key, or symbol to a token id."""
        needle = token_or_address
        if needle in self.index:
            return self.index[needle]
        for network in ("solana",):
            key = f"{network}_{needle}"
            if key in self.index:
                return self.index[key]
        upper = needle.upper()
        for i, tok in enumerate(self.tokens):
            if tok.symbol.upper() == upper:
                return i
        raise KeyError(f"token not found in graph: {token_or_address!r}")

    def counterparty_id(self, edge: int, token_id: int) -> int:
        b = int(self.edge_base[edge])
        return int(self.edge_quote[edge]) if b == token_id else b

    def total_reserve_usd(self, token_id: int) -> float:
        """Summed TVL of every pool holding this token."""
        return sum(self.pools[e].reserve_usd for e in self.incident[token_id])

    def degree(self, token_id: int) -> int:
        return len(self.incident[token_id])

    def lst_ids(self) -> set[int]:
        """Token ids that are liquid-staking wrappers of SOL.

        Called out separately because a portfolio holding SOL, mSOL and jitoSOL
        is one position wearing three hats, and no amount of graph topology will
        say so -- the pools between them are deep and the correlation is
        structural rather than liquidity-driven.
        """
        wanted = set(LST_MINTS.values())
        return {i for i, tok in enumerate(self.tokens) if tok.address in wanted}

    def describe(self) -> dict[str, object]:
        """Summary counts for logs and the API's ``/graph`` endpoint."""
        by_family: dict[str, int] = defaultdict(int)
        for pool in self.pools:
            by_family[pool.family.value] += 1
        return {
            "tokens": self.n_tokens,
            "pools": self.n_pools,
            "anchors": len(self.anchor_ids),
            "total_tvl_usd": sum(p.reserve_usd for p in self.pools),
            "pools_by_family": dict(sorted(by_family.items())),
            "isolated_tokens": sum(1 for i in range(self.n_tokens) if self.degree(i) == 0),
        }
