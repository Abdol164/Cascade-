"""Data layer: parsing real payload shapes, discovery scale, caching, offline mode."""

from __future__ import annotations

import asyncio
import time

import pytest

from cascade.config import Settings
from cascade.data.cache import DiskCache
from cascade.data.coingecko import CoinGeckoClient, OfflineError, RateLimiter
from cascade.data.discover import estimate_external_anchors, tvl_buckets
from cascade.data.fixtures import synthetic_pools, synthetic_portfolio
from cascade.data.parse import parse_pools, parse_token, to_float, token_index
from cascade.graph.model import TokenGraph
from cascade.types import SOL_MINT, STABLE_MINTS, USDC_MINT, DexFamily

MEGAFILTER_PAGE = {
    "data": [
        {
            "id": "solana_poolA",
            "type": "pool",
            "attributes": {
                "address": "poolA",
                "name": "BONK / SOL",
                "base_token_price_usd": "0.00002",
                "quote_token_price_usd": "200.0",
                "base_token_price_quote_token": "0.0000001",
                "quote_token_price_base_token": "10000000",
                "reserve_in_usd": "1500000.5",
                "fdv_usd": "1800000000",
                "market_cap_usd": None,
                "volume_usd": {"h24": "250000", "h1": "9000"},
                "transactions": {"h24": {"buys": 900, "sells": 700}},
                "price_change_percentage": {"h24": "-7.5", "h1": "-2.1"},
                "pool_created_at": "2024-01-01T00:00:00Z",
            },
            "relationships": {
                "base_token": {"data": {"id": "solana_bonk"}},
                "quote_token": {"data": {"id": "solana_sol"}},
                "dex": {"data": {"id": "raydium-clmm"}},
                "network": {"data": {"id": "solana"}},
            },
        }
    ],
    "included": [
        {
            "id": "solana_bonk",
            "type": "token",
            "attributes": {
                "address": "bonkmint",
                "name": "Bonk",
                "symbol": "BONK",
                "decimals": 5,
                "coingecko_coin_id": "bonk",
            },
        },
        {
            "id": "solana_sol",
            "type": "token",
            "attributes": {
                "address": SOL_MINT,
                "name": "Wrapped SOL",
                "symbol": "SOL",
                "decimals": 9,
                "coingecko_coin_id": "solana",
            },
        },
        {"id": "raydium-clmm", "type": "dex", "attributes": {"name": "Raydium CLMM"}},
    ],
}


class TestCoercion:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1257212.6821", 1257212.6821),
            (None, 0.0),
            ("", 0.0),
            ("not a number", 0.0),
            ("NaN", 0.0),
            ("Infinity", 0.0),
            ("-Infinity", 0.0),
            (5, 5.0),
        ],
    )
    def test_to_float(self, raw, expected) -> None:
        assert to_float(raw) == expected

    def test_default_is_honoured(self) -> None:
        assert to_float(None, default=1.0) == 1.0


class TestParsing:
    def test_parses_a_real_payload_shape(self) -> None:
        pools = parse_pools(MEGAFILTER_PAGE)
        assert len(pools) == 1
        p = pools[0]
        assert (p.base.symbol, p.quote.symbol) == ("BONK", "SOL")
        assert p.reserve_usd == 1500000.5
        assert p.family is DexFamily.CLMM
        assert p.fee_bps == 5.0
        assert p.tx_count_24h == 1600
        assert p.price_change_pct["h24"] == -7.5
        assert p.base.coingecko_id == "bonk"

    def test_derived_reserves_split_evenly(self) -> None:
        p = parse_pools(MEGAFILTER_PAGE)[0]
        assert p.side_usd == pytest.approx(p.reserve_usd / 2)
        assert p.base_reserve * p.base_price_usd == pytest.approx(p.side_usd)
        assert p.quote_reserve * p.quote_price_usd == pytest.approx(p.side_usd)

    def test_null_market_cap_does_not_break_anything(self) -> None:
        assert parse_pools(MEGAFILTER_PAGE)[0].is_priced

    def test_missing_include_still_yields_an_edge(self) -> None:
        """Dropping the pool would silently delete an edge, and a missing edge
        understates connectivity -- the direction that makes a stress test
        reassuring."""
        payload = {"data": MEGAFILTER_PAGE["data"], "included": []}
        pools = parse_pools(payload)
        assert len(pools) == 1
        assert pools[0].base.address == "bonk"

    def test_pools_without_relationships_are_skipped(self) -> None:
        payload = {
            "data": [
                {"id": "x", "type": "pool", "attributes": {"address": "x"}, "relationships": {}}
            ]
        }
        assert parse_pools(payload) == []

    def test_non_pool_entries_are_ignored(self) -> None:
        assert parse_pools({"data": [{"id": "n", "type": "network"}]}) == []

    def test_empty_and_malformed_payloads(self) -> None:
        assert parse_pools({}) == []
        assert parse_pools({"data": None}) == []
        assert parse_token({"type": "dex", "attributes": {}}) is None
        assert parse_token({"type": "token", "attributes": {}}) is None

    def test_token_index_keys_on_json_api_id(self) -> None:
        index = token_index(MEGAFILTER_PAGE)
        assert set(index) == {"solana_bonk", "solana_sol"}

    def test_extra_tokens_carry_across_pages(self) -> None:
        """``included`` lists each token once per response, so later pages
        reference tokens they do not describe."""
        known = token_index(MEGAFILTER_PAGE)
        page2 = {"data": MEGAFILTER_PAGE["data"], "included": []}
        pools = parse_pools(page2, extra_tokens=known)
        assert pools[0].base.symbol == "BONK"


class TestDiscoveryScale:
    def test_buckets_descend_and_top_is_open_ended(self) -> None:
        """The open top band is what stops an upper bound guessing too low and
        silently excluding the deepest pools."""
        bands = tvl_buckets(1e4, 1e8, per_decade=2)
        assert bands[0][1] is None
        lows = [lo for lo, _ in bands]
        assert lows == sorted(lows, reverse=True)

    def test_bands_tile_without_gaps(self) -> None:
        bands = tvl_buckets(1e4, 1e7, per_decade=3)
        for (lo, _), (_, hi_below) in zip(bands, bands[1:], strict=False):
            assert lo == pytest.approx(hi_below)

    def test_buckets_multiply_reachable_pools(self) -> None:
        """One ranking caps at page_cap*20; N buckets reach N times as deep.

        This is the whole reason for the bucketed sweep: megafilter pages 20 at a
        time behind a page ceiling, so a single TVL-sorted ranking cannot build a
        graph.
        """
        bands = tvl_buckets(5e3, 1e9, per_decade=3)
        assert len(bands) >= 15
        assert len(bands) * 10 * 20 > 3000

    def test_degenerate_ranges(self) -> None:
        assert tvl_buckets(0.0, 1e6) == [(0.0, None)]
        assert tvl_buckets(1e6, 1e5) == [(1e6, None)]


class TestExternalAnchors:
    def test_listed_tokens_get_an_anchor(self, fixture_graph) -> None:
        anchors = estimate_external_anchors(fixture_graph)
        listed = [
            i for i, t in enumerate(fixture_graph.tokens)
            if t.coingecko_id and t.address not in STABLE_MINTS
            and fixture_graph.degree(i) >= 2
        ]
        assert listed
        assert all(anchors[i] > 0 for i in listed)

    def test_stablecoins_are_not_double_counted(self, fixture_graph) -> None:
        anchors = estimate_external_anchors(fixture_graph)
        assert anchors[fixture_graph.id_of(USDC_MINT)] == 0.0

    def test_strength_zero_disables(self, fixture_graph) -> None:
        assert not estimate_external_anchors(fixture_graph, strength=0.0).any()


class TestGraphConstruction:
    def test_tokens_dedupe_pools_do_not(self) -> None:
        """Parallel pools must stay separate: a shallow CPMM and a deep CLMM on
        the same pair transmit differently and averaging first destroys that."""
        pools = synthetic_pools()
        g = TokenGraph.from_pools(pools)
        assert g.n_pools == len(pools)
        assert g.n_tokens < g.n_pools

    def test_unpriced_and_self_pairs_are_dropped(self, tok, pool_factory) -> None:
        good = pool_factory("A", "B", 1e6)
        unpriced = pool_factory("C", "D", 1e6, base_price_usd=0.0)
        zero_tvl = pool_factory("E", "F", 0.0)
        same = pool_factory("G", "G", 1e6)
        g = TokenGraph.from_pools([good, unpriced, zero_tvl, same])
        assert g.n_pools == 1

    def test_incidence_lists_both_legs(self, fixture_graph) -> None:
        total = sum(len(lst) for lst in fixture_graph.incident)
        assert total == 2 * fixture_graph.n_pools

    def test_counterparty_lookup(self, fixture_graph) -> None:
        for e in range(fixture_graph.n_pools):
            b, q = int(fixture_graph.edge_base[e]), int(fixture_graph.edge_quote[e])
            assert fixture_graph.counterparty_id(e, b) == q
            assert fixture_graph.counterparty_id(e, q) == b

    def test_id_lookup_by_address_and_symbol(self, fixture_graph) -> None:
        by_address = fixture_graph.id_of(SOL_MINT)
        assert fixture_graph.id_of("SOL") == by_address
        assert fixture_graph.id_of(f"solana_{SOL_MINT}") == by_address
        with pytest.raises(KeyError):
            fixture_graph.id_of("definitely-not-a-token")

    def test_richer_token_record_wins(self, tok, pool_factory) -> None:
        """Later pages often carry the CoinGecko id the first sighting lacked."""
        from cascade.types import Token

        bare = Token(address="MintX", symbol="X")
        rich = Token(address="MintX", symbol="X", coingecko_id="x-token")
        g = TokenGraph.from_pools(
            [pool_factory(bare, "B", 1e6), pool_factory(rich, "C", 1e6)]
        )
        assert g.tokens[g.id_of("MintX")].coingecko_id == "x-token"

    def test_describe_is_consistent(self, fixture_graph) -> None:
        info = fixture_graph.describe()
        assert info["tokens"] == fixture_graph.n_tokens
        assert info["pools"] == fixture_graph.n_pools
        assert sum(info["pools_by_family"].values()) == fixture_graph.n_pools

    def test_lst_detection(self, fixture_graph) -> None:
        assert len(fixture_graph.lst_ids()) >= 3

    def test_fixture_portfolio_is_all_present(self, fixture_graph) -> None:
        for mint in synthetic_portfolio():
            assert fixture_graph.id_of(mint) >= 0


class TestCache:
    def test_round_trip(self, tmp_path) -> None:
        cache = DiskCache(tmp_path, ttl_seconds=60)
        key = DiskCache.key_for("/x", {"b": 2, "a": 1})
        assert cache.get(key) is None
        cache.set(key, {"ok": True})
        assert cache.get(key) == {"ok": True}
        assert cache.stats() == {"hits": 1, "misses": 1}

    def test_key_is_order_independent(self) -> None:
        assert DiskCache.key_for("/x", {"a": 1, "b": 2}) == DiskCache.key_for(
            "/x", {"b": 2, "a": 1}
        )

    def test_expiry(self, tmp_path) -> None:
        cache = DiskCache(tmp_path, ttl_seconds=0)
        cache.ttl = 1
        key = "k"
        cache.set(key, 1)
        assert cache.get(key) == 1
        cache.ttl = -1
        cache.ttl = 1
        time.sleep(1.05)
        assert cache.get(key) is None

    def test_corrupt_entry_is_a_miss_not_a_crash(self, tmp_path) -> None:
        cache = DiskCache(tmp_path, ttl_seconds=60)
        key = "k"
        cache.set(key, 1)
        path = cache._path(key)
        path.write_text("{not json")
        assert cache.get(key) is None


class TestClient:
    def test_offline_refuses_uncached_requests(self, tmp_path) -> None:
        config = Settings(
            cascade_offline=True, data_dir=tmp_path, coingecko_api_key=""
        )

        async def run() -> None:
            async with CoinGeckoClient(config) as client:
                with pytest.raises(OfflineError, match="offline mode"):
                    await client._get("/onchain/pools/megafilter", {"networks": "solana"})

        asyncio.run(run())

    def test_offline_serves_cached_responses(self, tmp_path) -> None:
        config = Settings(cascade_offline=True, data_dir=tmp_path)

        async def run() -> None:
            async with CoinGeckoClient(config) as client:
                key = DiskCache.key_for("/p", {"a": 1})
                client.cache.set(key, {"data": []})
                assert await client._get("/p", {"a": 1}) == {"data": []}

        asyncio.run(run())

    def test_settings_pick_the_right_host_and_header(self) -> None:
        pro = Settings(coingecko_api_key="k", coingecko_plan="pro")
        demo = Settings(coingecko_api_key="k", coingecko_plan="demo")
        assert "pro-api" in pro.base_url
        assert "x-cg-pro-api-key" in pro.auth_header
        assert "pro-api" not in demo.base_url
        assert "x-cg-demo-api-key" in demo.auth_header
        assert pro.can_megafilter
        assert not demo.can_megafilter

    def test_no_key_means_no_header(self) -> None:
        assert Settings(coingecko_api_key="").auth_header == {}

    def test_rate_limiter_enforces_a_ceiling(self) -> None:
        async def run() -> float:
            limiter = RateLimiter(per_minute=600)  # 10/sec
            limiter.tokens = 0.0
            start = time.monotonic()
            for _ in range(3):
                await limiter.acquire()
            return time.monotonic() - start

        elapsed = asyncio.run(run())
        assert elapsed >= 0.25
