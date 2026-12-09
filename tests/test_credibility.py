"""Screening pools that claim numbers contradicting themselves.

The constants here are not invented. ``ՍЅᎠТ / ՍЅᎠТ`` was the top result of
CoinGecko's Solana megafilter by 24h volume on 2026-12-09, and the reference
distribution came from the top 100 pools in that same response.
"""

from __future__ import annotations

import pytest

from cascade.data.credibility import (
    MAX_USD_PER_TRADE,
    fold_confusables,
    impersonates,
    screen_pools,
    usd_per_trade,
)
from cascade.graph.model import TokenGraph

# The live forgery, verbatim: Armenian SEH, Cyrillic DZE, Cherokee A, Cyrillic TE.
SPOOF = "ՍЅᎠТ"


def test_the_live_forgery_folds_to_the_ticker_it_imitates():
    assert SPOOF.isascii() is False
    assert fold_confusables(SPOOF) == "USDT"
    assert impersonates(SPOOF) == "USDT"


def test_a_real_ticker_is_not_an_impersonation():
    # The attack is spelling a trusted ticker in another script. A token
    # actually called USDT is spelled in ASCII and must pass.
    for symbol in ("USDT", "USDC", "SOL", "jitoSOL", "BONK"):
        assert impersonates(symbol) is None


def test_non_ascii_symbols_that_imitate_nothing_are_left_alone():
    # Blanket-banning non-ASCII would quietly delete legitimate tokens, which
    # biases the graph just as surely as keeping a fake one.
    for symbol in ("Ethereum", "日本円", "Ñu", "Ξ", "кот"):
        assert impersonates(symbol) is None


def test_fullwidth_and_math_variants_fold_too():
    assert impersonates("ＵＳＤＣ") == "USDC"
    assert impersonates("\U0001d414\U0001d412\U0001d403\U0001d402") == "USDC"


def test_usd_per_trade_matches_the_observed_forgery(pool_factory):
    pool = pool_factory(
        "A", "B", 1_119_813_052.0, volume_24h_usd=954_481_001.0, tx_count_24h=16
    )
    assert usd_per_trade(pool) == pytest.approx(59_655_062.6, rel=1e-6)


def test_usd_per_trade_is_zero_when_there_are_no_trades(pool_factory):
    pool = pool_factory("A", "B", 1e6, volume_24h_usd=1e9, tx_count_24h=0)
    assert usd_per_trade(pool) == 0.0


def test_real_solana_pools_survive_the_screen(pool_factory):
    # Measured from the live top-100: dollars per trade ran p50 $420,
    # p95 $616, with the largest legitimate value $14,797.
    pools = [
        pool_factory("SOL", "USDC", 14_874_673.0, volume_24h_usd=75_306_578.0, tx_count_24h=78_014),
        pool_factory("SOL", "USDC", 2_418_678.0, volume_24h_usd=34_442_389.0, tx_count_24h=18_632),
        pool_factory("syrupUSDC", "USDC", 4_988_642.0, volume_24h_usd=5_371_468.0, tx_count_24h=363),
        pool_factory("WBTC", "SOL", 1_305_520.0, volume_24h_usd=6_462_188.0, tx_count_24h=74_168),
        pool_factory("USDT", "USDC", 1_089_341.0, volume_24h_usd=11_600_334.0, tx_count_24h=73_378),
    ]
    screening = screen_pools(pools)
    assert screening.rejected == []
    assert len(screening.kept) == 5


def test_the_forgery_is_rejected_and_its_claimed_tvl_reported(pool_factory, tok):
    real = pool_factory(
        "SOL", "USDC", 14_874_673.0, volume_24h_usd=75_306_578.0, tx_count_24h=78_014
    )
    fake = pool_factory(
        tok(SPOOF), tok(SPOOF), 1_119_813_052.0,
        volume_24h_usd=954_481_001.0, tx_count_24h=16,
    )
    screening = screen_pools([real, fake])
    assert [p.base.symbol for p in screening.kept] == ["SOL"]
    assert screening.reasons() == {"impersonated symbol": 1}
    assert screening.rejected_tvl == pytest.approx(1_119_813_052.0)
    assert "1,119,813,052" in screening.describe()


def test_trade_size_catches_a_forgery_with_an_honest_looking_name(pool_factory):
    # The symbol rule is the weaker of the two: picking Latin characters costs
    # an attacker nothing. Inflating volume while also manufacturing a
    # plausible number of distinct trades does not.
    fake = pool_factory(
        "WHALE", "USDC", 9e8, volume_24h_usd=8e8, tx_count_24h=40
    )
    screening = screen_pools([fake])
    assert screening.kept == []
    assert screening.reasons() == {"implausible trade size": 1}


def test_a_thin_new_pool_is_not_judged_on_too_few_trades(pool_factory):
    # A genuinely new pool can show one large first fill. Judging it on the
    # ratio would reject real venues; the TVL floor handles these instead.
    young = pool_factory(
        "NEW", "SOL", 50_000.0, volume_24h_usd=4e6, tx_count_24h=3
    )
    assert screen_pools([young]).kept == [young]


def test_threshold_sits_well_clear_of_the_largest_real_observation():
    # p99 of the live sample was $14,797. A threshold close to it would start
    # deleting unusual but real venues.
    assert MAX_USD_PER_TRADE / 14_797.0 > 15.0


def test_screening_keeps_the_forgery_out_of_the_graph(pool_factory, tok):
    real = pool_factory(
        "SOL", "USDC", 14_874_673.0, volume_24h_usd=75_306_578.0, tx_count_24h=78_014
    )
    fake = pool_factory(
        tok(SPOOF), tok(f"{SPOOF} "), 1_119_813_052.0,
        volume_24h_usd=954_481_001.0, tx_count_24h=16,
    )
    # Unscreened, the forgery is the deepest pool in the graph and would set
    # arbitrage depth for everything routing through it.
    unscreened = TokenGraph.from_pools([real, fake])
    assert max(p.reserve_usd for p in unscreened.pools) > 1e9

    screened = TokenGraph.from_pools(screen_pools([real, fake]).kept)
    assert max(p.reserve_usd for p in screened.pools) == pytest.approx(14_874_673.0)


class TestFabricatedReserves:
    """Reserves are reported at somebody's price, and anyone can set a price.

    All figures below are from Solana's megafilter on 2026-12-09, sorted by
    reserve descending -- the sort the project's bucketed discovery relies on.
    """

    def test_a_pool_nothing_trades_through_is_not_a_conduit(self, pool_factory):
        # BTC/SOL on Orca, claiming $42 trillion, zero trades in 24 hours.
        # Even granting the reserves, a pool with no trading conducts no
        # arbitrage and transmits no shock.
        ghost = pool_factory(
            "BTC", "SOL", 42_154_981_818_706.0, volume_24h_usd=0.0, tx_count_24h=0
        )
        screening = screen_pools([ghost])
        assert screening.kept == []
        assert screening.reasons() == {"no trades": 1}

    def test_fabricated_price_pools_are_caught_by_turnover(self, pool_factory):
        # These trade a little, so trade count alone does not expose them;
        # what gives them away is billions in claimed reserve turning over
        # a fraction of a percent per day.
        for symbol, tvl, vol, tx in [
            ("MONERO", 1_968_377_496.0, 3_176_902.0, 186),
            ("STELLAR", 1_810_331_370.0, 3_611_335.0, 570),
            ("MONERO", 790_651_550.0, 5_121_113.0, 474),
        ]:
            pool = pool_factory(symbol, "USDC", tvl, volume_24h_usd=vol, tx_count_24h=tx)
            assert screen_pools([pool]).reasons() == {"idle capital": 1}, symbol

    def test_the_quietest_genuine_pool_survives(self, pool_factory):
        # PYUSD/USDC was the lowest-turnover pool in the sample that is
        # unambiguously real, at 0.327x daily. The threshold must leave it
        # comfortable room.
        pyusd = pool_factory(
            "PYUSD", "USDC", 15_798_129.0, volume_24h_usd=5_172_975.0, tx_count_24h=1_723
        )
        assert screen_pools([pyusd]).kept == [pyusd]

    def test_busy_majors_are_untouched(self, pool_factory):
        pools = [
            pool_factory("SOL", "USDC", 14_874_673.0,
                         volume_24h_usd=75_306_578.0, tx_count_24h=78_014),
            pool_factory("cbBTC", "WBTC", 1_031_737.0,
                         volume_24h_usd=7_947_341.0, tx_count_24h=49_618),
            pool_factory("ZEC", "USDC", 3_112_274.0,
                         volume_24h_usd=5_853_146.0, tx_count_24h=20_716),
        ]
        assert screen_pools(pools).rejected == []

    def test_a_small_quiet_pool_is_left_to_the_tvl_floor(self, pool_factory):
        # Below the idle floor the fraud screen stays out of it: whether a
        # $120k pool belongs in the graph is a discovery question.
        small = pool_factory("TINY", "SOL", 120_000.0, volume_24h_usd=0.0, tx_count_24h=0)
        assert screen_pools([small]).kept == [small]

    def test_turnover_threshold_sits_inside_the_observed_gap(self):
        from cascade.data.credibility import MIN_TURNOVER

        worst_fake, quietest_real = 0.0065, 0.327
        assert worst_fake < MIN_TURNOVER < quietest_real
        assert MIN_TURNOVER / worst_fake > 2.5
        assert quietest_real / MIN_TURNOVER > 10
