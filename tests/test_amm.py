"""The AMM layer's invariants.

These are the tests that matter most: every number the simulator produces is
downstream of arbitrage depth, so an error here is invisible everywhere and wrong
everywhere.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from cascade.amm import (
    ConstantProductModel,
    CurveParams,
    concentration_factor,
    depth_usd,
    quote,
)
from cascade.amm.clmm import CLMMModel
from cascade.types import DEFAULT_FEE_BPS, DexFamily, Pool, Token, classify_dex


def _pool(tvl: float, family: DexFamily = DexFamily.CONSTANT_PRODUCT, **kw) -> Pool:
    return Pool(
        address="p",
        base=Token("A", "A"),
        quote=Token("B", "B"),
        reserve_usd=tvl,
        base_price_usd=kw.pop("base_price_usd", 1.0),
        quote_price_usd=kw.pop("quote_price_usd", 1.0),
        family=family,
        volume_24h_usd=kw.pop("volume_24h_usd", tvl * 1000.0),  # turnover ~1
        **kw,
    )


class TestConstantProduct:
    def test_marginal_depth_is_a_quarter_of_tvl(self, params: CurveParams) -> None:
        """L = R/4 is the central result; everything scales off it."""
        pool = _pool(4_000_000.0)
        # Turnover damping approaches 1 for a busy pool, so allow a whisker.
        assert depth_usd(pool, params) == pytest.approx(1_000_000.0, rel=1e-3)

    @pytest.mark.parametrize("fraction", [0.001, 0.01, 0.1, 0.5, 0.9])
    def test_matches_closed_form(self, params: CurveParams, fraction: float) -> None:
        """Notional must equal side*(e^{|g|/2}-1) for the xy=k curve."""
        pool = _pool(2_000_000.0, fee_bps=0.0)
        # Target price ratio after selling `fraction` of one side.
        target_ratio = 1.0 / (1.0 + fraction) ** 2
        g = math.log(target_ratio)
        got = ConstantProductModel().quote(pool, g, params).notional_usd
        assert got == pytest.approx(pool.side_usd * fraction, rel=1e-9)

    def test_cost_is_direction_symmetric(self, params: CurveParams) -> None:
        """Measured as USD paid in, pushing a price up costs the same as down.

        This caught a real sign error: computing the cheaper branch in both
        directions understated the cost of a downward move by a factor that grows
        with shock size.
        """
        pool = _pool(1_000_000.0, fee_bps=0.0)
        up = ConstantProductModel().quote(pool, 0.3, params).notional_usd
        down = ConstantProductModel().quote(pool, -0.3, params).notional_usd
        assert up == pytest.approx(down, rel=1e-12)

    def test_halving_costs_sqrt2_minus_one_of_a_side(self, params: CurveParams) -> None:
        pool = _pool(2_000_000.0, fee_bps=0.0)
        got = ConstantProductModel().quote(pool, math.log(0.5), params).notional_usd
        assert got == pytest.approx(pool.side_usd * (math.sqrt(2) - 1), rel=1e-9)

    def test_is_convex_in_shock_size(self, params: CurveParams) -> None:
        """Doubling the shock must cost more than double."""
        pool = _pool(1_000_000.0, fee_bps=0.0)
        small = ConstantProductModel().quote(pool, -0.05, params).notional_usd
        large = ConstantProductModel().quote(pool, -0.10, params).notional_usd
        assert large > 2.0 * small

    def test_never_exhausts(self, params: CurveParams) -> None:
        """xy=k is defined on all of (0, inf); only the cost is unbounded."""
        pool = _pool(1_000_000.0)
        assert not ConstantProductModel().quote(pool, -3.0, params).exhausted


class TestConcentration:
    def test_full_range_reduces_to_constant_product(self) -> None:
        assert concentration_factor(1e12) == pytest.approx(1.0, abs=1e-5)

    def test_one_percent_band_is_the_known_200x(self) -> None:
        """Matches the published Uniswap v3 capital-efficiency figure."""
        assert concentration_factor(0.01) == pytest.approx(201.5, rel=0.01)

    @given(band=st.floats(min_value=1e-4, max_value=10.0))
    def test_tighter_is_always_deeper(self, band: float) -> None:
        assert concentration_factor(band / 2.0) > concentration_factor(band)

    def test_clmm_reduces_to_cpmm_at_full_range(self, params: CurveParams) -> None:
        """The consistency check that validates the kappa derivation."""
        wide = CurveParams(clmm_band=1e9)
        pool = _pool(1_000_000.0, DexFamily.CLMM, fee_bps=0.0)
        clmm = CLMMModel(in_range_share=1.0).depth_usd(pool, wide)
        cpmm = ConstantProductModel().depth_usd(_pool(1_000_000.0, fee_bps=0.0), params)
        assert clmm == pytest.approx(cpmm, rel=1e-4)

    def test_range_breaks_at_log1p_band(self, params: CurveParams) -> None:
        pool = _pool(1_000_000.0, DexFamily.CLMM)
        edge = math.log1p(params.clmm_band)
        model = CLMMModel()
        assert not model.quote(pool, -edge * 0.99, params).exhausted
        assert model.quote(pool, -edge * 1.01, params).exhausted

    def test_average_depth_collapses_past_the_range(self, params: CurveParams) -> None:
        """The trapdoor. Cost per unit of shock must fall once the range goes."""
        pool = _pool(1_000_000.0, DexFamily.CLMM, fee_bps=0.0)
        model = CLMMModel()
        inside = model.quote(pool, -0.02, params).notional_usd / 0.02
        outside = model.quote(pool, -0.40, params).notional_usd / 0.40
        assert outside < inside / 3.0


class TestFamilies:
    def test_oracle_pools_do_not_conduct(self, params: CurveParams) -> None:
        """The key modelling claim: a Lifinity pool is a floor, not a channel."""
        from cascade.amm import pass_through

        pool = _pool(1_000_000.0, DexFamily.ORACLE)
        assert pass_through(pool, params) == 0.0

    def test_every_other_family_conducts_fully(self, params: CurveParams) -> None:
        from cascade.amm import pass_through

        for family in DexFamily:
            if family is DexFamily.ORACLE:
                continue
            assert pass_through(_pool(1e6, family), params) == 1.0

    def test_depth_ordering_across_families(self, params: CurveParams) -> None:
        """Identical TVL, wildly different resistance -- the whole thesis."""
        by_family = {
            family: depth_usd(_pool(1_000_000.0, family), params)
            for family in DexFamily
        }
        assert by_family[DexFamily.BONDING_CURVE] < by_family[DexFamily.CONSTANT_PRODUCT]
        assert by_family[DexFamily.CONSTANT_PRODUCT] < by_family[DexFamily.CLMM]
        assert by_family[DexFamily.CLMM] < by_family[DexFamily.STABLE]
        # The spread must be large enough to change conclusions, not just numbers.
        assert max(by_family.values()) / min(by_family.values()) > 100.0

    @pytest.mark.parametrize(
        ("dex_id", "expected"),
        [
            ("raydium", DexFamily.CONSTANT_PRODUCT),
            ("raydium-clmm", DexFamily.CLMM),
            ("orca-whirlpool", DexFamily.CLMM),
            ("meteora-dlmm", DexFamily.DLMM),
            ("lifinity-v2", DexFamily.ORACLE),
            ("openbook", DexFamily.ORDERBOOK),
            ("saber", DexFamily.STABLE),
            ("pump-fun", DexFamily.BONDING_CURVE),
            ("", DexFamily.CONSTANT_PRODUCT),
            (None, DexFamily.CONSTANT_PRODUCT),
            ("some-dex-launched-tomorrow", DexFamily.CONSTANT_PRODUCT),
        ],
    )
    def test_classification(self, dex_id, expected) -> None:
        assert classify_dex(dex_id) is expected

    def test_unknown_dex_errs_toward_more_contagion(self, params: CurveParams) -> None:
        """An unrecognised venue must not look safer than it might be."""
        unknown = depth_usd(_pool(1e6, classify_dex("brand-new-amm")), params)
        clmm = depth_usd(_pool(1e6, DexFamily.CLMM), params)
        assert unknown < clmm


class TestDamping:
    def test_dormant_pools_do_not_defend(self, params: CurveParams) -> None:
        """Reserves with no flow are a parked position, not a wall."""
        assert depth_usd(_pool(1e7, volume_24h_usd=0.0), params) == 0.0

    def test_turnover_damping_is_monotone(self, params: CurveParams) -> None:
        depths = [
            depth_usd(_pool(1e6, volume_24h_usd=v), params)
            for v in (1e3, 1e4, 1e5, 1e6, 1e7)
        ]
        assert depths == sorted(depths)

    def test_fee_deadband_blocks_sub_fee_gaps(self, params: CurveParams) -> None:
        pool = _pool(1e6, fee_bps=50.0)  # 1% round trip
        assert quote(pool, -0.005, params).notional_usd == 0.0
        assert quote(pool, -0.05, params).notional_usd > 0.0

    @given(
        tvl=st.floats(min_value=1e3, max_value=1e9),
        move=st.floats(min_value=-2.0, max_value=-1e-4),
    )
    @hyp_settings(max_examples=50, deadline=None)
    def test_notional_scales_linearly_with_tvl(self, tvl: float, move: float) -> None:
        """Doubling a pool's TVL doubles what it takes to move its price."""
        p = CurveParams()
        one = ConstantProductModel().quote(_pool(tvl, fee_bps=0.0), move, p)
        two = ConstantProductModel().quote(_pool(2 * tvl, fee_bps=0.0), move, p)
        assert two.notional_usd == pytest.approx(2.0 * one.notional_usd, rel=1e-9)

    def test_unpriced_pools_have_no_depth(self, params: CurveParams) -> None:
        assert depth_usd(_pool(1e6, base_price_usd=0.0), params) == 0.0
        assert depth_usd(_pool(0.0), params) == 0.0

    def test_default_fees_cover_every_family(self) -> None:
        for family in DexFamily:
            assert family in DEFAULT_FEE_BPS
