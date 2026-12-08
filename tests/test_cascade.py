"""The non-linear cascade: regime breaks, liquidity drain, and convergence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cascade.amm import CurveParams
from cascade.graph.model import TokenGraph
from cascade.sim.cascade import shock_from_pct, simulate
from cascade.types import SOL_MINT, USDC_MINT, DexFamily, Pool, Token

SOL = Token(SOL_MINT, "SOL")
USDC = Token(USDC_MINT, "USDC")


def _spine() -> Pool:
    return Pool("spine", SOL, USDC, 5e7, 200.0, 1.0, volume_24h_usd=1e8)


def _trapdoor_graph() -> TokenGraph:
    """A token conducted by a CPMM SOL pair, floored by a tight CLMM USDC pair."""
    tok = Token("Trap", "TOK")
    return TokenGraph.from_pools(
        [
            _spine(),
            Pool("sol", tok, SOL, 1e6, 1.0, 200.0, dex_id="raydium",
                 volume_24h_usd=5e6),
            Pool("usdc", tok, USDC, 3e5, 1.0, 1.0, dex_id="orca-whirlpool",
                 family=DexFamily.CLMM, volume_24h_usd=3e6),
        ]
    )


class TestShockConversion:
    @pytest.mark.parametrize(
        ("pct", "expected"), [(-15.0, math.log(0.85)), (0.0, 0.0), (10.0, math.log(1.1))]
    )
    def test_round_trip(self, pct: float, expected: float) -> None:
        assert shock_from_pct(pct) == pytest.approx(expected)


class TestRegimeBreak:
    def test_pass_through_jumps_once_the_floor_breaks(self) -> None:
        """The headline non-linearity. A CLMM floor is a trapdoor, not a floor."""
        g = _trapdoor_graph()
        i = g.id_of("TOK")
        mild = simulate(g, {g.id_of("SOL"): shock_from_pct(-5)})
        severe = simulate(g, {g.id_of("SOL"): shock_from_pct(-45)})

        mild_rate = float(mild.delta_pct[i]) / -5.0
        severe_rate = float(severe.delta_pct[i]) / -45.0
        assert severe_rate > 1.5 * mild_rate
        assert not mild.exhausted[2]
        assert severe.exhausted[2]

    def test_linear_model_understates_the_severe_case(self) -> None:
        g = _trapdoor_graph()
        i = g.id_of("TOK")
        severe = simulate(g, {g.id_of("SOL"): shock_from_pct(-45)})
        assert abs(severe.delta_pct[i]) > 1.2 * abs(severe.linear_delta_pct[i])
        assert severe.amplification() > 1.1

    def test_linear_and_nonlinear_agree_for_tiny_shocks(self) -> None:
        """The non-linear solver must reduce to the linear one in the limit."""
        g = _trapdoor_graph()
        tiny = simulate(g, {g.id_of("SOL"): shock_from_pct(-0.25)})
        assert np.allclose(tiny.delta_log, tiny.linear_delta_log, atol=2e-4)


class TestLiquidityDrain:
    def test_reserve_scale_is_the_geometric_mean(self) -> None:
        """Derived from the xy=k invariant, so it must hold exactly."""
        g = _trapdoor_graph()
        result = simulate(g, {g.id_of("SOL"): shock_from_pct(-20)})
        for e, _pool in enumerate(g.pools):
            b = result.delta_log[g.edge_base[e]]
            q = result.delta_log[g.edge_quote[e]]
            expected = math.exp(0.5 * (b + q))
            assert result.reserve_scale[e] == pytest.approx(expected, rel=1e-9)

    def test_a_pool_whose_legs_both_fall_15_percent_thins_by_15(self) -> None:
        g = _trapdoor_graph()
        result = simulate(g, {g.id_of("SOL"): shock_from_pct(-15)})
        spine = 0  # SOL/USDC: SOL falls 15%, USDC is pinned
        expected = math.sqrt(0.85 * 1.0)
        assert result.reserve_scale[spine] == pytest.approx(expected, rel=1e-6)

    def test_lp_flight_drains_depth_and_wrecks_exit_liquidity(self) -> None:
        """LP flight is a liquidity event, not necessarily a price event.

        Worth stating explicitly, because the intuitive expectation is wrong. A
        departing LP drains the pool whose legs fell furthest, which on a
        TOKEN/SOL pair is the SOL conduit itself -- its geometric-mean decline is
        far larger than that of a TOKEN/USDC pair with one pinned leg. So the
        conduit thins faster than the floor, the token's SOL beta *falls*, and
        the modelled price move can be smaller under panic than without it.

        What unambiguously gets worse is the ability to leave. The price looks
        better and the position is harder to sell, which is exactly why Cascade
        reports exit slippage next to every price move.
        """
        from cascade.amm import CurveParams
        from cascade.portfolio.stress import exit_impact

        g = _trapdoor_graph()
        i = g.id_of("TOK")
        calm = simulate(g, {g.id_of("SOL"): shock_from_pct(-30)}, lp_flight=0.0)
        panic = simulate(g, {g.id_of("SOL"): shock_from_pct(-30)}, lp_flight=0.6)

        assert panic.reserve_scale.mean() < calm.reserve_scale.mean()

        params = CurveParams()
        calm_slip = exit_impact(g, i, 50_000.0, params, reserve_scale=calm.reserve_scale)
        panic_slip = exit_impact(g, i, 50_000.0, params, reserve_scale=panic.reserve_scale)
        assert panic_slip > calm_slip

    def test_reserves_are_restored_after_simulation(self) -> None:
        """The solver mutates pool reserves while probing; it must put them back,
        or a second scenario on the same graph silently starts from a drained one."""
        g = _trapdoor_graph()
        before = [p.reserve_usd for p in g.pools]
        simulate(g, {g.id_of("SOL"): shock_from_pct(-40)})
        assert [p.reserve_usd for p in g.pools] == before


class TestConvergence:
    @pytest.mark.parametrize("pct", [-1, -5, -10, -20, -30, -45, -60, -75])
    def test_converges_across_the_range(self, pct: float) -> None:
        g = _trapdoor_graph()
        result = simulate(g, {g.id_of("SOL"): shock_from_pct(pct)})
        assert result.converged, f"{pct}%: rms={result.residual_rms:.2e}"
        assert result.residual_rms < 1e-5

    def test_converges_on_the_full_fixture_graph(self, fixture_graph) -> None:
        for pct in (-10, -25, -50):
            result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(pct)})
            assert result.converged, f"{pct}%: rms={result.residual_rms:.2e}"

    def test_residual_max_is_reported_separately(self, fixture_graph) -> None:
        """Knife-edge pools chatter; the diagnostic has to be visible."""
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-25)})
        assert result.residual_max >= result.residual_rms
        assert result.residual_max < 1e-2

    def test_no_shock_returns_zeros(self, fixture_graph) -> None:
        result = simulate(fixture_graph, {})
        assert not result.delta_log.any()

    def test_result_carries_the_stressed_operator(self, fixture_graph) -> None:
        """Betas must be readable off the graph as the shock left it."""
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-30)})
        assert result.system is not None
        assert result.system.weights.shape == (fixture_graph.n_tokens,) * 2


class TestMonotonicity:
    def test_bigger_shocks_hurt_more(self, fixture_graph) -> None:
        sol = fixture_graph.id_of("SOL")
        losses = [
            float(np.abs(simulate(fixture_graph, {sol: shock_from_pct(p)}).delta_log).sum())
            for p in (-2, -5, -10, -20, -40)
        ]
        assert losses == sorted(losses)

    def test_shocking_a_leaf_token_barely_moves_the_graph(self, fixture_graph) -> None:
        """Contagion has a direction: the tail does not move SOL."""
        sol = fixture_graph.id_of("SOL")
        leaf = max(
            (i for i in range(fixture_graph.n_tokens) if fixture_graph.degree(i) == 1),
            key=lambda i: 0,
        )
        result = simulate(fixture_graph, {leaf: shock_from_pct(-80)})
        assert abs(result.delta_pct[sol]) < 1.0

    def test_exhausted_count_grows_with_shock_size(self, fixture_graph) -> None:
        sol = fixture_graph.id_of("SOL")
        counts = [
            int(simulate(fixture_graph, {sol: shock_from_pct(p)}).exhausted.sum())
            for p in (-2, -10, -30, -50)
        ]
        assert counts == sorted(counts)
        assert counts[-1] > counts[0]


class TestParams:
    def test_param_vector_round_trips(self) -> None:
        p = CurveParams(
            clmm_band=0.04, dlmm_band=0.03, stable_band=0.01,
            turnover_tau=0.2, arb_efficiency=0.8,
        )
        assert CurveParams.from_vector(p.as_vector()).as_vector() == p.as_vector()

    def test_band_lookup_covers_the_concentrated_families(self) -> None:
        p = CurveParams()
        assert p.band_for("clmm") == p.clmm_band
        assert p.band_for("dlmm") == p.dlmm_band
        assert p.band_for("stable") == p.stable_band
