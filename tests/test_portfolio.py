"""Portfolio layer: exit liquidity, attribution, and real diversification."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cascade.amm import CurveParams
from cascade.graph.model import TokenGraph
from cascade.portfolio.stress import (
    UNTRADEABLE_SLIPPAGE,
    Position,
    diversification,
    exit_impact,
    stress_test,
)
from cascade.sim import transmission as tx
from cascade.sim.cascade import shock_from_pct, simulate
from cascade.types import LST_MINTS, SOL_MINT, USDC_MINT, Pool, Token

SOL = Token(SOL_MINT, "SOL")
USDC = Token(USDC_MINT, "USDC")


def _spine() -> Pool:
    return Pool("spine", SOL, USDC, 5e7, 200.0, 1.0, volume_24h_usd=1e8)


class TestExitImpact:
    @pytest.mark.parametrize("size", [1e3, 1e4, 5e4, 1e5, 4e5])
    def test_matches_the_cpmm_closed_form(self, params: CurveParams, size: float) -> None:
        """Validates the bisection against ``1 - (1 + V/side)^-2``."""
        tok = Token("Exit", "EXIT")
        g = TokenGraph.from_pools(
            [Pool("p", tok, SOL, 1e6, 1.0, 200.0, volume_24h_usd=5e6, fee_bps=0.0)]
        )
        got = 1.0 - math.exp(-exit_impact(g, g.id_of("EXIT"), size, params))
        expected = 1.0 - 1.0 / (1.0 + size / 5e5) ** 2
        assert got == pytest.approx(expected, rel=1e-6)

    def test_splitting_across_identical_pools_changes_nothing(
        self, params: CurveParams
    ) -> None:
        """Constant-product depth is additive and linear in reserves, so two
        half-size pools absorb exactly what one full-size pool does.

        The solve requires every pool to end at the same price -- the
        no-arbitrage condition -- so routing is implicit and optimal rather than
        assumed, and this equality is the check that it is being done right.
        """
        tok = Token("Split", "SPL")
        single = TokenGraph.from_pools(
            [Pool("a", tok, SOL, 1e6, 1.0, 200.0, volume_24h_usd=5e6, fee_bps=0.0)]
        )
        double = TokenGraph.from_pools(
            [
                Pool("a", tok, SOL, 5e5, 1.0, 200.0, volume_24h_usd=2.5e6, fee_bps=0.0),
                Pool("b", tok, USDC, 5e5, 1.0, 1.0, volume_24h_usd=2.5e6, fee_bps=0.0),
            ]
        )
        one = exit_impact(single, single.id_of("SPL"), 1e5, params)
        two = exit_impact(double, double.id_of("SPL"), 1e5, params)
        assert two == pytest.approx(one, rel=1e-9)

    def test_a_concentrated_venue_absorbs_far_more(self, params: CurveParams) -> None:
        """Same TVL, different curve: this is where routing actually helps."""
        from cascade.types import DexFamily

        tok = Token("Conc", "CNC")
        flat = TokenGraph.from_pools(
            [Pool("a", tok, USDC, 1e6, 1.0, 1.0, volume_24h_usd=5e6, fee_bps=0.0)]
        )
        tight = TokenGraph.from_pools(
            [
                Pool("a", tok, USDC, 1e6, 1.0, 1.0, dex_id="orca-whirlpool",
                     family=DexFamily.CLMM, volume_24h_usd=5e6, fee_bps=0.0)
            ]
        )
        assert exit_impact(tight, tight.id_of("CNC"), 5e4, params) < exit_impact(
            flat, flat.id_of("CNC"), 5e4, params
        )

    def test_post_cascade_depth_is_what_matters(self, params: CurveParams) -> None:
        """Measuring exit liquidity on pre-shock depth is how people conclude
        they can get out of a position they cannot."""
        tok = Token("Drain", "DRN")
        g = TokenGraph.from_pools(
            [Pool("p", tok, SOL, 1e6, 1.0, 200.0, volume_24h_usd=5e6, fee_bps=0.0)]
        )
        i = g.id_of("DRN")
        fresh = exit_impact(g, i, 1e5, params)
        drained = exit_impact(
            g, i, 1e5, params, reserve_scale=np.array([0.4])
        )
        assert drained > fresh * 1.5

    def test_zero_size_and_no_pools_are_harmless(self, params: CurveParams) -> None:
        tok = Token("Z", "Z")
        g = TokenGraph.from_pools(
            [Pool("p", tok, SOL, 1e6, 1.0, 200.0, volume_24h_usd=1e6)]
        )
        assert exit_impact(g, g.id_of("Z"), 0.0, params) == 0.0

    def test_impossible_size_saturates(self, params: CurveParams) -> None:
        tok = Token("Big", "BIG")
        g = TokenGraph.from_pools(
            [Pool("p", tok, SOL, 1e4, 1.0, 200.0, volume_24h_usd=1e5)]
        )
        slip = exit_impact(g, g.id_of("BIG"), 1e12, params, max_log_move=4.0)
        assert slip == pytest.approx(4.0)


class TestDiversification:
    def test_clones_of_sol_beta_are_one_bet(self) -> None:
        pools = [_spine()]
        for n in range(5):
            pools.append(
                Pool(f"q{n}", Token(f"C{n}", f"C{n}"), SOL, 2e5, 1.0, 200.0,
                     volume_24h_usd=1e6)
            )
        g = TokenGraph.from_pools(pools)
        system = tx.build_system(g)
        ids = [g.id_of(f"C{n}") for n in range(5)]
        eff, _ = diversification(system, ids, np.full(5, 1000.0), sol_id=g.id_of("SOL"))
        assert eff == pytest.approx(1.0, abs=0.02)

    def test_stablecoin_priced_tokens_are_separate_bets(self) -> None:
        pools = [_spine()]
        for n in range(5):
            pools.append(
                Pool(f"r{n}", Token(f"I{n}", f"I{n}"), USDC, 2e6, 1.0, 1.0,
                     volume_24h_usd=1e7)
            )
        g = TokenGraph.from_pools(pools)
        system = tx.build_system(g)
        ids = [g.id_of(f"I{n}") for n in range(5)]
        eff, _ = diversification(system, ids, np.full(5, 1000.0), sol_id=g.id_of("SOL"))
        assert eff == pytest.approx(5.0, abs=0.05)

    def test_position_size_counts(self) -> None:
        """A 1% position is not a full bet however independent it is."""
        pools = [_spine()]
        for n in range(4):
            pools.append(
                Pool(f"r{n}", Token(f"I{n}", f"I{n}"), USDC, 2e6, 1.0, 1.0,
                     volume_24h_usd=1e7)
            )
        g = TokenGraph.from_pools(pools)
        system = tx.build_system(g)
        ids = [g.id_of(f"I{n}") for n in range(4)]
        balanced, _ = diversification(system, ids, np.full(4, 1000.0), sol_id=g.id_of("SOL"))
        lopsided, _ = diversification(
            system, ids, np.array([97_000.0, 1000.0, 1000.0, 1000.0]), sol_id=g.id_of("SOL")
        )
        assert balanced == pytest.approx(4.0, abs=0.05)
        assert lopsided < 1.5

    def test_empty_portfolio(self, fixture_system) -> None:
        assert diversification(fixture_system, [], np.zeros(0)) == (0.0, 0)

    def test_effective_never_exceeds_nominal(self, fixture_graph, fixture_positions) -> None:
        system = tx.build_system(fixture_graph)
        ids, w = [], []
        for p in fixture_positions:
            ids.append(fixture_graph.id_of(p.mint))
            w.append(p.usd_value)
        eff, _ = diversification(
            system, ids, np.array(w), sol_id=fixture_graph.id_of("SOL")
        )
        assert 0.0 < eff <= len(ids) + 1e-9


class TestStressReport:
    def test_attribution_sums_to_the_total(self, fixture_graph, fixture_positions) -> None:
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-35)})
        report = stress_test(fixture_graph, fixture_positions, result)
        for p in report.positions:
            parts = p.direct_pct + p.first_order_pct + p.higher_order_pct
            assert parts == pytest.approx(p.price_change_pct, abs=1e-9)

    def test_holding_the_shocked_token_is_direct_not_contagion(self, fixture_graph) -> None:
        held = [Position(mint=SOL_MINT, usd_value=10_000.0)]
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-20)})
        report = stress_test(fixture_graph, held, result)
        pos = report.positions[0]
        assert pos.direct_pct == pytest.approx(-20.0, abs=1e-6)
        assert pos.first_order_pct == 0.0
        assert pos.higher_order_pct == 0.0

    def test_liquid_staking_overlap_is_flagged(self, fixture_graph) -> None:
        held = [
            Position(mint=SOL_MINT, usd_value=5_000.0),
            Position(mint=LST_MINTS["jitoSOL"], usd_value=3_000.0),
            Position(mint=LST_MINTS["mSoL"], usd_value=2_000.0),
        ]
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-15)})
        report = stress_test(fixture_graph, held, result)
        assert report.lst_overlap_usd == pytest.approx(10_000.0)
        assert report.effective_bets < 1.6

    def test_unknown_mints_are_reported_not_dropped_silently(self, fixture_graph) -> None:
        held = [Position(mint="NotInTheGraphAtAll", usd_value=1_000.0, symbol="GHOST")]
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-10)})
        report = stress_test(fixture_graph, held, result)
        assert report.positions == []
        assert any("GHOST" in note for note in report.notes)

    def test_portfolio_value_arithmetic(self, fixture_graph, fixture_positions) -> None:
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-25)})
        report = stress_test(fixture_graph, fixture_positions, result)
        assert report.usd_before == pytest.approx(
            sum(p.usd_value for p in fixture_positions)
        )
        assert report.usd_after < report.usd_before
        assert report.usd_loss == pytest.approx(report.usd_before - report.usd_after)
        assert report.loss_pct == pytest.approx(
            100.0 * report.usd_loss / report.usd_before
        )

    def test_losses_deepen_with_the_shock(self, fixture_graph, fixture_positions) -> None:
        system = tx.build_system(fixture_graph)
        losses = []
        for pct in (-5, -15, -30, -50):
            result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(pct)})
            losses.append(
                stress_test(fixture_graph, fixture_positions, result, system=system).loss_pct
            )
        assert losses == sorted(losses)

    def test_untradeable_threshold(self, fixture_graph) -> None:
        """A position far larger than its pool must be flagged."""
        g = fixture_graph
        tail = min(
            (i for i in range(g.n_tokens) if g.degree(i) == 1),
            key=lambda i: g.total_reserve_usd(i),
        )
        mint = g.tokens[tail].address
        tvl = g.total_reserve_usd(tail)
        held = [Position(mint=mint, usd_value=tvl * 5.0)]
        result = simulate(g, {g.id_of("SOL"): shock_from_pct(-20)})
        report = stress_test(g, held, result)
        assert report.positions[0].exit_slippage_pct / 100.0 >= UNTRADEABLE_SLIPPAGE
        assert report.untradeable()

    def test_over_threshold_filter(self, fixture_graph, fixture_positions) -> None:
        result = simulate(fixture_graph, {fixture_graph.id_of("SOL"): shock_from_pct(-45)})
        report = stress_test(fixture_graph, fixture_positions, result)
        breached = report.over_threshold(30.0)
        assert breached
        assert all(-p.price_change_pct > 30.0 for p in breached)
