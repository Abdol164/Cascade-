"""The solver: anchoring, all-orders correctness, and the hop decomposition."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cascade.amm import CurveParams
from cascade.graph.model import TokenGraph
from cascade.sim import transmission as tx
from cascade.types import SOL_MINT, USDC_MINT, DexFamily, Pool, Token

SOL = Token(SOL_MINT, "SOL", coingecko_id="solana")
USDC = Token(USDC_MINT, "USDC", coingecko_id="usd-coin")


def _graph(*pools: Pool) -> TokenGraph:
    return TokenGraph.from_pools(list(pools))


def _spine() -> Pool:
    return Pool("spine", SOL, USDC, 5e7, 200.0, 1.0, volume_24h_usd=1e8)


class TestAnchoring:
    def test_sol_only_token_inherits_everything(self, params: CurveParams) -> None:
        thin = Token("Thin", "THIN")
        g = _graph(_spine(), Pool("p", thin, SOL, 1e5, 0.01, 200.0, volume_24h_usd=1e6))
        d = tx.solve(tx.build_system(g, params), {g.id_of("SOL"): math.log(0.85)})
        assert math.exp(d[g.id_of("THIN")]) == pytest.approx(0.85, rel=1e-6)

    def test_deep_usdc_floor_absorbs_most_of_it(self, params: CurveParams) -> None:
        safe = Token("Safe", "SAFE")
        g = _graph(
            _spine(),
            Pool("a", safe, SOL, 1e5, 0.01, 200.0, volume_24h_usd=1e6),
            Pool("b", safe, USDC, 9e5, 0.01, 1.0, volume_24h_usd=5e6),
        )
        d = tx.solve(tx.build_system(g, params), {g.id_of("SOL"): math.log(0.85)})
        move = math.exp(d[g.id_of("SAFE")]) - 1.0
        assert -0.03 < move < -0.005

    def test_stablecoins_are_pinned(self, params: CurveParams) -> None:
        g = _graph(_spine())
        d = tx.solve(tx.build_system(g, params), {g.id_of("SOL"): math.log(0.5)})
        assert d[g.id_of("USDC")] == 0.0

    def test_depeg_is_expressed_by_shocking_the_anchor(self, params: CurveParams) -> None:
        """A stablecoin is pinned, not immovable: naming it moves it."""
        g = _graph(_spine())
        d = tx.solve(
            tx.build_system(g, params), {g.id_of("USDC"): math.log(0.95)}
        )
        assert math.exp(d[g.id_of("USDC")]) == pytest.approx(0.95)
        assert d[g.id_of("SOL")] < 0.0

    def test_oracle_pool_acts_as_a_floor_not_a_channel(self, params: CurveParams) -> None:
        """Identical TVL: a Lifinity pair protects where a Raydium pair conducts."""
        tok = Token("Tk", "TK")
        cpmm = _graph(
            _spine(),
            Pool("c", tok, SOL, 1e6, 1.0, 200.0, dex_id="raydium", volume_24h_usd=5e6),
        )
        oracle = _graph(
            _spine(),
            Pool(
                "o", tok, SOL, 1e6, 1.0, 200.0,
                dex_id="lifinity-v2", family=DexFamily.ORACLE, volume_24h_usd=5e6,
            ),
        )
        shock = math.log(0.8)
        a = tx.solve(tx.build_system(cpmm, params), {cpmm.id_of("SOL"): shock})
        b = tx.solve(tx.build_system(oracle, params), {oracle.id_of("SOL"): shock})
        assert a[cpmm.id_of("TK")] == pytest.approx(shock, rel=1e-6)
        assert b[oracle.id_of("TK")] == pytest.approx(0.0, abs=1e-9)

    def test_external_anchor_reduces_transmission(self, params: CurveParams) -> None:
        """A token with a real CEX market is not dragged through its SOL pool."""
        listed = Token("Lx", "LX", coingecko_id="listed")
        pools = [_spine(), Pool("p", listed, SOL, 1e6, 1.0, 200.0, volume_24h_usd=5e6)]
        bare = TokenGraph.from_pools(pools)
        anchored = TokenGraph.from_pools(pools)
        anchored.external_anchor_usd = np.zeros(anchored.n_tokens)
        anchored.external_anchor_usd[anchored.id_of("LX")] = 1e7

        shock = math.log(0.8)
        a = tx.solve(tx.build_system(bare, params), {bare.id_of("SOL"): shock})
        b = tx.solve(tx.build_system(anchored, params), {anchored.id_of("SOL"): shock})
        assert abs(b[anchored.id_of("LX")]) < abs(a[bare.id_of("LX")])


class TestStructure:
    def test_row_weights_never_exceed_one(self, fixture_system) -> None:
        rows = np.asarray(fixture_system.weights.sum(axis=1)).ravel()
        assert rows.max() <= 1.0 + 1e-9

    def test_no_token_moves_more_than_the_shock(self, fixture_graph) -> None:
        """A weighted average cannot exceed its largest input.

        Guards against a normalisation bug that would manufacture leverage out
        of graph topology.
        """
        shock = math.log(0.7)
        d = tx.solve(tx.build_system(fixture_graph), {fixture_graph.id_of("SOL"): shock})
        assert d.min() >= shock - 1e-9
        assert d.max() <= 1e-9

    def test_disconnected_component_is_untouched(self, params: CurveParams) -> None:
        """An unshocked, unanchored component has no price level -- not a crash."""
        x, y = Token("X", "X"), Token("Y", "Y")
        g = _graph(_spine(), Pool("iso", x, y, 1e5, 1.0, 1.0, volume_24h_usd=1e5))
        d = tx.solve(tx.build_system(g, params), {g.id_of("SOL"): math.log(0.8)})
        assert d[g.id_of("X")] == 0.0
        assert d[g.id_of("Y")] == 0.0

    def test_no_shock_is_a_no_op(self, fixture_graph) -> None:
        assert not tx.solve(tx.build_system(fixture_graph), {}).any()

    def test_parallel_pools_add_their_depth(self, params: CurveParams) -> None:
        tok = Token("Pp", "PP")
        one = _graph(_spine(), Pool("a", tok, USDC, 1e6, 1.0, 1.0, volume_24h_usd=5e6))
        two = _graph(
            _spine(),
            Pool("a", tok, USDC, 5e5, 1.0, 1.0, volume_24h_usd=2.5e6),
            Pool("b", tok, USDC, 5e5, 1.0, 1.0, volume_24h_usd=2.5e6),
        )
        d1 = tx.build_system(one, params).node_depth[one.id_of("PP")]
        d2 = tx.build_system(two, params).node_depth[two.id_of("PP")]
        assert d1 == pytest.approx(d2, rel=1e-9)


class TestHopDecomposition:
    def test_hops_sum_to_the_exact_solution(self, fixture_graph) -> None:
        """The decomposition must be a decomposition, not an approximation."""
        system = tx.build_system(fixture_graph)
        shocks = {fixture_graph.id_of("SOL"): math.log(0.85)}
        direct = tx.solve(system, shocks)
        total, hops = tx.solve_by_hop(system, shocks, max_hops=40)
        assert np.allclose(total, direct, atol=1e-7)
        assert np.allclose(sum(hops), total, atol=1e-7)

    def test_second_order_exists_and_is_smaller(self, fixture_graph) -> None:
        system = tx.build_system(fixture_graph)
        _, hops = tx.solve_by_hop(
            system, {fixture_graph.id_of("SOL"): math.log(0.85)}
        )
        imposed = float(np.abs(hops[0]).sum())
        first = float(np.abs(hops[1]).sum())
        second = float(np.abs(hops[2]).sum())
        assert imposed > 0.0
        assert first > second > 0.0

    def test_hop_contributions_decay(self, fixture_graph) -> None:
        """Later hops must shrink, or the graph has a feedback loop with gain>1."""
        system = tx.build_system(fixture_graph)
        _, hops = tx.solve_by_hop(
            system, {fixture_graph.id_of("SOL"): math.log(0.85)}, max_hops=8
        )
        sizes = [float(np.abs(h).sum()) for h in hops[2:]]
        assert all(b <= a + 1e-12 for a, b in zip(sizes, sizes[1:], strict=False))


class TestArbEfficiency:
    def test_lower_efficiency_means_less_transmission(self) -> None:
        thin = Token("Thin", "THIN")
        g = _graph(_spine(), Pool("p", thin, SOL, 1e5, 0.01, 200.0, volume_24h_usd=1e6))
        shock = math.log(0.8)
        full = tx.solve(
            tx.build_system(g, CurveParams(arb_efficiency=1.0)), {g.id_of("SOL"): shock}
        )
        partial = tx.solve(
            tx.build_system(g, CurveParams(arb_efficiency=0.5)), {g.id_of("SOL"): shock}
        )
        assert abs(partial[g.id_of("THIN")]) < abs(full[g.id_of("THIN")])

    def test_efficiency_is_visible_to_the_linear_solver(self) -> None:
        """Regression: it used to be applied only in the non-linear path, which
        made it invisible to calibration and silently unfittable."""
        thin = Token("Thin", "THIN")
        g = _graph(_spine(), Pool("p", thin, SOL, 1e5, 0.01, 200.0, volume_24h_usd=1e6))
        betas = [
            tx.response_matrix(
                tx.build_system(g, CurveParams(arb_efficiency=eta)), [g.id_of("SOL")]
            )[g.id_of("THIN"), 0]
            for eta in (0.4, 0.7, 1.0)
        ]
        assert betas[0] < betas[1] < betas[2]


class TestPerformance:
    def test_realtime_solve_is_fast(self, fixture_graph) -> None:
        """The live monitor re-solves on a trigger; it has to fit in a tick."""
        import time

        system = tx.build_system(fixture_graph)
        shocks = {fixture_graph.id_of("SOL"): math.log(0.9)}
        tx.solve(system, shocks)  # warm
        start = time.perf_counter()
        for _ in range(20):
            tx.solve(system, shocks)
        per_solve = (time.perf_counter() - start) / 20
        assert per_solve < 0.05, f"{per_solve * 1000:.1f} ms per solve"
