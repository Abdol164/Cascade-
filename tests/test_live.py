"""The live monitor, driven from a synthetic tick stream rather than a socket."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from cascade.sim.live import Alert, LiveMonitor, Tick, WebSocketFeed, parse_tick
from cascade.types import SOL_MINT


class ScriptedFeed:
    """A finite tick stream, so the monitor can be tested deterministically."""

    def __init__(self, ticks: list[Tick]) -> None:
        self.ticks = ticks
        self.subscriptions: list[str] = []

    async def stream(self, subscriptions: list[str]) -> AsyncIterator[Tick]:
        self.subscriptions = subscriptions
        for tick in self.ticks:
            yield tick
            await asyncio.sleep(0)


def _slide(steps: int, per_step: float = -0.01, start: float = 200.0) -> list[Tick]:
    ticks, price = [], start
    for n in range(steps):
        price *= 1.0 + per_step
        ticks.append(
            Tick(
                network="solana",
                token_address=SOL_MINT,
                price_usd=price,
                total_reserve_usd=1.2e9,
                timestamp=n,
            )
        )
    return ticks


class TestTickParsing:
    def test_parses_the_channel_payload(self) -> None:
        tick = parse_tick(
            {
                "c": "G1",
                "n": "solana",
                "ta": "So111",
                "p": 205.4,
                "tr": 1.2e9,
                "v": 5e8,
                "t": 1780840630,
            }
        )
        assert tick is not None
        assert tick.price_usd == 205.4
        assert tick.total_reserve_usd == 1.2e9
        assert tick.volume_24h_usd == 5e8

    @pytest.mark.parametrize(
        "frame",
        [
            {"type": "welcome", "sid": "abc"},
            {"code": 2000, "message": "Subscription successful"},
            {"code": 3000, "message": "Connection established"},
            {"type": "ping"},
            {},
            {"ta": "x"},
            {"ta": "x", "p": "not a number"},
            {"ta": "x", "p": 0.0},
            {"ta": "x", "p": -5.0},
            {"ta": "x", "p": float("nan")},
        ],
    )
    def test_control_frames_and_junk_are_ignored(self, frame) -> None:
        assert parse_tick(frame) is None

    def test_missing_reserve_is_tolerated(self) -> None:
        tick = parse_tick({"ta": "x", "p": 1.0})
        assert tick is not None
        assert tick.total_reserve_usd is None


class TestSubscriptions:
    def test_sol_is_always_first(self, fixture_graph, fixture_positions) -> None:
        """SOL is the shock source; dropping it would blind the monitor."""
        mon = LiveMonitor(
            fixture_graph, positions={p.mint: p.usd_value for p in fixture_positions}
        )
        subs = mon.subscriptions()
        assert subs[0] == f"solana:{SOL_MINT}"

    def test_held_positions_are_included(self, fixture_graph, fixture_positions) -> None:
        held = {p.mint: p.usd_value for p in fixture_positions}
        mon = LiveMonitor(fixture_graph, positions=held)
        subs = set(mon.subscriptions())
        for mint in held:
            assert f"solana:{mint}" in subs

    def test_respects_the_channel_cap(self, fixture_graph, fixture_positions) -> None:
        """100 subscriptions per channel is a hard API limit."""
        mon = LiveMonitor(
            fixture_graph, positions={p.mint: p.usd_value for p in fixture_positions}
        )
        assert len(mon.subscriptions(limit=100)) <= 100
        assert len(mon.subscriptions(limit=5)) == 5

    def test_counterparties_fill_the_remaining_slots(
        self, fixture_graph, fixture_positions
    ) -> None:
        held = {p.mint: p.usd_value for p in fixture_positions}
        mon = LiveMonitor(fixture_graph, positions=held)
        subs = mon.subscriptions()
        assert len(subs) > len(held) + 1

    def test_feed_rejects_oversized_subscriptions(self) -> None:
        feed = WebSocketFeed()
        with pytest.raises(ValueError, match="exceeds the per-channel"):
            asyncio.run(anext(feed.stream([f"solana:{n}" for n in range(101)])))

    def test_feed_requires_a_key(self) -> None:
        from cascade.config import Settings

        feed = WebSocketFeed(Settings(coingecko_api_key=""))
        with pytest.raises(RuntimeError, match="COINGECKO_API_KEY"):
            asyncio.run(anext(feed.stream(["solana:x"])))


class TestTriggers:
    def test_small_moves_do_not_fire(self, fixture_graph) -> None:
        mon = LiveMonitor(fixture_graph, trigger_pct=5.0, debounce_seconds=0.0)
        alerts = asyncio.run(mon.run(ScriptedFeed(_slide(3, -0.002))))
        assert alerts == []
        assert mon.ticks_seen == 3

    def test_a_real_slide_fires(self, fixture_graph, fixture_positions) -> None:
        mon = LiveMonitor(
            fixture_graph,
            positions={p.mint: p.usd_value for p in fixture_positions},
            trigger_pct=2.0,
            debounce_seconds=0.0,
        )
        alerts = asyncio.run(mon.run(ScriptedFeed(_slide(12, -0.01))))
        assert alerts
        assert alerts[-1].sol_move_pct < -2.0
        assert alerts[-1].portfolio_loss_pct is not None
        assert alerts[-1].portfolio_loss_pct < 0.0

    def test_projection_deepens_as_the_slide_continues(
        self, fixture_graph, fixture_positions
    ) -> None:
        mon = LiveMonitor(
            fixture_graph,
            positions={p.mint: p.usd_value for p in fixture_positions},
            trigger_pct=2.0,
            debounce_seconds=0.0,
        )
        alerts = asyncio.run(mon.run(ScriptedFeed(_slide(20, -0.01))))
        losses = [a.portfolio_loss_pct for a in alerts]
        assert len(losses) >= 3
        assert losses == sorted(losses, reverse=True)

    def test_debounce_collapses_a_burst(self, fixture_graph) -> None:
        mon = LiveMonitor(fixture_graph, trigger_pct=1.0, debounce_seconds=30.0)
        alerts = asyncio.run(mon.run(ScriptedFeed(_slide(20, -0.01))))
        assert len(alerts) == 1

    def test_depth_collapse_fires_on_its_own(self, fixture_graph) -> None:
        """LPs leaving is itself a contagion signal, with no price move needed."""
        ticks = [
            Tick("solana", SOL_MINT, 200.0, total_reserve_usd=1.2e9, timestamp=0),
            Tick("solana", SOL_MINT, 200.0, total_reserve_usd=0.8e9, timestamp=1),
        ]
        mon = LiveMonitor(
            fixture_graph, trigger_pct=50.0, depth_trigger_pct=10.0, debounce_seconds=0.0
        )
        alerts = asyncio.run(mon.run(ScriptedFeed(ticks)))
        assert alerts
        assert "depth" in alerts[0].reason

    def test_max_ticks_bounds_the_run(self, fixture_graph) -> None:
        mon = LiveMonitor(fixture_graph, trigger_pct=99.0, debounce_seconds=0.0)
        asyncio.run(mon.run(ScriptedFeed(_slide(50)), max_ticks=7))
        assert mon.ticks_seen == 7


class TestRealtimeBudget:
    def test_projection_is_fast_enough_for_a_tick(
        self, fixture_graph, fixture_positions
    ) -> None:
        """The spec's requirement: a full re-solve inside a second. The linear
        all-orders solve is what makes that possible."""
        mon = LiveMonitor(
            fixture_graph,
            positions={p.mint: p.usd_value for p in fixture_positions},
            trigger_pct=1.0,
            debounce_seconds=0.0,
        )
        alerts = asyncio.run(mon.run(ScriptedFeed(_slide(15, -0.01))))
        assert alerts
        worst = max(a.solve_ms for a in alerts)
        assert worst < 200.0, f"{worst:.1f} ms per projection"

    def test_observing_a_tick_does_not_solve(self, fixture_graph) -> None:
        """The hot path must stay allocation-light: no solve per tick."""
        import time

        mon = LiveMonitor(fixture_graph)
        ticks = _slide(2000, -0.0001)
        start = time.perf_counter()
        for tick in ticks:
            mon.observe(tick)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.5, f"{elapsed * 1000:.0f} ms for 2000 ticks"


class TestDepthFeedback:
    def test_observed_depth_loss_reaches_the_graph(self, fixture_graph) -> None:
        mon = LiveMonitor(fixture_graph, debounce_seconds=0.0)
        before = sum(p.reserve_usd for p in fixture_graph.pools)
        mon.observe(Tick("solana", SOL_MINT, 200.0, total_reserve_usd=1.0e9))
        mon.observe(Tick("solana", SOL_MINT, 200.0, total_reserve_usd=0.5e9))
        mon.rescale_depth()
        after = sum(p.reserve_usd for p in fixture_graph.pools)
        assert after < before

    def test_alert_renders(self, fixture_graph) -> None:
        mon = LiveMonitor(fixture_graph, trigger_pct=1.0, debounce_seconds=0.0)
        for tick in _slide(6, -0.01):
            mon.observe(tick)
        alert = mon.project("test")
        assert isinstance(alert, Alert)
        assert "SOL" in str(alert)
