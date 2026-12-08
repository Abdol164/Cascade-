"""Smoke tests for the command line.

Every command must work with no key and no network, because that is the state a
fresh checkout is in -- and because a demo that needs credentials to show
anything is a demo that fails in the room.
"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from cascade.cli import app

runner = CliRunner()


def flat(text: str) -> str:
    """Collapse the line wrapping rich applies, so assertions match phrases."""
    return " ".join(text.split())


@pytest.fixture
def positions_file(tmp_path):
    from cascade.data.fixtures import synthetic_portfolio

    path = tmp_path / "positions.json"
    path.write_text(json.dumps(synthetic_portfolio()))
    return path


class TestCommands:
    def test_doctor_reports_the_environment(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "offline mode" in flat(result.stdout)

    def test_graph_describes_the_fixture(self) -> None:
        result = runner.invoke(app, ["graph"])
        assert result.exit_code == 0
        assert "Contagion graph" in flat(result.stdout)
        assert "SOL with extra steps" in flat(result.stdout)

    def test_shock_runs_a_scenario(self) -> None:
        result = runner.invoke(app, ["shock", "--sol", "-20"])
        assert result.exit_code == 0
        assert "contagion" in flat(result.stdout)
        assert "converged=True" in flat(result.stdout)

    def test_shock_accepts_a_token_source(self) -> None:
        result = runner.invoke(app, ["shock", "--token", "BONK", "--sol", "-40"])
        assert result.exit_code == 0

    def test_stress_reports_a_portfolio(self) -> None:
        result = runner.invoke(app, ["stress", "--sol", "-30"])
        assert result.exit_code == 0
        assert "effective independent bets" in flat(result.stdout)

    def test_stress_reads_a_positions_file(self, positions_file) -> None:
        result = runner.invoke(
            app, ["stress", "--positions", str(positions_file), "--sol", "-25"]
        )
        assert result.exit_code == 0
        assert "loss" in flat(result.stdout)

    def test_sweep_produces_a_ladder(self) -> None:
        result = runner.invoke(app, ["sweep"])
        assert result.exit_code == 0
        assert "Shock ladder" in flat(result.stdout)

    def test_calibrate_self_test_recovers_parameters(self) -> None:
        result = runner.invoke(app, ["calibrate", "--self-test"])
        assert result.exit_code == 0
        assert "Calibration" in flat(result.stdout)
        assert "better" in flat(result.stdout)

    def test_monitor_replay_emits_projections(self) -> None:
        result = runner.invoke(app, ["monitor", "--replay", "--max-ticks", "20"])
        assert result.exit_code == 0
        assert "projection" in flat(result.stdout)

    def test_snapshot_refuses_without_a_key(self) -> None:
        result = runner.invoke(app, ["snapshot"])
        assert result.exit_code == 1
        assert "COINGECKO_API_KEY" in flat(result.stdout)

    def test_live_degrades_with_a_message_rather_than_failing(self) -> None:
        """Asking for live data without a key must explain itself, not crash."""
        result = runner.invoke(app, ["graph", "--live"])
        assert result.exit_code == 0
        out = flat(result.stdout)
        assert "CASCADE_OFFLINE" in out or "COINGECKO_API_KEY" in out


class TestPositionsParsing:
    def test_accepts_a_mapping(self, tmp_path) -> None:
        from cascade.cli import _load_positions
        from cascade.types import SOL_MINT

        path = tmp_path / "p.json"
        path.write_text(json.dumps({SOL_MINT: 1000.0}))
        held = _load_positions(path)
        assert len(held) == 1
        assert held[0].usd_value == 1000.0

    def test_accepts_a_list_of_records(self, tmp_path) -> None:
        from cascade.cli import _load_positions
        from cascade.types import SOL_MINT

        path = tmp_path / "p.json"
        path.write_text(
            json.dumps([{"mint": SOL_MINT, "usd_value": 500.0, "symbol": "SOL"}])
        )
        held = _load_positions(path)
        assert held[0].symbol == "SOL"

    def test_defaults_to_the_fixture_portfolio(self) -> None:
        from cascade.cli import _load_positions

        assert len(_load_positions(None)) == 6
