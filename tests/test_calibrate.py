"""Calibration: event detection, the measurement identity, and the fitter."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cascade.amm import CurveParams
from cascade.calibrate.events import Drawdown, detect_drawdowns
from cascade.calibrate.fit import PARAM_NAMES, fit_params, identifiability, score
from cascade.calibrate.measure import (
    observation_weight,
    ohlcv_to_series,
    pass_through,
    window_log_change,
)
from cascade.calibrate.pipeline import synthetic_observations


class TestEventDetection:
    def test_finds_distinct_episodes(self) -> None:
        ts = np.arange(0, 100) * 3600
        px = np.concatenate(
            [
                np.full(20, 200.0),
                np.linspace(200.0, 160.0, 10),
                np.full(30, 160.0),
                np.linspace(160.0, 144.0, 10),
                np.full(30, 144.0),
            ]
        )
        events = detect_drawdowns(ts, px, min_drop_pct=8.0, max_hours=24.0)
        assert len(events) == 2
        assert events[0].pct_move == pytest.approx(-20.0, abs=0.1)
        assert events[1].pct_move == pytest.approx(-10.0, abs=0.1)

    def test_quiet_markets_produce_nothing(self) -> None:
        ts = np.arange(0, 100) * 3600
        assert detect_drawdowns(ts, np.full(100, 200.0)) == []

    def test_small_dips_are_below_threshold(self) -> None:
        ts = np.arange(0, 50) * 3600
        px = 200.0 * (1.0 - 0.01 * np.sin(np.arange(50) / 5.0))
        assert detect_drawdowns(ts, px, min_drop_pct=8.0) == []

    def test_events_do_not_overlap(self) -> None:
        rng = np.random.default_rng(3)
        ts = np.arange(0, 800) * 3600
        px = 200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 800)))
        events = detect_drawdowns(ts, px, min_drop_pct=10.0, max_hours=48.0)
        for a, b in zip(events, events[1:], strict=False):
            assert a.end_ts <= b.start_ts

    def test_handles_degenerate_input(self) -> None:
        assert detect_drawdowns([], []) == []
        assert detect_drawdowns([1], [200.0]) == []
        assert detect_drawdowns([1, 2, 3], [0.0, -1.0, float("nan")]) == []

    def test_unsorted_and_dirty_series(self) -> None:
        ts = np.array([300, 100, 200, 400], dtype=np.int64)
        px = np.array([150.0, 200.0, 190.0, float("nan")])
        events = detect_drawdowns(ts, px, min_drop_pct=8.0, max_hours=24.0)
        assert len(events) == 1
        assert events[0].pct_move == pytest.approx(-25.0, abs=0.1)

    def test_log_move_and_hours(self) -> None:
        d = Drawdown(0, 7200, 200.0, 160.0)
        assert d.log_move == pytest.approx(math.log(0.8))
        assert d.hours == pytest.approx(2.0)


class TestMeasurementIdentity:
    def test_flat_ratio_means_full_transmission(self) -> None:
        """The core identity: if the pool ratio did not move, the pool passed
        the whole shock through."""
        assert pass_through(0.0, math.log(0.8)) == pytest.approx(1.0)

    def test_offsetting_ratio_means_full_absorption(self) -> None:
        assert pass_through(-math.log(0.8), math.log(0.8)) == pytest.approx(0.0)

    def test_amplification_is_representable(self) -> None:
        assert pass_through(math.log(0.9), math.log(0.8)) > 1.0

    def test_tiny_reference_moves_are_refused(self) -> None:
        """Dividing by a 0.05% move yields a beta made of rounding error."""
        assert pass_through(0.01, 0.0005) is None

    @pytest.mark.parametrize("beta", [0.0, 0.25, 0.5, 1.0, 1.5])
    def test_identity_round_trips(self, beta: float) -> None:
        sol = math.log(0.82)
        ratio = (beta - 1.0) * sol
        assert pass_through(ratio, sol) == pytest.approx(beta)

    def test_ohlcv_parsing_sorts_oldest_first(self) -> None:
        payload = {
            "data": {
                "attributes": {
                    "ohlcv_list": [
                        [1700003600, 1.0, 1.1, 0.9, 1.05, 500.0],
                        [1700000000, 0.9, 1.0, 0.8, 0.95, 400.0],
                    ]
                }
            }
        }
        ts, close = ohlcv_to_series(payload)
        assert ts.tolist() == [1700000000, 1700003600]
        assert close.tolist() == [0.95, 1.05]

    def test_ohlcv_parsing_survives_junk(self) -> None:
        assert ohlcv_to_series({})[0].size == 0
        assert ohlcv_to_series({"data": {"attributes": {"ohlcv_list": None}}})[0].size == 0
        assert ohlcv_to_series(
            {"data": {"attributes": {"ohlcv_list": [[1, 2]]}}}
        )[0].size == 0

    def test_window_change_requires_coverage(self) -> None:
        """A missing measurement must be None, never 0 -- zero reads as 'no
        transmission', which is the most misleading possible default."""
        ts = np.array([100, 200, 300], dtype=np.int64)
        v = np.array([1.0, 1.0, 0.5])
        assert window_log_change(ts, v, 5000, 6000) is None
        assert window_log_change(ts, v, 150, 250) is not None

    def test_weights_favour_big_moves_and_busy_pools(self) -> None:
        big, small = Drawdown(0, 3600, 200.0, 160.0), Drawdown(0, 3600, 200.0, 184.0)
        assert observation_weight(big, 1e6) > observation_weight(small, 1e6)
        assert observation_weight(big, 1e6) > observation_weight(big, 1e3)


class TestScoring:
    def test_naive_null_is_computed(self) -> None:
        obs = np.array([1.0, 0.5, 0.2])
        s = score(obs, np.array([0.95, 0.55, 0.25]), np.ones(3))
        assert s.naive_mae == pytest.approx(np.mean(np.abs(1.0 - obs)))
        assert s.improvement_pct > 85.0

    def test_perfect_prediction(self) -> None:
        obs = np.array([1.0, 0.4, 0.1])
        s = score(obs, obs.copy(), np.ones(3))
        assert s.mae == pytest.approx(0.0)
        assert s.r2 == pytest.approx(1.0)

    def test_nans_are_dropped(self) -> None:
        s = score(
            np.array([1.0, 0.5, np.nan]),
            np.array([1.0, 0.5, 0.1]),
            np.ones(3),
        )
        assert s.n == 2

    def test_empty_is_safe(self) -> None:
        assert score(np.zeros(0), np.zeros(0), np.zeros(0)).n == 0


class TestIdentifiability:
    def test_dead_columns_are_named(self) -> None:
        jac = np.array([[1.0, 0.0, 0.5, 0.02, 0.0], [2.0, 0.0, 0.25, 0.01, 0.0]])
        sens, dead, weak = identifiability(jac)
        assert dead == ["dlmm_band", "arb_efficiency"]
        assert weak == ["turnover_tau"]
        assert sens["clmm_band"] == pytest.approx(1.0)


class TestParameterRecovery:
    """The fitter must be able to recover parameters it generated data from.

    If it cannot do that, nothing it reports about the market means anything, and
    this test is how the two failure modes are told apart.
    """

    @pytest.fixture
    def truth(self) -> CurveParams:
        return CurveParams(
            clmm_band=0.035,
            dlmm_band=0.02,
            stable_band=0.008,
            turnover_tau=0.15,
            arb_efficiency=0.82,
        )

    def test_noiseless_data_is_reproduced_exactly(self, fixture_graph, truth) -> None:
        from cascade.calibrate.fit import predicted_betas

        obs = synthetic_observations(fixture_graph, truth, noise_sd=0.0, max_tokens=60)
        addresses = [o.token_address for o in obs.observations]
        s = score(obs.betas(), predicted_betas(fixture_graph, truth, addresses), obs.weights())
        assert s.mae == pytest.approx(0.0, abs=1e-12)

    def test_recovers_the_influential_parameters(self, fixture_graph, truth) -> None:
        events = [
            Drawdown(0, 6 * 3600, 200.0, 200.0 * math.exp(-0.18)),
            Drawdown(10 * 86400, 10 * 86400 + 8 * 3600, 190.0, 190.0 * math.exp(-0.30)),
        ]
        obs = synthetic_observations(
            fixture_graph, truth, events=events, noise_sd=0.04, max_tokens=120
        )
        report = fit_params(fixture_graph, obs, initial=CurveParams(), holdout_events=1)

        assert report.after.mae < report.before.mae
        # arb_efficiency is the most influential parameter and must come back close.
        fitted = dict(zip(PARAM_NAMES, report.params.as_vector(), strict=True))
        assert fitted["arb_efficiency"] == pytest.approx(truth.arb_efficiency, abs=0.06)
        assert fitted["clmm_band"] == pytest.approx(truth.clmm_band, abs=0.02)

    def test_beats_the_naive_null_out_of_sample(self, fixture_graph, truth) -> None:
        events = [
            Drawdown(0, 6 * 3600, 200.0, 200.0 * math.exp(-0.18)),
            Drawdown(10 * 86400, 10 * 86400 + 8 * 3600, 190.0, 190.0 * math.exp(-0.30)),
        ]
        obs = synthetic_observations(
            fixture_graph, truth, events=events, noise_sd=0.04, max_tokens=120
        )
        report = fit_params(fixture_graph, obs, initial=CurveParams(), holdout_events=1)
        assert report.holdout is not None
        assert report.holdout.n > 0
        assert report.holdout.improvement_pct > 50.0

    def test_unidentifiable_parameters_are_flagged_not_quoted(
        self, fixture_graph, truth
    ) -> None:
        """``stable_band`` cannot be identified from a graph whose only
        stableswap pool sits between two pinned stablecoins -- moving it changes
        no token's pass-through at all. The report has to say so."""
        obs = synthetic_observations(fixture_graph, truth, noise_sd=0.03)
        report = fit_params(fixture_graph, obs, initial=CurveParams())
        assert "stable_band" in report.unidentified
        assert "stable_band" not in report.identified_params()
        assert any("stable_band" in note for note in report.notes)

    def test_no_observations_fails_cleanly(self, fixture_graph) -> None:
        from cascade.calibrate.measure import ObservationSet

        report = fit_params(fixture_graph, ObservationSet())
        assert not report.success
        assert report.after.n == 0
