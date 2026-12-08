"""Measure what transmission *actually* was, from pool-internal ratios.

The measurement trick
---------------------
The obvious way to measure how much of a SOL drawdown reached a token is to pull
two USD series and regress one on the other. It is also the noisy way: both
series are built from the same pools, so the regression confounds the thing being
measured with the mechanism producing it, and a token with sparse trading yields
a beta driven mostly by stale prints.

CoinGecko's OHLCV endpoint takes ``currency=token``, which returns the
**pool-internal ratio** instead of a USD price. That changes the measurement
completely, because a token's USD price decomposes exactly:

.. math:: \\ln P^{USD}_{\\text{TOKEN}} = \\ln R_{\\text{TOKEN/SOL}} + \\ln P^{USD}_{\\text{SOL}}

so over any window,

.. math:: \\delta_{\\text{TOKEN}} = \\delta_R + \\delta_{\\text{SOL}}

and the realised pass-through is

.. math:: \\beta_{\\text{obs}} = \\frac{\\delta_{\\text{TOKEN}}}{\\delta_{\\text{SOL}}}
          = 1 + \\frac{\\delta_R}{\\delta_{\\text{SOL}}}

The interpretation is direct and needs no statistics:

* ratio unchanged through the drawdown -> ``β = 1``, the pool transmitted
  everything,
* ratio rose by exactly what SOL fell -> ``β = 0``, arbitrage absorbed all of it,
* ratio fell as well -> ``β > 1``, the token did worse than SOL and the pool
  amplified.

One series per pool, one aggregate series for SOL, and the quantity the model
predicts is read off directly. That is both cheaper in API credits and far less
noisy than a two-series regression.

Known limitation
----------------
The graph Cascade fits is built from *current* reserves, while the observation
comes from a past window. Attribution is therefore only valid insofar as the
pool's composition was similar then -- which is why
:func:`cascade.calibrate.events.detect_drawdowns` caps event length, and why
observations are weighted by how cleanly they can be measured. Reconstructing
historical TVL from the ``liquidity_events`` endpoint is the rigorous fix and
slots in behind :class:`Observation` without changing the fitter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cascade.calibrate.events import Drawdown

__all__ = [
    "Observation",
    "ObservationSet",
    "ohlcv_to_series",
    "pass_through",
    "window_log_change",
]


def ohlcv_to_series(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(timestamps, closes)`` from an OHLCV response.

    The payload nests the list under ``data.attributes.ohlcv_list`` as rows of
    ``[ts, open, high, low, close, volume]``, newest first.

    >>> payload = {"data": {"attributes": {"ohlcv_list": [
    ...     [1700003600, 1.0, 1.1, 0.9, 1.05, 500.0],
    ...     [1700000000, 0.9, 1.0, 0.8, 0.95, 400.0]]}}}
    >>> ts, close = ohlcv_to_series(payload)
    >>> ts.tolist(), close.tolist()
    ([1700000000, 1700003600], [0.95, 1.05])
    >>> ohlcv_to_series({})[0].size
    0
    """
    rows = (
        ((payload.get("data") or {}).get("attributes") or {}).get("ohlcv_list") or []
    )
    clean = [r for r in rows if isinstance(r, (list, tuple)) and len(r) >= 5]
    if not clean:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    arr = np.asarray(clean, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    return arr[order, 0].astype(np.int64), arr[order, 4]


def window_log_change(
    timestamps: np.ndarray, values: np.ndarray, start_ts: int, end_ts: int
) -> float | None:
    """Log change in ``values`` between the candles bracketing the window.

    Returns ``None`` when the series does not cover the window or carries no
    usable prices, so a missing observation is dropped rather than silently
    contributing a zero -- a zero would read as "no transmission", which is the
    single most misleading value this function could return.

    >>> import numpy as np
    >>> ts = np.array([100, 200, 300, 400], dtype=np.int64)
    >>> v = np.array([1.0, 1.0, 0.5, 0.5])
    >>> round(window_log_change(ts, v, 150, 350), 4)
    -0.6931
    >>> window_log_change(ts, v, 5000, 6000) is None
    True
    """
    if timestamps.size == 0:
        return None
    i = int(np.searchsorted(timestamps, start_ts, side="right")) - 1
    j = int(np.searchsorted(timestamps, end_ts, side="right")) - 1
    if i < 0 or j < 0 or j <= i:
        return None
    a, b = float(values[i]), float(values[j])
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0 or b <= 0:
        return None
    return math.log(b / a)


def pass_through(ratio_log_change: float, sol_log_change: float) -> float | None:
    """Realised pass-through ``β = 1 + δ_R / δ_SOL``.

    ``None`` when the reference move is too small to divide by: a 0.1% SOL move
    produces a beta dominated by rounding and would swamp the fit.

    >>> # Ratio held flat through a 20% SOL fall: the pool transmitted all of it.
    >>> pass_through(0.0, math.log(0.8))
    1.0
    >>> # Ratio rose exactly as much as SOL fell: fully absorbed.
    >>> pass_through(-math.log(0.8), math.log(0.8))
    0.0
    >>> # Token fell further than SOL.
    >>> round(pass_through(math.log(0.9), math.log(0.8)), 3)
    1.472
    >>> pass_through(0.01, 0.0005) is None
    True
    """
    if abs(sol_log_change) < 1e-3:
        return None
    return 1.0 + ratio_log_change / sol_log_change


@dataclass(slots=True, frozen=True)
class Observation:
    """One measured pass-through, for one pool, during one event."""

    token_address: str
    pool_address: str
    event: Drawdown
    beta_observed: float
    ratio_log_change: float
    weight: float = 1.0
    """Confidence in this observation. Larger events and better-traded pools
    carry more, so the fit is not dominated by thin pools during small moves --
    exactly where the measurement is least reliable."""

    token_symbol: str = ""

    @property
    def sol_log_change(self) -> float:
        return self.event.log_move


@dataclass(slots=True)
class ObservationSet:
    """Measured pass-throughs, with the bookkeeping to interpret them."""

    observations: list[Observation] = field(default_factory=list)
    skipped_no_data: int = 0
    skipped_small_move: int = 0
    events: list[Drawdown] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.observations)

    def betas(self) -> np.ndarray:
        return np.array([o.beta_observed for o in self.observations], dtype=np.float64)

    def weights(self) -> np.ndarray:
        return np.array([o.weight for o in self.observations], dtype=np.float64)

    def summary(self) -> dict[str, object]:
        betas = self.betas()
        return {
            "observations": len(self.observations),
            "events": len(self.events),
            "skipped_no_data": self.skipped_no_data,
            "skipped_small_move": self.skipped_small_move,
            "beta_mean": float(betas.mean()) if betas.size else 0.0,
            "beta_median": float(np.median(betas)) if betas.size else 0.0,
            "beta_p10": float(np.percentile(betas, 10)) if betas.size else 0.0,
            "beta_p90": float(np.percentile(betas, 90)) if betas.size else 0.0,
        }


def observation_weight(event: Drawdown, pool_volume_usd: float) -> float:
    """Confidence weight for one measurement.

    Scales with the size of the reference move -- a bigger denominator means a
    better-conditioned beta -- and with the square root of the pool's traded
    volume, which stands in for how many real prints the candles rest on.

    >>> from cascade.calibrate.events import Drawdown
    >>> big = Drawdown(0, 3600, 200.0, 160.0)     # -20%
    >>> small = Drawdown(0, 3600, 200.0, 184.0)   # -8%
    >>> observation_weight(big, 1e6) > observation_weight(small, 1e6)
    True
    >>> observation_weight(big, 1e6) > observation_weight(big, 1e3)
    True
    """
    return abs(event.log_move) * math.sqrt(max(pool_volume_usd, 1.0))
