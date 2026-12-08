"""Find the historical drawdowns worth calibrating against.

A model fitted on quiet days measures pools in the wrong regime: concentrated
liquidity is deep and well behaved until it is not, so a fit dominated by 1%
wobbles will confidently under-predict a 25% one. Calibration therefore starts by
locating the events where the graph was actually stressed.

Events come from CoinGecko's aggregated SOL price rather than from any single
pool. A pool's own series carries its idiosyncratic noise, its own liquidity
changes and occasionally a bad print; the aggregate is the cleaner trigger for
"the market moved", which is the thing being conditioned on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Drawdown", "detect_drawdowns"]


@dataclass(slots=True, frozen=True)
class Drawdown:
    """A peak-to-trough fall in the reference asset."""

    start_ts: int
    end_ts: int
    peak_price: float
    trough_price: float

    @property
    def log_move(self) -> float:
        """Signed log move, negative for a fall."""
        return float(np.log(self.trough_price / self.peak_price))

    @property
    def pct_move(self) -> float:
        return 100.0 * (self.trough_price / self.peak_price - 1.0)

    @property
    def hours(self) -> float:
        return (self.end_ts - self.start_ts) / 3600.0

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.pct_move:.1f}% over {self.hours:.0f}h"


def detect_drawdowns(
    timestamps: np.ndarray | list[int],
    prices: np.ndarray | list[float],
    *,
    min_drop_pct: float = 8.0,
    max_hours: float = 48.0,
    min_separation_hours: float = 12.0,
    limit: int = 12,
) -> list[Drawdown]:
    """Locate non-overlapping peak-to-trough falls of at least ``min_drop_pct``.

    Each candidate start looks forward up to ``max_hours`` for its deepest
    trough; candidates are then ranked by severity and taken greedily subject to
    a separation rule, so the result is a set of distinct episodes rather than a
    hundred overlapping views of the same crash.

    The window cap matters for a reason beyond tidiness. Calibration compares a
    pool's observed behaviour against a graph built from *today's* reserves, so
    the shorter the event, the less the pool's composition can have drifted in
    between. Multi-week drawdowns are excluded not because they are
    uninteresting but because they cannot be attributed to a known pool state.

    >>> import numpy as np
    >>> # A synthetic series: flat, then a 20% fall, then flat, then a 10% fall.
    >>> ts = np.arange(0, 100) * 3600
    >>> px = np.concatenate([
    ...     np.full(20, 200.0),
    ...     np.linspace(200.0, 160.0, 10),
    ...     np.full(30, 160.0),
    ...     np.linspace(160.0, 144.0, 10),
    ...     np.full(30, 144.0)])
    >>> events = detect_drawdowns(ts, px, min_drop_pct=8.0, max_hours=24.0)
    >>> len(events)
    2
    >>> round(events[0].pct_move, 1)
    -20.0
    >>> round(events[1].pct_move, 1)
    -10.0
    >>> detect_drawdowns(ts, np.full(100, 200.0))      # nothing happened
    []
    """
    ts = np.asarray(timestamps, dtype=np.int64)
    px = np.asarray(prices, dtype=np.float64)
    if ts.size < 3 or ts.size != px.size:
        return []

    order = np.argsort(ts)
    ts, px = ts[order], px[order]
    valid = np.isfinite(px) & (px > 0)
    ts, px = ts[valid], px[valid]
    if ts.size < 3:
        return []

    window = int(max_hours * 3600)
    threshold = 1.0 - min_drop_pct / 100.0

    candidates: list[Drawdown] = []
    for i in range(ts.size - 1):
        horizon = np.searchsorted(ts, ts[i] + window, side="right")
        if horizon <= i + 1:
            continue
        segment = px[i + 1 : horizon]
        j_rel = int(np.argmin(segment))
        trough = float(segment[j_rel])
        if trough / px[i] <= threshold:
            candidates.append(
                Drawdown(
                    start_ts=int(ts[i]),
                    end_ts=int(ts[i + 1 + j_rel]),
                    peak_price=float(px[i]),
                    trough_price=trough,
                )
            )

    if not candidates:
        return []

    # Keep the most severe, then suppress anything that overlaps or sits within
    # the separation window of one already chosen.
    candidates.sort(key=lambda d: d.log_move)
    separation = int(min_separation_hours * 3600)
    chosen: list[Drawdown] = []
    for cand in candidates:
        clash = any(
            cand.start_ts <= other.end_ts + separation
            and other.start_ts <= cand.end_ts + separation
            for other in chosen
        )
        if not clash:
            chosen.append(cand)
        if len(chosen) >= limit:
            break

    chosen.sort(key=lambda d: d.start_ts)
    return chosen
