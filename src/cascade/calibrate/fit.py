"""Fit the model's free parameters to measured pass-through, and score the result.

What is being fitted
--------------------
Five parameters, each with a physical meaning rather than a curve-fitting role:

======================  ====================================================
``clmm_band``           Typical half-width of a CLMM position's active range
``dlmm_band``           The same for Meteora DLMM bins
``stable_band``         How far a stableswap pool holds its peg
``turnover_tau``        Turnover at which a pool is half as arbitraged
``arb_efficiency``      How completely arbitrage closes gaps at all
======================  ====================================================

Everything else in the model is derived. ``κ(b) = 1/(1 - 1/√(1+b))``,
``L = R/4``, the geometric-mean drain -- none of those are tunable, which is
deliberate: a model with a knob per behaviour can fit anything and predict
nothing. Five parameters against hundreds of observations is a constrained enough
fit that agreement means something.

How it is scored
----------------
Against the obvious null, which is the model this project exists to improve on:
**everything on Solana has a SOL beta of 1**. That null is not a straw man -- for
the long tail it is very nearly right, which is exactly why a contagion model has
to beat it to justify itself. :func:`score` reports both, so the write-up can
state the improvement rather than assert it.

``r2`` here is computed against the observed mean, in the usual way, and can go
negative when the model is worse than simply predicting the average beta. That is
left visible on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from cascade.amm import CurveParams
from cascade.calibrate.measure import ObservationSet
from cascade.graph.model import TokenGraph
from cascade.sim import transmission as tx

__all__ = [
    "FitReport",
    "PARAM_NAMES",
    "Score",
    "fit_params",
    "identifiability",
    "predicted_betas",
    "score",
]

PARAM_NAMES = (
    "clmm_band",
    "dlmm_band",
    "stable_band",
    "turnover_tau",
    "arb_efficiency",
)


# Bounds keep the optimiser inside physically meaningful territory. A negative
# range width or an arbitrage efficiency above 1 would fit numbers while meaning
# nothing.
PARAM_BOUNDS = (
    np.array([0.002, 0.002, 0.0005, 0.001, 0.05]),
    np.array([1.500, 1.500, 0.1000, 2.000, 1.00]),
)


@dataclass(slots=True)
class Score:
    """Goodness of fit, against the model and against the naive null."""

    n: int
    r2: float
    mae: float
    rmse: float
    bias: float
    """Mean signed error. Positive means the model over-predicts transmission,
    which for a stress test is the forgivable direction."""

    naive_mae: float
    """Error of assuming every token has a SOL beta of exactly 1."""

    naive_r2: float

    @property
    def improvement_pct(self) -> float:
        """How much the model reduces mean absolute error versus the null."""
        if self.naive_mae <= 0:
            return 0.0
        return 100.0 * (1.0 - self.mae / self.naive_mae)

    def summary(self) -> dict[str, float]:
        return {
            "n": float(self.n),
            "r2": self.r2,
            "mae": self.mae,
            "rmse": self.rmse,
            "bias": self.bias,
            "naive_mae": self.naive_mae,
            "naive_r2": self.naive_r2,
            "improvement_pct": self.improvement_pct,
        }


@dataclass(slots=True)
class FitReport:
    """Outcome of a calibration run."""

    params: CurveParams
    initial: CurveParams
    before: Score
    after: Score
    iterations: int
    success: bool
    message: str = ""
    holdout: Score | None = None
    """Score on events withheld from the fit. The only number that says anything
    about whether the model generalises; the in-sample score always improves."""

    sensitivity: dict[str, float] = field(default_factory=dict)
    """Per parameter, how much the fit residuals respond to it, normalised so the
    most influential parameter is 1. See :func:`identifiability`."""

    unidentified: list[str] = field(default_factory=list)
    """Parameters the data could not constrain at all. Their fitted values are
    whatever the optimiser started with and must not be reported as
    measurements."""

    weakly_identified: list[str] = field(default_factory=list)
    """Parameters the data constrains only loosely. Their fitted values carry
    real information but wide uncertainty, and a sensitivity analysis is more
    honest than a point estimate."""

    notes: list[str] = field(default_factory=list)

    def identified_params(self) -> dict[str, float]:
        """Fitted values, excluding the ones the data never constrained."""
        return {
            name: float(value)
            for name, value in zip(PARAM_NAMES, self.params.as_vector(), strict=True)
            if name not in self.unidentified
        }


def predicted_betas(
    graph: TokenGraph,
    params: CurveParams,
    token_addresses: list[str],
    *,
    sol_address: str = "So11111111111111111111111111111111111111112",
) -> np.ndarray:
    """Model-predicted SOL pass-through for each address, in order.

    Uses the linear all-orders solution rather than the non-linear cascade.
    That is the right choice for calibration: one sparse solve per evaluation
    keeps the optimiser's inner loop cheap, and the observations come from
    drawdowns where the small-shock limit is a fair approximation of the
    *average* pass-through over the window. The non-linear regime matters for
    the tail of a scenario, not for fitting a conditional mean.

    Missing addresses return ``nan`` so the caller can drop them explicitly.
    """
    system = tx.build_system(graph, params)
    try:
        sol_id = graph.id_of(sol_address)
    except KeyError:
        return np.full(len(token_addresses), np.nan)

    response = tx.response_matrix(system, [sol_id])[:, 0]
    out = np.full(len(token_addresses), np.nan, dtype=np.float64)
    for k, address in enumerate(token_addresses):
        try:
            out[k] = response[graph.id_of(address)]
        except KeyError:
            continue
    return out


def score(observed: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> Score:
    """Weighted fit statistics, with the naive ``beta = 1`` null alongside.

    >>> import numpy as np
    >>> obs = np.array([1.0, 0.5, 0.2])
    >>> pred = np.array([0.95, 0.55, 0.25])
    >>> w = np.ones(3)
    >>> s = score(obs, pred, w)
    >>> round(s.mae, 4), round(s.r2, 3)
    (0.05, 0.977)
    >>> # The null predicts 1.0 everywhere, so it does much worse here.
    >>> round(s.naive_mae, 4)
    0.4333
    >>> s.improvement_pct > 85
    True
    """
    mask = np.isfinite(observed) & np.isfinite(predicted) & (weights > 0)
    obs, pred, w = observed[mask], predicted[mask], weights[mask]
    if obs.size == 0:
        return Score(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    w = w / w.sum()
    err = pred - obs
    mae = float(np.sum(w * np.abs(err)))
    rmse = float(np.sqrt(np.sum(w * err**2)))
    bias = float(np.sum(w * err))

    mean_obs = float(np.sum(w * obs))
    ss_tot = float(np.sum(w * (obs - mean_obs) ** 2))
    r2 = 1.0 - float(np.sum(w * err**2)) / ss_tot if ss_tot > 0 else 0.0

    naive_err = 1.0 - obs
    naive_mae = float(np.sum(w * np.abs(naive_err)))
    naive_r2 = (
        1.0 - float(np.sum(w * naive_err**2)) / ss_tot if ss_tot > 0 else 0.0
    )

    return Score(
        n=int(obs.size),
        r2=r2,
        mae=mae,
        rmse=rmse,
        bias=bias,
        naive_mae=naive_mae,
        naive_r2=naive_r2,
    )


def identifiability(
    jacobian: np.ndarray, *, threshold: float = 1e-3, weak_threshold: float = 0.15
) -> tuple[dict[str, float], list[str], list[str]]:
    """Which parameters the observations actually constrain.

    The Jacobian at the solution has one column per parameter holding the
    derivative of every residual with respect to it. A column of near-zero norm
    means the data simply does not respond to that parameter: the optimiser left
    it wherever it started, and quoting its "fitted" value would be reporting an
    initial guess as a measurement.

    This is not a rare edge case. ``stable_band`` is unidentifiable on any graph
    whose only stableswap pool sits between two pinned stablecoins, because
    moving it changes no token's pass-through at all. Reporting that honestly is
    more useful than reporting a number.

    Returns ``(sensitivity, unidentified, weakly_identified)``, with sensitivity
    normalised so the most influential parameter is 1. The weak tier exists
    because "constrained" is a spectrum: a parameter the residuals respond to at
    a tenth the rate of the strongest one is measured, but loosely, and saying so
    is better than quoting four decimal places.

    >>> import numpy as np
    >>> jac = np.array([[1.0, 0.0, 0.5, 0.02, 0.0],
    ...                 [2.0, 0.0, 0.25, 0.01, 0.0]])
    >>> sens, dead, weak = identifiability(jac)
    >>> dead
    ['dlmm_band', 'arb_efficiency']
    >>> weak
    ['turnover_tau']
    >>> round(sens["clmm_band"], 3), round(sens["stable_band"], 3)
    (1.0, 0.25)
    """
    norms = np.linalg.norm(np.atleast_2d(jacobian), axis=0)
    peak = float(norms.max()) if norms.size else 0.0
    sensitivity: dict[str, float] = {}
    unidentified: list[str] = []
    weak: list[str] = []
    for k, name in enumerate(PARAM_NAMES[: norms.size]):
        rel = float(norms[k] / peak) if peak > 0 else 0.0
        sensitivity[name] = rel
        if rel < threshold:
            unidentified.append(name)
        elif rel < weak_threshold:
            weak.append(name)
    return sensitivity, unidentified, weak


def fit_params(
    graph: TokenGraph,
    observations: ObservationSet,
    *,
    initial: CurveParams | None = None,
    holdout_events: int = 0,
    max_nfev: int = 240,
) -> FitReport:
    """Least-squares fit of the five free parameters to measured pass-through.

    Parameters
    ----------
    holdout_events:
        Number of events, chosen as the most severe, to withhold from the fit and
        score separately. Withholding by *event* rather than by observation is
        the point: observations within one drawdown share the same market state,
        so a random split would leak and report an honest-looking score for a
        model that had already seen the answer.

    Notes
    -----
    Trust-region reflective least squares with explicit bounds. Each residual
    evaluation rebuilds the transmission operator and runs one sparse solve,
    which is milliseconds for a few thousand pools, so the optimiser is free to
    take as many steps as it needs.
    """
    initial = initial or CurveParams()
    report_notes: list[str] = []

    if len(observations) == 0:
        return FitReport(
            params=initial,
            initial=initial,
            before=score(np.zeros(0), np.zeros(0), np.zeros(0)),
            after=score(np.zeros(0), np.zeros(0), np.zeros(0)),
            iterations=0,
            success=False,
            message="no observations to fit",
        )

    obs_list = list(observations.observations)
    held: list = []
    if holdout_events > 0:
        severity = sorted(
            {o.event for o in obs_list}, key=lambda e: e.log_move
        )
        withheld = set(severity[:holdout_events])
        held = [o for o in obs_list if o.event in withheld]
        obs_list = [o for o in obs_list if o.event not in withheld]
        report_notes.append(
            f"withheld {len(withheld)} event(s) / {len(held)} observation(s) "
            "as a holdout, chosen as the most severe"
        )
        if not obs_list:
            report_notes.append("holdout consumed every observation; fitting on all")
            obs_list, held = list(observations.observations), []

    addresses = [o.token_address for o in obs_list]
    observed = np.array([o.beta_observed for o in obs_list], dtype=np.float64)
    weights = np.array([o.weight for o in obs_list], dtype=np.float64)
    sqrt_w = np.sqrt(weights / weights.sum()) if weights.sum() > 0 else weights

    def residuals(vector: np.ndarray) -> np.ndarray:
        params = CurveParams.from_vector(list(vector))
        pred = predicted_betas(graph, params, addresses)
        err = np.nan_to_num(pred - observed, nan=0.0)
        return err * sqrt_w

    x0 = np.clip(np.array(initial.as_vector(), dtype=np.float64), *PARAM_BOUNDS)
    before = score(observed, predicted_betas(graph, initial, addresses), weights)

    solution = least_squares(
        residuals,
        x0,
        bounds=PARAM_BOUNDS,
        max_nfev=max_nfev,
        xtol=1e-8,
        ftol=1e-8,
    )
    fitted = CurveParams.from_vector(list(solution.x))
    after = score(observed, predicted_betas(graph, fitted, addresses), weights)

    holdout_score = None
    if held:
        holdout_score = score(
            np.array([o.beta_observed for o in held]),
            predicted_betas(graph, fitted, [o.token_address for o in held]),
            np.array([o.weight for o in held]),
        )

    sensitivity, unidentified, weak = identifiability(np.asarray(solution.jac))
    if unidentified:
        report_notes.append(
            "not constrained by these observations, value is the starting guess: "
            + ", ".join(unidentified)
        )
    if weak:
        report_notes.append("only weakly constrained, wide uncertainty: " + ", ".join(weak))

    if after.mae > before.mae:
        report_notes.append(
            "fit did not improve on the starting parameters; keeping the fitted "
            "values but treat them as unidentified"
        )

    return FitReport(
        params=fitted,
        initial=initial,
        before=before,
        after=after,
        iterations=int(solution.nfev),
        success=bool(solution.success),
        message=str(solution.message),
        holdout=holdout_score,
        sensitivity=sensitivity,
        unidentified=unidentified,
        weakly_identified=weak,
        notes=report_notes,
    )
