"""Wire format for the graph view.

Field names are short because the graph payload is the one response whose size
matters: a thousand-token graph with its pools is the bulk of what crosses the
wire, and every byte of it is re-sent on nothing -- the graph is static for the
life of a session, while scenarios are re-solved on every slider drag.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class NodeOut(BaseModel):
    id: int
    symbol: str
    name: str = ""
    address: str
    role: str
    """hub | anchor | wrapper | token -- the structural distinction that mark
    shape carries, so hue stays free for the data."""

    degree: int
    tvl: float
    sol_beta: float
    hop: int
    cg_id: str | None = None
    families: list[str] = Field(default_factory=list)


class EdgeOut(BaseModel):
    id: int
    source: int
    target: int
    dex: str
    family: str
    reserve_usd: float
    depth_usd: float
    fee_bps: float


class GraphOut(BaseModel):
    nodes: list[NodeOut]
    edges: list[EdgeOut]
    sol_id: int | None
    source: str
    note: str


class ScenarioIn(BaseModel):
    sol_pct: float = -15.0
    lp_flight: float = 0.0
    """Behavioural LP withdrawal on top of arbitrage. 0 is the defensible
    default; the model's own finding is that panic withdrawal makes modelled
    price moves *smaller* while making exits worse, so it is exposed rather
    than hidden."""


class NodeDelta(BaseModel):
    id: int
    pct: float
    linear_pct: float
    arrival: int
    """First hop at which this token receives any of the shock. The animation
    plays these in order, so what the viewer watches is the Neumann expansion
    rather than a decorative sweep."""

    hops: list[float]
    """Percentage points arriving at each hop, summing to ``pct``."""


class EdgeDelta(BaseModel):
    id: int
    scale: float
    """Surviving TVL as a fraction of pre-shock."""

    exhausted: bool


class Diagnostics(BaseModel):
    converged: bool
    runaway: bool
    iterations: int
    residual_rms: float
    residual_max: float
    amplification: float
    snapped: int
    solve_ms: float


class ScenarioOut(BaseModel):
    sol_pct: float
    lp_flight: float
    nodes: list[NodeDelta]
    edges: list[EdgeDelta]
    max_hop: int
    diagnostics: Diagnostics


class PositionIn(BaseModel):
    mint: str
    usd: float
    symbol: str = ""


class PortfolioIn(BaseModel):
    sol_pct: float = -15.0
    lp_flight: float = 0.0
    positions: list[PositionIn] = Field(default_factory=list)


class PositionOut(BaseModel):
    symbol: str
    mint: str
    usd_before: float
    usd_after: float
    pct: float
    direct_pct: float
    first_order_pct: float
    higher_order_pct: float
    exit_slippage_pct: float
    sol_beta: float
    pools: int
    has_usd_floor: bool
    floor_broke: bool
    untradeable: bool


class PortfolioOut(BaseModel):
    scenario: str
    usd_before: float
    usd_after: float
    loss_pct: float
    effective_bets: float
    nominal_bets: int
    components: int
    sol_beta: float
    lst_overlap_usd: float
    converged: bool
    runaway: bool
    notes: list[str]
    positions: list[PositionOut]


class SweepPoint(BaseModel):
    sol_pct: float
    amplification: float
    worst_pct: float
    median_pct: float
    snapped: int
    portfolio_loss_pct: float
    effective_bets: float


class MetaOut(BaseModel):
    source: str
    note: str
    n_tokens: int
    n_pools: int
    offline: bool
    has_key: bool
    params: dict[str, float]
