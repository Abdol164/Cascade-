"""FastAPI application: the engine, over HTTP, for the graph view.

Read-only and stateless apart from the cached graph, so it is safe to run with a
single worker and safe to export to a static bundle (``cascade export-web``) for
hosting without a Python runtime.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cascade.amm import registry as amm
from cascade.api import schemas as S
from cascade.api.state import (
    EngineState,
    current,
    default_positions,
    refresh_forever,
    status,
    token_role,
    warm,
)
from cascade.config import settings
from cascade.portfolio.stress import Position, stress_test
from cascade.sim import transmission as tx
from cascade.sim.cascade import CascadeResult, shock_from_pct, simulate


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Open the port first, build the graph second.

    A live sweep is minutes of paged requests. Building it before binding would
    fail every health check and get the container killed before it served
    anything, so the build runs in a background thread and the routes answer
    503 until it lands -- which the front end already handles by falling back
    to the pre-solved bundle.
    """
    if os.environ.get("CASCADE_WARM", "1") != "0":
        warm()
        every = float(os.environ.get("CASCADE_REFRESH_SECONDS", "0") or 0)
        if every > 0:
            refresh_forever(every)
    yield


app = FastAPI(
    title="Cascade",
    summary="Cross-token contagion over Solana liquidity",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"https://cascade-contagion[\w-]*\.vercel\.app",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def ready() -> EngineState:
    """The loaded graph, or a 503 that tells the caller to come back.

    Never builds. A request that triggered the sweep would hold a connection
    open for minutes and time out anyway; saying "not yet" in milliseconds is
    both honest and faster.
    """
    state = current()
    if state is None:
        raise HTTPException(
            status_code=503,
            detail="graph still loading",
            headers={"Retry-After": "20"},
        )
    return state


# -- payload builders -------------------------------------------------------
# Pure functions of engine state, so the static exporter produces byte-identical
# payloads to the live server rather than a second, drifting serialisation.


def graph_payload(state: EngineState) -> dict[str, Any]:
    graph, params = state.graph, state.params
    families: list[set[str]] = [set() for _ in range(graph.n_tokens)]
    for pool in graph.pools:
        for tid in (graph.id_of(pool.base.address), graph.id_of(pool.quote.address)):
            families[tid].add(pool.family.value)

    nodes = [
        S.NodeOut(
            id=i,
            symbol=t.symbol,
            name=t.name,
            address=t.address,
            role=token_role(state, i),
            degree=graph.degree(i),
            tvl=graph.total_reserve_usd(i),
            sol_beta=float(state.base_sol_beta[i]),
            hop=int(state.hop_from_sol[i]),
            cg_id=t.coingecko_id,
            families=sorted(families[i]),
        )
        for i, t in enumerate(graph.tokens)
    ]
    edges = [
        S.EdgeOut(
            id=e,
            source=int(graph.edge_base[e]),
            target=int(graph.edge_quote[e]),
            dex=pool.dex_id,
            family=pool.family.value,
            reserve_usd=pool.reserve_usd,
            depth_usd=amm.depth_usd(pool, params),
            fee_bps=pool.fee * 10_000.0,
        )
        for e, pool in enumerate(graph.pools)
    ]
    return S.GraphOut(
        nodes=nodes,
        edges=edges,
        sol_id=state.sol_id,
        source=state.source,
        note=state.note,
    ).model_dump()


def _solve(state: EngineState, sol_pct: float, lp_flight: float) -> tuple[CascadeResult, float]:
    if state.sol_id is None:
        raise HTTPException(503, "graph has no SOL node to shock")
    shocks = {state.sol_id: shock_from_pct(sol_pct)}
    started = time.perf_counter()
    result = simulate(state.graph, shocks, state.params, lp_flight=lp_flight)
    return result, (time.perf_counter() - started) * 1000.0


def scenario_payload(state: EngineState, sol_pct: float, lp_flight: float) -> dict[str, Any]:
    result, solve_ms = _solve(state, sol_pct, lp_flight)
    system = result.system or tx.build_system(state.graph, state.params)
    _, hops = tx.solve_by_hop(system, result.shocks)

    # Hop parts are additive in log space; the view needs them in percentage
    # points of the non-linear total, so apportion by the linear hop shares --
    # the same arithmetic the portfolio report uses, for the same reason
    # (percentages compose multiplicatively and would not appear to add up).
    hop_stack = np.vstack(hops) if hops else np.zeros((1, state.graph.n_tokens))
    linear_total = hop_stack.sum(axis=0)
    pct = result.delta_pct
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(np.abs(linear_total) > 1e-12, hop_stack / linear_total, 0.0)
    hop_pct = share * pct

    arrival = np.full(state.graph.n_tokens, -1, dtype=np.int32)
    for h in range(hop_stack.shape[0] - 1, -1, -1):
        arrival[np.abs(hop_stack[h]) > 1e-9] = h

    nodes = [
        S.NodeDelta(
            id=i,
            pct=round(float(pct[i]), 6),
            linear_pct=round(float(result.linear_delta_pct[i]), 6),
            arrival=int(arrival[i]),
            hops=[round(float(v), 6) for v in hop_pct[:, i]],
        )
        for i in range(state.graph.n_tokens)
    ]
    edges = [
        S.EdgeDelta(
            id=e,
            scale=round(float(result.reserve_scale[e]), 6),
            exhausted=bool(result.exhausted[e]),
        )
        for e in range(state.graph.n_pools)
    ]
    return S.ScenarioOut(
        sol_pct=sol_pct,
        lp_flight=lp_flight,
        nodes=nodes,
        edges=edges,
        max_hop=int(hop_stack.shape[0]),
        diagnostics=S.Diagnostics(
            converged=result.converged,
            runaway=result.runaway,
            iterations=result.iterations,
            residual_rms=result.residual_rms,
            residual_max=result.residual_max,
            amplification=result.amplification(),
            snapped=int(result.exhausted.sum()),
            solve_ms=round(solve_ms, 3),
        ),
    ).model_dump()


def _positions(state: EngineState, raw: list[S.PositionIn]) -> list[Position]:
    if raw:
        return [Position(mint=p.mint, usd_value=p.usd, symbol=p.symbol) for p in raw]
    graph = state.graph
    out: list[Position] = []
    for mint, usd in default_positions(state).items():
        try:
            symbol = graph.tokens[graph.id_of(mint)].symbol
        except KeyError:
            symbol = ""
        out.append(Position(mint=mint, usd_value=usd, symbol=symbol))
    return out


def portfolio_payload(
    state: EngineState, sol_pct: float, lp_flight: float, raw: list[S.PositionIn]
) -> dict[str, Any]:
    result, _ = _solve(state, sol_pct, lp_flight)
    positions = _positions(state, raw)
    report = stress_test(
        state.graph, positions, result, scenario=f"SOL {sol_pct:+.1f}%"
    )
    return S.PortfolioOut(
        scenario=report.scenario,
        usd_before=report.usd_before,
        usd_after=report.usd_after,
        loss_pct=report.loss_pct,
        effective_bets=report.effective_bets,
        nominal_bets=report.nominal_bets,
        components=report.components,
        sol_beta=report.sol_beta,
        lst_overlap_usd=report.lst_overlap_usd,
        converged=report.converged,
        runaway=report.runaway,
        notes=report.notes,
        positions=[
            S.PositionOut(
                symbol=p.symbol,
                mint=p.mint,
                usd_before=p.usd_before,
                usd_after=p.usd_after,
                pct=p.price_change_pct,
                direct_pct=p.direct_pct,
                first_order_pct=p.first_order_pct,
                higher_order_pct=p.higher_order_pct,
                exit_slippage_pct=p.exit_slippage_pct,
                sol_beta=p.sol_beta,
                pools=p.pools,
                has_usd_floor=p.has_usd_floor,
                floor_broke=p.floor_broke,
                untradeable=p.untradeable,
            )
            for p in report.positions
        ],
    ).model_dump()


def sweep_payload(state: EngineState, levels: list[float], lp_flight: float = 0.0) -> list[dict]:
    positions = _positions(state, [])
    out = []
    for pct in levels:
        result, _ = _solve(state, pct, lp_flight)
        report = stress_test(state.graph, positions, result, scenario=f"SOL {pct:+.1f}%")
        moves = result.delta_pct
        out.append(
            S.SweepPoint(
                sol_pct=pct,
                amplification=result.amplification(),
                worst_pct=float(moves.min()),
                median_pct=float(np.median(moves)),
                snapped=int(result.exhausted.sum()),
                portfolio_loss_pct=report.loss_pct,
                effective_bets=report.effective_bets,
            ).model_dump()
        )
    return out


def trapdoor_payload(state: EngineState, levels: list[float]) -> dict[str, Any]:
    """The token a linear model is most wrong about, across the ladder.

    The headline claim of the whole model is that contagion is not linear in the
    size of the shock: a stablecoin floor that holds at -10% is gone at -40%,
    and the token behind it falls through. That claim is checkable, so this
    returns the evidence rather than an assertion -- both the solved move and
    the model's own linear baseline for whichever token the two disagree about
    most at the deepest level on the ladder.
    """
    rows: list[dict[str, Any]] = []
    worst_id: int | None = None
    worst_gap = 0.0
    for pct in levels:
        result, _ = _solve(state, pct, 0.0)
        nl = result.delta_pct
        lin = result.linear_delta_pct
        rows.append({"sol_pct": pct, "nl": nl.copy(), "lin": lin.copy()})
        # The surprise worth surfacing is one-sided. A token the linear model
        # treats too harshly is good news; a token that falls *further* than it
        # predicts is the trapdoor, so rank on the signed gap, not its size.
        gaps = lin - nl
        if state.sol_id is not None:
            gaps[state.sol_id] = 0.0
        candidate = int(np.argmax(gaps))
        if gaps[candidate] > worst_gap:
            worst_gap = float(gaps[candidate])
            worst_id = candidate

    if worst_id is None:
        return {"symbol": "", "mint": "", "points": []}
    token = state.graph.tokens[worst_id]
    return {
        "symbol": token.symbol,
        "mint": token.address,
        "points": [
            {
                "sol_pct": r["sol_pct"],
                "pct": round(float(r["nl"][worst_id]), 4),
                "linear_pct": round(float(r["lin"][worst_id]), 4),
            }
            for r in rows
        ],
    }


def meta_payload(state: EngineState) -> dict[str, Any]:
    config = settings()
    p = state.params
    return S.MetaOut(
        source=state.source,
        note=state.note,
        n_tokens=state.graph.n_tokens,
        n_pools=state.graph.n_pools,
        offline=config.cascade_offline,
        has_key=config.has_key,
        params={
            "clmm_band": p.clmm_band,
            "dlmm_band": p.dlmm_band,
            "stable_band": p.stable_band,
            "turnover_tau": p.turnover_tau,
            "arb_efficiency": p.arb_efficiency,
        },
    ).model_dump()


# -- routes -----------------------------------------------------------------

DEFAULT_LEVELS = [-1.0, -2.5, -5.0, -10.0, -15.0, -25.0, -40.0, -60.0, -75.0]


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    """Always 200, with or without a graph: this is what the host polls."""
    return status()


@app.get("/api/meta", response_model=S.MetaOut)
def get_meta() -> dict[str, Any]:
    return meta_payload(ready())


@app.get("/api/graph", response_model=S.GraphOut)
def get_graph() -> dict[str, Any]:
    return graph_payload(ready())


@app.post("/api/scenario", response_model=S.ScenarioOut)
def post_scenario(body: S.ScenarioIn) -> dict[str, Any]:
    return scenario_payload(ready(), body.sol_pct, body.lp_flight)


@app.post("/api/portfolio", response_model=S.PortfolioOut)
def post_portfolio(body: S.PortfolioIn) -> dict[str, Any]:
    return portfolio_payload(ready(), body.sol_pct, body.lp_flight, body.positions)


@app.get("/api/sweep", response_model=list[S.SweepPoint])
def get_sweep() -> list[dict]:
    return sweep_payload(ready(), DEFAULT_LEVELS)


@app.get("/api/trapdoor")
def get_trapdoor() -> dict[str, Any]:
    return trapdoor_payload(ready(), DEFAULT_LEVELS)


@app.get("/api/positions")
def get_positions() -> list[dict[str, Any]]:
    state = ready()
    return [
        {"mint": p.mint, "usd": p.usd_value, "symbol": p.symbol}
        for p in _positions(state, [])
    ]


# -- static front end -------------------------------------------------------
# Mounted last so /api wins. Absent in development, where Vite serves the app
# and proxies /api here.

_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"
if _DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str) -> FileResponse:
        candidate = _DIST / path
        if path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_DIST / "index.html")
