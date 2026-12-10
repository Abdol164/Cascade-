"""Cascade's command line.

Every command works offline against the synthetic fixture graph, and switches to
live CoinGecko data when ``COINGECKO_API_KEY`` is set and ``CASCADE_OFFLINE`` is
false. That means the whole tool is demonstrable before a key arrives, and the
same code paths run either way.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from cascade.amm import CurveParams
from cascade.config import settings
from cascade.data.coingecko import CoinGeckoClient
from cascade.data.discover import build_graph, estimate_external_anchors
from cascade.data.fixtures import FIXTURE_NOTE, synthetic_pools, synthetic_portfolio
from cascade.data.portfolios import live_demo_portfolio
from cascade.graph.model import TokenGraph
from cascade.portfolio.stress import Position, stress_test
from cascade.sim import transmission as tx
from cascade.sim.cascade import shock_from_pct, simulate
from cascade.types import SOL_MINT

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Cross-token contagion simulator for Solana liquidity graphs.",
)
console = Console()


# --------------------------------------------------------------------------
# graph loading
# --------------------------------------------------------------------------


def _load_graph(
    live: bool,
    *,
    min_volume: float = 5_000.0,
    max_tokens: int | None = 400,
    portfolio_mints: tuple[str, ...] = (),
) -> tuple[TokenGraph, dict[str, object]]:
    config = settings()
    if live and config.cascade_offline:
        console.print(
            "[yellow]--live requested but CASCADE_OFFLINE is true; "
            "set CASCADE_OFFLINE=false in .env to fetch[/yellow]"
        )
        live = False
    if live and not config.has_key:
        console.print(
            "[yellow]--live requested but COINGECKO_API_KEY is unset; "
            "using the fixture graph[/yellow]"
        )
        live = False

    if not live:
        graph = TokenGraph.from_pools(synthetic_pools())
        graph.external_anchor_usd = estimate_external_anchors(graph)
        return graph, {"source": "fixture", "note": FIXTURE_NOTE}

    async def fetch() -> tuple[TokenGraph, dict[str, object]]:
        async with CoinGeckoClient(config) as client:
            if not config.can_megafilter:
                console.print(
                    "[yellow]demo-tier key: the megafilter is Analyst-only, so "
                    "discovery falls back to top pools per network[/yellow]"
                )
            graph, report = await build_graph(
                client,
                min_volume=min_volume,
                max_tokens=max_tokens,
                portfolio_mints=list(portfolio_mints),
            )
            if report.screening and report.screening.rejected:
                # Surfaced, not swallowed: a pool claiming a billion dollars
                # that the screen threw away is something the reader should
                # know happened, in either direction.
                console.print(f"[yellow]{report.screening.describe()}[/yellow]")
                for pool, why in report.screening.rejected[:5]:
                    console.print(
                        f"  [dim]dropped[/dim] {pool.base.symbol}/{pool.quote.symbol} "
                        f"[dim]${pool.reserve_usd:,.0f} claimed — {why}[/dim]"
                    )
            return graph, {"source": "coingecko", **report.summary()}

    return asyncio.run(fetch())


def _load_positions(path: Path | None, *, live: bool = False) -> list[Position]:
    """Positions from a file, or the demo wallet that matches the graph.

    The fixture wallet holds fixture mints, which resolve to nothing in a live
    graph. Defaulting to it under ``--live`` would silently stress an empty
    portfolio, so each graph gets the demo wallet built for it.
    """
    if path is None:
        holdings = live_demo_portfolio() if live else synthetic_portfolio()
        return [Position(mint=m, usd_value=v) for m, v in holdings.items()]
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        return [Position(mint=str(k), usd_value=float(v)) for k, v in raw.items()]
    return [
        Position(
            mint=str(entry["mint"]),
            usd_value=float(entry.get("usd_value", entry.get("usd", 0.0))),
            symbol=str(entry.get("symbol", "")),
        )
        for entry in raw
    ]


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


@app.command()
def graph(
    live: Annotated[bool, typer.Option(help="Fetch from CoinGecko.")] = False,
    min_volume: Annotated[
        float, typer.Option(help="Discovery 24h-volume floor, USD.")
    ] = 5_000.0,
    max_tokens: Annotated[
        int, typer.Option(help="Token budget for the graph; 0 for no cap.")
    ] = 400,
) -> None:
    """Build the contagion graph and describe it."""
    g, meta = _load_graph(
        live, min_volume=min_volume, max_tokens=max_tokens or None
    )
    info = g.describe()

    table = Table(title="Contagion graph", show_header=False)
    table.add_column(style="cyan")
    table.add_column(justify="right")
    table.add_row("source", str(meta.get("source")))
    table.add_row("tokens", f"{info['tokens']:,}")
    table.add_row("pools", f"{info['pools']:,}")
    table.add_row("total TVL", f"${info['total_tvl_usd']:,.0f}")
    table.add_row("stablecoin anchors", str(info["anchors"]))
    table.add_row("isolated tokens", str(info["isolated_tokens"]))
    for family, count in info["pools_by_family"].items():  # type: ignore[union-attr]
        table.add_row(f"  {family}", f"{count:,}")
    console.print(table)

    system = tx.build_system(g)
    sol_id = g.id_of(SOL_MINT)
    beta = tx.response_matrix(system, [sol_id])[:, 0]
    pure = int(np.sum(beta > 0.95))
    console.print(
        f"\n[bold]{pure}[/bold] of {info['tokens']} tokens inherit more than 95% "
        "of a SOL move: they are SOL with extra steps."
    )
    if meta.get("note"):
        console.print(f"[dim]{meta['note']}[/dim]")


@app.command()
def shock(
    sol: Annotated[float, typer.Option(help="SOL price move, percent.")] = -15.0,
    token: Annotated[str, typer.Option(help="Shock this mint/symbol instead.")] = "",
    live: bool = False,
    top: Annotated[int, typer.Option(help="Rows to show.")] = 15,
    lp_flight: Annotated[
        float, typer.Option(help="LP withdrawal per unit of decline, 0-1.")
    ] = 0.0,
) -> None:
    """Simulate a shock and show the hardest-hit tokens."""
    g, _ = _load_graph(live)
    source = g.id_of(token) if token else g.id_of(SOL_MINT)
    label = g.tokens[source].symbol

    result = simulate(
        g, {source: shock_from_pct(sol)}, lp_flight=lp_flight
    )

    table = Table(title=f"{label} {sol:+.1f}%  ->  contagion")
    table.add_column("token", style="cyan")
    table.add_column("move", justify="right")
    table.add_column("linear", justify="right")
    table.add_column("pools", justify="right")
    table.add_column("TVL", justify="right")
    for i in np.argsort(result.delta_log)[:top]:
        table.add_row(
            g.tokens[i].symbol,
            f"{result.delta_pct[i]:+.2f}%",
            f"{result.linear_delta_pct[i]:+.2f}%",
            str(g.degree(int(i))),
            f"${g.total_reserve_usd(int(i)):,.0f}",
        )
    console.print(table)

    snapped = result.snapped_edges()
    console.print(
        f"converged={result.converged} iterations={result.iterations} "
        f"residual={result.residual_rms:.1e} amplification={result.amplification():.3f}"
    )
    if result.runaway:
        console.print(
            "[bold red]no equilibrium: each round of liquidity drain produced more "
            "transmission than the last. This is a cascade that does not settle.[/bold red]"
        )
    if snapped:
        console.print(
            f"[yellow]{len(snapped)} pool(s) left their usable range[/yellow]: "
            + ", ".join(snapped[:5])
            + (" ..." if len(snapped) > 5 else "")
        )


@app.command()
def stress(
    positions: Annotated[
        Path | None, typer.Option(help="JSON of mint -> USD value.")
    ] = None,
    sol: Annotated[float, typer.Option(help="SOL move, percent.")] = -20.0,
    live: bool = False,
    threshold: Annotated[float, typer.Option(help="Flag losses beyond this %.")] = 30.0,
) -> None:
    """Stress a portfolio and attribute the damage."""
    held = _load_positions(positions, live=live)
    g, _ = _load_graph(live, portfolio_mints=tuple(p.mint for p in held))
    system = tx.build_system(g)
    result = simulate(g, {g.id_of(SOL_MINT): shock_from_pct(sol)})
    report = stress_test(g, held, result, scenario=f"SOL {sol:+.1f}%", system=system)

    table = Table(title=f"Portfolio under {report.scenario}")
    table.add_column("position", style="cyan")
    table.add_column("USD", justify="right")
    table.add_column("move", justify="right")
    table.add_column("1st order", justify="right")
    table.add_column("2nd+ order", justify="right")
    table.add_column("exit slip", justify="right")
    table.add_column("SOL beta", justify="right")
    table.add_column("floor")
    for p in sorted(report.positions, key=lambda x: x.price_change_pct):
        floor = (
            "[red]BROKE[/red]"
            if p.floor_broke
            else ("yes" if p.has_usd_floor else "[yellow]none[/yellow]")
        )
        table.add_row(
            p.symbol,
            f"${p.usd_before:,.0f}",
            f"{p.price_change_pct:+.2f}%",
            f"{p.first_order_pct:+.2f}%",
            f"{p.higher_order_pct:+.2f}%",
            f"{p.exit_slippage_pct:.1f}%",
            f"{p.sol_beta:.2f}",
            floor,
        )
    console.print(table)

    console.print(
        f"\n${report.usd_before:,.0f} -> ${report.usd_after:,.0f}  "
        f"([bold]{report.loss_pct:.2f}%[/bold] loss)"
    )
    console.print(
        f"{report.nominal_bets} positions, but "
        f"[bold]{report.effective_bets:.2f}[/bold] effective independent bets "
        f"({report.components} graph component(s)); portfolio SOL beta "
        f"{report.sol_beta:.2f}"
    )
    if report.lst_overlap_usd > 0:
        console.print(
            f"[yellow]${report.lst_overlap_usd:,.0f} is SOL or a staking wrapper of "
            "it -- the same exposure under different tickers.[/yellow]"
        )
    breached = report.over_threshold(threshold)
    if breached:
        console.print(
            f"[red]lost more than {threshold:.0f}%:[/red] "
            + ", ".join(f"{p.symbol} ({p.price_change_pct:+.1f}%)" for p in breached)
        )
    stuck = report.untradeable()
    if stuck:
        console.print(
            "[red]effectively untradeable at this size:[/red] "
            + ", ".join(f"{p.symbol} ({p.exit_slippage_pct:.0f}% slippage)" for p in stuck)
        )
    for note in report.notes:
        console.print(f"[dim]note: {note}[/dim]")


@app.command()
def sweep(
    positions: Annotated[Path | None, typer.Option()] = None,
    live: bool = False,
) -> None:
    """Run a ladder of SOL shocks to expose where the floors break."""
    held = _load_positions(positions, live=live)
    g, _ = _load_graph(live, portfolio_mints=tuple(p.mint for p in held))
    system = tx.build_system(g)

    table = Table(title="Shock ladder")
    table.add_column("SOL", justify="right")
    table.add_column("portfolio", justify="right")
    table.add_column("effective bets", justify="right")
    table.add_column("worst exit slip", justify="right")
    table.add_column("snapped edges", justify="right")
    table.add_column("amplification", justify="right")
    for pct in (-2, -5, -10, -15, -20, -30, -40, -50):
        result = simulate(g, {g.id_of(SOL_MINT): shock_from_pct(pct)})
        report = stress_test(g, held, result, scenario=f"SOL {pct}%", system=system)
        worst_slip = max((p.exit_slippage_pct for p in report.positions), default=0.0)
        table.add_row(
            f"{pct}%",
            f"{report.loss_pct:.2f}%",
            f"{report.effective_bets:.2f}",
            f"{worst_slip:.1f}%",
            str(int(result.exhausted.sum())),
            f"{result.amplification():.3f}",
        )
    console.print(table)
    console.print(
        "[dim]A portfolio loss growing faster than the SOL move is a floor "
        "breaking, not leverage.[/dim]"
    )
    console.print(
        "[dim]Watch 'effective bets' and 'worst exit slip' together. Positions can "
        "appear to decouple deep in a crash because the pool that priced them "
        "stopped defending -- that is illiquidity, not diversification, and the "
        "slippage column is where it shows up.[/dim]"
    )


@app.command()
def calibrate(
    live: bool = False,
    days: Annotated[str, typer.Option(help="History window for event detection.")] = "90",
    holdout: Annotated[int, typer.Option(help="Events to withhold.")] = 1,
    self_test: Annotated[
        bool, typer.Option("--self-test", help="Fit synthetic data with known truth.")
    ] = False,
) -> None:
    """Fit the model's free parameters to measured pass-through."""
    from cascade.calibrate.fit import PARAM_NAMES, fit_params
    from cascade.calibrate.pipeline import collect_observations, synthetic_observations

    g, _ = _load_graph(live)

    if self_test or not live:
        if not self_test:
            console.print(
                "[yellow]offline: calibrating against synthetic observations with "
                "known parameters, which validates the fitter rather than the "
                "market. Use --live with a key for a real calibration.[/yellow]"
            )
        from cascade.calibrate.events import Drawdown

        truth = CurveParams(
            clmm_band=0.035,
            dlmm_band=0.02,
            stable_band=0.008,
            turnover_tau=0.15,
            arb_efficiency=0.82,
        )
        # Two events of different severity, so withholding one still leaves a
        # fit set -- and so the holdout is genuinely out of sample.
        events = [
            Drawdown(0, 6 * 3600, 200.0, 200.0 * math.exp(-0.18)),
            Drawdown(10 * 86400, 10 * 86400 + 8 * 3600, 190.0, 190.0 * math.exp(-0.30)),
        ]
        observations = synthetic_observations(g, truth, events=events, noise_sd=0.04)
    else:
        truth = None

        async def gather():
            async with CoinGeckoClient(settings()) as client:
                return await collect_observations(client, g, days=days)

        observations = asyncio.run(gather())

    console.print(f"observations: {len(observations)}")
    console.print({k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in observations.summary().items()})
    if len(observations) == 0:
        console.print("[red]no observations; nothing to fit[/red]")
        raise typer.Exit(1)

    report = fit_params(g, observations, holdout_events=holdout)

    table = Table(title="Calibration")
    table.add_column("parameter", style="cyan")
    table.add_column("start", justify="right")
    table.add_column("fitted", justify="right")
    if truth is not None:
        table.add_column("truth", justify="right")
    table.add_column("sensitivity", justify="right")
    table.add_column("status")
    for k, name in enumerate(PARAM_NAMES):
        status = (
            "[red]unidentified[/red]"
            if name in report.unidentified
            else ("[yellow]weak[/yellow]" if name in report.weakly_identified else "ok")
        )
        row = [
            name,
            f"{report.initial.as_vector()[k]:.4f}",
            f"{report.params.as_vector()[k]:.4f}",
        ]
        if truth is not None:
            row.append(f"{truth.as_vector()[k]:.4f}")
        row += [f"{report.sensitivity.get(name, 0.0):.3f}", status]
        table.add_row(*row)
    console.print(table)

    console.print(
        f"\nin-sample  MAE {report.before.mae:.4f} -> {report.after.mae:.4f}   "
        f"R2 {report.before.r2:.4f} -> {report.after.r2:.4f}"
    )
    console.print(
        f"naive 'everything is SOL beta 1'  MAE {report.after.naive_mae:.4f}  "
        f"R2 {report.after.naive_r2:.4f}  ->  model is "
        f"[bold]{report.after.improvement_pct:.1f}%[/bold] better"
    )
    if report.holdout:
        console.print(
            f"[bold]holdout[/bold] (unseen events) n={report.holdout.n} "
            f"MAE {report.holdout.mae:.4f} R2 {report.holdout.r2:.4f} "
            f"improvement {report.holdout.improvement_pct:.1f}%"
        )
    for note in report.notes:
        console.print(f"[dim]note: {note}[/dim]")


@app.command()
def monitor(
    positions: Annotated[Path | None, typer.Option()] = None,
    trigger: Annotated[float, typer.Option(help="SOL move that fires an alert, %.")] = 2.0,
    max_ticks: Annotated[int, typer.Option(help="Stop after this many ticks.")] = 200,
    replay: Annotated[
        bool, typer.Option("--replay", help="Drive from a synthetic tick stream.")
    ] = False,
) -> None:
    """Watch the live feed and project contagion as it starts."""
    from collections.abc import AsyncIterator

    from cascade.sim.live import LiveMonitor, Tick, WebSocketFeed

    config = settings()
    use_replay = replay or config.cascade_offline or not config.has_key
    held = _load_positions(positions, live=not use_replay)
    g, _ = _load_graph(not use_replay, portfolio_mints=tuple(p.mint for p in held))

    mon = LiveMonitor(
        g,
        positions={p.mint: p.usd_value for p in held},
        trigger_pct=trigger,
        # The replay compresses a slide into microseconds, so the real
        # debounce would collapse it to a single projection. Live, the
        # default is what throttles a burst of ticks.
        debounce_seconds=0.0 if use_replay else 1.0,
    )

    if use_replay:
        console.print(
            "[yellow]no key or offline: replaying a synthetic SOL slide so the "
            "detection path can be seen end to end[/yellow]"
        )

        class Replay:
            async def stream(self, subscriptions: list[str]) -> AsyncIterator[Tick]:
                price = 205.0
                for step in range(max_ticks):
                    price *= 1.0 - 0.0075
                    yield Tick(
                        network="solana",
                        token_address=SOL_MINT,
                        price_usd=price,
                        total_reserve_usd=1.2e9 * (1.0 - 0.002 * step),
                        timestamp=step,
                    )
                    await asyncio.sleep(0)

        feed: object = Replay()
    else:
        feed = WebSocketFeed(config)
        console.print(f"subscribing to {len(mon.subscriptions())} tokens")

    def show(alert) -> None:
        console.print(str(alert))

    alerts = asyncio.run(
        mon.run(feed, on_alert=show, max_ticks=max_ticks)  # type: ignore[arg-type]
    )
    console.print(
        f"\n{mon.ticks_seen} ticks, {len(alerts)} projection(s); "
        f"median solve {np.median([a.solve_ms for a in alerts]) if alerts else 0:.1f} ms"
    )


@app.command()
def snapshot(
    min_volume: Annotated[float, typer.Option()] = 5_000.0,
    out: Annotated[Path | None, typer.Option(help="Where to write the graph JSON.")] = None,
) -> None:
    """Fetch a live graph once and save it, so later runs need no network."""
    config = settings()
    if config.cascade_offline or not config.has_key:
        console.print(
            "[red]snapshotting needs COINGECKO_API_KEY and CASCADE_OFFLINE=false[/red]"
        )
        raise typer.Exit(1)

    async def run() -> None:
        async with CoinGeckoClient(config) as client:
            g, report = await build_graph(client, min_volume=min_volume)
            console.print(report.summary())
            payload = {
                "tokens": [
                    {
                        "address": t.address,
                        "symbol": t.symbol,
                        "name": t.name,
                        "decimals": t.decimals,
                        "coingecko_id": t.coingecko_id,
                    }
                    for t in g.tokens
                ],
                "pools": [
                    {
                        "address": p.address,
                        "base": p.base.address,
                        "quote": p.quote.address,
                        "reserve_usd": p.reserve_usd,
                        "base_price_usd": p.base_price_usd,
                        "quote_price_usd": p.quote_price_usd,
                        "dex_id": p.dex_id,
                        "family": p.family.value,
                        "volume_24h_usd": p.volume_24h_usd,
                    }
                    for p in g.pools
                ],
            }
            target = out or (config.snapshot_dir / "graph.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload))
            console.print(f"wrote {target} ({len(g.pools)} pools)")

    asyncio.run(run())


@app.command()
def doctor() -> None:
    """Report what Cascade can and cannot currently do."""
    config = settings()
    table = Table(title="Cascade environment", show_header=False)
    table.add_column(style="cyan")
    table.add_column()
    table.add_row("API key", "set" if config.has_key else "[yellow]not set[/yellow]")
    table.add_row("plan", config.coingecko_plan)
    table.add_row("offline mode", str(config.cascade_offline))
    table.add_row("base URL", config.base_url)
    table.add_row(
        "megafilter (Analyst+)",
        "available" if config.can_megafilter else "[yellow]unavailable[/yellow]",
    )
    table.add_row(
        "WebSocket",
        "available" if config.has_key and config.is_pro else "[yellow]unavailable[/yellow]",
    )
    table.add_row("cache", str(config.cache_dir))
    console.print(table)
    if not config.has_key:
        console.print(
            "\nEvery command still runs against the fixture graph. To go live, put "
            "an Analyst-plan key in [cyan].env[/cyan] as COINGECKO_API_KEY and set "
            "CASCADE_OFFLINE=false."
        )


# --------------------------------------------------------------------------
# web
# --------------------------------------------------------------------------

WEB_LEVELS = [
    -1.0, -2.5, -5.0, -7.5, -10.0, -12.5, -15.0,
    -20.0, -25.0, -30.0, -40.0, -50.0, -60.0, -75.0,
]


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Reload on source changes.")] = False,
) -> None:
    """Run the HTTP engine behind the graph view.

    Serves ``web/dist`` when it has been built, so this one process is the whole
    application; in development Vite serves the front end and proxies here.
    """
    try:
        import uvicorn
    except ModuleNotFoundError:
        console.print(
            "[red]uvicorn is not installed.[/red] Install the API extra:\n"
            '  pip install -e ".[api]"'
        )
        raise typer.Exit(1) from None

    console.print(f"engine on [cyan]http://{host}:{port}[/cyan]")
    uvicorn.run("cascade.api.app:app", host=host, port=port, reload=reload)


@app.command("export-web")
def export_web(
    out: Annotated[
        Path, typer.Option(help="Bundle path to write.")
    ] = Path("web/public/data/bundle.json"),
    levels: Annotated[
        str, typer.Option(help="Comma-separated SOL percentages to pre-solve.")
    ] = "",
    lp_flight: Annotated[float, typer.Option(help="LP flight for every level.")] = 0.0,
) -> None:
    """Pre-solve a scenario ladder into a static bundle.

    Static hosting has no Python runtime, so the graph view cannot call the
    solver. Rather than reimplement the physics in TypeScript -- which would
    give two models that disagree -- the ladder is solved here, once, and the
    front end reads the same payloads it would have received over HTTP. The
    scenario slider then snaps to the nearest exported level and says so.
    """
    from cascade.api.app import (
        graph_payload,
        meta_payload,
        portfolio_payload,
        scenario_payload,
        trapdoor_payload,
    )
    from cascade.api.state import default_positions, engine

    want = (
        [float(x) for x in levels.split(",") if x.strip()] if levels else list(WEB_LEVELS)
    )
    state = engine()

    def thin(obj: object, places: int = 4) -> object:
        """Round every float in the payload. At four decimal places a price move
        is resolved to a hundredth of a basis point, which is far finer than the
        model's own accuracy, and it roughly halves the bundle."""
        if isinstance(obj, float):
            return round(obj, places)
        if isinstance(obj, dict):
            return {k: thin(v, places) for k, v in obj.items()}
        if isinstance(obj, list):
            return [thin(v, places) for v in obj]
        return obj

    positions = [
        {
            "mint": mint,
            "usd": usd,
            "symbol": (
                state.graph.tokens[state.graph.id_of(mint)].symbol
                if _has_token(state.graph, mint)
                else ""
            ),
        }
        for mint, usd in default_positions(state).items()
    ]

    scenarios: dict[str, object] = {}
    portfolios: dict[str, object] = {}
    with console.status("solving ladder...") as status:
        for pct in want:
            status.update(f"solving SOL {pct:+.1f}%")
            key = f"{pct:.2f}"
            scenarios[key] = thin(scenario_payload(state, pct, lp_flight))
            portfolios[key] = thin(portfolio_payload(state, pct, lp_flight, []))

    bundle = {
        "meta": meta_payload(state),
        "trapdoor": thin(trapdoor_payload(state, want)),
        "graph": thin(graph_payload(state)),
        "positions": positions,
        "scenarios": scenarios,
        "portfolios": portfolios,
        "levels": want,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, separators=(",", ":")))
    size = out.stat().st_size / 1024
    console.print(
        f"wrote [cyan]{out}[/cyan] -- {len(want)} levels, "
        f"{state.graph.n_tokens} tokens, {state.graph.n_pools} pools, {size:.0f} KiB"
    )


def _has_token(graph: TokenGraph, mint: str) -> bool:
    try:
        graph.id_of(mint)
    except KeyError:
        return False
    return True


if __name__ == "__main__":  # pragma: no cover
    app()
