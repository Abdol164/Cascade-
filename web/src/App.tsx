import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import GraphView, { type ColorBy } from "./components/GraphView";
import HopTimeline from "./components/HopTimeline";
import LadderChart from "./components/LadderChart";
import TrapdoorChart from "./components/TrapdoorChart";
import Legend from "./components/Legend";
import NodeInspector from "./components/NodeInspector";
import PortfolioPanel from "./components/PortfolioPanel";
import ScenarioBar from "./components/ScenarioBar";
import StatTile from "./components/StatTile";
import TableView from "./components/TableView";
import Tooltip from "./components/Tooltip";
import {
  openSource,
  snap,
  type LadderPoint,
  type Source,
  type Trapdoor,
} from "./lib/api";
import { buildFrames } from "./lib/cascadeFrames";
import { polarityOf, readRamps, type Ramps } from "./lib/color";
import type { GraphNode, Portfolio, Scenario } from "./lib/types";

type Theme = "dark" | "light";

const prefersReducedMotion = () =>
  typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

/** `?theme=light` pins the mode, for sharing a link and for screenshot runs.
 *  Otherwise dark is the default: a dense graph reads better on a dark plane. */
function initialTheme(): Theme {
  const want = new URLSearchParams(location.search).get("theme");
  return want === "light" ? "light" : "dark";
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [ramps, setRamps] = useState<Ramps | null>(null);
  const [source, setSource] = useState<Source | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [solPct, setSolPct] = useState(-15);
  const [lpFlight, setLpFlight] = useState(0);
  const [colorBy, setColorBy] = useState<ColorBy>("impact");
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [portfolio, setPortfolio] = useState<Portfolio | null>(null);
  const [busy, setBusy] = useState(false);

  const [playhead, setPlayhead] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const rafRef = useRef<number | null>(null);

  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<GraphNode | null>(null);
  const [pointer, setPointer] = useState({ x: 0, y: 0 });
  const [focusMint, setFocusMint] = useState<string | null>(null);
  const [showTable, setShowTable] = useState(false);
  const [ladder, setLadder] = useState<LadderPoint[]>([]);
  const [trapdoor, setTrapdoor] = useState<Trapdoor | null>(null);

  // -- theme ---------------------------------------------------------------
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    setRamps(readRamps());
  }, [theme]);

  // -- data ----------------------------------------------------------------
  useEffect(() => {
    openSource().then(setSource).catch((e) => setError(String(e)));
  }, []);

  // The ladder is scenario-independent, so it is fetched once.
  useEffect(() => {
    source?.ladder().then(setLadder).catch(() => setLadder([]));
    source?.trapdoor().then(setTrapdoor).catch(() => setTrapdoor(null));
  }, [source]);

  const effectiveSolPct = useMemo(
    () => (source?.mode === "bundle" ? snap(source.levels, solPct) : solPct),
    [source, solPct],
  );

  useEffect(() => {
    if (!source) return;
    let live = true;
    setBusy(true);
    Promise.all([
      source.scenario(effectiveSolPct, lpFlight),
      source.portfolio(effectiveSolPct, lpFlight),
    ])
      .then(([s, p]) => {
        if (!live) return;
        setScenario(s);
        setPortfolio(p);
      })
      .catch((e) => live && setError(String(e)))
      .finally(() => live && setBusy(false));
    return () => {
      live = false;
    };
  }, [source, effectiveSolPct, lpFlight]);

  const frames = useMemo(
    () => (source && scenario ? buildFrames(source.graph, scenario) : null),
    [source, scenario],
  );

  // -- playback ------------------------------------------------------------
  const stop = useCallback(() => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    setPlaying(false);
    setPlayhead(null);
  }, []);

  const replay = useCallback(() => {
    if (!frames) return;
    if (playing) {
      stop();
      return;
    }
    // Reduced motion: no sweep, no ripples — land on the answer and leave the
    // scrubber for anyone who wants to step through it.
    if (prefersReducedMotion()) {
      setPlayhead(null);
      return;
    }
    const span = frames.span;
    const perStep = 420; // ms a hop takes to land
    const start = performance.now();
    setPlaying(true);
    const tick = (now: number) => {
      const t = ((now - start) / perStep);
      if (t >= span) {
        setPlayhead(null);
        setPlaying(false);
        rafRef.current = null;
        return;
      }
      setPlayhead(t);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [frames, playing, stop]);

  useEffect(() => () => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
  }, []);

  // Replay automatically when the scenario changes, so the slider does not
  // just recolour — it shows the new cascade arriving.
  const lastKey = useRef("");
  useEffect(() => {
    const key = `${effectiveSolPct}:${lpFlight}`;
    if (!frames || key === lastKey.current) return;
    lastKey.current = key;
    if (prefersReducedMotion()) return;
    replay();
    // replay is intentionally not a dependency: re-running on its identity
    // would restart the animation on every frame it sets state.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frames]);

  // -- derived -------------------------------------------------------------
  const highlight = useMemo(() => {
    if (!source || !portfolio) return new Set<number>();
    const mints = focusMint
      ? [focusMint]
      : portfolio.positions.map((p) => p.mint);
    const ids = new Set<number>();
    for (const m of mints) {
      const n = source.graph.nodes.find((x) => x.address === m);
      if (n) ids.add(n.id);
    }
    return focusMint ? ids : new Set<number>();
  }, [source, portfolio, focusMint]);

  const selectedNode = useMemo(
    () => source?.graph.nodes.find((n) => n.id === selected) ?? null,
    [source, selected],
  );
  const selectedDelta = useMemo(
    () => scenario?.nodes.find((n) => n.id === selected) ?? null,
    [scenario, selected],
  );
  const hoverDelta = useMemo(
    () => (hover ? scenario?.nodes.find((n) => n.id === hover.id) ?? null : null),
    [scenario, hover],
  );
  const selectedPools = useMemo(() => {
    if (!source || selected === null) return [];
    const scaleOf = new Map(scenario?.edges.map((e) => [e.id, e]) ?? []);
    return source.graph.edges
      .filter((e) => e.source === selected || e.target === selected)
      .map((e) => {
        const otherId = e.source === selected ? e.target : e.source;
        const d = scaleOf.get(e.id);
        return {
          edge: e,
          other: source.graph.nodes.find((n) => n.id === otherId),
          scale: d?.scale ?? 1,
          exhausted: d?.exhausted ?? false,
        };
      })
      .sort((a, b) => b.edge.depth_usd - a.edge.depth_usd);
  }, [source, selected, scenario]);

  if (error) {
    return (
      <div className="boot boot-error">
        <h1>Cascade</h1>
        <p>Could not load the engine or the exported bundle.</p>
        <code>{error}</code>
      </div>
    );
  }
  if (!source || !ramps) {
    return (
      <div className="boot">
        <h1>Cascade</h1>
        <p>building the liquidity graph…</p>
      </div>
    );
  }

  const diag = scenario?.diagnostics;
  const polarity = polarityOf(scenario?.nodes.map((n) => n.pct) ?? [0]);

  // "Worst token" excludes the asset that was shocked: reporting that SOL fell
  // 15% in a scenario defined as SOL falling 15% is not a finding. What the
  // reader wants is the worst thing the shock *did to something else*.
  const worst = scenario
    ? [...scenario.nodes]
        .filter((n) => n.id !== source.graph.sol_id)
        .sort((a, b) => a.pct - b.pct)[0]
    : undefined;
  const worstSymbol = worst
    ? source.graph.nodes.find((n) => n.id === worst.id)?.symbol
    : undefined;

  // On a live graph hundreds of tokens land on exactly the shock, because they
  // are SOL with extra steps. Naming one of them "the worst" is a coin toss
  // between equals and reads as a finding about that ticker. The finding is
  // the count: how much of the market moved as one asset.
  const asHardAsSol = scenario
    ? scenario.nodes.filter(
        (n) => n.id !== source.graph.sol_id && n.pct <= effectiveSolPct + 0.05,
      ).length
    : 0;
  const tied = worst !== undefined && asHardAsSol > 1;

  return (
    <div className="app" onPointerMove={(e) => setPointer({ x: e.clientX, y: e.clientY })}>
      <header className="topbar">
        <div className="brand">
          <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden="true">
            <circle cx="16" cy="16" r="3.4" fill="var(--gecko)" />
            <g fill="none" stroke="var(--gecko)" strokeWidth="1.6" opacity="0.8">
              <circle cx="16" cy="16" r="8" />
              <circle cx="16" cy="16" r="13" opacity="0.45" />
            </g>
          </svg>
          <div>
            <h1>Cascade</h1>
            <p>Cross-token contagion over Solana liquidity</p>
          </div>
        </div>

        <div className="topbar-right">
          <span className={`pill ${source.mode === "live" ? "pill-live" : ""}`}>
            <span aria-hidden="true">{source.mode === "live" ? "●" : "◍"}</span>
            {source.mode === "live" ? "live engine" : "pre-solved bundle"}
          </span>
          <span className="pill">
            {source.meta.n_tokens} tokens · {source.meta.n_pools} pools
          </span>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setShowTable((v) => !v)}
            aria-pressed={showTable}
          >
            {showTable ? "Graph" : "Table"}
          </button>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      <p className="question">
        If SOL drops {Math.abs(effectiveSolPct).toFixed(0)}% tonight, which positions lose
        more than 30%, which become untradeable, and which are actually independent?
      </p>

      <ScenarioBar
        solPct={solPct}
        lpFlight={lpFlight}
        colorBy={colorBy}
        levels={source.levels}
        playing={playing}
        busy={busy}
        onSolPct={setSolPct}
        onLpFlight={setLpFlight}
        onColorBy={setColorBy}
        onReplay={replay}
      />

      {source.mode === "bundle" && Math.abs(effectiveSolPct - solPct) > 0.01 && (
        <p className="snap-note">
          Static hosting has no Python runtime, so scenarios come from an exported
          ladder — showing the nearest solved level, SOL {effectiveSolPct.toFixed(1)}%.
          Run <code>cascade serve</code> locally to solve any level on demand.
        </p>
      )}

      <main className={showTable ? "layout layout-table" : "layout"}>
        {showTable ? (
          <TableView graph={source.graph} scenario={scenario} />
        ) : (
          <section className="graph-card">
            <GraphView
              graph={source.graph}
              scenario={scenario}
              ramps={ramps}
              colorBy={colorBy}
              playhead={playhead}
              selected={selected}
              highlight={highlight}
              onSelect={setSelected}
              onHover={setHover}
            />
            <HopTimeline frames={frames} playhead={playhead} onScrub={setPlayhead} />
            <Legend
              ramps={ramps}
              colorBy={colorBy}
              domain={frames?.domain ?? Math.abs(effectiveSolPct)}
              polarity={polarity}
              snapped={diag?.snapped ?? 0}
            />
          </section>
        )}

        <div className="side">
          <div className="kpi-row">
            <StatTile
              hero
              label="Portfolio loss"
              value={portfolio ? `${portfolio.loss_pct.toFixed(1)}%` : "—"}
              sub={portfolio ? `of $${portfolio.usd_before.toLocaleString()}` : undefined}
              tone="down"
            />
            <StatTile
              label="Independent bets"
              value={portfolio ? portfolio.effective_bets.toFixed(1) : "—"}
              sub={portfolio ? `${portfolio.nominal_bets} positions held` : undefined}
              tone={portfolio && portfolio.effective_bets < 2.5 ? "warn" : "neutral"}
            />
            <StatTile
              label={tied ? "Fell as hard as SOL" : "Worst token"}
              value={
                tied
                  ? String(asHardAsSol)
                  : worst
                    ? `${worst.pct.toFixed(1)}%`
                    : "—"
              }
              sub={
                tied
                  ? `tokens at ${effectiveSolPct.toFixed(0)}% or worse`
                  : worstSymbol
              }
              tone="down"
            />
            <StatTile
              label="Pools out of range"
              value={diag ? String(diag.snapped) : "—"}
              sub={diag ? `${diag.iterations} iterations · ${diag.solve_ms.toFixed(1)} ms` : undefined}
              tone={diag && diag.snapped > 0 ? "warn" : "neutral"}
            />
          </div>

          <PortfolioPanel
            portfolio={portfolio}
            ramps={ramps}
            onFocus={setFocusMint}
            focused={focusMint}
          />

          <TrapdoorChart trapdoor={trapdoor} current={effectiveSolPct} ramps={ramps} />

          <LadderChart points={ladder} current={effectiveSolPct} ramps={ramps} />

          {selectedNode && (
            <NodeInspector
              node={selectedNode}
              delta={selectedDelta}
              pools={selectedPools}
              onClose={() => setSelected(null)}
            />
          )}
        </div>
      </main>

      <footer className="footer">
        <span>{source.meta.note}</span>
        {diag && (
          <span>
            solver: {diag.converged ? "converged" : "not converged"} · residual RMS{" "}
            {diag.residual_rms.toExponential(1)} · amplification{" "}
            {diag.amplification.toFixed(2)}×{diag.runaway ? " · RUNAWAY" : ""}
          </span>
        )}
      </footer>

      <Tooltip node={hover} delta={hoverDelta} x={pointer.x} y={pointer.y} />
    </div>
  );
}
