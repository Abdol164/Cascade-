/**
 * Data access with one deliberate property: the view never knows whether it is
 * talking to a live engine or reading a pre-solved bundle.
 *
 * Locally, `cascade serve` runs the FastAPI engine and every slider position is
 * solved on demand. Hosted as a static site there is no Python runtime, so the
 * same payloads are read from a bundle written at build time by
 * `cascade export-web`, and the scenario slider snaps to the exported ladder.
 * This mirrors the engine's own offline/live split rather than inventing a
 * second one.
 */

import type { Bundle, GraphData, Meta, Portfolio, Scenario } from "./types";

export type Mode = "live" | "bundle";

export interface LadderPoint {
  sol_pct: number;
  portfolio_loss_pct: number;
  effective_bets: number;
}

export interface Trapdoor {
  symbol: string;
  mint: string;
  points: { sol_pct: number; pct: number; linear_pct: number }[];
}

export interface Source {
  mode: Mode;
  meta: Meta;
  graph: GraphData;
  positions: { mint: string; usd: number; symbol: string }[];
  levels: number[];
  scenario(solPct: number, lpFlight: number): Promise<Scenario>;
  portfolio(solPct: number, lpFlight: number): Promise<Portfolio>;
  ladder(): Promise<LadderPoint[]>;
  trapdoor(): Promise<Trapdoor | null>;
}

const LIVE_LEVELS = [
  -1, -2.5, -5, -7.5, -10, -12.5, -15, -20, -25, -30, -40, -50, -60, -75,
];

async function json<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? undefined : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${url} → ${res.status}`);
  return (await res.json()) as T;
}

/** Nearest exported level, for the bundle path. */
function snap(levels: number[], want: number): number {
  let best = levels[0]!;
  for (const l of levels) if (Math.abs(l - want) < Math.abs(best - want)) best = l;
  return best;
}

const key = (pct: number) => pct.toFixed(2);

async function liveSource(): Promise<Source> {
  const [meta, graph, positions] = await Promise.all([
    json<Meta>("/api/meta"),
    json<GraphData>("/api/graph"),
    json<{ mint: string; usd: number; symbol: string }[]>("/api/positions"),
  ]);
  return {
    mode: "live",
    meta,
    graph,
    positions,
    levels: LIVE_LEVELS,
    scenario: (sol_pct, lp_flight) =>
      json<Scenario>("/api/scenario", { sol_pct, lp_flight }),
    portfolio: (sol_pct, lp_flight) =>
      json<Portfolio>("/api/portfolio", { sol_pct, lp_flight, positions: [] }),
    ladder: () => json<LadderPoint[]>("/api/sweep"),
    trapdoor: () => json<Trapdoor>("/api/trapdoor"),
  };
}

declare global {
  interface Window {
    /** A bundle inlined into the page, for a single-file export that needs no
     *  server at all. `cascade export-web --inline` writes one. */
    __CASCADE_BUNDLE__?: Bundle;
  }
}

async function bundleSource(): Promise<Source> {
  const b =
    window.__CASCADE_BUNDLE__ ??
    (await json<Bundle>(`${import.meta.env.BASE_URL}data/bundle.json`));
  const pick = (want: number) => snap(b.levels, want);
  return {
    mode: "bundle",
    meta: b.meta,
    graph: b.graph,
    positions: b.positions,
    levels: b.levels,
    async scenario(want) {
      const s = b.scenarios[key(pick(want))];
      if (!s) throw new Error(`no exported scenario near ${want}%`);
      return s;
    },
    async portfolio(want) {
      const p = b.portfolios[key(pick(want))];
      if (!p) throw new Error(`no exported portfolio near ${want}%`);
      return p;
    },
    async ladder() {
      return b.levels
        .map((lvl) => {
          const p = b.portfolios[key(lvl)];
          return p
            ? {
                sol_pct: lvl,
                portfolio_loss_pct: p.loss_pct,
                effective_bets: p.effective_bets,
              }
            : null;
        })
        .filter((x): x is LadderPoint => x !== null)
        .sort((a, c) => a.sol_pct - c.sol_pct);
    },
    async trapdoor() {
      return b.trapdoor ?? null;
    },
  };
}

/** Try the live engine; fall back to the exported bundle. */
export async function openSource(): Promise<Source> {
  if (window.__CASCADE_BUNDLE__) return bundleSource();
  try {
    const probe = await fetch("/api/meta", { signal: AbortSignal.timeout(2500) });
    if (probe.ok) return await liveSource();
  } catch {
    /* no engine on this origin — static hosting */
  }
  return bundleSource();
}

export { snap };
