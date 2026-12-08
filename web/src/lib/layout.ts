/**
 * Graph layout.
 *
 * The honest picture of this graph is not a hop diagram. 136 of the fixture's
 * 138 tokens sit exactly one pool from SOL, so laying nodes out on BFS rings
 * draws one fat circle and says nothing. What the graph is actually *about* is
 * how much of a SOL move each token inherits — so that becomes the radius:
 *
 *   beta = 1  →  dead centre, on top of SOL: "SOL with extra steps"
 *   beta = 0  →  the rim: genuinely independent
 *
 * Radius carries dependence; the force simulation is then only allowed to
 * choose *angle*, which it spends pulling pool-linked tokens together. So
 * clusters on the rim are real communities, and distance from the middle is a
 * number the reader can look up in the table.
 */

import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceRadial,
  forceSimulation,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from "d3-force";
import type { GraphData } from "./types";

export interface Placed extends SimulationNodeDatum {
  id: number;
  r: number;
  targetRadius: number;
  x: number;
  y: number;
}

export interface RingTick {
  /** Pixel radius of the ring. */
  r: number;
  /** The SOL beta a node sitting on this ring actually has. */
  beta: number;
}

export interface Layout {
  nodes: Placed[];
  byId: Map<number, Placed>;
  width: number;
  height: number;
  maxRadius: number;
  ringTicks: RingTick[];
}

interface Link extends SimulationLinkDatum<Placed> {
  source: number;
  target: number;
  strength: number;
}

/** Mark radius from TVL: area-proportional, so a 10× pool is not a 10× blob. */
export function nodeRadius(tvl: number, role: string): number {
  const base = 3.2 + 9.5 * Math.sqrt(Math.min(1, Math.log10(1 + tvl) / 9));
  return role === "hub" ? base * 1.55 : base;
}

export function computeLayout(graph: GraphData, width: number, height: number): Layout {
  const maxRadius = Math.min(width, height) / 2 - 46;

  // Radius is assigned by *rank* in beta, not by beta itself.
  //
  // Mapping beta linearly to radius looks principled and draws a useless
  // picture: on a hub-and-spoke graph almost every token has a beta near 1, so
  // a linear map stacks 130 nodes on one ring and leaves the rest of the
  // canvas empty. Rank spends the canvas where the data actually is, and
  // because the ordering is identical the ranking still says exactly what beta
  // said — "closer to the middle is more SOL" — with the rings labelled by the
  // beta they fall on, so the reader can still convert distance into a number.
  const order = graph.nodes
    .map((n) => ({ id: n.id, beta: Math.min(1, Math.max(0, Math.abs(n.sol_beta))) }))
    .sort((a, b) => b.beta - a.beta);
  const rankOf = new Map(order.map((o, i) => [o.id, i]));
  const last = Math.max(1, order.length - 1);
  // sqrt spreads rank by area rather than by radius, so the outer rings — which
  // enclose far more space — do not look sparse next to a dense middle.
  const radiusForRank = (rank: number) =>
    maxRadius * (0.1 + 0.9 * Math.sqrt(rank / last));

  const nodes: Placed[] = graph.nodes.map((n) => {
    const targetRadius =
      n.role === "hub" ? 0 : radiusForRank(rankOf.get(n.id) ?? last);
    // Seed on the target ring at a stable angle (golden-angle stride), so the
    // layout is deterministic: the same graph always draws the same picture.
    const angle = (n.id * 2.399963) % (Math.PI * 2);
    return {
      id: n.id,
      r: nodeRadius(n.tvl, n.role),
      targetRadius,
      x: width / 2 + Math.cos(angle) * (targetRadius || 1),
      y: height / 2 + Math.sin(angle) * (targetRadius || 1),
    };
  });
  const byId = new Map(nodes.map((n) => [n.id, n]));

  // Ring ticks: what beta does a node at this radius have? Inverting the rank
  // map keeps the axis honest — the rings are a real scale, read off the data.
  // Invert the rank map analytically: r = maxRadius·(0.1 + 0.9·√(rank/last)).
  const rankAtRadius = (r: number) => {
    const f = Math.min(1, Math.max(0, (r / maxRadius - 0.1) / 0.9));
    return Math.min(last, Math.max(0, Math.round(f * f * last)));
  };
  // Three rings, and only where they say something new: on a hub-and-spoke
  // graph the inner rings all land on beta 1.00, and drawing two labels that
  // read the same invites the reader to look for a difference that is not
  // there.
  const seen = new Set<string>();
  const ringTicks: RingTick[] = [];
  for (const f of [0.4, 0.7, 1]) {
    const r = maxRadius * f;
    const beta = order[rankAtRadius(r)]!.beta;
    const key = beta.toFixed(2);
    if (seen.has(key)) continue;
    seen.add(key);
    ringTicks.push({ r, beta });
  }

  // Link strength from arbitrage depth: a deep pool is a tight tie. Depth
  // spans several orders of magnitude, so pull on its logarithm.
  const depths = graph.edges.map((e) => Math.log10(1 + Math.max(0, e.depth_usd)));
  const dMax = Math.max(1e-9, ...depths);
  // Links are kept deliberately weak. Radius is the encoding, and a link force
  // strong enough to cluster neighbours is also strong enough to drag them off
  // their ring — at which point distance from the centre stops meaning beta.
  // Links get only the angular slack the radial force leaves them.
  const links: Link[] = graph.edges.map((e, i) => ({
    source: e.source,
    target: e.target,
    strength: 0.004 + 0.045 * (depths[i]! / dMax),
  }));

  const sim = forceSimulation<Placed>(nodes)
    .force(
      "link",
      forceLink<Placed, Link>(links)
        .id((d) => d.id)
        .distance(42)
        .strength((l) => l.strength),
    )
    // Repulsion spreads nodes around their ring instead of letting them pile
    // into one arc; capped by distance so it does not inflate the whole cloud.
    .force("charge", forceManyBody<Placed>().strength(-58).distanceMax(170))
    // Radial is the dominant force: it is the encoding, not a suggestion.
    .force(
      "radial",
      forceRadial<Placed>((d) => d.targetRadius, width / 2, height / 2).strength(0.98),
    )
    .force("collide", forceCollide<Placed>((d) => d.r + 2.5).strength(0.9))
    .stop();

  // Run to a settled state up front, then render static. A graph that keeps
  // drifting cannot be read, and the cascade animation needs the frame budget.
  sim.alpha(1).alphaMin(0.001).alphaDecay(0.0228);
  for (let i = 0; i < 520; i++) sim.tick();

  // Re-centre on the hub: the force simulation drifts the whole cloud a little,
  // and a dependence scale whose origin is not under SOL is simply wrong.
  const hub = nodes.find((n) => n.targetRadius === 0);
  if (hub) {
    const dx = width / 2 - hub.x;
    const dy = height / 2 - hub.y;
    for (const n of nodes) {
      n.x += dx;
      n.y += dy;
    }
  }
  for (const n of nodes) {
    n.x = Math.max(n.r + 4, Math.min(width - n.r - 4, n.x));
    n.y = Math.max(n.r + 4, Math.min(height - n.r - 4, n.y));
  }
  return { nodes, byId, width, height, maxRadius, ringTicks };
}
