/**
 * Turning a solved cascade into something that can be watched.
 *
 * The engine already decomposes the answer by hop — `per_hop[0]` is the imposed
 * shock, `[1]` is what arrives through a pool shared with a shocked token, and
 * `[2…]` is contagion proper. That decomposition is the Neumann expansion of
 * (I − W)⁻¹, so playing it back in order is not a decorative sweep over the
 * graph: it is the solution being assembled, one order of transmission at a
 * time. The totals the viewer reads at the end of the animation are the same
 * numbers the solver converged to.
 */

import type { GraphData, Scenario } from "./types";

export interface Frames {
  maxHop: number;
  /** `cumulative[hop][nodeIndex]` — percentage points received through `hop`. */
  cumulative: Float64Array[];
  /** Final non-linear move per node index, in percent. */
  final: Float64Array;
  /** First hop at which each node receives anything; -1 if never. */
  arrival: Int16Array;
  /** Edge ids that carry the wavefront at each hop. */
  wavefront: number[][];
  /** Edge id → the hop it transmits at. Looked up every animation frame, so
   *  it is a map rather than a scan over `wavefront`. */
  edgeHop: Map<number, number>;
  /** Largest absolute move on screen, for the colour domain. */
  domain: number;
  byId: Map<number, number>;
  /**
   * Playhead targets: every hop's cumulative total, then the converged answer.
   * The extra final step is the non-linear settle — the hop sum is the *linear*
   * total, and the gap between it and the solved answer is the part only a
   * non-linear model finds, so the animation shows it landing rather than
   * implying the hops were the whole story.
   */
  targets: Float64Array[];
  /** Length of the playhead, in steps. */
  span: number;
}

export function buildFrames(graph: GraphData, scenario: Scenario): Frames {
  const n = graph.nodes.length;
  const byId = new Map(graph.nodes.map((node, i) => [node.id, i]));
  const maxHop = Math.max(1, scenario.max_hop);

  const arrival = new Int16Array(n).fill(-1);
  const final = new Float64Array(n);
  const hopPct: Float64Array[] = Array.from(
    { length: maxHop },
    () => new Float64Array(n),
  );

  for (const d of scenario.nodes) {
    const i = byId.get(d.id);
    if (i === undefined) continue;
    arrival[i] = d.arrival;
    final[i] = d.pct;
    for (let h = 0; h < maxHop; h++) hopPct[h]![i] = d.hops[h] ?? 0;
  }

  // Cumulative through each hop. The last frame is the linear total, which is
  // not quite the non-linear answer — the gap is exactly the damage only the
  // non-linear model finds, so the animation ends on a final settle step
  // toward `final` rather than pretending the hop sum is the answer.
  const cumulative: Float64Array[] = [];
  const running = new Float64Array(n);
  for (let h = 0; h < maxHop; h++) {
    for (let i = 0; i < n; i++) running[i] += hopPct[h]![i]!;
    cumulative.push(Float64Array.from(running));
  }

  // The wavefront at hop h: pools joining a token that already has the shock
  // to one receiving it now.
  const wavefront: number[][] = Array.from({ length: maxHop }, () => []);
  for (const e of graph.edges) {
    const a = byId.get(e.source);
    const b = byId.get(e.target);
    if (a === undefined || b === undefined) continue;
    const av = arrival[a]!;
    const bv = arrival[b]!;
    if (av < 0 || bv < 0) continue;
    const lo = Math.min(av, bv);
    const hi = Math.max(av, bv);
    if (hi === lo + 1 && hi < maxHop) wavefront[hi]!.push(e.id);
  }

  let domain = 0;
  for (let i = 0; i < n; i++) domain = Math.max(domain, Math.abs(final[i]!));

  const edgeHop = new Map<number, number>();
  wavefront.forEach((ids, hop) => ids.forEach((id) => edgeHop.set(id, hop)));

  const targets = [...cumulative, final];
  return {
    maxHop,
    cumulative,
    final,
    arrival,
    wavefront,
    edgeHop,
    domain,
    byId,
    targets,
    span: targets.length,
  };
}

/**
 * Interpolate the node values at a continuous playhead.
 *
 * `t` runs 0 → `span`. Reaching integer `h` means hop `h − 1` has fully
 * landed; the last step is the non-linear settle.
 */
export function valuesAt(frames: Frames, t: number, out: Float64Array): void {
  const { targets, span } = frames;
  const n = out.length;
  if (t <= 0) {
    out.fill(0);
    return;
  }
  if (t >= span) {
    out.set(targets[span - 1]!);
    return;
  }
  const i = Math.floor(t);
  const f = t - i;
  const prev = i === 0 ? null : targets[i - 1]!;
  const next = targets[i]!;
  for (let k = 0; k < n; k++) {
    const a = prev ? prev[k]! : 0;
    out[k] = a + (next[k]! - a) * f;
  }
}
