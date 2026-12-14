import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { buildFrames, valuesAt } from "../lib/cascadeFrames";
import { impactScale, sequentialBeta, type Ramps } from "../lib/color";
import { computeLayout, nodeRadius } from "../lib/layout";
import type { GraphData, GraphNode, Scenario } from "../lib/types";

export type ColorBy = "impact" | "exposure";

interface Props {
  graph: GraphData;
  scenario: Scenario | null;
  ramps: Ramps;
  colorBy: ColorBy;
  /** Playhead, 0 → frames.span. Null means "show the settled answer". */
  playhead: number | null;
  selected: number | null;
  highlight: Set<number>;
  onSelect(id: number | null): void;
  onHover(node: GraphNode | null): void;
}

const UI_FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const SYMBOL_FONT = `600 10.5px ${UI_FONT}`;
const PCT_FONT = `10.5px ${UI_FONT}`;
const RING_FONT = `9.5px ${UI_FONT}`;

/** Halo allowance: .node-label paints a 3px stroke under the glyphs, so its
 *  footprint is wider than its text on every side. */
const HALO = 3;

interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** Text width in CSS pixels, measured with the font the label actually uses.
 *  The canvas is created once and never attached to the document. */
const measure = (() => {
  let ctx: CanvasRenderingContext2D | null | undefined;
  const cache = new Map<string, number>();
  return (text: string, font: string): number => {
    const key = `${font}|${text}`;
    const hit = cache.get(key);
    if (hit !== undefined) return hit;
    if (ctx === undefined) ctx = document.createElement("canvas").getContext("2d");
    // Without a 2d context (very old or headless environments) fall back to a
    // deliberately generous estimate: too wide only costs a label.
    const w = ctx ? ((ctx.font = font), ctx.measureText(text).width) : text.length * 7;
    cache.set(key, w);
    return w;
  };
})();

/** The rectangle a centre-anchored label occupies, halo included. */
/** Breathing room on top of the halo. Labels that merely fail to overlap still
 *  read as a stack when they share a column, which is exactly what happens
 *  above the hub: it is the densest part of the picture and the part the eye
 *  goes to first. Demanding a real gap drops the third name instead. */
const GUTTER = 5;

const boxAt = (cx: number, baseline: number, w: number, fontPx: number): Box => ({
  x1: cx - w / 2 - HALO,
  y1: baseline - fontPx - HALO - GUTTER,
  x2: cx + w / 2 + HALO,
  y2: baseline + fontPx * 0.25 + HALO + GUTTER,
});

const overlaps = (a: Box, b: Box): boolean =>
  !(a.x2 < b.x1 || a.x1 > b.x2 || a.y2 < b.y1 || a.y1 > b.y2);

/** Mark shape by structural role. Hue is spent on the data, so shape carries
 *  whether a node is the hub, a dollar anchor, a SOL wrapper, or a plain token. */
function shapeFor(role: string, r: number): string {
  if (role === "anchor") {
    const s = r * 1.72;
    const k = Math.min(3.2, s * 0.22);
    return `M ${-s / 2 + k} ${-s / 2} h ${s - 2 * k} a ${k} ${k} 0 0 1 ${k} ${k}
            v ${s - 2 * k} a ${k} ${k} 0 0 1 ${-k} ${k} h ${-(s - 2 * k)}
            a ${k} ${k} 0 0 1 ${-k} ${-k} v ${-(s - 2 * k)} a ${k} ${k} 0 0 1 ${k} ${-k} Z`;
  }
  if (role === "wrapper") {
    const s = r * 1.36;
    return `M 0 ${-s} L ${s} 0 L 0 ${s} L ${-s} 0 Z`;
  }
  const s = r;
  return `M ${-s} 0 a ${s} ${s} 0 1 0 ${2 * s} 0 a ${s} ${s} 0 1 0 ${-2 * s} 0 Z`;
}

const fmtUsd = (v: number) =>
  v >= 1e9
    ? `$${(v / 1e9).toFixed(2)}B`
    : v >= 1e6
      ? `$${(v / 1e6).toFixed(1)}M`
      : v >= 1e3
        ? `$${(v / 1e3).toFixed(0)}k`
        : `$${v.toFixed(0)}`;

export default function GraphView({
  graph,
  scenario,
  ramps,
  colorBy,
  playhead,
  selected,
  highlight,
  onSelect,
  onHover,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 920, h: 680 });

  useLayoutEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const box = entry!.contentRect;
      setSize({ w: Math.max(420, box.width), h: Math.max(380, box.height) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const layout = useMemo(
    () => computeLayout(graph, size.w, size.h),
    [graph, size.w, size.h],
  );
  const frames = useMemo(
    () => (scenario ? buildFrames(graph, scenario) : null),
    [graph, scenario],
  );

  // Edge geometry, and the drain/snap state the scenario leaves behind.
  const edges = useMemo(() => {
    const dMax = Math.max(
      1e-9,
      ...graph.edges.map((e) => Math.log10(1 + Math.max(0, e.depth_usd))),
    );
    const edgeDelta = new Map(scenario?.edges.map((e) => [e.id, e]) ?? []);
    const arrivalOf = new Map(scenario?.nodes.map((n) => [n.id, n.arrival]) ?? []);
    return graph.edges.map((e) => {
      const a = layout.byId.get(e.source);
      const b = layout.byId.get(e.target);
      const d = edgeDelta.get(e.id);
      // Travel runs from whichever end is shocked first.
      const sourceFirst =
        (arrivalOf.get(e.source) ?? 99) <= (arrivalOf.get(e.target) ?? 99);
      const from = sourceFirst ? a : b;
      const to = sourceFirst ? b : a;
      return {
        e,
        x1: a?.x ?? 0,
        y1: a?.y ?? 0,
        x2: b?.x ?? 0,
        y2: b?.y ?? 0,
        fromX: from?.x ?? 0,
        fromY: from?.y ?? 0,
        toX: to?.x ?? 0,
        toY: to?.y ?? 0,
        // Width carries arbitrage depth — the one quantity contagion
        // actually depends on. Logarithmic, because depth on identical TVL
        // spans two orders of magnitude across DEX families.
        width: 0.5 + 2.6 * (Math.log10(1 + Math.max(0, e.depth_usd)) / dMax),
        scale: d?.scale ?? 1,
        exhausted: d?.exhausted ?? false,
      };
    });
  }, [graph, layout, scenario]);

  const nodeRefs = useRef<(SVGPathElement | null)[]>([]);
  const edgeRefs = useRef<(SVGLineElement | null)[]>([]);
  const dotRefs = useRef<(SVGCircleElement | null)[]>([]);
  const ringRef = useRef<SVGCircleElement | null>(null);

  const values = useMemo(
    () => new Float64Array(graph.nodes.length),
    [graph.nodes.length],
  );

  // Paint pass. Runs on every animation frame, so it writes attributes
  // straight to the DOM rather than going through React — 400 marks through
  // reconciliation will not hold 60fps, and the layout is static anyway.
  useEffect(() => {
    const impact = impactScale(ramps, frames?.domain ?? 1);
    const exposure = sequentialBeta(ramps);
    const t = playhead ?? (frames ? frames.span : 0);

    if (frames) valuesAt(frames, t, values);
    else values.fill(0);

    graph.nodes.forEach((node, i) => {
      const el = nodeRefs.current[i];
      if (!el) return;
      const fill =
        colorBy === "exposure"
          ? exposure(Math.abs(node.sol_beta))
          : impact(values[i] ?? 0);
      el.setAttribute("fill", fill);
      const dim = highlight.size > 0 && !highlight.has(node.id);
      el.setAttribute("opacity", dim ? "0.22" : "1");
    });

    edges.forEach((edge, i) => {
      const el = edgeRefs.current[i];
      if (el) {
        // Surviving depth: a drained pool thins, so the picture of the graph
        // after the shock is a thinner graph.
        el.setAttribute("stroke-width", String(edge.width * (0.35 + 0.65 * edge.scale)));
        el.setAttribute(
          "stroke",
          edge.exhausted && playhead === null ? ramps.status.critical : ramps.axis,
        );
        el.setAttribute(
          "stroke-opacity",
          edge.exhausted && playhead === null ? "0.75" : "0.42",
        );
      }
      // The wavefront is a dot travelling the pool, from the token that
      // already has the shock to the one receiving it. Lighting whole edges
      // instead turns a 136-way fan-out into a green starburst that says
      // nothing; a moving dot still reads as direction at that fan-out.
      const dot = dotRefs.current[i];
      if (dot) {
        let on = 0;
        let f = 0;
        if (frames && playhead !== null) {
          const hop = frames.edgeHop.get(edge.e.id);
          if (hop !== undefined) {
            const age = t - (hop - 1);
            if (age >= 0 && age < 1) {
              on = Math.sin(Math.PI * age) ** 0.6;
              f = age;
            }
          }
        }
        dot.setAttribute("opacity", String(on * 0.95));
        if (on > 0) {
          dot.setAttribute("r", String(1.6 + 1.4 * on));
          dot.setAttribute("cx", String(edge.fromX + (edge.toX - edge.fromX) * f));
          dot.setAttribute("cy", String(edge.fromY + (edge.toY - edge.fromY) * f));
        }
      }
    });

    if (ringRef.current) {
      const live = playhead !== null && frames;
      ringRef.current.setAttribute("opacity", live ? "0.5" : "0");
      if (live) {
        const frac = Math.min(1, t / frames.span);
        ringRef.current.setAttribute("r", String(14 + frac * layout.maxRadius));
        ringRef.current.setAttribute("opacity", String(0.5 * (1 - frac)));
      }
    }
  }, [graph, edges, frames, ramps, colorBy, playhead, highlight, values, layout]);

  const pctOf = useMemo(() => {
    const m = new Map<number, number>();
    scenario?.nodes.forEach((d) => m.set(d.id, d.pct));
    return m;
  }, [scenario]);

  // Direct labels, selectively and without collisions.
  //
  // Two rules. First, only name marks worth naming: the hub, the dollar
  // anchors, whatever the viewer has selected or is stressing, and the worst
  // movers — a number beside every node is chaos and goes unread. Second,
  // place them greedily in priority order and drop any that would overlap a
  // label already placed. A clipped or stacked label is worse than no label,
  // and the tooltip and table still carry every value.
  //
  // The widths are measured, not estimated. A per-character guess was close
  // enough at 138 tokens and wrong at 410: it under-read bold symbols and
  // ignored the 3px halo stroke, so boxes that cleared each other by a pixel
  // rendered as a stack. measureText with the same font is exact, and the
  // ring labels are seeded into the occupied set so a node never lands on
  // "β 0.00 · independent of SOL" either.
  const labelled = useMemo(() => {
    const byId = new Map(graph.nodes.map((n) => [n.id, n]));
    const ranked: { node: GraphNode; rank: number }[] = [];
    const push = (n: GraphNode | undefined, rank: number) => {
      if (n && !ranked.some((r) => r.node.id === n.id)) ranked.push({ node: n, rank });
    };

    if (selected !== null) push(byId.get(selected), 0);
    for (const id of highlight) push(byId.get(id), 1);
    for (const n of graph.nodes) if (n.role === "hub") push(n, 2);
    if (scenario) {
      [...scenario.nodes]
        .sort((a, b) => a.pct - b.pct)
        .slice(0, 8)
        .forEach((d, i) => push(byId.get(d.id), 3 + i * 0.01));
    }
    for (const n of graph.nodes) if (n.role === "anchor") push(n, 20);
    ranked.sort((a, b) => a.rank - b.rank);

    const placed: Box[] = [];
    // The ring ticks are drawn first and are not negotiable, so they claim
    // their space before any node label asks for it.
    layout.ringTicks.forEach((tick, i) => {
      const text =
        i === layout.ringTicks.length - 1
          ? `β ${tick.beta.toFixed(2)} · independent of SOL`
          : `β ${tick.beta.toFixed(2)}`;
      const w = measure(text, RING_FONT);
      const cy = size.h / 2 - tick.r - 4;
      placed.push(boxAt(size.w / 2, cy, w, 9.5));
    });

    const out: GraphNode[] = [];
    for (const { node } of ranked) {
      const p = layout.byId.get(node.id);
      if (!p) continue;
      const r = nodeRadius(node.tvl, node.role);
      const pct = scenario ? pctOf.get(node.id) : undefined;
      const w =
        measure(node.symbol, SYMBOL_FONT) +
        (pct !== undefined && colorBy === "impact"
          ? measure(` ${pct.toFixed(1)}%`, PCT_FONT)
          : 0);
      const box = boxAt(p.x, p.y - r - 7, w, 10.5);
      if (placed.some((b) => overlaps(box, b))) continue;
      placed.push(box);
      out.push(node);
      if (out.length >= 14) break;
    }
    return out;
  }, [graph, scenario, highlight, selected, layout, size, colorBy, pctOf]);

  return (
    <div className="graph-wrap" ref={wrapRef}>
      <svg
        className="graph"
        width={size.w}
        height={size.h}
        role="img"
        aria-label={`Contagion graph: ${graph.nodes.length} tokens, ${graph.edges.length} pools. Distance from the centre is independence from SOL.`}
        onClick={(ev) => {
          if (ev.target === ev.currentTarget) onSelect(null);
        }}
      >
        {/* Dependence rings. Recessive hairlines, one shade off the surface,
            solid — a dashed grid reads as "threshold" when it is just a grid. */}
        <g className="rings" fill="none" stroke={ramps.grid}>
          {layout.ringTicks.map((tick) => (
            <circle
              key={tick.r}
              cx={size.w / 2}
              cy={size.h / 2}
              r={tick.r}
              strokeWidth={1}
            />
          ))}
        </g>

        <circle
          ref={ringRef}
          cx={size.w / 2}
          cy={size.h / 2}
          r={14}
          fill="none"
          stroke={ramps.gecko}
          strokeWidth={1.5}
          opacity={0}
        />

        <g className="edges" strokeLinecap="round">
          {edges.map((edge, i) => (
            <line
              key={edge.e.id}
              ref={(el) => {
                edgeRefs.current[i] = el;
              }}
              x1={edge.x1}
              y1={edge.y1}
              x2={edge.x2}
              y2={edge.y2}
              stroke={ramps.axis}
              strokeWidth={edge.width}
              strokeOpacity={0.42}
            />
          ))}
        </g>
        <g className="pulses" pointerEvents="none">
          {edges.map((edge, i) => (
            <circle
              key={edge.e.id}
              ref={(el) => {
                dotRefs.current[i] = el;
              }}
              cx={edge.fromX}
              cy={edge.fromY}
              r={2}
              fill={ramps.gecko}
              opacity={0}
            />
          ))}
        </g>

        <g className="nodes">
          {graph.nodes.map((node, i) => {
            const p = layout.byId.get(node.id);
            const r = nodeRadius(node.tvl, node.role);
            const isSel = selected === node.id;
            return (
              <g key={node.id} transform={`translate(${p?.x ?? 0},${p?.y ?? 0})`}>
                {node.role === "hub" && (
                  <circle
                    r={r + 6}
                    fill="none"
                    stroke={ramps.gecko}
                    strokeWidth={1.5}
                    opacity={0.8}
                  />
                )}
                <path
                  ref={(el) => {
                    nodeRefs.current[i] = el;
                  }}
                  d={shapeFor(node.role, r)}
                  /* A 2px surface ring separates overlapping marks — a border
                     drawn around every mark would read as chrome. */
                  stroke={ramps.surface}
                  strokeWidth={2}
                />
                {isSel && (
                  <path
                    d={shapeFor(node.role, r + 4)}
                    fill="none"
                    stroke={ramps.ink}
                    strokeWidth={1.5}
                  />
                )}
                {/* Hit target: at least 24px across, so an 8px mark does not
                    demand a dead-centre landing. */}
                <circle
                  r={Math.max(r + 4, 12)}
                  fill="transparent"
                  className="hit"
                  tabIndex={0}
                  role="button"
                  aria-label={`${node.symbol}: SOL beta ${node.sol_beta.toFixed(2)}, ${node.degree} pools, ${fmtUsd(node.tvl)} liquidity`}
                  onMouseEnter={() => onHover(node)}
                  onMouseLeave={() => onHover(null)}
                  onFocus={() => onHover(node)}
                  onBlur={() => onHover(null)}
                  onClick={() => onSelect(isSel ? null : node.id)}
                  onKeyDown={(ev) => {
                    if (ev.key === "Enter" || ev.key === " ") {
                      ev.preventDefault();
                      onSelect(isSel ? null : node.id);
                    }
                  }}
                />
              </g>
            );
          })}
        </g>

        {/* Ring labels print the beta a node on that ring actually has, so
            distance from the middle converts back into a number. Painted
            after the marks, with the same halo the node labels use: drawn
            underneath, 410 nodes bury them. */}
        <g className="ring-labels" fill={ramps.inkDim} fontSize={9.5}>
          {layout.ringTicks.map((tick, i) => (
            <text
              key={tick.r}
              x={size.w / 2}
              y={size.h / 2 - tick.r - 4}
              textAnchor="middle"
            >
              {i === layout.ringTicks.length - 1
                ? `β ${tick.beta.toFixed(2)} · independent of SOL`
                : `β ${tick.beta.toFixed(2)}`}
            </text>
          ))}
        </g>
        <g className="labels" pointerEvents="none">
          {labelled.map((node) => {
            const p = layout.byId.get(node.id);
            if (!p) return null;
            const r = nodeRadius(node.tvl, node.role);
            const pct = pctOf.get(node.id);
            return (
              <text
                key={node.id}
                x={p.x}
                y={p.y - r - 7}
                textAnchor="middle"
                className="node-label"
              >
                <tspan fill={ramps.ink} fontWeight={600}>
                  {node.symbol}
                </tspan>
                {pct !== undefined && colorBy === "impact" && (
                  <tspan fill={ramps.inkDim}> {pct.toFixed(1)}%</tspan>
                )}
              </text>
            );
          })}
        </g>
      </svg>
    </div>
  );
}
