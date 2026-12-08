import { useMemo, useState } from "react";
import type { LadderPoint } from "../lib/api";
import type { Ramps } from "../lib/color";

interface Props {
  points: LadderPoint[];
  current: number;
  ramps: Ramps;
}

const W = 380;
const H = 150;
const PAD = { l: 34, r: 14, t: 10, b: 24 };

/**
 * Portfolio loss against the size of the SOL shock.
 *
 * One series, so no legend box — the title names it. The point of the chart is
 * that the line is not straight: if contagion were linear, doubling the shock
 * would double the loss, and the curve would sit on the dashed reference. Where
 * it bends away is where stablecoin floors break and the graph gets worse at
 * absorbing exactly when it is asked to absorb more.
 */
export default function LadderChart({ points, current, ramps }: Props) {
  const [hover, setHover] = useState<LadderPoint | null>(null);

  const { path, linear, xOf, yOf, maxX, maxY } = useMemo(() => {
    const xs = points.map((p) => Math.abs(p.sol_pct));
    const ys = points.map((p) => Math.abs(p.portfolio_loss_pct));
    const maxX = Math.max(1, ...xs);
    const maxY = Math.max(1, ...ys);
    const xOf = (v: number) => PAD.l + (Math.abs(v) / maxX) * (W - PAD.l - PAD.r);
    const yOf = (v: number) => H - PAD.b - (Math.abs(v) / maxY) * (H - PAD.t - PAD.b);
    const path = points
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p.sol_pct)} ${yOf(p.portfolio_loss_pct)}`)
      .join(" ");
    // Reference: loss proportional to shock, anchored on the smallest level.
    const first = points[0];
    const slope = first ? Math.abs(first.portfolio_loss_pct) / Math.abs(first.sol_pct) : 0;
    const linear = `M ${xOf(0)} ${yOf(0)} L ${xOf(maxX)} ${yOf(slope * maxX)}`;
    return { path, linear, xOf, yOf, maxX, maxY };
  }, [points]);

  if (points.length < 2) return null;
  const now =
    points.reduce(
      (best, p) =>
        Math.abs(p.sol_pct - current) < Math.abs(best.sol_pct - current) ? p : best,
      points[0]!,
    ) ?? points[0]!;
  const shown = hover ?? now;

  return (
    <section className="panel" aria-labelledby="ladder-title">
      <header className="panel-head">
        <h2 id="ladder-title">Portfolio loss vs shock size</h2>
        <span className="panel-sub">
          {shown.sol_pct.toFixed(1)}% → {shown.portfolio_loss_pct.toFixed(1)}%
        </span>
      </header>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart"
        role="img"
        aria-label="Portfolio loss against SOL shock size, with a straight-line reference"
        onMouseLeave={() => setHover(null)}
      >
        <g stroke={ramps.grid} strokeWidth={1}>
          {[0, 0.5, 1].map((f) => (
            <line
              key={f}
              x1={PAD.l}
              x2={W - PAD.r}
              y1={yOf(maxY * f)}
              y2={yOf(maxY * f)}
            />
          ))}
        </g>
        <line
          x1={PAD.l}
          x2={W - PAD.r}
          y1={H - PAD.b}
          y2={H - PAD.b}
          stroke={ramps.axis}
          strokeWidth={1}
        />

        <path d={linear} fill="none" stroke={ramps.axis} strokeWidth={1.5} opacity={0.6} />
        <path
          d={path}
          fill="none"
          stroke={ramps.sequential[8]}
          strokeWidth={2}
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        <circle
          cx={xOf(shown.sol_pct)}
          cy={yOf(shown.portfolio_loss_pct)}
          r={4.5}
          fill={ramps.sequential[8]}
          stroke={ramps.surface}
          strokeWidth={2}
        />

        {/* Hit areas wider than the marks. */}
        {points.map((p) => (
          <rect
            key={p.sol_pct}
            x={xOf(p.sol_pct) - 11}
            y={PAD.t}
            width={22}
            height={H - PAD.t - PAD.b}
            fill="transparent"
            onMouseEnter={() => setHover(p)}
          />
        ))}

        <g fill={ramps.inkDim} fontSize={9} className="ticks">
          <text x={PAD.l} y={H - 8}>0%</text>
          <text x={W - PAD.r} y={H - 8} textAnchor="end">−{maxX.toFixed(0)}%</text>
          <text x={PAD.l - 5} y={yOf(maxY) + 3} textAnchor="end">
            {maxY.toFixed(0)}%
          </text>
          <text x={PAD.l - 5} y={H - PAD.b + 3} textAnchor="end">0</text>
        </g>
        <text
          x={xOf(maxX)}
          y={yOf(points.at(-1)!.portfolio_loss_pct) - 8}
          textAnchor="end"
          fill={ramps.ink}
          fontSize={10}
          fontWeight={600}
        >
          actual
        </text>
      </svg>
      <p className="chart-note">
        The straight line is what a linear model predicts. Where the curve pulls away,
        stablecoin floors have broken and the graph absorbs less exactly as it is
        asked to absorb more.
      </p>
    </section>
  );
}
