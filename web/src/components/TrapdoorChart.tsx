import { useMemo, useState } from "react";
import type { Trapdoor } from "../lib/api";
import type { Ramps } from "../lib/color";

interface Props {
  trapdoor: Trapdoor | null;
  current: number;
  ramps: Ramps;
}

const W = 380;
const H = 168;
const PAD = { l: 36, r: 16, t: 14, b: 26 };

/**
 * The trapdoor: what a linear model misses.
 *
 * This is an *emphasis* chart, not a two-colour comparison. One line is the
 * point — the solved, non-linear answer — and the other is context, the same
 * engine's own linear baseline. So the solved line takes the accent and the
 * baseline recedes into the de-emphasis grey, which is the honest hierarchy:
 * the reader should be looking at the gap, not comparing two equal claims.
 *
 * Both series come from the solver (`delta_pct` and `linear_delta_pct`), so the
 * reference is the model's own small-shock behaviour rather than a line drawn
 * to make a point.
 */
export default function TrapdoorChart({ trapdoor, current, ramps }: Props) {
  const [hover, setHover] = useState<number | null>(null);

  const geom = useMemo(() => {
    const pts = trapdoor?.points ?? [];
    if (pts.length < 2) return null;
    const maxX = Math.max(...pts.map((p) => Math.abs(p.sol_pct)));
    const maxY = Math.max(
      ...pts.map((p) => Math.max(Math.abs(p.pct), Math.abs(p.linear_pct))),
    );
    const xOf = (v: number) => PAD.l + (Math.abs(v) / maxX) * (W - PAD.l - PAD.r);
    const yOf = (v: number) =>
      H - PAD.b - (Math.abs(v) / Math.max(1, maxY)) * (H - PAD.t - PAD.b);
    const line = (key: "pct" | "linear_pct") =>
      pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p.sol_pct)} ${yOf(p[key])}`).join(" ");
    // The band between the two lines: down the solved line, back up the
    // baseline. Built from the points rather than by splicing path strings.
    const band =
      pts.map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(p.sol_pct)} ${yOf(p.pct)}`).join(" ") +
      " " +
      [...pts]
        .reverse()
        .map((p) => `L ${xOf(p.sol_pct)} ${yOf(p.linear_pct)}`)
        .join(" ") +
      " Z";
    return { pts, maxX, maxY, xOf, yOf, actual: line("pct"), linear: line("linear_pct"), band };
  }, [trapdoor]);

  if (!trapdoor || !geom) return null;
  const { pts, maxX, maxY, xOf, yOf } = geom;

  const nearest =
    hover !== null
      ? pts[hover]!
      : pts.reduce(
          (best, p) =>
            Math.abs(p.sol_pct - current) < Math.abs(best.sol_pct - current) ? p : best,
          pts[0]!,
        );
  const last = pts.at(-1)!;
  const factor = Math.abs(last.pct) / Math.max(1e-6, Math.abs(last.linear_pct));

  return (
    <section className="panel" aria-labelledby="trap-title">
      <header className="panel-head">
        <h2 id="trap-title">
          The trapdoor: <span className="sym-inline">{trapdoor.symbol}</span>
        </h2>
        <span className="panel-sub">
          SOL {nearest.sol_pct.toFixed(1)}% → {nearest.pct.toFixed(1)}%
        </span>
      </header>

      {/* Two series, so a legend is always present — and both are also
          directly labelled at their endpoints. */}
      <ul className="inline-legend">
        <li>
          <span className="line-swatch" style={{ background: ramps.sequential[8] }} />
          solved (non-linear)
        </li>
        <li>
          <span className="line-swatch" style={{ background: ramps.axis }} />
          linear baseline
        </li>
      </ul>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart"
        role="img"
        aria-label={`${trapdoor.symbol} price move against SOL shock size: solved versus linear baseline`}
        onMouseLeave={() => setHover(null)}
      >
        <g stroke={ramps.grid} strokeWidth={1}>
          {[0, 0.5, 1].map((f) => (
            <line key={f} x1={PAD.l} x2={W - PAD.r} y1={yOf(maxY * f)} y2={yOf(maxY * f)} />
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

        {/* The gap is the subject, so it is filled rather than left to the eye. */}
        <path d={geom.band} fill={ramps.sequential[8]} opacity={0.12} stroke="none" />

        <path d={geom.linear} fill="none" stroke={ramps.axis} strokeWidth={2} />
        <path
          d={geom.actual}
          fill="none"
          stroke={ramps.sequential[8]}
          strokeWidth={2}
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        <circle
          cx={xOf(nearest.sol_pct)}
          cy={yOf(nearest.pct)}
          r={4.5}
          fill={ramps.sequential[8]}
          stroke={ramps.surface}
          strokeWidth={2}
        />

        {pts.map((p, i) => (
          <rect
            key={p.sol_pct}
            x={xOf(p.sol_pct) - 11}
            y={PAD.t}
            width={22}
            height={H - PAD.t - PAD.b}
            fill="transparent"
            onMouseEnter={() => setHover(i)}
          />
        ))}

        <g fontSize={9.5} className="ticks">
          <text x={PAD.l} y={H - 9} fill={ramps.inkDim}>0%</text>
          <text x={W - PAD.r} y={H - 9} textAnchor="end" fill={ramps.inkDim}>
            −{maxX.toFixed(0)}%
          </text>
          <text x={PAD.l - 5} y={yOf(maxY) + 3} textAnchor="end" fill={ramps.inkDim}>
            −{maxY.toFixed(0)}%
          </text>
          <text x={PAD.l - 5} y={H - PAD.b + 3} textAnchor="end" fill={ramps.inkDim}>0</text>
        </g>

        <text
          x={xOf(last.sol_pct) - 4}
          y={yOf(last.pct) + 12}
          textAnchor="end"
          fill={ramps.ink}
          fontSize={10}
          fontWeight={650}
        >
          solved {last.pct.toFixed(0)}%
        </text>
        <text
          x={xOf(last.sol_pct) - 4}
          y={yOf(last.linear_pct) - 7}
          textAnchor="end"
          fill={ramps.inkDim}
          fontSize={10}
        >
          linear {last.linear_pct.toFixed(0)}%
        </text>
      </svg>

      <p className="chart-note">
        At SOL −15% this token looks barely correlated, at{" "}
        {pts.find((p) => Math.abs(p.sol_pct + 15) < 0.6)?.pct.toFixed(1) ?? "—"}%. Deeper
        in, its stablecoin floor leaves its range and it falls{" "}
        <strong>{factor.toFixed(1)}×</strong> further than the linear model predicts. That
        gap is the whole reason for solving the graph rather than correlating returns.
      </p>
    </section>
  );
}
