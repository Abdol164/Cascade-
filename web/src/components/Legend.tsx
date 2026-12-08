import { impactScale, sequentialBeta, type Polarity, type Ramps } from "../lib/color";
import type { ColorBy } from "./GraphView";

interface Props {
  ramps: Ramps;
  colorBy: ColorBy;
  domain: number;
  polarity: Polarity;
  snapped: number;
}

/** A legend is always present. Identity is never carried by colour alone:
 *  shape carries structural role, and the table view repeats every value. */
export default function Legend({ ramps, colorBy, domain, polarity, snapped }: Props) {
  const impact = impactScale(ramps, domain);
  const exposure = sequentialBeta(ramps);

  // Only show the arms the data can reach. A gain arm on a scale where nothing
  // gains is a promise the picture cannot keep.
  const fractions =
    polarity === "both"
      ? [-1, -0.6, -0.3, 0, 0.3, 0.6, 1]
      : polarity === "loss"
        ? [0, -0.25, -0.5, -0.75, -1]
        : [0, 0.25, 0.5, 0.75, 1];

  const stops =
    colorBy === "impact"
      ? fractions.map((f, i) => ({
          c: impact(f * domain),
          label:
            i === 0 && polarity !== "both"
              ? "0"
              : f === -1
                ? `−${domain.toFixed(0)}%`
                : f === 1
                  ? `+${domain.toFixed(0)}%`
                  : f === 0
                    ? "0"
                    : "",
        }))
      : [0, 0.25, 0.5, 0.75, 1].map((f) => ({
          c: exposure(f),
          label: f === 0 ? "0" : f === 1 ? "1.0" : f === 0.5 ? "0.5" : "",
        }));

  const scaleNote =
    colorBy === "exposure"
      ? "sequential, one hue · share of a SOL move this token inherits"
      : polarity === "both"
        ? "diverging, gray at zero · stretched to the worst move on screen"
        : "one hue · nothing rises in this scenario, so there is no second arm";

  return (
    <div className="legend">
      <div className="legend-block">
        <span className="legend-title">
          {colorBy === "impact" ? "Price move" : "SOL beta"}
        </span>
        <div className="ramp">
          {stops.map((s, i) => (
            <div key={i} className="ramp-cell">
              <span className="swatch" style={{ background: s.c }} />
              <span className="ramp-label">{s.label}</span>
            </div>
          ))}
        </div>
        <span className="legend-note">{scaleNote}</span>
      </div>

      <div className="legend-block">
        <span className="legend-title">Node</span>
        <ul className="legend-list">
          <li>
            <svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">
              <circle r="5.5" fill="none" stroke={ramps.gecko} strokeWidth="1.4" />
              <circle r="3" fill={ramps.inkDim} />
            </svg>
            SOL — the hub
          </li>
          <li>
            <svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">
              <rect x="-4.5" y="-4.5" width="9" height="9" rx="2" fill={ramps.inkDim} />
            </svg>
            Dollar anchor
          </li>
          <li>
            <svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">
              <path d="M 0 -5.5 L 5.5 0 L 0 5.5 L -5.5 0 Z" fill={ramps.inkDim} />
            </svg>
            SOL wrapper (LST)
          </li>
          <li>
            <svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">
              <circle r="4.5" fill={ramps.inkDim} />
            </svg>
            Token · area = liquidity
          </li>
        </ul>
      </div>

      <div className="legend-block">
        <span className="legend-title">Pool &amp; distance</span>
        <ul className="legend-list">
          <li>
            <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
              <line x1="1" y1="8" x2="15" y2="8" stroke={ramps.axis} strokeWidth="2.6" />
            </svg>
            Width = arbitrage depth
          </li>
          <li>
            <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
              <line
                x1="1"
                y1="8"
                x2="15"
                y2="8"
                stroke={ramps.status.critical}
                strokeWidth="2.6"
              />
            </svg>
            <span className="status-row">
              <span className="status-icon" style={{ color: ramps.status.critical }}>
                ⚠
              </span>
              Range broken · {snapped} {snapped === 1 ? "pool" : "pools"}
            </span>
          </li>
          <li>
            <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
              <circle cx="8" cy="8" r="3" fill={ramps.gecko} />
            </svg>
            Carrying the wavefront
          </li>
          <li>
            <svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">
              <circle r="6.5" fill="none" stroke={ramps.grid} strokeWidth="1.2" />
              <circle r="2" fill={ramps.inkDim} />
            </svg>
            Rings: distance from SOL = independence
          </li>
        </ul>
      </div>
    </div>
  );
}
