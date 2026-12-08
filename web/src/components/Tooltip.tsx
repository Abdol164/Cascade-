import type { GraphNode, NodeDelta } from "../lib/types";

interface Props {
  node: GraphNode | null;
  delta: NodeDelta | null;
  x: number;
  y: number;
}

const fmtUsd = (v: number) =>
  v >= 1e6 ? `$${(v / 1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(0)}k` : `$${v.toFixed(0)}`;

/** Per-mark hover tooltip. It enhances; it never gates — the table view
 *  carries every one of these numbers too. */
export default function Tooltip({ node, delta, x, y }: Props) {
  if (!node) return null;
  return (
    <div
      className="tooltip"
      style={{ left: x + 14, top: y + 14 }}
      role="tooltip"
      aria-live="polite"
    >
      <div className="tt-head">
        <strong>{node.symbol}</strong>
        <span className="muted">{node.role}</span>
      </div>
      {delta && (
        <div className={`tt-big ${delta.pct < -1e-9 ? "tone-down" : delta.pct > 1e-9 ? "tone-up" : ""}`}>
          {delta.pct.toFixed(2)}%
        </div>
      )}
      <dl className="tt-kv">
        <dt>SOL β</dt>
        <dd>{node.sol_beta.toFixed(3)}</dd>
        <dt>Liquidity</dt>
        <dd>{fmtUsd(node.tvl)}</dd>
        <dt>Pools</dt>
        <dd>{node.degree}</dd>
        {delta && delta.arrival >= 0 && (
          <>
            <dt>Arrives</dt>
            <dd>hop {delta.arrival}</dd>
          </>
        )}
      </dl>
      <div className="tt-fams">{node.families.join(" · ")}</div>
    </div>
  );
}
