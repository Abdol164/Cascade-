import type { GraphEdge, GraphNode, NodeDelta } from "../lib/types";

interface Props {
  node: GraphNode | null;
  delta: NodeDelta | null;
  pools: { edge: GraphEdge; other: GraphNode | undefined; scale: number; exhausted: boolean }[];
  onClose(): void;
}

const fmtUsd = (v: number) =>
  v >= 1e6 ? `$${(v / 1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(0)}k` : `$${v.toFixed(0)}`;

export default function NodeInspector({ node, delta, pools, onClose }: Props) {
  if (!node) return null;
  const hops = delta?.hops ?? [];
  const direct = hops[0] ?? 0;
  const first = hops[1] ?? 0;
  const higher = hops.slice(2).reduce((a, b) => a + b, 0);

  return (
    <aside className="panel inspector" aria-labelledby="insp-title">
      <header className="panel-head">
        <h2 id="insp-title">
          {node.symbol} <span className="muted">{node.name}</span>
        </h2>
        <button type="button" className="btn-ghost" onClick={onClose} aria-label="Close">
          ✕
        </button>
      </header>

      <dl className="kv kv-tight">
        <div>
          <dt>Price move</dt>
          <dd className={(delta?.pct ?? 0) < 0 ? "tone-down" : ""}>
            {delta ? `${delta.pct.toFixed(2)}%` : "—"}
          </dd>
        </div>
        <div>
          <dt>SOL beta</dt>
          <dd>{node.sol_beta.toFixed(3)}</dd>
        </div>
        <div>
          <dt>Liquidity</dt>
          <dd>{fmtUsd(node.tvl)}</dd>
        </div>
        <div>
          <dt>Pools</dt>
          <dd>{node.degree}</dd>
        </div>
        <div>
          <dt>Arrives at hop</dt>
          <dd>{delta && delta.arrival >= 0 ? delta.arrival : "never"}</dd>
        </div>
        <div>
          <dt>Role</dt>
          <dd>{node.role}</dd>
        </div>
      </dl>

      {delta && (
        <p className="attr-text">
          direct <strong>{direct.toFixed(2)}pp</strong> · first order{" "}
          <strong>{first.toFixed(2)}pp</strong> · higher order{" "}
          <strong>{higher.toFixed(2)}pp</strong>
        </p>
      )}

      <table className="data-table compact">
        <caption className="sr-only">Pools this token trades in</caption>
        <thead>
          <tr>
            <th scope="col">Pair</th>
            <th scope="col">Venue</th>
            <th scope="col" className="num">TVL</th>
            <th scope="col" className="num">Depth</th>
            <th scope="col" className="num">Left</th>
          </tr>
        </thead>
        <tbody>
          {pools.map(({ edge, other, scale, exhausted }) => (
            <tr key={edge.id} className={exhausted ? "row-critical" : ""}>
              <th scope="row">
                {node.symbol}/{other?.symbol ?? "?"}
              </th>
              <td className="muted">{edge.dex}</td>
              <td className="num">{fmtUsd(edge.reserve_usd)}</td>
              <td className="num">{fmtUsd(edge.depth_usd)}</td>
              <td className="num">
                {(scale * 100).toFixed(0)}%
                {exhausted && (
                  <span className="badge badge-critical inline">
                    <span aria-hidden="true">⚠</span> snapped
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </aside>
  );
}
