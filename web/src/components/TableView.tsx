import { useMemo, useState } from "react";
import type { GraphData, Scenario } from "../lib/types";

interface Props {
  graph: GraphData;
  scenario: Scenario | null;
}

type Key = "symbol" | "role" | "tvl" | "degree" | "sol_beta" | "pct" | "arrival";

const fmtUsd = (v: number) =>
  v >= 1e6 ? `$${(v / 1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(0)}k` : `$${v.toFixed(0)}`;

/**
 * The table-view twin. Every value the graph encodes in colour, size or
 * position is readable here as a number — which is what makes a colour scale
 * legitimate rather than the only way in.
 */
export default function TableView({ graph, scenario }: Props) {
  const [sort, setSort] = useState<{ key: Key; dir: 1 | -1 }>({ key: "pct", dir: 1 });

  const rows = useMemo(() => {
    const d = new Map(scenario?.nodes.map((n) => [n.id, n]) ?? []);
    const out = graph.nodes.map((n) => ({
      ...n,
      pct: d.get(n.id)?.pct ?? 0,
      arrival: d.get(n.id)?.arrival ?? -1,
      direct: d.get(n.id)?.hops[0] ?? 0,
      first: d.get(n.id)?.hops[1] ?? 0,
      higher: (d.get(n.id)?.hops.slice(2) ?? []).reduce((a, b) => a + b, 0),
    }));
    out.sort((a, b) => {
      const av = a[sort.key];
      const bv = b[sort.key];
      if (typeof av === "string" || typeof bv === "string")
        return String(av).localeCompare(String(bv)) * sort.dir;
      return ((av as number) - (bv as number)) * sort.dir;
    });
    return out;
  }, [graph, scenario, sort]);

  const head = (key: Key, label: string, num = false) => (
    <th scope="col" className={num ? "num sortable" : "sortable"}>
      <button
        type="button"
        onClick={() =>
          setSort((s) => ({ key, dir: s.key === key && s.dir === 1 ? -1 : 1 }))
        }
      >
        {label}
        {sort.key === key && <span aria-hidden="true">{sort.dir === 1 ? " ↑" : " ↓"}</span>}
      </button>
    </th>
  );

  return (
    <div className="table-scroll">
      <table className="data-table">
        <caption className="sr-only">
          Every token in the graph, with the values the picture encodes.
        </caption>
        <thead>
          <tr>
            {head("symbol", "Token")}
            {head("role", "Role")}
            {head("tvl", "Liquidity", true)}
            {head("degree", "Pools", true)}
            {head("sol_beta", "SOL β", true)}
            {head("pct", "Δ%", true)}
            <th scope="col" className="num">direct</th>
            <th scope="col" className="num">1st</th>
            <th scope="col" className="num">higher</th>
            {head("arrival", "Hop", true)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <th scope="row">{r.symbol}</th>
              <td className="muted">{r.role}</td>
              <td className="num">{fmtUsd(r.tvl)}</td>
              <td className="num">{r.degree}</td>
              <td className="num">{r.sol_beta.toFixed(3)}</td>
              <td className={`num ${r.pct < 0 ? "tone-down" : ""}`}>{r.pct.toFixed(2)}</td>
              <td className="num muted">{r.direct.toFixed(2)}</td>
              <td className="num muted">{r.first.toFixed(2)}</td>
              <td className="num muted">{r.higher.toFixed(2)}</td>
              <td className="num">{r.arrival >= 0 ? r.arrival : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
