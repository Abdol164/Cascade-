import type { Ramps } from "../lib/color";
import type { Portfolio } from "../lib/types";

interface Props {
  portfolio: Portfolio | null;
  ramps: Ramps;
  onFocus(mint: string | null): void;
  focused: string | null;
}

const usd = (v: number) =>
  v.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

/**
 * The attribution bar: direct exposure, first order, higher order.
 *
 * These are an *ordered* sequence, not three identities — swapping them would
 * change the meaning — so they take one hue in monotone steps rather than three
 * categorical slots. The hue is Sky, which keeps red and green reserved for
 * polarity.
 */
function AttributionBar({ p, ramps }: { p: Portfolio["positions"][number]; ramps: Ramps }) {
  const parts = [
    { label: "direct", v: Math.abs(p.direct_pct), c: ramps.sequential[4]! },
    { label: "1st order", v: Math.abs(p.first_order_pct), c: ramps.sequential[7]! },
    { label: "higher order", v: Math.abs(p.higher_order_pct), c: ramps.sequential[10]! },
  ];
  const total = parts.reduce((a, b) => a + b.v, 0) || 1;
  return (
    <div className="attr" title={parts.map((x) => `${x.label} ${x.v.toFixed(2)}pp`).join(" · ")}>
      {parts.map((x) => (
        <span
          key={x.label}
          className="attr-seg"
          style={{ width: `${(x.v / total) * 100}%`, background: x.c }}
        />
      ))}
    </div>
  );
}

export default function PortfolioPanel({ portfolio, ramps, onFocus, focused }: Props) {
  if (!portfolio) return <div className="panel panel-loading">solving…</div>;

  const over30 = portfolio.positions.filter((p) => p.pct <= -30).length;
  const untradeable = portfolio.positions.filter((p) => p.untradeable).length;

  return (
    <section className="panel" aria-labelledby="pf-title">
      <header className="panel-head">
        <h2 id="pf-title">Portfolio under {portfolio.scenario}</h2>
        <span className="panel-sub">
          {usd(portfolio.usd_before)} → {usd(portfolio.usd_after)}
        </span>
      </header>

      <p className="headline">
        <strong className="headline-n">{over30}</strong> of {portfolio.nominal_bets} positions
        lose more than 30% · <strong className="headline-n">{untradeable}</strong>{" "}
        {untradeable === 1 ? "becomes" : "become"} untradeable ·{" "}
        <strong className="headline-n">{portfolio.effective_bets.toFixed(1)}</strong> independent
        bets, not {portfolio.nominal_bets}
      </p>

      <table className="data-table">
        <caption className="sr-only">
          Per-position impact, with loss attributed to direct exposure, first-order
          transmission and higher-order contagion.
        </caption>
        <thead>
          <tr>
            <th scope="col">Position</th>
            <th scope="col" className="num">Δ%</th>
            <th scope="col">Attribution</th>
            <th scope="col" className="num">β</th>
            <th scope="col" className="num">Exit slip</th>
            <th scope="col">Flags</th>
          </tr>
        </thead>
        <tbody>
          {portfolio.positions.map((p) => (
            <tr
              key={p.mint}
              className={focused === p.mint ? "row-on" : ""}
              onMouseEnter={() => onFocus(p.mint)}
              onMouseLeave={() => onFocus(null)}
            >
              <th scope="row">
                <span className="sym">{p.symbol || p.mint.slice(0, 6)}</span>
                <span className="muted">{usd(p.usd_before)}</span>
              </th>
              <td
                className={`num ${
                  p.pct < -1e-9 ? "tone-down" : p.pct > 1e-9 ? "tone-up" : ""
                }`}
              >
                {p.pct.toFixed(2)}%
              </td>
              <td className="attr-cell">
                <AttributionBar p={p} ramps={ramps} />
              </td>
              <td className="num">{p.sol_beta.toFixed(2)}</td>
              <td className="num">{p.exit_slippage_pct.toFixed(1)}%</td>
              <td className="flags">
                {p.untradeable && (
                  <span className="badge badge-critical">
                    <span aria-hidden="true">⚠</span> untradeable
                  </span>
                )}
                {p.floor_broke && (
                  <span className="badge badge-serious">
                    <span aria-hidden="true">⊘</span> floor broke
                  </span>
                )}
                {!p.has_usd_floor && (
                  <span className="badge badge-warning">
                    <span aria-hidden="true">◇</span> no $ floor
                  </span>
                )}
                {p.sol_beta >= 0.9 && (
                  <span className="badge badge-info">
                    <span aria-hidden="true">≡</span> SOL proxy
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <dl className="kv">
        <div>
          <dt>Independent bets</dt>
          <dd>
            {portfolio.effective_bets.toFixed(2)} of {portfolio.nominal_bets}
          </dd>
        </div>
        <div>
          <dt>Graph components</dt>
          <dd>{portfolio.components}</dd>
        </div>
        <div>
          <dt>Portfolio β to SOL</dt>
          <dd>{portfolio.sol_beta.toFixed(2)}</dd>
        </div>
        <div>
          <dt>SOL + wrappers</dt>
          <dd>{usd(portfolio.lst_overlap_usd)}</dd>
        </div>
      </dl>

      {portfolio.notes.length > 0 && (
        <ul className="notes">
          {portfolio.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
