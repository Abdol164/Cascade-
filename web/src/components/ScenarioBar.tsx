import type { ColorBy } from "./GraphView";

interface Props {
  solPct: number;
  lpFlight: number;
  colorBy: ColorBy;
  levels: number[];
  playing: boolean;
  busy: boolean;
  onSolPct(v: number): void;
  onLpFlight(v: number): void;
  onColorBy(v: ColorBy): void;
  onReplay(): void;
}

/** One filter row above everything it scopes — never per-panel controls. */
export default function ScenarioBar({
  solPct,
  lpFlight,
  colorBy,
  levels,
  playing,
  busy,
  onSolPct,
  onLpFlight,
  onColorBy,
  onReplay,
}: Props) {
  const min = Math.min(...levels);
  return (
    <div className="filter-row" role="group" aria-label="Scenario controls">
      <label className="control grow">
        <span className="control-label">
          SOL shock
          <strong className="control-value">{solPct.toFixed(1)}%</strong>
        </span>
        <input
          type="range"
          min={min}
          max={-1}
          step={0.5}
          value={solPct}
          onChange={(e) => onSolPct(Number(e.target.value))}
          aria-label="SOL price shock, percent"
        />
      </label>

      <div className="control presets" role="group" aria-label="Shock presets">
        <span className="control-label">Presets</span>
        <div className="chip-row">
          {[-5, -15, -25, -40, -60].map((p) => (
            <button
              key={p}
              type="button"
              className={`chip ${Math.abs(solPct - p) < 0.26 ? "on" : ""}`}
              onClick={() => onSolPct(p)}
            >
              {p}%
            </button>
          ))}
        </div>
      </div>

      <label className="control">
        <span className="control-label">
          LP flight
          <strong className="control-value">{(lpFlight * 100).toFixed(0)}%</strong>
        </span>
        <input
          type="range"
          min={0}
          max={0.6}
          step={0.05}
          value={lpFlight}
          onChange={(e) => onLpFlight(Number(e.target.value))}
          aria-label="Behavioural LP withdrawal, fraction"
        />
      </label>

      <div className="control" role="group" aria-label="Colour encoding">
        <span className="control-label">Colour by</span>
        <div className="chip-row">
          <button
            type="button"
            className={`chip ${colorBy === "impact" ? "on" : ""}`}
            onClick={() => onColorBy("impact")}
          >
            Impact Δ%
          </button>
          <button
            type="button"
            className={`chip ${colorBy === "exposure" ? "on" : ""}`}
            onClick={() => onColorBy("exposure")}
          >
            Exposure β
          </button>
        </div>
      </div>

      <button type="button" className="btn-primary" onClick={onReplay} disabled={busy}>
        {playing ? "■ Stop" : "▶ Replay cascade"}
      </button>
    </div>
  );
}
