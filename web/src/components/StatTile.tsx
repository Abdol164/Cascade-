interface Props {
  label: string;
  value: string;
  sub?: string;
  tone?: "neutral" | "down" | "up" | "warn";
  hero?: boolean;
}

/** A single number is a stat tile, not a one-bar bar chart. Proportional
 *  figures — tabular-nums makes a large standalone number read loose. */
export default function StatTile({ label, value, sub, tone = "neutral", hero }: Props) {
  return (
    <div className={`tile ${hero ? "tile-hero" : ""}`}>
      <span className="tile-label">{label}</span>
      <span className={`tile-value tone-${tone}`}>{value}</span>
      {sub && <span className="tile-sub">{sub}</span>}
    </div>
  );
}
