import type { Frames } from "../lib/cascadeFrames";

interface Props {
  frames: Frames | null;
  playhead: number | null;
  onScrub(t: number | null): void;
}

/**
 * The scrubber over the hop decomposition.
 *
 * Labelled by what each step *is*, not "frame 3 of 9": step 0 is the imposed
 * shock, step 1 is what arrives through a pool shared with SOL, steps 2+ are
 * contagion proper, and the last step is the non-linear settle.
 */
export default function HopTimeline({ frames, playhead, onScrub }: Props) {
  if (!frames) return null;
  const span = frames.span;
  const t = playhead ?? span;

  const labelFor = (i: number) => {
    if (i === 0) return "shock";
    if (i === 1) return "1st order";
    if (i === span - 1) return "settle";
    return `${i}${i === 2 ? "nd" : i === 3 ? "rd" : "th"}`;
  };

  return (
    <div className="timeline">
      <div className="timeline-head">
        <span className="timeline-title">Transmission order</span>
        <span className="timeline-hint">
          {playhead === null
            ? "settled — drag to replay the expansion"
            : t >= span - 1
              ? "non-linear settle: the part the hop sum misses"
              : `hop ${Math.floor(t)} landing`}
        </span>
      </div>
      <input
        className="scrub"
        type="range"
        min={0}
        max={span}
        step={0.02}
        value={t}
        onChange={(e) => {
          const v = Number(e.target.value);
          onScrub(v >= span ? null : v);
        }}
        aria-label="Transmission hop playhead"
      />
      <div className="timeline-ticks">
        {Array.from({ length: span }, (_, i) => (
          <button
            key={i}
            type="button"
            className={`tick ${Math.floor(t) === i && playhead !== null ? "on" : ""}`}
            /* Clamp the end ticks so neither is clipped by the track edge. */
            style={{
              left: `${(i / span) * 100}%`,
              transform:
                i === 0
                  ? "translateX(0)"
                  : i === span - 1
                    ? "translateX(-70%)"
                    : "translateX(-50%)",
            }}
            onClick={() => onScrub(i + 0.999)}
            title={`Jump to ${labelFor(i)}`}
          >
            <span>{labelFor(i)}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
