/**
 * Colour scales, read from the CSS custom properties in `styles/tokens.css`.
 *
 * The ramps live in CSS so light and dark swap in one place and the validated
 * steps are the single source of truth. This module only *samples* them: it
 * never invents a colour. Interpolation between steps happens in OKLab, where
 * a midpoint looks like a midpoint — sRGB interpolation would dip through a
 * muddy band and undo the lightness monotonicity the ramps were built for.
 */

type RGB = [number, number, number];
type Lab = [number, number, number];

const srgbToLinear = (c: number) =>
  c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
const linearToSrgb = (c: number) =>
  c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;

function hexToRgb(hex: string): RGB {
  const h = hex.trim().replace("#", "");
  const full =
    h.length === 3
      ? h
          .split("")
          .map((c) => c + c)
          .join("")
      : h;
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16) / 255) as RGB;
}

function rgbToHex([r, g, b]: RGB): string {
  const to = (v: number) =>
    Math.round(Math.min(1, Math.max(0, v)) * 255)
      .toString(16)
      .padStart(2, "0");
  return `#${to(r)}${to(g)}${to(b)}`;
}

function rgbToOklab(rgb: RGB): Lab {
  const [r, g, b] = rgb.map(srgbToLinear) as RGB;
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklabToRgb([L, a, b]: Lab): RGB {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    linearToSrgb(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    linearToSrgb(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    linearToSrgb(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}

/** Sample a list of hex steps at t in [0, 1], interpolating in OKLab. */
export function sampleRamp(steps: string[], t: number): string {
  if (steps.length === 0) return "#888888";
  if (steps.length === 1) return steps[0]!;
  const clamped = Math.min(1, Math.max(0, t));
  const x = clamped * (steps.length - 1);
  const i = Math.min(steps.length - 2, Math.floor(x));
  const f = x - i;
  const a = rgbToOklab(hexToRgb(steps[i]!));
  const b = rgbToOklab(hexToRgb(steps[i + 1]!));
  return rgbToHex(oklabToRgb([
    a[0] + (b[0] - a[0]) * f,
    a[1] + (b[1] - a[1]) * f,
    a[2] + (b[2] - a[2]) * f,
  ]));
}

/** Mix two colours in OKLab; `t` is the weight on `b`. */
export function mix(aHex: string, bHex: string, t: number): string {
  return sampleRamp([aHex, bHex], t);
}

const SEQ_STEPS = [
  100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700,
] as const;

export interface Ramps {
  /** Sky, light→dark in light mode and deep→bright in dark mode. */
  sequential: string[];
  /** Loss arm, nearest-zero first. */
  loss: string[];
  /** Gain arm, nearest-zero first. */
  gain: string[];
  neutral: string;
  series: string[];
  status: Record<"good" | "warning" | "serious" | "critical" | "info", string>;
  gecko: string;
  surface: string;
  grid: string;
  axis: string;
  ink: string;
  inkDim: string;
}

const varOf = (style: CSSStyleDeclaration, name: string) =>
  style.getPropertyValue(name).trim();

/** Read the live token values off :root. Call again after a theme change. */
export function readRamps(): Ramps {
  const s = getComputedStyle(document.documentElement);
  return {
    sequential: SEQ_STEPS.map((n) => varOf(s, `--seq-${n}`)),
    loss: [1, 2, 3, 4].map((n) => varOf(s, `--div-loss-${n}`)),
    gain: [1, 2, 3, 4].map((n) => varOf(s, `--div-gain-${n}`)),
    neutral: varOf(s, "--div-mid"),
    series: [1, 2, 3, 4, 5, 6, 7].map((n) => varOf(s, `--series-${n}`)),
    status: {
      good: varOf(s, "--status-good"),
      warning: varOf(s, "--status-warning"),
      serious: varOf(s, "--status-serious"),
      critical: varOf(s, "--status-critical"),
      info: varOf(s, "--status-info"),
    },
    gecko: varOf(s, "--gecko"),
    surface: varOf(s, "--surface-1"),
    grid: varOf(s, "--grid"),
    axis: varOf(s, "--axis"),
    ink: varOf(s, "--text-primary"),
    inkDim: varOf(s, "--text-secondary"),
  };
}

/** Which arms of the impact scale the data actually uses. */
export type Polarity = "loss" | "gain" | "both";

export function polarityOf(values: Iterable<number>): Polarity {
  let hasLoss = false;
  let hasGain = false;
  for (const v of values) {
    if (v < -1e-9) hasLoss = true;
    else if (v > 1e-9) hasGain = true;
  }
  if (hasLoss && hasGain) return "both";
  return hasGain ? "gain" : "loss";
}

/**
 * Impact scale on a price move, in percent.
 *
 * Diverging is for polarity — which side of a baseline — and it is only
 * honest when both sides occur. In a SOL drawdown nothing goes up, so a
 * red↔green scale would spend half its range and half the legend advertising
 * a state the data cannot reach. When every move has the same sign this
 * collapses to the matching single arm, which is the sequential job it
 * actually is: one hue, near-zero → deep. The ramp itself is the same
 * function either way; `polarityOf` tells the legend which arms to show, so
 * the key never promises a colour the picture cannot produce.
 *
 * `domain` is the largest absolute move on screen, so the scale stretches with
 * the scenario instead of saturating: at SOL −1% the deepest red still means
 * "worst on screen", and the legend prints the number it stands for.
 */
export function impactScale(ramps: Ramps, domain: number) {
  const d = Math.max(1e-6, domain);
  return (pct: number): string => {
    if (Math.abs(pct) < 1e-9) return ramps.neutral;
    const t = Math.min(1, Math.abs(pct) / d);
    const arm = pct < 0 ? ramps.loss : ramps.gain;
    return sampleRamp([ramps.neutral, ...arm], t);
  };
}

/** Sequential scale on SOL beta, 0→1. One hue, light→dark. */
export function sequentialBeta(ramps: Ramps) {
  return (beta: number): string =>
    sampleRamp(ramps.sequential, Math.min(1, Math.max(0, beta)));
}
