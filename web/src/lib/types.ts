/** Wire types, mirroring `cascade.api.schemas`. */

export type Role = "hub" | "anchor" | "wrapper" | "token";

export interface GraphNode {
  id: number;
  symbol: string;
  name: string;
  address: string;
  role: Role;
  degree: number;
  tvl: number;
  sol_beta: number;
  hop: number;
  cg_id: string | null;
  families: string[];
}

export interface GraphEdge {
  id: number;
  source: number;
  target: number;
  dex: string;
  family: string;
  reserve_usd: number;
  depth_usd: number;
  fee_bps: number;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  sol_id: number | null;
  source: string;
  note: string;
}

export interface NodeDelta {
  id: number;
  pct: number;
  linear_pct: number;
  /** First hop at which this token receives any of the shock; -1 if never. */
  arrival: number;
  /** Percentage points arriving at each hop, summing to `pct`. */
  hops: number[];
}

export interface EdgeDelta {
  id: number;
  scale: number;
  exhausted: boolean;
}

export interface Diagnostics {
  converged: boolean;
  runaway: boolean;
  iterations: number;
  residual_rms: number;
  residual_max: number;
  amplification: number;
  snapped: number;
  solve_ms: number;
}

export interface Scenario {
  sol_pct: number;
  lp_flight: number;
  nodes: NodeDelta[];
  edges: EdgeDelta[];
  max_hop: number;
  diagnostics: Diagnostics;
}

export interface PositionImpact {
  symbol: string;
  mint: string;
  usd_before: number;
  usd_after: number;
  pct: number;
  direct_pct: number;
  first_order_pct: number;
  higher_order_pct: number;
  exit_slippage_pct: number;
  sol_beta: number;
  pools: number;
  has_usd_floor: boolean;
  floor_broke: boolean;
  untradeable: boolean;
}

export interface Portfolio {
  scenario: string;
  usd_before: number;
  usd_after: number;
  loss_pct: number;
  effective_bets: number;
  nominal_bets: number;
  components: number;
  sol_beta: number;
  lst_overlap_usd: number;
  converged: boolean;
  runaway: boolean;
  notes: string[];
  positions: PositionImpact[];
}

export interface Meta {
  source: string;
  note: string;
  n_tokens: number;
  n_pools: number;
  offline: boolean;
  has_key: boolean;
  params: Record<string, number>;
}

export interface Bundle {
  meta: Meta;
  graph: GraphData;
  positions: { mint: string; usd: number; symbol: string }[];
  /** Pre-solved ladder, keyed by the SOL percentage as a string. */
  scenarios: Record<string, Scenario>;
  portfolios: Record<string, Portfolio>;
  levels: number[];
  trapdoor?: {
    symbol: string;
    mint: string;
    points: { sol_pct: number; pct: number; linear_pct: number }[];
  };
}
