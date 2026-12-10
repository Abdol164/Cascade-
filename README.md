# Cascade — Cross-Token Contagion Simulator

**CoinGecko Solana API Hackathon · Trading and Financial Markets**

Every long-tail Solana token trades through SOL. When SOL falls, every TOKEN/SOL
pool reprices TOKEN mechanically — the pool's internal ratio doesn't move, so the
token's USD price goes with SOL. How much of that reaches the token depends on
the pool's depth, on whether the token has a USDC pair acting as a floor, and on
what happens to the tokens *that* token is paired against.

Cascade maps the dependency graph and simulates what a shock to any node does to
your portfolio.

> **"If SOL drops 15% tonight, which of my five long-tail positions lose more
> than 30%, which become untradeable, and which are actually independent?"**

```
$ cascade stress --sol -35

                               Portfolio under SOL -35.0%
┏━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━┓
┃ position ┃     USD ┃    move ┃ 1st order ┃ 2nd+ order ┃ exit slip ┃ SOL beta ┃ floor ┃
┡━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━┩
│ T006     │ $12,000 │ -35.00% │   -35.00% │     +0.00% │      6.6% │     1.00 │ none  │
│ jitoSOL  │  $4,000 │ -30.92% │   -30.92% │     +0.00% │      0.1% │     0.86 │ BROKE │
│ TRAPDOOR │ $11,000 │ -19.82% │   -19.82% │     +0.00% │      1.1% │     0.51 │ BROKE │
│ T062     │  $9,000 │  -8.27% │    -2.30% │     -5.97% │      1.9% │     0.20 │ yes   │
│ BONK     │  $8,000 │  -6.48% │    -5.56% │     -0.92% │      0.2% │     0.16 │ yes   │
│ INDIE    │  $6,000 │  +0.00% │    +0.00% │     +0.00% │      0.1% │    -0.00 │ yes   │
└──────────┴─────────┴─────────┴───────────┴────────────┴───────────┴──────────┴───────┘

$50,000 -> $41,121  (17.76% loss)
6 positions, but 3.40 effective independent bets; portfolio SOL beta 0.48
$4,000 is SOL or a staking wrapper of it -- the same exposure under different tickers.
lost more than 30%: T006 (-35.0%), jitoSOL (-30.9%)
```

Read the `2nd+ order` column: **T062 takes nearly three quarters of its loss
through tokens it isn't paired with.** No single-pool analysis finds that.

---

## Quick start

Everything runs offline against a synthetic-but-structurally-faithful Solana
graph. No key needed to see the whole engine work.

```bash
python3 -m venv .venv && ./.venv/bin/pip install -e ".[dev]"

./.venv/bin/cascade doctor               # what's available right now
./.venv/bin/cascade graph                # build and describe the graph
./.venv/bin/cascade shock --sol -25      # who gets hit
./.venv/bin/cascade stress --sol -35     # portfolio attribution
./.venv/bin/cascade sweep                # ladder of shocks: find the cliffs
./.venv/bin/cascade calibrate --self-test
./.venv/bin/cascade monitor --replay     # live detection path
./.venv/bin/pytest -q                    # 252 tests
```

To go live, put an Analyst-plan key in `.env` (see `.env.example`), set
`CASCADE_OFFLINE=false`, and add `--live` to any command.

---

## The model

The core of this project is one derivation. Everything else follows from it.

### Arbitrage depth is the only thing a pool needs to tell you

A pool doesn't reprice anything by itself. When SOL falls 15%, the TOKEN/SOL pool
momentarily implies a TOKEN price 15% lower in USD. What happens next is
arbitrage, and how far it gets is a question about cost.

Let `a = ln S_A` be a token's log USD price and `q_j = ln p_j` pool *j*'s internal
log price. Arbitrage enforces `a = q_j + b_c(j)` for each pool holding A, where
`c(j)` is the counterparty. Moving pool *j*'s log price by `Δq` costs about
`½ L_j (Δq)²` — the price-impact integral — which defines

```
L_j = |dV / d ln p|    (USD to move the pool's log price by 1)
```

Arbitrageurs compete gaps away, minimising total cost across A's pools:

```
min over Δa  of   Σ_j  ½ L_j (Δa − δ_c(j))²
```

whose stationary point is

```
            Σ_j L_j · δ_c(j)
     Δa  =  ────────────────
                Σ_j L_j
```

**A depth-weighted average of the shocks arriving through each pool** — derived,
not assumed. Two consequences fall straight out:

- A token whose only pool is a thin SOL pair has one term, weight 1, and
  inherits SOL's move *in full*.
- A token with a deep USDC pool gets a large `L` attached to a counterparty whose
  shock is zero, dragging `Δa` toward zero. That's the "floor", and it's the same
  formula.

So every AMM family only has to answer one question: **what is your L?**

### What L is, per family

| Family | Arbitrage depth | Why it matters |
|---|---|---|
| Constant product | `L = R/4`, exactly | Derived from `(p'/p) = (x/(x+Δx))²`. A quarter of TVL moves the log price by 1. |
| CLMM / DLMM | `κ(b)·R/4`, `κ(b) = 1/(1 − 1/√(1+b))` | ±1% range → κ ≈ 201, matching the published Uniswap v3 figure. `κ → 1` as `b → ∞`, which is the consistency check. |
| Stableswap | Same geometry, narrow band | Flat near the peg, degrades once it goes. |
| Oracle MM | `pass-through = 0` | **See below — this is the one most models get backwards.** |
| Order book | Discounted TVL proxy | Depth is in resting orders we can't observe; discount rather than guess. |
| Bonding curve | `0.35 · R/4` | One-sided inventory, no competing venue, wide fees. |

Identical $1M of TVL spans **86k to 30M of arbitrage depth** across these
families — a 350× range. TVL alone tells you almost nothing.

### The oracle inversion

Lifinity, SolFi and Obric don't price from reserves; they quote both legs from an
external feed. So when SOL falls 15%, a TOKEN/SOL pool on one of these venues
does **not** hand that 15% to TOKEN — it re-prices the pair so TOKEN stays at its
own oracle value. The sticky internal ratio that makes constant product a conduit
is actively reset here.

For contagion purposes **an oracle pool behaves like a USDC pair, not a SOL
pair**: an anchor to the outside world, not a channel from SOL. Cascade models it
with `pass_through = 0` while keeping its depth. Treating these as ordinary AMMs
is wrong twice over — it invents contagion that doesn't exist, and misses that
they're among the few genuine shock absorbers in the graph.

### Solving all orders at once

Collecting the coefficients into a sparse matrix `W` turns the graph into
`δ = Wδ` with shocked and anchored nodes pinned. Splitting into pinned `S` and
free `F`:

```
(I − η·W_FF) δ_F  =  η·W_FS δ_S
```

A naive simulator walks outward from SOL — one hop, two hops, stop. That's a
truncation, and where it stops is arbitrary. But

```
(I − W)⁻¹  =  I + W + W² + W³ + ...
```

so **the linear solve *is* the sum over all hop counts**, including the cycles
hop-counting can't represent at all (A→B→A feedback, which is real whenever two
long-tail tokens share a pool). One sparse factorisation replaces an unbounded
walk, and is both more correct and faster. `η` is arbitrage efficiency, applied
per hop so the shortfall compounds along a path.

The per-hop terms are still available via the Neumann expansion — that's where
the `1st order` / `2nd+ order` attribution columns come from, and they sum back
to the exact result rather than approximating it.

### Where it goes non-linear

Two effects the linear solve can't express are the ones that turn a repricing
into a cascade.

**Regime breaks.** A CLMM pool is ~26× deeper than its TVL suggests while price
stays in range, and about as deep as a constant-product pool once it doesn't.
A 3% shock meets the deep version; a 25% shock meets the shallow one. So
effective depth depends on the size of the gap, and the system is non-linear in
the shock. *This is why a model fitted on quiet days under-predicts drawdowns: it
measured the pool in the wrong regime.*

Concentration buys depth, not capacity. A symmetric range still holds half its
TVL on each side, so it absorbs the same dollar flow either way — it just runs
out at a much smaller *price* move. The range breaks at `|g| = ln(1+b)`.

**Liquidity drain.** The arbitrage that transmits the shock also changes the
pool. For constant product there's a closed form: with `k` invariant, pool value
is `2√(kP)·S_q`, so

```
R_new / R_old  =  √((1+δ_base)(1+δ_quote))
```

TVL follows the **geometric mean** of its two tokens' moves. A TOKEN/SOL pool
whose legs both fall 15% is left 15% thinner, so it transmits the next increment
harder. No fudge factor — it's the same invariant that gives impermanent loss.

Drain and transmission are simultaneous, so Cascade solves for a fixed point in
both: depths set prices, prices set drain, drain sets depths. **If it doesn't
converge, that's the result** — feedback gain above 1 means no equilibrium, which
is the formal signature of a cascade that doesn't settle, and it's reported as
`runaway` rather than hidden behind an iteration cap.

Here's the non-linearity in one table — a token conducted by a CPMM SOL pair and
floored by a concentrated USDC pair:

| SOL shock | pass-through | floor | nonlinear vs linear |
|---:|---:|---|---:|
| −5% | 0.175 | held | 1.00× |
| −20% | 0.179 | held | 0.98× |
| −30% | 0.182 | held | 0.97× |
| −45% | **0.291** | **BROKE** | **1.19×** |
| −60% | **0.499** | **BROKE** | **1.65×** |
| −75% | **0.631** | **BROKE** | **1.87×** |

Flat for a 30% drawdown, then the floor turns out to be a trapdoor. A linear
model reading the same graph understates the −75% loss by almost half.

### "Am I diversified?"

Holding six tokens that all price through SOL is one bet with six names on it.
Cascade builds the covariance the *graph* implies — each position decomposed into
its SOL loading `β_i` (read off the transmission matrix, so it already includes
every hop) and an idiosyncratic axis of weight `√(1−β_i²)` — and reports the
eigenvalue participation ratio:

```
N_eff  =  (Σ λ_k)² / Σ λ_k²
```

Six independent positions give 6. Six that are all SOL beta give ≈1. Covariance
rather than correlation, so position *size* counts: a 1% position isn't a full
bet however independent it is.

### The demo wallet, and what it is for

`cascade stress --live` defaults to a $50,000 wallet assembled to be *defensible
on its own terms* — every position is one a careful holder would describe as
deliberately uncorrelated:

| | USD | the holder's reasoning | SOL −60% |
|---|---:|---|---:|
| SOL | $12,000 | the position they know is SOL | −60.00% |
| cbBTC | $9,000 | "bitcoin exposure, uncorrelated to Solana" | **−16.39%** |
| HYPE | $8,000 | "a different L1 entirely" | **−21.91%** |
| PUMP | $8,000 | openly a SOL-beta bet | −5.07% |
| JLP | $7,000 | "yield, not directional" | **−20.92%** |
| PYUSD | $6,000 | dollars — the one thing that should be independent | 0.00% |

`$50,000 → $37,702 (24.60% loss) · 6 positions, 4.52 effective independent bets`

The bitcoin position loses a sixth of its value in a Solana drawdown, and 2.72
of those 16.39 points arrive *second-order or later* — through paths, not
through any direct link to SOL. The openly-SOL bet is the smallest loser,
because PUMP/USDC is a $17.9M pool and arbitrage pins it to the dollar. The
model does not care what the thesis was; it cares what the plumbing is.

Every mint is pinned by **CoinGecko token id**, not by ticker. Searching live
Solana for `bonk` returns a pool at `SnsJYYnD…` with no CoinGecko id at all —
real BONK is `DezXAZ8z…`. A demo wallet selected by symbol would have shipped
holding a copycat.

### "Can I get out?"

The question most stress tests skip. Selling size `V` must leave every pool
holding the token at the same price — otherwise there's an arbitrage — so the
exit impact is the single `g` solving `Σ_j V_j(g) = V`, found by bisection.
Critically, it's measured on **post-cascade** pool state: the drawdown has
already drained the pools you'd be selling into. Exit liquidity measured on
pre-shock depth is how people conclude they can leave a position they can't.

---

## Calibration

A model whose predictions don't match reality is decoration. Five parameters are
free; everything else (`κ(b)`, `L = R/4`, the geometric-mean drain) is derived,
because a model with a knob per behaviour fits anything and predicts nothing.

### The measurement trick

The obvious way to measure transmission is to pull two USD series and regress
one on the other. It's also the noisy way — both are built from the same pools,
so the regression confounds the thing being measured with the mechanism
producing it.

CoinGecko's OHLCV endpoint takes **`currency=token`**, returning the
**pool-internal ratio** instead of a USD price. Since

```
ln P_TOKEN  =  ln R_TOKEN/SOL  +  ln P_SOL
```

realised pass-through reads off directly:

```
β_obs  =  1  +  δ_ratio / δ_SOL
```

- ratio flat through the drawdown → **β = 1**, the pool transmitted everything
- ratio rose exactly as SOL fell → **β = 0**, arbitrage absorbed all of it
- ratio fell too → **β > 1**, the pool amplified

One series per pool plus one aggregate SOL series, no statistics required —
cheaper in credits and far less noisy than a two-series regression.

### Scoring, honestly

Against the null this project exists to beat: **everything on Solana has SOL beta
1**. That's not a straw man — for the long tail it's very nearly right, which is
exactly why a contagion model has to beat it to justify itself.

Events are withheld **by event, not by observation**, because observations within
one drawdown share market state and a random split would leak.

```
$ cascade calibrate --self-test

┏━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃ parameter      ┃  start ┃ fitted ┃  truth ┃ sensitivity ┃ status       ┃
┡━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━┩
│ clmm_band      │ 0.0800 │ 0.0254 │ 0.0350 │       0.769 │ ok           │
│ dlmm_band      │ 0.0500 │ 0.0147 │ 0.0200 │       0.736 │ ok           │
│ stable_band    │ 0.0150 │ 0.0005 │ 0.0080 │       0.000 │ unidentified │
│ turnover_tau   │ 0.0500 │ 0.0610 │ 0.1500 │       0.086 │ weak         │
│ arb_efficiency │ 1.0000 │ 0.8088 │ 0.8200 │       1.000 │ ok           │
└────────────────┴────────┴────────┴────────┴─────────────┴──────────────┘

in-sample  MAE 0.1482 -> 0.0247   R2 0.5169 -> 0.9806
naive 'everything is SOL beta 1'  MAE 0.3561  R2 -2.4108  ->  model is 93.1% better
holdout (unseen events) n=135 MAE 0.0272 R2 0.9772 improvement 92.2%
note: not constrained by these observations, value is the starting guess: stable_band
note: only weakly constrained, wide uncertainty: turnover_tau
```

This run fits data the model generated from known parameters — the validation
that the fitter works at all, so that a disappointing fit against the market can
be attributed to the market rather than the optimiser. `arb_efficiency` comes
back at 0.809 against a truth of 0.820.

Note what it refuses to claim. **`stable_band` is reported as unidentified**, not
as a measurement: the fixture's only stableswap pool sits between two pinned
stablecoins, so moving the parameter changes no token's pass-through and the
optimiser left it wherever it started. The Jacobian's column norms at the
solution are what detect that. Quoting four decimal places for a number the data
never constrained is the easiest way to make a model look better than it is.

---

## Screening what discovery returns

Discovery sorted by volume does not return the most important pools. It
returns the pools *claiming* the largest numbers, and on a permissionless
chain anyone can create a pool and claim anything in it. The first page of
Solana's megafilter, fetched 2026-12-09, opened with this:

```
ՍЅᎠТ / ՍЅᎠТ    TVL $1,119,813,052    24h volume $954,481,001    16 trades
```

Two forgeries in one row. The symbol is a homoglyph of `USDT` built from
Armenian `Ս` (U+054D), Cyrillic `Ѕ` (U+0405), Cherokee `Ꭰ` (U+13A0) and
Cyrillic `Т` (U+0422) — not one Latin character. And the reported volume works
out to **$59.7 million per trade** across twelve unique traders.

Left in, it is not cosmetic. Arbitrage depth is proportional to reserves, so a
fake $1.1B stable-stable pool becomes the deepest conduit in the graph and its
largest dollar anchor — and every token touching it is reported as far better
protected from a SOL drawdown than it is. Before the screen existed, it entered
the graph as the single largest node, 75× the real SOL/USDC pool.

The screen is economic first and typographic second, because picking Latin
characters costs an attacker nothing while manufacturing plausible trade counts
does not. The threshold is measured rather than guessed — across the top 100
Solana pools by 24h volume, dollars per trade ran:

| p50 | p75 | p90 | p95 | p99 | largest legitimate |
|---|---|---|---|---|---|
| $420 | $495 | $548 | $616 | $14,797 | $14,797 (syrupUSDC/USDC) |

`MAX_USD_PER_TRADE` sits at $250,000 — 17× above the largest real observation,
so an unusual venue has a wide margin, and still 238× below the forgery. Pools
with fewer than ten trades are not judged on the ratio at all, since a genuinely
new pool can show one large first fill.

### Reserves are reported at somebody's price

The homoglyph was the visible problem. The larger one is that `reserve_in_usd`
is a *valuation*, and anyone can set it: mint a token, pool it against a little
real USDC, price it absurdly, and the reserve reads in the trillions. Sorting
Solana's megafilter by reserve descending returned `BTC/SOL` on Orca claiming
**$42 trillion** with zero trades, and in a 200-pool sample above $1M, 98 pools
had no trades at all, between them claiming **$53 trillion** — against a real
Solana DEX TVL in the single-digit billions.

Turnover separates them, and it is not only a fraud test: **a pool nothing
trades through conducts no arbitrage, so it transmits no shock.** Depth that
never moves is not depth, and entering it as a conduit is wrong whether or not
its reserves are honest. Over active pools (TVL > $100k, ≥ 50 trades) turnover
ran p50 7.6×, p25 1.85×, p10 0.33× daily. Every sampled pool below 0.01× was a
fabricated-price pool claiming hundreds of millions; the quietest genuine one
was PYUSD/USDC at 0.327×. `MIN_TURNOVER` sits at 0.02 — in the gap, 3× above
the worst fake and 16× below the quietest real pool.

### What this implies for discovery

Screening the same 200-pool sample two ways is the uncomfortable result:

| Megafilter ordering | kept | screened out |
|---|---|---|
| `reserve_in_usd_desc` | **4** | **196** (98 no trades, 94 idle capital, 4 other) |
| `h24_volume_usd_desc` | **199** | 1 |

Discovery ordered by claimed TVL samples a population that is ~98% fabricated;
discovery ordered by realised volume samples one that is almost entirely real.
The bucketed TVL sweep below was designed against the fixture, where reserves
are honest by construction. On live Solana it is the wrong axis, and the screen
is doing work that the sampling strategy should not have required.

### Where turnover runs out, and what replaces it

Moving to the volume axis removed the catastrophic cases and left a residue one
order of magnitude smaller. On the first full live sweep the eight deepest
pools in the finished graph were all `X/USDC` on `raydium-clmm`, all between
0.02× and 0.05× turnover, the largest claiming **$111,914,152**. Depth is
proportional to reserves, so these were again the graph's main conduits.

Raising `MIN_TURNOVER` does not fix it, and the measurement says why. On the
same 1,459-pool sweep, RAY/SOL — indisputably real — turned over **0.032×**,
and the fabricated MONERO/USDC turned over **0.033×**. PENGU/SOL ran 0.070×,
below several of the fakes. **On the turnover axis the two populations
overlap.** Any threshold that removes the fakes removes real Solana pools with
them.

What separates them is a fact that does not come from the pool. CoinGecko
assigns a token id to an asset it tracks independently, across venues, with no
stake in this pool's reported reserves. A pool can mint its own price; it
cannot mint that.

So the claim a pool may make scales with the corroboration behind it:

| Evidence | Admitted |
|---|---|
| Both tokens carry a CoinGecko id | at any size, on the turnover floor alone |
| Either side unlisted, under $10M | yes — too small to distort the graph |
| Either side unlisted, over $10M | only at ≥ 0.3× turnover: flow must prove it |

Both thresholds sit in measured gaps. All 36 surviving unlisted pools over $10M
traded at or below 0.112×; the largest *credibly traded* unlisted pool was
RUMORS/USDC at $7.0M and 0.70×; the smallest pool the rule rejects claimed
$11.1M. An unlisted token backed by real trading still enters at any size, so
this is not a listing requirement.

The effect on the finished graph:

| Deepest edge | before | after |
|---|---|---|
| 1 | MONERO/USDC $111.9M · 0.03× · unlisted | USDG/USDC $18.7M · 0.13× |
| 2 | GOTF/USDC $81.2M · 0.05× · unlisted | PUMP/USDC $17.9M · 0.11× |
| 3 | ACR/USDC $64.1M · 0.04× · unlisted | PYUSD/USDC $15.9M · 0.44× |
| 4 | AKE/USDC $48.4M · 0.03× · unlisted | OUSD/USDC $15.5M · 0.07× |
| 5 | NIGHT/USDC $43.1M · 0.04× · unlisted | SOL/USDC $14.7M · 5.50× |

The direction of error is the reason to err this way at all. A fake deep pool
makes a portfolio look *safer* than it is; a missing quiet pool makes it look
*riskier*. A risk model should fail toward overstating risk.

Rejections are recorded with their reason and surfaced by `cascade graph --live`,
never filtered silently: dropping a real venue biases the graph just as surely as
keeping a fake one, so both directions stay auditable.

## Discovery at scale

The megafilter returns **20 pools per page** behind a page ceiling. Sorting by
TVL descending and paging therefore yields a couple of hundred pools and stops —
and it's the wrong couple of hundred, since the deepest pools on Solana are the
majors while the tokens that actually cascade are in the thin tail.

The fix is to stop asking for one ordered list and **partition an axis**.
`h24_volume_usd_min` / `h24_volume_usd_max` turn one unreachable ranking into
many short reachable ones — `[$100M, ∞)`, `[$46M, $100M)`, … `[$5k, $10k)` —
spaced geometrically because the distribution is roughly log-uniform, so no
bucket overflows while the next sits empty. Buckets sweep concurrently behind a
semaphore, bounded by a client-side rate limiter rather than by latency.

The axis is **24h volume, not TVL**, for the reason measured above: the TVL
ordering samples a population that is ~98% fabricated. `reserve_in_usd_min` is
still passed as a floor — it just no longer decides *which* pools are seen.
A live sweep: **1,769 pools over 410 tokens in 190 s**, 36 of them held back by
the corroboration rule and 390 by the screen in total, carrying
**$978,733,399,712** of claimed TVL that the graph does not believe.

Two further passes matter as much:

- **Neighbourhood expansion.** Any TVL floor excludes the shallowest pools, and
  those are the most contagious edges — a $30k TOKEN/SOL pool transmits almost
  perfectly. For every token you actually hold, Cascade queries
  `/tokens/{address}/pools` directly, so your own exposure is never left to a
  cutoff.
- **Closure**, over newly discovered counterparties, so a token whose USDC pair
  simply wasn't fetched doesn't appear to be pure SOL beta.

The discovery report is part of the deliverable, not debug output: a contagion
number is only as good as the completeness of the graph behind it, and
`frontier_tokens` says how much graph is still missing.

---

## Live monitoring

A tick arrives roughly every second per actively traded token, so the monitor
runs at two speeds:

- **Every tick** — fold in prices and depth. No solve.
- **On a trigger** — SOL past a threshold, *or* watched depth falling — re-solve
  and project. Debounced, so a burst gives one projection rather than fifty.

Measured: **0.3 ms median** per full-graph projection, against the spec's
one-second budget. That's what the linear all-orders solve buys.

The feed's `tr` field (total reserve across all pools) is more useful than it
looks: when LPs pull out mid-drawdown it falls, every edge touching that token
thins, and everything downstream transmits harder. Feeding it back means the
monitor watches the thing that makes cascades *accelerate*, not just prices. A
20% SOL move into a graph that has lost a third of its depth is a different event
from the same move yesterday.

```
$ cascade monitor --replay --max-ticks 25
[SOL moved -13.98%] SOL -13.98% -> portfolio -7.64%  (1 ms)  SOL -14.0%, T067 -14.0% ...
[SOL moved -16.53%] SOL -16.53% -> portfolio -9.07%  (0 ms)  SOL -16.5%, T067 -16.5% ...
25 ticks, 22 projection(s); median solve 0.3 ms
```

---

## Where CoinGecko is essential

| Endpoint | What it makes possible |
|---|---|
| `/onchain/pools/megafilter` | Builds the graph, including the thin long-tail pairs most vulnerable to contagion. Analyst+. |
| `/onchain/networks/{n}/tokens/{a}/pools` | Expands around held positions below the discovery floor. |
| `/onchain/.../ohlcv/{tf}` with **`currency=token`** | The calibration backbone. Returns the pool-internal ratio, which isolates transmission from the mechanism producing it. |
| `/coins/{id}/market_chart` | Clean aggregated SOL series for event detection — better than any single pool, which carries its own noise. |
| `/onchain/.../liquidity_events` | Pins the `lp_flight` term down from observation rather than assumption. |
| `/onchain/.../trades` | Reconstructs how a specific cascade spread. |
| WebSocket `OnchainSimpleTokenPrice` (G1) | Real-time detection; `tr` doubles as a live depth signal. |

The `currency=token` parameter is the one that changed the design. It's the
difference between inferring transmission from two noisy series and measuring it.

---

## What this does not do

Stated plainly, because a stress test that hides its assumptions is worse than
none.

- **Calibration compares a past window against today's reserves.** CoinGecko
  doesn't serve historical pool TVL directly, so attribution is only valid
  insofar as pool composition was similar. Event windows are capped to limit the
  drift; reconstructing historical TVL from `liquidity_events` is the rigorous
  fix and slots in behind the `Observation` type without touching the fitter.
- **CLMM tick distributions are inferred, not observed.** No endpoint exposes
  per-tick liquidity, so range width and in-range share are *calibrated
  parameters* with a documented physical meaning — not a fitted fudge.
- **The off-chain anchor is the crudest part of the model.** "Has a CoinGecko
  coin id" proxies for "has a real CEX market". Reading actual venue volume from
  `/coins/{id}/tickers` and scaling by it is the obvious refinement; it's
  isolated in one function for exactly that reason.
- **Diversification uses one systematic factor.** Adding hub tokens as extra
  axes without orthogonalising them against SOL would double-count, since those
  hubs are themselves largely SOL beta. One factor errs toward reporting *less*
  diversification — the safe direction.
- **The fee deadband is excluded from the non-linear fixed point.** It's a soft
  threshold on the arbitrage residual, and expressing it as a depth change
  creates a discontinuity that makes the iterate limit-cycle across the
  no-arbitrage boundary. Bounded by twice the swap fee against 15–30% shocks, so
  dropping it costs little and buys unconditional stability. It still applies in
  the exit-liquidity calculation, where gaps genuinely are that small.
- **A few pools sitting exactly on a range boundary chatter indefinitely.** That's
  a property of a non-smooth model, not a numerical failure — convergence is
  judged on RMS residual and the max is reported separately.
- **Shocks propagate instantaneously.** There is no notion of how long arbitrage
  takes, so this models the equilibrium after a shock, not the path to it.

One result worth flagging because it's counter-intuitive: **raising `lp_flight`
can make the modelled price move *smaller*.** A departing LP drains the pool
whose legs fell furthest — on a TOKEN/SOL pair, the SOL conduit itself, whose
geometric-mean decline dwarfs that of a TOKEN/USDC pair with one pinned leg. The
conduit thins faster than the floor, so the token's SOL beta falls. What
unambiguously worsens is the ability to leave. A price that looks better because
nobody can trade it is not good news, which is why exit slippage sits beside
every price move.

---

## Layout

```
src/cascade/
  types.py            Tokens, pools, DEX-family classification
  amm/
    base.py           The derivation: arbitrage depth from cost minimisation
    constant_product.py   L = R/4, closed form
    clmm.py           κ(b) = 1/(1−1/√(1+b)), two-regime cliff
    quoted.py         Oracle MMs (pass-through 0) and order books
    bonding.py        Launch curves
  graph/model.py      Sparse token-pool graph
  sim/
    transmission.py   Assemble W, solve all orders, hop decomposition
    cascade.py        Non-linear fixed point: regime breaks + drain
    live.py           WebSocket monitor
  portfolio/stress.py Attribution, exit liquidity, effective bets
  calibrate/
    events.py         Drawdown detection
    measure.py        β = 1 + δ_ratio/δ_SOL
    fit.py            Least squares + identifiability
    pipeline.py       Collection, and synthetic self-validation
  data/
    coingecko.py      Async client, rate limiting, caching
    discover.py       Bucketed TVL sweep
    parse.py          JSON:API → domain types
    fixtures.py       Synthetic Solana graph
  api/
    state.py          The graph, built once; BFS rings and base betas
    schemas.py        Wire format
    app.py            FastAPI routes; payload builders shared with the exporter
  cli.py

web/
  src/
    lib/
      layout.ts       Radial layout: radius = independence from SOL
      cascadeFrames.ts  The Neumann expansion, as something watchable
      color.ts        OKLab sampling of the token ramps
      api.ts          Live engine or pre-solved bundle, same interface
    components/
      GraphView.tsx   The force-directed graph and the cascade animation
      TrapdoorChart.tsx  What a linear model misses
      PortfolioPanel.tsx, TableView.tsx, Legend.tsx, HopTimeline.tsx
    styles/tokens.css CoinGecko's palette, snapped to the a11y gates
```

252 tests, including closed-form checks on every AMM curve, exact
hop-decomposition sums, parameter recovery, and a real-time latency budget.

## The graph view

```bash
pip install -e ".[api]"      # FastAPI + uvicorn
cascade serve                # engine on :8000, serves web/dist if built
cd web && npm install && npm run dev    # or Vite on :5173, proxying /api
```

The view is one picture and three panels. Nothing in the front end computes
physics: every number it draws comes from `cascade.sim` over HTTP, so the
picture and the CLI cannot disagree.

**Radius is the thesis.** The obvious layout — rings by hop distance from SOL —
draws one fat circle and says nothing, because 136 of the 138 tokens sit exactly
one pool from SOL. So distance from the centre is *independence*: a token that
inherits all of a SOL move sits on top of SOL, one that inherits none sits on
the rim. Radius is assigned by rank rather than by beta directly (the beta
distribution is far too concentrated to spend a canvas on linearly), and the
rings are labelled with the beta that actually falls on them, so distance
converts back into a number.

**The animation is the solution being assembled.** The solver already
decomposes its answer by hop — `per_hop[0]` is the imposed shock, `[1]` arrives
through a pool shared with SOL, `[2…]` is contagion proper — and that
decomposition *is* the Neumann expansion of (I − W)⁻¹. Playing it back in order
is not a sweep over the graph for effect; it is the series converging, with a
final step for the non-linear settle, which is the part the hop sum misses. The
scrubber steps through it, and `prefers-reduced-motion` skips straight to the
answer.

**Hosting without a Python runtime.** `cascade export-web` pre-solves a ladder
of scenarios into `web/public/data/bundle.json` (438 KiB, 14 levels), and the
front end reads the identical payloads it would have received from the API. The
alternative — reimplementing the solver in TypeScript — would mean two models
that drift apart. The slider snaps to the nearest exported level and says so.

### Colour

The palette is CoinGecko's published brand palette, snapped to the
data-visualization gates. Every hue is theirs; where a published hex could not
carry data safely, its OKLCH *hue* is held and only lightness moves. The
categorical order and those lightness steps came out of a search over orderings
and lightness assignments scored by a CVD validator, maximising brand fidelity
subject to a separation floor — two slots (Purple `#7A55FF`, Tongue `#FF7761`)
survive as their published hexes.

| Gate | Light (`#ffffff`) | Dark (`#0D1217`) |
|---|---|---|
| 7-slot adjacent CVD ΔE | 10.1 | 10.1 |
| 7-slot normal-vision ΔE | 19.0 | 18.8 |
| First 3, all-pairs CVD ΔE | 15.7 | 12.4 |

Target is ΔE ≥ 8 under protanopia and deuteranopia, with a hard floor of 15
unsimulated. Two consequences are recorded rather than hidden: all-pairs forms
cap at **three** series, because CoinGecko's yellow and orange measure ΔE 1.6
apart under deuteranopia and no reordering fixes it; and five light-mode slots
sit below 3:1 on white, which obligates a relief channel — the view ships direct
labels on every mark that matters and a full table view.

Three colour jobs, one at a time: **sequential** (one hue) for SOL beta,
**diverging** for price moves — collapsing to a single arm when nothing rises,
because a gain arm in a drawdown is a promise the picture cannot keep — and
**status** tokens, always with an icon and a label, for broken ranges and
untradeable positions. Structural role is carried by mark *shape*, not hue, so
hue stays on the data.

## Next

The engine, CLI and graph view are complete. Still to build:

- **Live calibration against real drawdowns**, the moment an Analyst key is in
  place. The pipeline, measurement and scoring are done and tested — `cascade
  calibrate --live` is the single command, and the self-test above exists so that
  a poor result can be attributed to the market rather than the fitter.
- **Historical TVL reconstruction** from `liquidity_events`, which removes the
  largest caveat in the calibration.
