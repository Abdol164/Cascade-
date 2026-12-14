---
title: Cascade Engine
emoji: 🦎
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
short_description: Cross-token contagion engine over live Solana liquidity
---

# Cascade — engine

The solver behind [cascade-contagion.vercel.app](https://cascade-contagion.vercel.app),
running as a service so the front end can ask for arbitrary scenarios rather
than reading a pre-solved ladder.

This Space serves JSON only; the interface is on Vercel, which proxies `/api`
here.

| Route | What it answers |
|---|---|
| `GET /api/health` | always 200 — readiness, graph age, last build error |
| `GET /api/meta` | provenance: source, note, token and pool counts |
| `GET /api/graph` | the contagion graph: nodes, edges, SOL betas |
| `POST /api/scenario` | solve one shock: `{sol_pct, lp_flight}` |
| `POST /api/portfolio` | stress a wallet under that shock |
| `GET /api/sweep` | portfolio loss across a ladder of shock sizes |
| `GET /api/trapdoor` | the token whose loss most exceeds its linear estimate |

**First boot takes minutes.** Startup is a discovery sweep of Solana liquidity —
hundreds of paged CoinGecko requests — so the port opens immediately and the
routes answer `503` with `Retry-After` until a graph exists. `/api/health` is
200 throughout and tells you where it is. The graph then rebuilds every 30
minutes.

Source: [github.com/Abdol164/Cascade-](https://github.com/Abdol164/Cascade-)
