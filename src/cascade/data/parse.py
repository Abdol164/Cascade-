"""Parse CoinGecko's JSON:API onchain payloads into Cascade's domain types.

Kept separate from the HTTP client so it can be exercised against recorded
fixtures with no network and no key -- which is most of what the test suite does.

Every numeric field in these payloads arrives as a *string*, and several are
legitimately ``null``: ``market_cap_usd`` for unverified tokens,
``base_token_price_native_currency`` for pools the indexer has not fully priced.
Coercing them defensively here is what stops a single malformed pool from
poisoning an adjacency matrix built from thousands of them.
"""

from __future__ import annotations

from typing import Any

from cascade.types import DEFAULT_FEE_BPS, Pool, Token, classify_dex

__all__ = ["parse_pools", "parse_token", "to_float", "token_index"]


def to_float(value: Any, default: float = 0.0) -> float:
    """Coerce a CoinGecko numeric string to a float.

    >>> to_float("1257212.6821")
    1257212.6821
    >>> to_float(None), to_float(""), to_float("not a number")
    (0.0, 0.0, 0.0)
    >>> to_float(None, default=1.0)
    1.0
    """
    if value is None or value == "":
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    # NaN and the infinities are never meaningful reserves or prices.
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def parse_token(entry: dict[str, Any], network: str = "solana") -> Token | None:
    """Build a :class:`Token` from an ``included`` entry of type ``token``.

    >>> e = {"id": "solana_So111", "type": "token", "attributes": {
    ...     "address": "So111", "name": "Wrapped SOL", "symbol": "SOL",
    ...     "decimals": 9, "coingecko_coin_id": "solana"}}
    >>> t = parse_token(e)
    >>> t.symbol, t.decimals, t.coingecko_id
    ('SOL', 9, 'solana')
    """
    if entry.get("type") != "token":
        return None
    attrs = entry.get("attributes") or {}
    address = attrs.get("address")
    if not address:
        return None
    decimals = attrs.get("decimals")
    return Token(
        address=address,
        symbol=(attrs.get("symbol") or "")[:32] or address[:6],
        name=(attrs.get("name") or "")[:96],
        decimals=int(decimals) if isinstance(decimals, int) else 9,
        network=network,
        coingecko_id=attrs.get("coingecko_coin_id") or None,
    )


def token_index(payload: dict[str, Any], network: str = "solana") -> dict[str, Token]:
    """Index the payload's ``included`` tokens by their JSON:API id.

    Pool ``relationships`` reference tokens by this id -- ``solana_<mint>`` --
    rather than by address, so the index is what joins the two halves of the
    response.
    """
    out: dict[str, Token] = {}
    for entry in payload.get("included") or []:
        token = parse_token(entry, network=network)
        if token is not None:
            out[entry.get("id", "")] = token
    return out


def _dex_id(relationships: dict[str, Any]) -> str:
    data = (relationships.get("dex") or {}).get("data") or {}
    return data.get("id") or ""


def _related_id(relationships: dict[str, Any], name: str) -> str:
    data = (relationships.get(name) or {}).get("data") or {}
    return data.get("id") or ""


def _fallback_token(json_api_id: str, network: str) -> Token:
    """Last resort when ``include`` was omitted or the token is missing.

    The JSON:API id embeds the mint, so the graph can still place the node; it
    just has no symbol or decimals. Dropping the pool instead would silently
    delete edges, which is the worse failure for a contagion graph -- a missing
    edge understates connectivity, and understating connectivity is how a stress
    test ends up reassuring.
    """
    address = json_api_id.split("_", 1)[-1] if "_" in json_api_id else json_api_id
    return Token(address=address, symbol=address[:6], network=network)


def parse_pools(
    payload: dict[str, Any],
    network: str = "solana",
    *,
    extra_tokens: dict[str, Token] | None = None,
) -> list[Pool]:
    """Convert a megafilter / top-pools response into :class:`Pool` objects.

    ``extra_tokens`` lets a caller supply token metadata gathered from earlier
    pages, so later pages that reference an already-seen token still get its
    symbol even though ``included`` only carries each token once per response.

    >>> payload = {
    ...   "data": [{"id": "solana_poolA", "type": "pool", "attributes": {
    ...       "address": "poolA", "name": "BONK / SOL",
    ...       "base_token_price_usd": "0.00002",
    ...       "quote_token_price_usd": "200.0",
    ...       "quote_token_price_base_token": "10000000",
    ...       "reserve_in_usd": "1500000.5",
    ...       "volume_usd": {"h24": "250000"},
    ...       "transactions": {"h24": {"buys": 900, "sells": 700}},
    ...       "price_change_percentage": {"h24": "-7.5"},
    ...       "pool_created_at": "2024-01-01T00:00:00Z"},
    ...     "relationships": {
    ...       "base_token": {"data": {"id": "solana_bonk"}},
    ...       "quote_token": {"data": {"id": "solana_sol"}},
    ...       "dex": {"data": {"id": "raydium-clmm"}}}}],
    ...   "included": [
    ...     {"id": "solana_bonk", "type": "token", "attributes": {
    ...         "address": "bonkmint", "symbol": "BONK", "decimals": 5}},
    ...     {"id": "solana_sol", "type": "token", "attributes": {
    ...         "address": "So111", "symbol": "SOL", "decimals": 9}}]}
    >>> pools = parse_pools(payload)
    >>> p = pools[0]
    >>> p.base.symbol, p.quote.symbol, p.reserve_usd
    ('BONK', 'SOL', 1500000.5)
    >>> p.family.value, p.fee_bps
    ('clmm', 5.0)
    >>> p.tx_count_24h, p.price_change_pct["h24"]
    (1600, -7.5)
    """
    tokens = dict(extra_tokens or {})
    tokens.update(token_index(payload, network=network))

    pools: list[Pool] = []
    for entry in payload.get("data") or []:
        if entry.get("type") != "pool":
            continue
        attrs = entry.get("attributes") or {}
        rels = entry.get("relationships") or {}
        address = attrs.get("address")
        if not address:
            continue

        base_id = _related_id(rels, "base_token")
        quote_id = _related_id(rels, "quote_token")
        if not base_id or not quote_id:
            continue

        base = tokens.get(base_id) or _fallback_token(base_id, network)
        quote = tokens.get(quote_id) or _fallback_token(quote_id, network)

        dex_id = _dex_id(rels)
        family = classify_dex(dex_id)

        volume = attrs.get("volume_usd") or {}
        txs = (attrs.get("transactions") or {}).get("h24") or {}
        changes = attrs.get("price_change_percentage") or {}

        pools.append(
            Pool(
                address=address,
                base=base,
                quote=quote,
                reserve_usd=to_float(attrs.get("reserve_in_usd")),
                base_price_usd=to_float(attrs.get("base_token_price_usd")),
                quote_price_usd=to_float(attrs.get("quote_token_price_usd")),
                base_per_quote=to_float(attrs.get("quote_token_price_base_token")),
                dex_id=dex_id,
                family=family,
                fee_bps=DEFAULT_FEE_BPS.get(family, 25.0),
                volume_24h_usd=to_float(volume.get("h24")),
                tx_count_24h=int(to_float(txs.get("buys")) + to_float(txs.get("sells"))),
                created_at=attrs.get("pool_created_at"),
                network=network,
                price_change_pct={
                    horizon: to_float(changes.get(horizon))
                    for horizon in ("m5", "m15", "m30", "h1", "h6", "h24")
                    if changes.get(horizon) is not None
                },
            )
        )
    return pools
