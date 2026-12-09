"""Shared fixtures."""

from __future__ import annotations

import pytest

from cascade.amm import CurveParams
from cascade.data.discover import estimate_external_anchors
from cascade.data.fixtures import synthetic_pools, synthetic_portfolio
from cascade.graph.model import TokenGraph
from cascade.portfolio.stress import Position
from cascade.sim import transmission as tx
from cascade.types import Pool, Token


@pytest.fixture(autouse=True)
def hermetic_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test against a keyless, offline configuration.

    Without this the suite reads whatever ``.env`` the developer happens to
    have. That is not a theoretical problem: adding a real CoinGecko key made
    two CLI tests fail, because the commands they exercise take the degraded
    path only when no key is present -- and one of them would have started
    making live network calls from the test run.

    A test whose result depends on an untracked file is not a test. Settings
    are read once behind an ``lru_cache``, so the cache is cleared on the way
    in and on the way out, leaving the developer's own configuration intact
    for anything that runs after pytest.
    """
    from cascade.config import settings

    monkeypatch.setenv("COINGECKO_API_KEY", "")
    monkeypatch.setenv("COINGECKO_PLAN", "pro")
    monkeypatch.setenv("CASCADE_OFFLINE", "true")
    settings.cache_clear()
    yield
    settings.cache_clear()


@pytest.fixture(scope="session")
def params() -> CurveParams:
    return CurveParams()


@pytest.fixture
def fixture_graph() -> TokenGraph:
    graph = TokenGraph.from_pools(synthetic_pools())
    graph.external_anchor_usd = estimate_external_anchors(graph)
    return graph


@pytest.fixture
def fixture_system(fixture_graph: TokenGraph) -> tx.TransmissionSystem:
    return tx.build_system(fixture_graph)


@pytest.fixture
def fixture_positions() -> list[Position]:
    return [Position(mint=m, usd_value=v) for m, v in synthetic_portfolio().items()]


@pytest.fixture
def tok():
    def make(symbol: str, **kwargs) -> Token:
        return Token(address=f"Mint{symbol}", symbol=symbol, **kwargs)

    return make


@pytest.fixture
def pool_factory(tok):
    counter = {"n": 0}

    def make(base: str, quote: str, tvl: float, **kwargs) -> Pool:
        counter["n"] += 1
        return Pool(
            address=f"pool{counter['n']}",
            base=tok(base) if isinstance(base, str) else base,
            quote=tok(quote) if isinstance(quote, str) else quote,
            reserve_usd=tvl,
            base_price_usd=kwargs.pop("base_price_usd", 1.0),
            quote_price_usd=kwargs.pop("quote_price_usd", 1.0),
            volume_24h_usd=kwargs.pop("volume_24h_usd", tvl * 5.0),
            **kwargs,
        )

    return make
