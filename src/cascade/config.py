"""Runtime configuration, read from the environment or a ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings", "settings", "PROJECT_ROOT"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Everything Cascade needs to know about its environment.

    Offline by default. An unconfigured checkout runs the full engine against
    recorded fixtures rather than failing on a missing key, which keeps the
    maths testable and the demo reproducible without burning API credits.
    """

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"),
        env_prefix="",
        extra="ignore",
    )

    coingecko_api_key: str = ""
    coingecko_plan: str = "pro"
    """``pro`` or ``demo``. The demo tier has neither the megafilter nor the
    WebSocket, so :mod:`cascade.data.discover` falls back to per-network top-pool
    pagination and the live monitor falls back to REST polling."""

    cascade_offline: bool = True
    """Refuse all network access and read from ``data/fixtures`` instead."""

    cascade_cache_ttl: int = 900
    cascade_rpm: int = 450
    """Client-side request ceiling per minute. Kept under the Analyst plan's
    allowance so a full graph build cannot trip a 429 mid-pagination and leave a
    half-built adjacency matrix."""

    network: str = "solana"
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data")

    # -- derived ------------------------------------------------------------

    @property
    def is_pro(self) -> bool:
        return self.coingecko_plan.lower() == "pro"

    @property
    def base_url(self) -> str:
        return (
            "https://pro-api.coingecko.com/api/v3"
            if self.is_pro
            else "https://api.coingecko.com/api/v3"
        )

    @property
    def ws_url(self) -> str:
        return "wss://stream.coingecko.com/v1"

    @property
    def auth_header(self) -> dict[str, str]:
        if not self.coingecko_api_key:
            return {}
        name = "x-cg-pro-api-key" if self.is_pro else "x-cg-demo-api-key"
        return {name: self.coingecko_api_key}

    @property
    def has_key(self) -> bool:
        return bool(self.coingecko_api_key)

    @property
    def can_megafilter(self) -> bool:
        """The megafilter needs an Analyst-or-above key on the pro host."""
        return self.has_key and self.is_pro

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def fixture_dir(self) -> Path:
        return self.data_dir / "fixtures"

    @property
    def snapshot_dir(self) -> Path:
        return self.data_dir / "snapshots"


@lru_cache(maxsize=1)
def settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings()
