"""Shared fixtures."""

from __future__ import annotations

import pytest

from cascade.amm import CurveParams


@pytest.fixture(scope="session")
def params() -> CurveParams:
    return CurveParams()
