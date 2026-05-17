"""Shared fixtures for the test suite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from credit_risk_scoring import data_loading


@pytest.fixture(scope="session")
def synthetic_raw_dir(tmp_path_factory) -> Path:
    """Generate a tiny synthetic dataset in a session-scoped temp folder."""
    raw = tmp_path_factory.mktemp("raw")
    data_loading.generate_synthetic_sample(raw_dir=raw, n_rows=500, seed=123)
    return raw


@pytest.fixture(scope="session")
def application_df(synthetic_raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(synthetic_raw_dir / "application_train.csv")
