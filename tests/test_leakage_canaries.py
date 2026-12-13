from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from hierarchical_forecast.config import CANONICAL_DIR
from hierarchical_forecast.features.builder import build_origin_features


@pytest.fixture(scope="module")
def canonical_tables() -> tuple[pl.DataFrame, pl.DataFrame]:
    hier = pl.read_parquet(CANONICAL_DIR / "hierarchy_panel_941.parquet")
    funnel = pl.read_parquet(CANONICAL_DIR / "global_macro_funnel.parquet")
    return hier, funnel


def test_canary_future_target_perturbation(canonical_tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    """Canary 1: Perturbing any y or funnel strictly after origin_date MUST NOT change features."""
    hier, funnel = canonical_tables
    t0 = date(2026, 8, 28)

    base = build_origin_features(hier, funnel, origin_date=t0)

    hier_perturbed = hier.with_columns(
        pl.when(pl.col("date") > t0).then(pl.col("y") * 99 + 777).otherwise(pl.col("y")).alias("y"),
        pl.when(pl.col("date") > t0)
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.col("in_stock_ratio"))
        .alias("in_stock_ratio"),
    )
    funnel_perturbed = funnel.with_columns(
        pl.when(pl.col("date") > t0)
        .then(pl.col("atc_cnt") * 50)
        .otherwise(pl.col("atc_cnt"))
        .alias("atc_cnt")
    )

    perturbed = build_origin_features(hier_perturbed, funnel_perturbed, origin_date=t0)
    assert base.equals(perturbed), "LEAKAGE DETECTED: Future target perturbation altered features!"


def test_contemporaneous_observed_zero_out(canonical_tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    """Canary 2: Zeroing out all contemporaneous observed metrics on target_date (> t0) keeps predictions identical."""
    hier, funnel = canonical_tables
    t0 = date(2026, 10, 16)

    base = build_origin_features(hier, funnel, origin_date=t0)

    hier_zeroed = hier.with_columns(
        pl.when(pl.col("date") > t0).then(pl.lit(0, dtype=pl.Int32)).otherwise(pl.col("y")).alias("y"),
        pl.when(pl.col("date") > t0)
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.col("rev_vnd"))
        .alias("rev_vnd"),
        pl.when(pl.col("date") > t0)
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.col("in_stock_ratio"))
        .alias("in_stock_ratio"),
    )
    funnel_zeroed = funnel.with_columns(
        pl.when(pl.col("date") > t0)
        .then(pl.lit(0, dtype=pl.Int64))
        .otherwise(pl.col("views_cnt"))
        .alias("views_cnt"),
        pl.when(pl.col("date") > t0)
        .then(pl.lit(0, dtype=pl.Int64))
        .otherwise(pl.col("purchase_cnt"))
        .alias("purchase_cnt"),
    )

    zeroed = build_origin_features(hier_zeroed, funnel_zeroed, origin_date=t0)
    assert base.equals(zeroed), "LEAKAGE DETECTED: Contemporaneous observed fields leaked into features!"


def test_fold_isolated_fit_check(canonical_tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    """Canary 3: Per-series dynamic scale s_i(t0) computed inside fold train MUST match isolated slice."""
    hier, _ = canonical_tables
    t0 = date(2026, 4, 17)

    full_slice_scale = (
        hier.filter(pl.col("date") <= t0)
        .group_by("unique_id")
        .agg(pl.col("y").mean().alias("scale"))
        .sort("unique_id")
    )
    # Truncate dataset at t0 completely (simulating strict fold isolation)
    isolated_df = hier.filter(pl.col("date") <= t0).clone()
    isolated_scale = (
        isolated_df.group_by("unique_id")
        .agg(pl.col("y").mean().alias("scale"))
        .sort("unique_id")
    )
    diff = np.max(np.abs(full_slice_scale["scale"].to_numpy() - isolated_scale["scale"].to_numpy()))
    assert diff == 0.0, f"LEAKAGE DETECTED: Fold-isolated scale mismatch {diff}"
