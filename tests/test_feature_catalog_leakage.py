from __future__ import annotations

from datetime import date

import polars as pl

from hierarchical_forecast.config import CANONICAL_DIR
from hierarchical_forecast.features.feature_catalog_v1 import build_feature_table_for_cutoff


def test_feature_catalog_v1_zero_future_leakage() -> None:
    hier = pl.read_parquet(CANONICAL_DIR / "hierarchy_panel_941.parquet")
    funnel = pl.read_parquet(CANONICAL_DIR / "global_macro_funnel.parquet")
    prod_dim = pl.read_parquet(CANONICAL_DIR / "product_dim.parquet")

    t0 = date(2026, 8, 28)
    base_df, feat_cols = build_feature_table_for_cutoff(
        hier, funnel, prod_dim, cutoff_date=t0, origins=[t0], horizon=28
    )

    hier_mut = hier.with_columns(
        pl.when(pl.col("date") > t0).then(pl.col("y") * 50 + 123).otherwise(pl.col("y")).alias("y"),
        pl.when(pl.col("date") > t0)
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.col("in_stock_ratio"))
        .alias("in_stock_ratio"),
    )
    funnel_mut = funnel.with_columns(
        pl.when(pl.col("date") > t0)
        .then(pl.col("atc_cnt") * 99)
        .otherwise(pl.col("atc_cnt"))
        .alias("atc_cnt")
    )

    mut_df, _ = build_feature_table_for_cutoff(
        hier_mut, funnel_mut, prod_dim, cutoff_date=t0, origins=[t0], horizon=28
    )

    assert base_df.select(feat_cols).equals(
        mut_df.select(feat_cols)
    ), "LEAKAGE DETECTED in Feature Catalog v1.0!"
