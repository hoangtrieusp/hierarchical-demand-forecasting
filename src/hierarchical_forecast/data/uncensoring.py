from __future__ import annotations

import numpy as np
import polars as pl


def apply_cnb_uncensoring_and_exposure(
    hier_panel: pl.DataFrame,
    cutoff_date,
    min_instock_floor: float = 0.25,
    max_uplift_cap: float = 2.5,
) -> pl.DataFrame:
    """Strict causal (< cutoff_date) exposure weighting & censored demand adjustment.

    When `in_stock_ratio` drops below 1.0 (partial or full stockout across sizes/warehouses),
    observed demand `y` is right-censored. Rather than hallucinating extreme values, we compute:
    1. `exposure_weight`: tau_{i,t} = max(min_instock_floor, in_stock_ratio) for weighted training.
    2. `y_uncensored`: conservative CNB-style expected latent demand for rolling lag calculation
       when stockout occurs, strictly capped at `max_uplift_cap` times series clean mean.
    """
    hist = hier_panel.filter(pl.col("date") <= cutoff_date).sort(["unique_id", "date"])

    # Clean in-stock baseline mean per series strictly <= cutoff_date
    clean_stats = (
        hist.filter(pl.col("in_stock_ratio") >= 0.90)
        .group_by("unique_id")
        .agg(pl.col("y").mean().alias("clean_mean_y"))
    )

    return (
        hist.join(clean_stats, on="unique_id", how="left")
        .with_columns(
            pl.col("clean_mean_y").fill_null(pl.col("y").mean().over("unique_id")).alias("clean_mean_y"),
            pl.col("in_stock_ratio").clip(lower_bound=min_instock_floor, upper_bound=1.0).alias("exposure_weight"),
        )
        .with_columns(
            pl.when(pl.col("in_stock_ratio") < 0.05)
            .then(pl.col("clean_mean_y").clip(lower_bound=0.0))
            .when(pl.col("in_stock_ratio") < 0.90)
            .then(
                pl.min_horizontal(
                    pl.col("y").cast(pl.Float64) / pl.col("in_stock_ratio").clip(lower_bound=0.25),
                    pl.col("clean_mean_y") * max_uplift_cap,
                )
            )
            .otherwise(pl.col("y").cast(pl.Float64))
            .cast(pl.Float32)
            .alias("y_uncensored"),
            (1.0 - pl.col("in_stock_ratio")).clip(lower_bound=0.0, upper_bound=1.0).cast(pl.Float32).alias("broken_size_gap"),
        )
        .drop("clean_mean_y")
    )
