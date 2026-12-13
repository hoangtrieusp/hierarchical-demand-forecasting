from __future__ import annotations

from datetime import date

import polars as pl


def build_origin_features(
    hier_panel: pl.DataFrame,
    macro_funnel: pl.DataFrame,
    origin_date: date,
    horizon: int = 28,
) -> pl.DataFrame:
    """Zero-leakage feature snapshot at cutoff origin_date (strictly <= origin_date)."""
    hist = hier_panel.filter(pl.col("date") <= origin_date).sort(["unique_id", "date"])
    funnel_hist = macro_funnel.filter(pl.col("date") <= origin_date).sort("date")

    # Series history summaries strictly <= origin_date
    series_feats = (
        hist.group_by(["unique_id", "level"])
        .agg(
            pl.col("y").tail(7).mean().cast(pl.Float32).alias("lag_mean_7d"),
            pl.col("y").tail(28).mean().cast(pl.Float32).alias("lag_mean_28d"),
            pl.col("y").tail(28).std().fill_null(0.0).cast(pl.Float32).alias("lag_std_28d"),
            pl.col("y").last().cast(pl.Float32).alias("y_at_t0"),
            pl.col("in_stock_ratio").tail(7).mean().cast(pl.Float32).alias("instock_mean_7d"),
            pl.col("in_stock_ratio").last().cast(pl.Float32).alias("instock_at_t0"),
        )
        .sort("unique_id")
    )

    # Global macro funnel strictly <= origin_date
    atc_3d = float(funnel_hist["atc_cnt"].tail(3).mean() or 0.0)
    atc_14d = float(funnel_hist["atc_cnt"].tail(14).mean() or 1.0)
    views_28d = float(funnel_hist["views_cnt"].tail(28).sum() or 1.0)
    purch_28d = float(funnel_hist["purchase_cnt"].tail(28).sum() or 0.0)
    global_atc_vel = atc_3d / max(atc_14d, 1.0)
    global_cvr_28d = purch_28d / max(views_28d, 1.0)

    # Expand across known-in-advance forecast horizons h = 1..horizon
    h_df = pl.DataFrame({"h": list(range(1, horizon + 1))}).with_columns(
        (pl.lit(origin_date) + pl.duration(days=pl.col("h"))).alias("target_date")
    ).with_columns(
        pl.col("target_date").dt.weekday().cast(pl.Int8).alias("dow"),
        pl.col("target_date").dt.day().cast(pl.Int8).alias("dom"),
        pl.col("target_date").dt.month().cast(pl.Int8).alias("month"),
        (
            (pl.col("target_date").dt.day() == pl.col("target_date").dt.month())
            & (pl.col("target_date").dt.month() >= 3)
        )
        .cast(pl.Int8)
        .alias("is_double_day"),
    )

    return series_feats.join(h_df, how="cross").with_columns(
        pl.lit(origin_date).alias("origin_date"),
        pl.lit(global_atc_vel, dtype=pl.Float32).alias("global_atc_velocity_3d_vs_14d_t0"),
        pl.lit(global_cvr_28d, dtype=pl.Float32).alias("global_cvr_eb_28d_t0"),
    )
