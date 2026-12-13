from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from hierarchical_forecast.data.uncensoring import apply_cnb_uncensoring_and_exposure
from hierarchical_forecast.features.calendar_vn import build_vn_calendar


def build_feature_table_for_cutoff(
    hier_panel: pl.DataFrame,
    macro_funnel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    cutoff_date: date,
    origins: list[date],
    horizon: int = 28,
    use_uncensoring: bool = True,
) -> tuple[pl.DataFrame, list[str]]:
    """Build zero-leakage Feature Catalog v1.0 strictly from data <= cutoff_date.

    Returns (feature_frame, feature_columns) for all (unique_id, origin_date, h=1..horizon).
    """
    hist_raw = hier_panel.filter(pl.col("date") <= cutoff_date).sort(["unique_id", "date"])
    if use_uncensoring:
        hist = apply_cnb_uncensoring_and_exposure(hist_raw, cutoff_date=cutoff_date)
        y_src = "y_uncensored"
    else:
        hist = hist_raw.with_columns(
            pl.col("y").cast(pl.Float32).alias("y_uncensored"),
            pl.lit(1.0, dtype=pl.Float32).alias("exposure_weight"),
            (1.0 - pl.col("in_stock_ratio")).cast(pl.Float32).alias("broken_size_gap"),
        )
        y_src = "y"

    min_d = hist["date"].min()
    max_target_d = max(origins) + pl.duration(days=horizon) if isinstance(max(origins), pl.Expr) else None
    from datetime import timedelta

    cal_end = max(origins) + timedelta(days=horizon)
    cal = build_vn_calendar(min_d, cal_end)

    # Join calendar to history for De-Promo Cleaned Lags
    hist_cal = hist.join(
        cal.select(["date", "is_event_day", "is_weekend", "dow"]),
        on="date",
        how="left",
    ).with_columns(
        pl.when((pl.col("is_event_day") == 0) & (pl.col("in_stock_ratio") >= 0.85))
        .then(pl.col(y_src).cast(pl.Float32))
        .otherwise(pl.lit(None, dtype=pl.Float32))
        .alias("y_clean")
    )

    # Global macro funnel strictly <= cutoff_date
    f_hist = (
        macro_funnel.filter(pl.col("date") <= cutoff_date)
        .sort("date")
        .with_columns(
            (
                pl.col("atc_cnt").rolling_mean(3)
                / pl.col("atc_cnt").rolling_mean(14).clip(lower_bound=1.0)
            )
            .fill_null(1.0)
            .cast(pl.Float32)
            .alias("global_atc_vel_3v14"),
            (
                pl.col("atc_cnt").rolling_sum(7)
                / pl.col("purchase_cnt").rolling_sum(7).clip(lower_bound=1.0)
            )
            .fill_null(5.0)
            .cast(pl.Float32)
            .alias("global_cart_parking_7d"),
            (
                (pl.col("purchase_cnt").rolling_sum(28) + 5.0)
                / (pl.col("views_cnt").rolling_sum(28) + 200.0)
            )
            .fill_null(0.02)
            .cast(pl.Float32)
            .alias("global_cvr_eb_28d"),
            (
                pl.col("views_cnt").rolling_mean(7)
                / pl.col("views_cnt").rolling_mean(28).clip(lower_bound=1.0)
            )
            .fill_null(1.0)
            .cast(pl.Float32)
            .alias("global_views_vel_7v28"),
        )
        .select(
            [
                "date",
                "global_atc_vel_3v14",
                "global_cart_parking_7d",
                "global_cvr_eb_28d",
                "global_views_vel_7v28",
            ]
        )
    )

    # First active sale date & peak rolling demand per series (lifecycle features, strictly <= cutoff)
    snaps = (
        hist_cal.sort(["unique_id", "date"])
        .with_columns(
            # Group 1: Raw & De-Promo Cleaned Rolling Lags
            pl.col(y_src).rolling_mean(3).over("unique_id").cast(pl.Float32).alias("rm_3"),
            pl.col(y_src).rolling_mean(7).over("unique_id").cast(pl.Float32).alias("rm_7"),
            pl.col(y_src).rolling_mean(14).over("unique_id").cast(pl.Float32).alias("rm_14"),
            pl.col(y_src).rolling_mean(28).over("unique_id").cast(pl.Float32).alias("rm_28"),
            pl.col(y_src).rolling_mean(56).over("unique_id").cast(pl.Float32).alias("rm_56"),
            pl.col(y_src).rolling_std(7).over("unique_id").fill_null(0.0).cast(pl.Float32).alias("rs_7"),
            pl.col(y_src).rolling_std(28).over("unique_id").fill_null(0.0).cast(pl.Float32).alias("rs_28"),
            pl.col(y_src).rolling_max(28).over("unique_id").cast(pl.Float32).alias("rmax_28"),
            pl.col(y_src).rolling_quantile(0.90, window_size=28).over("unique_id").cast(pl.Float32).alias("rq90_28"),
            pl.col("y_clean").forward_fill().over("unique_id").rolling_mean(28).over("unique_id").cast(pl.Float32).alias("clean_rm_28"),
            pl.col("y_clean").forward_fill().over("unique_id").rolling_mean(56).over("unique_id").cast(pl.Float32).alias("clean_rm_56"),
            pl.col(y_src).shift(6).over("unique_id").cast(pl.Float32).alias("raw_lag_7"),
            pl.col(y_src).shift(13).over("unique_id").cast(pl.Float32).alias("raw_lag_14"),
            pl.col(y_src).shift(27).over("unique_id").cast(pl.Float32).alias("raw_lag_28"),
            # Intermittency & ADI proxies
            (pl.col("y") > 0).cast(pl.Float32).rolling_mean(7).over("unique_id").alias("nz_rate_7"),
            (pl.col("y") > 0).cast(pl.Float32).rolling_mean(28).over("unique_id").alias("nz_rate_28"),
            (pl.col("y") > 0).cast(pl.Float32).rolling_mean(56).over("unique_id").alias("nz_rate_56"),
            # Stock & Broken Size-Curve
            pl.col("in_stock_ratio").cast(pl.Float32).alias("isr_0"),
            pl.col("in_stock_ratio").rolling_mean(7).over("unique_id").cast(pl.Float32).alias("isr_7"),
            pl.col("in_stock_ratio").rolling_mean(28).over("unique_id").cast(pl.Float32).alias("isr_28"),
            pl.col("broken_size_gap").rolling_mean(7).over("unique_id").cast(pl.Float32).alias("broken_size_7"),
            pl.col("exposure_weight").rolling_mean(14).over("unique_id").cast(pl.Float32).alias("exp_w_14"),
            # Lifecycle cumulative stats
            pl.col(y_src).cum_max().over("unique_id").cast(pl.Float32).alias("peak_y_sofar"),
            pl.int_range(0, pl.len()).over("unique_id").cast(pl.Float32).alias("days_active"),
        )
        .with_columns(
            # Derived ratios & De-Promo Echo Killer
            (pl.col("rm_7") / (pl.col("rm_28") + 0.1)).cast(pl.Float32).alias("trend_7v28"),
            (pl.col("rm_14") / (pl.col("rm_56") + 0.1)).cast(pl.Float32).alias("trend_14v56"),
            (pl.col("raw_lag_7").fill_null(0.0) / (pl.col("clean_rm_28").fill_null(pl.col("rm_28")) + 0.1))
            .clip(upper_bound=5.0)
            .cast(pl.Float32)
            .alias("post_promo_echo_ratio"),
            (pl.col("rs_28") / (pl.col("rm_28") + 0.1)).cast(pl.Float32).alias("cv_28"),
            (pl.col("rm_7") / (pl.col("peak_y_sofar") + 0.1)).cast(pl.Float32).alias("recent_to_peak_ratio"),
            # Per-Series Dynamic Scale s_i(t0) strictly <= t0
            pl.max_horizontal(
                pl.col("clean_rm_28").fill_null(pl.col("rm_28")).fill_null(0.1),
                pl.lit(0.05, dtype=pl.Float32),
            ).alias("dyn_scale_t0"),
        )
        .filter(pl.col("date").is_in(origins))
        .join(f_hist, on="date", how="left")
        .rename({"date": "origin_date"})
    )

    # Static product / hierarchy attributes (many-to-one safe)
    spu_meta = (
        prod_dim.group_by("product_id")
        .agg(
            pl.col("list_price").median().cast(pl.Float32).alias("spu_list_price"),
            pl.col("sale_price").median().cast(pl.Float32).alias("spu_sale_price"),
            pl.col("unit_cost").median().cast(pl.Float32).alias("spu_unit_cost"),
            pl.len().cast(pl.Float32).alias("spu_n_skus"),
        )
        .with_columns(
            ((pl.col("spu_list_price") - pl.col("spu_sale_price")) / pl.col("spu_list_price").clip(lower_bound=1.0))
            .cast(pl.Float32)
            .alias("spu_base_disc_pct"),
            ((pl.col("spu_sale_price") - pl.col("spu_unit_cost")) / pl.col("spu_sale_price").clip(lower_bound=1.0))
            .cast(pl.Float32)
            .alias("spu_margin_pct"),
        )
    )

    snaps = (
        snaps.with_columns(
            pl.when(pl.col("level").is_in(["SPU", "SPU_WH"]))
            .then(pl.col("unique_id").str.split("::").list.get(1))
            .otherwise(pl.lit(None))
            .alias("_product_id"),
            pl.when(pl.col("unique_id").str.ends_with("::CENTRAL"))
            .then(pl.lit(1, dtype=pl.Int8))
            .when(pl.col("unique_id").str.ends_with("::STORE"))
            .then(pl.lit(0, dtype=pl.Int8))
            .otherwise(pl.lit(-1, dtype=pl.Int8))
            .alias("is_central_wh"),
            pl.col("level")
            .replace_strict(
                {"Total": 0, "Category": 1, "Category_Channel": 2, "SPU": 3, "SPU_WH": 4},
                default=4,
            )
            .cast(pl.Int8)
            .alias("level_id"),
        )
        .join(spu_meta, left_on="_product_id", right_on="product_id", how="left")
        .drop("_product_id")
        .with_columns(
            pl.col("spu_list_price").fill_null(0.0).log1p().cast(pl.Float32).alias("log_list_price"),
            pl.col("spu_base_disc_pct").fill_null(0.0).cast(pl.Float32),
            pl.col("spu_margin_pct").fill_null(0.0).cast(pl.Float32),
            pl.col("spu_n_skus").fill_null(0.0).cast(pl.Float32),
        )
    )

    # Cross with forecast horizons h = 1..horizon & join known-in-advance VN calendar
    h_df = pl.DataFrame({"h": list(range(1, horizon + 1))})
    pairs = (
        snaps.join(h_df, how="cross")
        .with_columns(
            (pl.col("origin_date") + pl.duration(days=pl.col("h"))).alias("target_date")
        )
        .join(cal, left_on="target_date", right_on="date", how="left")
        .with_columns(
            (pl.col("global_atc_vel_3v14") * pl.col("is_event_day")).cast(pl.Float32).alias("funnel_x_event"),
            (pl.col("rm_28") * pl.col("is_weekend")).cast(pl.Float32).alias("rm28_x_weekend"),
            (pl.col("rm_28") * pl.col("is_double_day")).cast(pl.Float32).alias("rm28_x_dd"),
            (pl.col("h") / float(horizon)).cast(pl.Float32).alias("h_norm"),
        )
    )

    feature_cols = [
        # History & De-Promo (17)
        "rm_3", "rm_7", "rm_14", "rm_28", "rm_56",
        "rs_7", "rs_28", "rmax_28", "rq90_28",
        "clean_rm_28", "clean_rm_56",
        "raw_lag_7", "raw_lag_14", "raw_lag_28",
        "trend_7v28", "trend_14v56", "post_promo_echo_ratio",
        # Intermittency, Stock & Lifecycle (10 — strictly stationary, no monotonic days_active)
        "cv_28", "nz_rate_7", "nz_rate_28", "nz_rate_56",
        "isr_0", "isr_7", "isr_28", "broken_size_7", "exp_w_14",
        "recent_to_peak_ratio",
        # Global Macro Funnel (regularized coarse signal to prevent origin_date memorization) & Interactions
        "funnel_x_event", "rm28_x_weekend", "rm28_x_dd",
        # Static Product / Hierarchy (6)
        "level_id", "is_central_wh", "log_list_price", "spu_base_disc_pct", "spu_margin_pct", "spu_n_skus",
        # Known-in-advance Stationary VN Calendar & Horizon (12) -> Exact 52 Features v1.0
        "h", "h_norm", "dow", "dom", "is_weekend", "is_double_day", "is_mega_sale",
        "is_payday", "is_holiday", "is_event_day", "sin_dow", "cos_dow",
    ]
    return pairs, feature_cols
