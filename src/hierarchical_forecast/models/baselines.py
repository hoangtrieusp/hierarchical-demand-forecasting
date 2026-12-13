from __future__ import annotations

from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from statsforecast import StatsForecast
from statsforecast.models import TSB, DynamicOptimizedTheta, MSTL, SeasonalNaive

from hierarchical_forecast.reconciliation.bottom_up import reconcile_bottom_up


def _attach_empirical_quantiles(
    preds: pl.DataFrame,
    train_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach simple symmetric/non-negative residual spread quantiles for point-only baselines."""
    # Compute per-series 28d std strictly on train_df (zero leakage)
    spread = (
        train_df.sort(["unique_id", "date"])
        .group_by("unique_id")
        .agg(pl.col("y").tail(28).std().fill_null(0.0).alias("s28"))
    )
    return (
        preds.join(spread, on="unique_id", how="left")
        .with_columns(
            pl.col("y_hat").clip(lower_bound=0.0).alias("y_hat"),
            (pl.col("y_hat") - 1.2816 * pl.col("s28").fill_null(0.0))
            .clip(lower_bound=0.0)
            .alias("q10"),
            pl.col("y_hat").clip(lower_bound=0.0).alias("q50"),
            (pl.col("y_hat") + 1.2816 * pl.col("s28").fill_null(0.0))
            .clip(lower_bound=0.0)
            .alias("q90"),
        )
        .drop("s28")
    )


def predict_m0_seasonal_naive(
    hier_panel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    train_end: date,
    val_start: date,
    val_end: date,
) -> pl.DataFrame:
    """M0 Anchor: 7-day SeasonalNaive + BottomUp."""
    train_df = hier_panel.filter(pl.col("date") <= train_end).sort(["unique_id", "date"])
    last7 = (
        train_df.filter(pl.col("date") > train_end - timedelta(days=7))
        .with_columns(pl.col("date").dt.weekday().alias("dow"))
        .select(["unique_id", "level", "dow", pl.col("y").cast(pl.Float64).alias("y_hat")])
    )
    val_dates = pl.date_range(val_start, val_end, interval="1d", eager=True).alias("date")
    val_cal = pl.DataFrame({"date": val_dates}).with_columns(pl.col("date").dt.weekday().alias("dow"))

    raw_preds = (
        last7.join(val_cal, on="dow", how="inner")
        .select(["unique_id", "level", "date", "y_hat"])
    )
    raw_preds = _attach_empirical_quantiles(raw_preds, train_df)
    return reconcile_bottom_up(raw_preds, prod_dim)


def predict_m1_statsforecast(
    hier_panel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    train_end: date,
    val_start: date,
    val_end: date,
) -> pl.DataFrame:
    """M1 Statistical Baseline: StatsForecast (MSTL for Macro/Mid, DOT for Smooth, TSB for Intermittent) + BottomUp."""
    horizon = (val_end - val_start).days + 1
    train_df = hier_panel.filter(pl.col("date") <= train_end).sort(["unique_id", "date"])

    # Classify series into Macro/Mid vs Smooth vs Intermittent strictly on train_df
    stats_meta = (
        train_df.group_by(["unique_id", "level"])
        .agg(
            (pl.col("y") > 0).mean().alias("nz_rate"),
            pl.col("y").mean().alias("mean_y"),
        )
    )
    macro_ids = stats_meta.filter(
        pl.col("level").is_in(["Total", "Category", "Category_Channel"])
    )["unique_id"].to_list()
    smooth_ids = stats_meta.filter(
        (~pl.col("unique_id").is_in(macro_ids)) & (pl.col("nz_rate") >= 0.35)
    )["unique_id"].to_list()
    inter_ids = stats_meta.filter(
        (~pl.col("unique_id").is_in(macro_ids)) & (pl.col("nz_rate") < 0.35)
    )["unique_id"].to_list()

    def _run_sf(ids: list[str], model, col_name: str) -> pl.DataFrame:
        if not ids:
            return pl.DataFrame(schema={"unique_id": pl.String, "date": pl.Date, "y_hat": pl.Float64})
        sub = (
            train_df.filter(pl.col("unique_id").is_in(ids))
            .select([pl.col("unique_id"), pl.col("date").alias("ds"), pl.col("y").cast(pl.Float64)])
            .to_pandas()
        )
        sub["ds"] = pd.to_datetime(sub["ds"])
        sf = StatsForecast(models=[model], freq="D", n_jobs=-1)
        fc = sf.forecast(df=sub, h=horizon)
        out = pl.from_pandas(fc[["unique_id", "ds", col_name]]).rename(
            {"ds": "date", col_name: "y_hat"}
        ).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("y_hat").fill_nan(0.0).fill_null(0.0).clip(lower_bound=0.0),
        )
        return out

    fc_macro = _run_sf(macro_ids, MSTL(season_length=7, trend_forecaster=DynamicOptimizedTheta(season_length=1)), "MSTL")
    fc_smooth = _run_sf(smooth_ids, DynamicOptimizedTheta(season_length=7), "DynamicOptimizedTheta")
    fc_inter = _run_sf(inter_ids, TSB(alpha_d=0.2, alpha_p=0.2), "TSB")

    lvl_map = train_df.select(["unique_id", "level"]).unique()
    raw_preds = (
        pl.concat([fc_macro, fc_smooth, fc_inter])
        .join(lvl_map, on="unique_id", how="left")
        .select(["unique_id", "level", "date", "y_hat"])
    )
    raw_preds = _attach_empirical_quantiles(raw_preds, train_df)
    return reconcile_bottom_up(raw_preds, prod_dim)


def _build_basic_lag_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Fast vectorized basic features for Round 1 M2 Raw Direct-Global LGBM (strictly causal)."""
    return (
        df.sort(["unique_id", "date"])
        .with_columns(
            pl.col("y").shift(7).over("unique_id").alias("lag_7"),
            pl.col("y").shift(14).over("unique_id").alias("lag_14"),
            pl.col("y").shift(28).over("unique_id").alias("lag_28"),
            pl.col("y").shift(1).rolling_mean(7).over("unique_id").alias("roll_mean_7"),
            pl.col("y").shift(1).rolling_mean(28).over("unique_id").alias("roll_mean_28"),
            pl.col("y").shift(1).rolling_std(28).over("unique_id").alias("roll_std_28"),
            pl.col("in_stock_ratio").shift(1).over("unique_id").alias("instock_lag1"),
            pl.col("date").dt.weekday().cast(pl.Int8).alias("dow"),
            pl.col("date").dt.day().cast(pl.Int8).alias("dom"),
            pl.col("date").dt.month().cast(pl.Int8).alias("month"),
            (
                (pl.col("date").dt.day() == pl.col("date").dt.month())
                & (pl.col("date").dt.month() >= 3)
            )
            .cast(pl.Int8)
            .alias("is_double_day"),
        )
    )


def predict_m2_lgbm_raw(
    hier_panel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    train_end: date,
    val_start: date,
    val_end: date,
) -> pl.DataFrame:
    """M2 Raw Direct-Global 2-Regime LGBM (Tweedie p=1.25 Macro / p=1.65 SPU) + BottomUp.

    Uses strict direct-horizon features frozen at cutoff t0 (zero leakage into val window).
    """
    train_df = hier_panel.filter(pl.col("date") <= train_end).sort(["unique_id", "date"])
    horizon = (val_end - val_start).days + 1

    # Build direct multi-horizon training set from historical origins strictly <= train_end - horizon
    # Sample origins every 7 days for speed in Round 1 baseline (plus last 28 days every 2 days)
    all_train_dates = sorted(train_df["date"].unique().to_list())
    min_origin_idx = 28
    max_origin_idx = len(all_train_dates) - horizon - 1
    origins = [
        all_train_dates[i]
        for i in range(min_origin_idx, max_origin_idx + 1)
        if (i % 7 == 0) or (i >= max_origin_idx - 21 and i % 2 == 0)
    ]

    # Precompute daily snapshot stats per (unique_id, date) strictly <= date
    snaps = (
        train_df.with_columns(
            pl.col("y").rolling_mean(7).over("unique_id").cast(pl.Float32).alias("rm7"),
            pl.col("y").rolling_mean(28).over("unique_id").cast(pl.Float32).alias("rm28"),
            pl.col("y").rolling_std(28).over("unique_id").fill_null(0.0).cast(pl.Float32).alias("rs28"),
            pl.col("y").rolling_mean(56).over("unique_id").cast(pl.Float32).alias("rm56"),
            (pl.col("y") > 0).cast(pl.Float32).rolling_mean(28).over("unique_id").alias("nz28"),
            pl.col("in_stock_ratio").rolling_mean(7).over("unique_id").cast(pl.Float32).alias("isr7"),
            pl.col("in_stock_ratio").cast(pl.Float32).alias("isr0"),
        )
        .select(["unique_id", "level", "date", "rm7", "rm28", "rs28", "rm56", "nz28", "isr7", "isr0"])
    )

    h_tbl = pl.DataFrame({"h": list(range(1, horizon + 1))})
    origin_snaps = snaps.filter(pl.col("date").is_in(origins)).rename({"date": "origin_date"})
    train_pairs = (
        origin_snaps.join(h_tbl, how="cross")
        .with_columns(
            (pl.col("origin_date") + pl.duration(days=pl.col("h"))).alias("target_date")
        )
        .join(
            train_df.select(["unique_id", pl.col("date").alias("target_date"), "y"]),
            on=["unique_id", "target_date"],
            how="inner",
        )
        .with_columns(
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
    )

    # Inference snapshot at origin_date = train_end
    val_pairs = (
        snaps.filter(pl.col("date") == train_end)
        .rename({"date": "origin_date"})
        .join(h_tbl, how="cross")
        .with_columns(
            (pl.col("origin_date") + pl.duration(days=pl.col("h"))).alias("target_date")
        )
        .with_columns(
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
    )

    feat_cols = ["rm7", "rm28", "rs28", "rm56", "nz28", "isr7", "isr0", "h", "dow", "dom", "month", "is_double_day"]
    macro_lvls = ["Total", "Category", "Category_Channel"]

    preds_parts: list[pl.DataFrame] = []
    for is_macro, p_val, n_est in [(True, 1.25, 250), (False, 1.65, 300)]:
        cond_tr = pl.col("level").is_in(macro_lvls) if is_macro else ~pl.col("level").is_in(macro_lvls)
        tr_sub = train_pairs.filter(cond_tr).drop_nulls(subset=["rm28", "y"])
        va_sub = val_pairs.filter(cond_tr)

        X_tr = tr_sub.select(feat_cols).to_numpy()
        y_tr = tr_sub["y"].to_numpy().astype(np.float32)
        X_va = va_sub.select(feat_cols).to_numpy()

        model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=p_val,
            n_estimators=n_est,
            learning_rate=0.05,
            num_leaves=31 if is_macro else 63,
            min_child_samples=20 if is_macro else 50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        y_hat = np.clip(model.predict(X_va), 0.0, None)

        # Quantile models for q10, q50, q90 on SPU / Macro
        q_preds = {}
        for q_name, alpha in [("q10", 0.10), ("q50", 0.50), ("q90", 0.90)]:
            qm = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            qm.fit(X_tr, y_tr)
            q_preds[q_name] = np.clip(qm.predict(X_va), 0.0, None)

        # Enforce non-crossing quantiles q10 <= q50 <= q90
        q_mat = np.sort(np.vstack([q_preds["q10"], q_preds["q50"], q_preds["q90"]]), axis=0)

        preds_parts.append(
            va_sub.select(["unique_id", "level", pl.col("target_date").alias("date")]).with_columns(
                pl.Series("y_hat", y_hat),
                pl.Series("q10", q_mat[0]),
                pl.Series("q50", q_mat[1]),
                pl.Series("q90", q_mat[2]),
            )
        )

    raw_preds = pl.concat(preds_parts)
    return reconcile_bottom_up(raw_preds, prod_dim)
