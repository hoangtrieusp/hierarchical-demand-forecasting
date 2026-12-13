from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
from sklearn.kernel_ridge import KernelRidge


def predict_cold_start_dual_krr(
    hier_panel: pl.DataFrame,
    spu_embeddings: pl.DataFrame,
    prod_dim: pl.DataFrame,
    train_end: date,
    val_start: date,
    val_end: date,
    cold_spu_ids: list[str],
    alpha: float = 1.5,
    wise_weight: float = 0.65,
) -> pl.DataFrame:
    """Strict Leave-One-Group-Out Dual-Embedding Kernel Ridge Regression for Cold-Start Suite E.

    Trains strictly on warm SPUs (excluding `cold_spu_ids`) using <= train_end history,
    combining L2-normalized `emb_wise50` (0.65) + `emb_silhouette` (0.35) + standardized
    log_list_price & category one-hot to predict daily SPU demand rate, modulated by
    category DOW seasonality from warm SPUs.
    """
    train_df = hier_panel.filter(
        (pl.col("date") <= train_end) & (pl.col("level") == "SPU")
    ).with_columns(
        pl.col("unique_id").str.replace("SPU::", "").alias("product_id"),
        pl.col("date").dt.weekday().alias("dow"),
    )

    # Warm SPUs strictly exclude cold_spu_ids
    warm_spu_df = train_df.filter(~pl.col("product_id").is_in(cold_spu_ids))

    # Recent 56d mean demand per warm SPU (strictly <= train_end)
    recent_cut = train_df["date"].max()
    from datetime import timedelta

    cut56 = recent_cut - timedelta(days=56)
    warm_targets = (
        warm_spu_df.filter(pl.col("date") > cut56)
        .group_by("product_id")
        .agg(pl.col("y").mean().alias("mean_y_56"))
    )

    # Build SPU feature matrix from embeddings + price + category
    spu_meta = (
        prod_dim.group_by("product_id")
        .agg(
            pl.col("category_id").first().alias("category_id"),
            pl.col("list_price").median().alias("med_price"),
        )
        .join(spu_embeddings, on="product_id", how="inner")
        .sort("product_id")
    )

    cats = sorted(spu_meta["category_id"].unique().to_list())
    cat_to_idx = {c: i for i, c in enumerate(cats)}

    pids = spu_meta["product_id"].to_list()
    pid_to_cat = dict(zip(pids, spu_meta["category_id"].to_list()))

    w_emb = np.asarray(spu_meta["emb_wise50"].to_list(), dtype=np.float32)
    s_emb = np.asarray(spu_meta["emb_silhouette"].to_list(), dtype=np.float32)
    log_p = np.log1p(spu_meta["med_price"].to_numpy().astype(np.float32))
    log_p = (log_p - np.mean(log_p)) / (np.std(log_p) + 1e-6)

    cat_oh = np.zeros((len(pids), len(cats)), dtype=np.float32)
    for idx, c in enumerate(spu_meta["category_id"].to_list()):
        cat_oh[idx, cat_to_idx[c]] = 1.0

    X_all = np.hstack(
        [
            np.sqrt(wise_weight) * w_emb,
            np.sqrt(1.0 - wise_weight) * s_emb,
            0.35 * log_p[:, None],
            0.50 * cat_oh,
        ]
    )
    pid_to_row = {pid: i for i, pid in enumerate(pids)}

    warm_pids = [p for p in warm_targets["product_id"].to_list() if p in pid_to_row]
    warm_y_map = dict(zip(warm_targets["product_id"].to_list(), warm_targets["mean_y_56"].to_list()))
    X_tr = np.vstack([X_all[pid_to_row[p]] for p in warm_pids])
    y_tr = np.log1p(np.array([warm_y_map[p] for p in warm_pids], dtype=np.float64))

    krr = KernelRidge(alpha=alpha, kernel="rbf", gamma=0.5)
    krr.fit(X_tr, y_tr)

    # Category DOW profile from warm SPUs
    warm_with_cat = warm_spu_df.with_columns(
        pl.col("product_id").replace_strict(pid_to_cat, default="UNK").alias("category_id")
    )
    cat_dow = (
        warm_with_cat.group_by(["category_id", "dow"])
        .agg(pl.col("y").mean().alias("dow_mean"))
    )
    cat_base = (
        warm_with_cat.group_by("category_id")
        .agg(pl.col("y").mean().alias("cat_mean"))
    )
    cat_dow_mult = (
        cat_dow.join(cat_base, on="category_id", how="left")
        .with_columns(
            (pl.col("dow_mean") / pl.col("cat_mean").clip(lower_bound=1e-6))
            .clip(lower_bound=0.5, upper_bound=2.0)
            .alias("dow_mult")
        )
        .select(["category_id", "dow", "dow_mult"])
    )

    X_cs = np.vstack([X_all[pid_to_row[p]] for p in cold_spu_ids])
    base_rate = np.clip(np.expm1(krr.predict(X_cs)), 0.0, None)

    val_dates = pl.date_range(val_start, val_end, interval="1d", eager=True).alias("date")
    val_cal = pl.DataFrame({"date": val_dates}).with_columns(pl.col("date").dt.weekday().alias("dow"))

    cs_base_df = pl.DataFrame(
        {
            "product_id": cold_spu_ids,
            "unique_id": [f"SPU::{p}" for p in cold_spu_ids],
            "category_id": [pid_to_cat[p] for p in cold_spu_ids],
            "base_rate": base_rate,
        }
    )

    return (
        cs_base_df.join(val_cal, how="cross")
        .join(cat_dow_mult, on=["category_id", "dow"], how="left")
        .with_columns(
            (pl.col("base_rate") * pl.col("dow_mult").fill_null(1.0))
            .clip(lower_bound=0.0)
            .alias("y_hat")
        )
        .select(["unique_id", "date", "y_hat"])
        .sort(["unique_id", "date"])
    )
