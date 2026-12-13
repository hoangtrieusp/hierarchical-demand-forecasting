from __future__ import annotations

import polars as pl


def reconcile_bottom_up(
    preds: pl.DataFrame,
    prod_dim: pl.DataFrame,
    value_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Enforce exact Bottom-Up coherence across all 941 nodes.

    Tree 1 (Product/WH): SPU_WH (600) -> SPU (300) -> Category (8) -> Total (1).
    Tree 2 (Channel): Category_Channel (32) scaled proportionally to match Category (8).
    """
    cols = value_cols or ["y_hat", "q10", "q50", "q90"]
    cols = [c for c in cols if c in preds.columns]

    spu_to_cat = (
        prod_dim.select(["product_id", "category_id"]).unique()
    )

    spu_wh = (
        preds.filter(pl.col("level") == "SPU_WH")
        .with_columns(
            pl.col("unique_id").str.split("::").list.get(1).alias("product_id"),
        )
        .join(spu_to_cat, on="product_id", how="left", validate="m:1")
    )

    # Ensure non-negativity on bottom level
    spu_wh = spu_wh.with_columns([pl.col(c).clip(lower_bound=0.0) for c in cols])

    # Aggregate SPU_WH -> SPU (300)
    spu_agg = (
        spu_wh.group_by(["product_id", "date"])
        .agg([pl.col(c).sum().alias(c) for c in cols])
        .with_columns(
            pl.format("SPU::{}", pl.col("product_id")).alias("unique_id"),
            pl.lit("SPU").alias("level"),
        )
        .drop("product_id")
    )

    # Aggregate SPU_WH -> Category (8)
    cat_agg = (
        spu_wh.group_by(["category_id", "date"])
        .agg([pl.col(c).sum().alias(c) for c in cols])
        .with_columns(
            pl.format("CAT::{}", pl.col("category_id")).alias("unique_id"),
            pl.lit("Category").alias("level"),
        )
    )

    # Aggregate SPU_WH -> Total (1)
    tot_agg = (
        spu_wh.group_by("date")
        .agg([pl.col(c).sum().alias(c) for c in cols])
        .with_columns(
            pl.lit("TOTAL").alias("unique_id"),
            pl.lit("Total").alias("level"),
        )
    )

    # Scale Category_Channel (32) so sum over channels == Category (8) for each (category_id, date)
    cat_ch = (
        preds.filter(pl.col("level") == "Category_Channel")
        .with_columns(
            pl.col("unique_id").str.split("::").list.get(1).alias("category_id"),
            *[pl.col(c).clip(lower_bound=0.0) for c in cols],
        )
    )
    share_col = "y_hat" if "y_hat" in cols else cols[0]
    cat_ch_sums = cat_ch.group_by(["category_id", "date"]).agg(
        pl.col(share_col).sum().alias("_sum_share")
    )
    cat_targets = cat_agg.select(
        ["category_id", "date"] + [pl.col(c).alias(f"_tgt_{c}") for c in cols]
    )
    cat_ch_reconciled = (
        cat_ch.join(cat_ch_sums, on=["category_id", "date"], how="left")
        .join(cat_targets, on=["category_id", "date"], how="left")
        .with_columns(
            pl.when(pl.col("_sum_share") > 1e-12)
            .then(pl.col(share_col) / pl.col("_sum_share"))
            .otherwise(0.25)
            .alias("_ch_share")
        )
        .with_columns([(pl.col("_ch_share") * pl.col(f"_tgt_{c}")).alias(c) for c in cols])
        .select(["unique_id", "level", "date"] + cols)
    )

    out_cols = ["unique_id", "level", "date"] + cols
    return (
        pl.concat(
            [
                tot_agg.select(out_cols),
                cat_agg.select(out_cols),
                spu_agg.select(out_cols),
                spu_wh.select(out_cols),
                cat_ch_reconciled.select(out_cols),
            ]
        )
        .sort(["unique_id", "date"])
    )


def check_coherence_max_error(preds: pl.DataFrame, col: str = "y_hat") -> float:
    by_lvl = (
        preds.group_by(["date", "level"])
        .agg(pl.col(col).sum().alias("s"))
        .pivot(on="level", index="date", values="s")
    )
    max_err = 0.0
    for lvl in ["Category", "SPU", "SPU_WH", "Category_Channel"]:
        if lvl in by_lvl.columns and "Total" in by_lvl.columns:
            err = float((by_lvl["Total"] - by_lvl[lvl]).abs().max() or 0.0)
            max_err = max(max_err, err)
    return max_err
