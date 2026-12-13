from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from hierarchical_forecast.config import (
    CANONICAL_DIR,
    CATALOG_EMBEDDINGS_PATH,
    DATA_END_DATE,
    DATA_START_DATE,
    RAW_PROCESSED_DIR,
)


def build_canonical_datasets(
    raw_dir: Path = RAW_PROCESSED_DIR,
    out_dir: Path = CANONICAL_DIR,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    orders = pl.read_parquet(raw_dir / "orders.parquet")
    items = pl.read_parquet(raw_dir / "order_items.parquet")
    ledger = pl.read_parquet(raw_dir / "inventory_ledger.parquet")
    funnel = pl.read_parquet(raw_dir / "daily_funnel_agg.parquet")
    products = pl.read_parquet(raw_dir / "products.parquet")
    variants = pl.read_parquet(raw_dir / "product_variants.parquet")
    categories = pl.read_parquet(raw_dir / "categories.parquet")
    emb = pl.read_parquet(CATALOG_EMBEDDINGS_PATH)

    # 1. Commercial warehouse dimension (Central = largest fulfillment WH)
    wh_counts = (
        orders.group_by("warehouse_id")
        .len()
        .sort("len", descending=True)
        .with_row_index("rank")
        .with_columns(
            pl.when(pl.col("rank") == 0)
            .then(pl.lit("CENTRAL"))
            .otherwise(pl.lit("STORE"))
            .alias("wh_type"),
            pl.when(pl.col("rank") == 0)
            .then(pl.lit("WH_CENTRAL"))
            .otherwise(pl.format("WH_STORE_{}", pl.col("rank")))
            .alias("wh_code"),
        )
        .select(["warehouse_id", "wh_code", "wh_type", "len"])
    )
    comm_wh_ids = wh_counts["warehouse_id"].to_list()
    wh_dim_path = out_dir / "warehouse_dim.parquet"
    wh_counts.write_parquet(wh_dim_path)

    # 2. Product / SKU dimension
    sku_dim = (
        variants.select(
            [
                pl.col("id").alias("variant_id"),
                "product_id",
                "sku",
                "color",
                "size",
                "list_price",
                "sale_price",
                "unit_cost",
            ]
        )
        .join(
            products.select(
                [
                    pl.col("id").alias("product_id"),
                    "category_id",
                    "spu_code",
                    pl.col("created_at").alias("spu_created_at"),
                ]
            ),
            on="product_id",
            how="left",
            validate="m:1",
        )
        .join(
            categories.select([pl.col("id").alias("category_id"), pl.col("slug").alias("category_slug")]),
            on="category_id",
            how="left",
            validate="m:1",
        )
    )
    prod_dim_path = out_dir / "product_dim.parquet"
    sku_dim.write_parquet(prod_dim_path)

    # 3. Mean-pooled & L2-normalized SPU embeddings (300 rows, many_to_one safe)
    emb_rows = []
    for pid, grp in emb.group_by("product_id", maintain_order=True):
        w = np.asarray(grp["emb_wise50_hflip"].to_list(), dtype=np.float32).mean(axis=0)
        s = np.asarray(grp["emb_silhouette"].to_list(), dtype=np.float32).mean(axis=0)
        w = w / (np.linalg.norm(w) + 1e-12)
        s = s / (np.linalg.norm(s) + 1e-12)
        emb_rows.append(
            {
                "product_id": pid[0],
                "emb_wise50": w.tolist(),
                "emb_silhouette": s.tolist(),
            }
        )
    spu_emb = pl.DataFrame(emb_rows).sort("product_id")
    emb_path = out_dir / "spu_embeddings.parquet"
    spu_emb.write_parquet(emb_path)

    # 4. Valid gross demand (COMPLETED + RETURNED, wall-clock business date)
    valid_orders = (
        orders.filter(pl.col("status").is_in(["COMPLETED", "RETURNED"]))
        .with_columns(
            pl.col("created_at").str.to_datetime(time_zone="UTC").dt.date().alias("date")
        )
        .select(["id", "date", "warehouse_id", "channel", "status"])
    )
    valid_lines = (
        items.join(valid_orders, left_on="order_id", right_on="id", how="inner")
        .join(
            sku_dim.select(["variant_id", "product_id", "category_id", "list_price"]),
            on="variant_id",
            how="left",
            validate="m:1",
        )
        .join(wh_counts.select(["warehouse_id", "wh_type"]), on="warehouse_id", how="left")
    )

    # Daily SKU x WH sales
    daily_sales = (
        valid_lines.group_by(["date", "variant_id", "warehouse_id"])
        .agg(
            pl.col("qty").sum().cast(pl.Int32).alias("gross_units"),
            (pl.col("qty") * pl.col("unit_price")).sum().cast(pl.Float64).alias("gross_rev_vnd"),
            pl.col("unit_price").mean().cast(pl.Float32).alias("avg_unit_price"),
            pl.col("voucher_discount_allocated").sum().cast(pl.Float64).alias("voucher_disc_vnd"),
        )
    )

    # 5. Reconstruct SOD stock (zero-leakage start-of-day stock) per (date, variant_id, warehouse_id)
    comm_ledger = (
        ledger.filter(pl.col("warehouse_id").is_in(comm_wh_ids))
        .with_columns(
            pl.col("created_at").str.to_datetime(time_zone="UTC").dt.date().alias("date")
        )
    )
    opening = (
        comm_ledger.filter(pl.col("reason") == "OPENING_STOCK")
        .group_by(["variant_id", "warehouse_id"])
        .agg(pl.col("delta_on_hand").sum().cast(pl.Int32).alias("open_qty"))
    )
    daily_delta = (
        comm_ledger.filter(pl.col("reason") != "OPENING_STOCK")
        .group_by(["date", "variant_id", "warehouse_id"])
        .agg(pl.col("delta_on_hand").sum().cast(pl.Int32).alias("delta_qty"))
    )

    all_dates = pl.date_range(
        date.fromisoformat(DATA_START_DATE),
        date.fromisoformat(DATA_END_DATE),
        interval="1d",
        eager=True,
    ).alias("date")
    sku_wh_grid = (
        sku_dim.select(["variant_id", "product_id", "category_id", "list_price"])
        .join(wh_counts.select(["warehouse_id", "wh_type"]), how="cross")
    )
    full_grid = pl.DataFrame({"date": all_dates}).join(sku_wh_grid, how="cross")

    sku_wh_panel = (
        full_grid.join(opening, on=["variant_id", "warehouse_id"], how="left")
        .join(daily_delta, on=["date", "variant_id", "warehouse_id"], how="left")
        .join(daily_sales, on=["date", "variant_id", "warehouse_id"], how="left")
        .with_columns(
            pl.col("open_qty").fill_null(0),
            pl.col("delta_qty").fill_null(0),
            pl.col("gross_units").fill_null(0).cast(pl.Int32),
            pl.col("gross_rev_vnd").fill_null(0.0).cast(pl.Float32),
            pl.col("voucher_disc_vnd").fill_null(0.0).cast(pl.Float32),
        )
        .sort(["variant_id", "warehouse_id", "date"])
        .with_columns(
            (
                pl.col("open_qty")
                + pl.col("delta_qty")
                .cum_sum()
                .over(["variant_id", "warehouse_id"])
                - pl.col("delta_qty")
            )
            .clip(lower_bound=0)
            .cast(pl.Int32)
            .alias("sod_stock")
        )
        .with_columns((pl.col("sod_stock") > 0).cast(pl.Int8).alias("in_stock"))
        .drop(["open_qty", "delta_qty"])
    )
    sku_panel_path = out_dir / "daily_sku_wh_panel.parquet"
    sku_wh_panel.write_parquet(sku_panel_path)

    # 6. Build 941-node Hierarchy Panel:
    # Total (1) + Category (8) + SPU (300) + SPU x WH_Type (600) + Category x Channel (32) = 941
    date_df = pl.DataFrame({"date": all_dates})

    # Level 0: Total (1)
    lvl_total = (
        sku_wh_panel.group_by("date")
        .agg(
            pl.col("gross_units").sum().alias("y"),
            pl.col("gross_rev_vnd").sum().alias("rev_vnd"),
            pl.col("in_stock").mean().cast(pl.Float32).alias("in_stock_ratio"),
        )
        .with_columns(
            pl.lit("TOTAL").alias("unique_id"),
            pl.lit("Total").alias("level"),
        )
    )

    # Level 1: Category (8)
    lvl_cat = (
        sku_wh_panel.group_by(["date", "category_id"])
        .agg(
            pl.col("gross_units").sum().alias("y"),
            pl.col("gross_rev_vnd").sum().alias("rev_vnd"),
            pl.col("in_stock").mean().cast(pl.Float32).alias("in_stock_ratio"),
        )
        .with_columns(
            pl.format("CAT::{}", pl.col("category_id")).alias("unique_id"),
            pl.lit("Category").alias("level"),
        )
        .drop("category_id")
    )

    # Level 2: SPU (300)
    lvl_spu = (
        sku_wh_panel.group_by(["date", "product_id"])
        .agg(
            pl.col("gross_units").sum().alias("y"),
            pl.col("gross_rev_vnd").sum().alias("rev_vnd"),
            pl.col("in_stock").mean().cast(pl.Float32).alias("in_stock_ratio"),
        )
        .with_columns(
            pl.format("SPU::{}", pl.col("product_id")).alias("unique_id"),
            pl.lit("SPU").alias("level"),
        )
        .drop("product_id")
    )

    # Level 3: SPU x WH_Type (600)
    lvl_spu_wh = (
        sku_wh_panel.group_by(["date", "product_id", "wh_type"])
        .agg(
            pl.col("gross_units").sum().alias("y"),
            pl.col("gross_rev_vnd").sum().alias("rev_vnd"),
            pl.col("in_stock").mean().cast(pl.Float32).alias("in_stock_ratio"),
        )
        .with_columns(
            pl.format("SPU_WH::{}::{}", pl.col("product_id"), pl.col("wh_type")).alias("unique_id"),
            pl.lit("SPU_WH").alias("level"),
        )
        .drop(["product_id", "wh_type"])
    )

    # Branch: Category x Channel (32)
    channels = sorted(orders["channel"].unique().to_list())
    cat_ch_grid = (
        date_df.join(categories.select([pl.col("id").alias("category_id")]), how="cross")
        .join(pl.DataFrame({"channel": channels}), how="cross")
    )
    cat_ch_sales = (
        valid_lines.group_by(["date", "category_id", "channel"])
        .agg(
            pl.col("qty").sum().cast(pl.Int32).alias("y"),
            (pl.col("qty") * pl.col("unit_price")).sum().cast(pl.Float32).alias("rev_vnd"),
        )
    )
    cat_instock = (
        sku_wh_panel.group_by(["date", "category_id"])
        .agg(pl.col("in_stock").mean().cast(pl.Float32).alias("in_stock_ratio"))
    )
    lvl_cat_ch = (
        cat_ch_grid.join(cat_ch_sales, on=["date", "category_id", "channel"], how="left")
        .join(cat_instock, on=["date", "category_id"], how="left")
        .with_columns(
            pl.col("y").fill_null(0).cast(pl.Int32),
            pl.col("rev_vnd").fill_null(0.0).cast(pl.Float32),
            pl.format("CAT_CH::{}::{}", pl.col("category_id"), pl.col("channel")).alias("unique_id"),
            pl.lit("Category_Channel").alias("level"),
        )
        .select(["date", "y", "rev_vnd", "in_stock_ratio", "unique_id", "level"])
    )

    hier_panel = (
        pl.concat(
            [
                lvl_total.select(["unique_id", "level", "date", "y", "rev_vnd", "in_stock_ratio"]),
                lvl_cat.select(["unique_id", "level", "date", "y", "rev_vnd", "in_stock_ratio"]),
                lvl_spu.select(["unique_id", "level", "date", "y", "rev_vnd", "in_stock_ratio"]),
                lvl_spu_wh.select(["unique_id", "level", "date", "y", "rev_vnd", "in_stock_ratio"]),
                lvl_cat_ch.select(["unique_id", "level", "date", "y", "rev_vnd", "in_stock_ratio"]),
            ]
        )
        .sort(["unique_id", "date"])
    )
    hier_path = out_dir / "hierarchy_panel_941.parquet"
    hier_panel.write_parquet(hier_path)

    # 7. Global Macro Funnel (zero-leakage lag-ready table)
    macro_funnel = (
        funnel.with_columns(pl.col("event_date").str.to_date().alias("date"))
        .sort("date")
        .select(["date", "views_cnt", "atc_cnt", "checkout_cnt", "purchase_cnt"])
    )
    funnel_path = out_dir / "global_macro_funnel.parquet"
    macro_funnel.write_parquet(funnel_path)

    return {
        "warehouse_dim": wh_dim_path,
        "product_dim": prod_dim_path,
        "spu_embeddings": emb_path,
        "daily_sku_wh_panel": sku_panel_path,
        "hierarchy_panel_941": hier_path,
        "global_macro_funnel": funnel_path,
    }
