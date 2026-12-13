from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hierarchical_forecast.config import (
    CANONICAL_DIR,
    COHERENCE_TOL,
    COLD_START_SEED,
    COLD_START_SPU_COUNT,
    DATA_END_DATE,
    DATA_START_DATE,
    HORIZON,
    MANIFEST_PATH,
)


CV_FOLDS = [
    {
        "fold_id": "cv1_tet_2026",
        "train_start": "2025-06-20",
        "train_end": "2026-02-06",
        "oos_calib_start": "2025-12-13",
        "oos_calib_end": "2026-02-06",
        "oos_calib_days": 56,
        "val_start": "2026-02-07",
        "val_end": "2026-03-06",
        "val_days": 28,
        "regime_tag": "tet_peak",
    },
    {
        "fold_id": "cv2_spring_base",
        "train_start": "2025-06-20",
        "train_end": "2026-04-17",
        "oos_calib_start": "2026-01-24",
        "oos_calib_end": "2026-04-17",
        "oos_calib_days": 84,
        "val_start": "2026-04-18",
        "val_end": "2026-05-15",
        "val_days": 28,
        "regime_tag": "spring_baseline",
    },
    {
        "fold_id": "cv3_summer_yoy",
        "train_start": "2025-06-20",
        "train_end": "2026-06-26",
        "oos_calib_start": "2026-04-04",
        "oos_calib_end": "2026-06-26",
        "oos_calib_days": 84,
        "val_start": "2026-06-27",
        "val_end": "2026-07-24",
        "val_days": 28,
        "regime_tag": "summer_yoy",
    },
    {
        "fold_id": "cv4_dd99_autumn",
        "train_start": "2025-06-20",
        "train_end": "2026-08-28",
        "oos_calib_start": "2026-06-06",
        "oos_calib_end": "2026-08-28",
        "oos_calib_days": 84,
        "val_start": "2026-08-29",
        "val_end": "2026-09-25",
        "val_days": 28,
        "regime_tag": "dd99_autumn",
    },
    {
        "fold_id": "cv5_dd1111_peak",
        "train_start": "2025-06-20",
        "train_end": "2026-10-16",
        "oos_calib_start": "2026-07-25",
        "oos_calib_end": "2026-10-16",
        "oos_calib_days": 84,
        "val_start": "2026-10-17",
        "val_end": "2026-11-13",
        "val_days": 28,
        "regime_tag": "dd1111_peak",
    },
]

FINAL_HOLDOUT = {
    "fold_id": "final_holdout",
    "locked": True,
    "train_start": "2025-06-20",
    "train_end": "2026-11-13",
    "oos_calib_start": "2026-08-22",
    "oos_calib_end": "2026-11-13",
    "oos_calib_days": 84,
    "val_start": "2026-11-14",
    "val_end": "2026-12-11",
    "val_days": 28,
    "target_scope": "gross_units_only_until_2026_12_25_return_embargo",
}


def select_cold_start_spus(
    canonical_dir: Path = CANONICAL_DIR,
    n_spus: int = COLD_START_SPU_COUNT,
    seed: int = COLD_START_SEED,
) -> dict[str, Any]:
    prod_dim = pl.read_parquet(canonical_dir / "product_dim.parquet")
    hier = pl.read_parquet(canonical_dir / "hierarchy_panel_941.parquet")

    spu_rev = (
        hier.filter(pl.col("level") == "SPU")
        .with_columns(pl.col("unique_id").str.replace("SPU::", "").alias("product_id"))
        .group_by("product_id")
        .agg(pl.col("rev_vnd").sum().alias("total_gmv"))
    )
    spu_meta = (
        prod_dim.group_by("product_id")
        .agg(
            pl.col("category_id").first().alias("category_id"),
            pl.col("list_price").median().alias("med_price"),
        )
        .join(spu_rev, on="product_id", how="left")
        .with_columns(pl.col("total_gmv").fill_null(0.0))
        .sort("product_id")
    )

    q33 = float(spu_meta["med_price"].quantile(0.33))
    q66 = float(spu_meta["med_price"].quantile(0.66))
    spu_meta = spu_meta.with_columns(
        pl.when(pl.col("med_price") <= q33)
        .then(pl.lit("LOW"))
        .when(pl.col("med_price") <= q66)
        .then(pl.lit("MID"))
        .otherwise(pl.lit("HIGH"))
        .alias("price_tier")
    ).with_columns(
        pl.format("{}::{}", pl.col("category_id"), pl.col("price_tier")).alias("stratum")
    )

    rng = np.random.default_rng(seed)
    total_gmv = float(spu_meta["total_gmv"].sum())
    strata = sorted(spu_meta["stratum"].unique().to_list())
    strata_groups = {
        s: spu_meta.filter(pl.col("stratum") == s)["product_id"].to_list() for s in strata
    }

    selected: list[str] = []
    # Proportional stratified draw across Category x Price_Tier
    n_total = spu_meta.height
    quotas = {s: max(1, int(round(len(pids) / n_total * n_spus))) for s, pids in strata_groups.items()}
    # Adjust quotas to sum exactly to n_spus
    while sum(quotas.values()) > n_spus:
        candidates = [s for s, q in quotas.items() if q > 1]
        pick = max(candidates, key=lambda s: quotas[s])
        quotas[pick] -= 1
    while sum(quotas.values()) < n_spus:
        candidates = [s for s, q in quotas.items() if q < len(strata_groups[s])]
        pick = max(candidates, key=lambda s: len(strata_groups[s]) - quotas[s])
        quotas[pick] += 1

    for s in strata:
        pids = strata_groups[s]
        q = min(quotas[s], len(pids))
        chosen = rng.choice(pids, size=q, replace=False).tolist()
        selected.extend(chosen)

    selected = sorted(selected)
    sel_gmv = float(
        spu_meta.filter(pl.col("product_id").is_in(selected))["total_gmv"].sum()
    )
    gmv_share = sel_gmv / max(total_gmv, 1.0)
    assert len(selected) == n_spus, f"Expected {n_spus} SPUs, got {len(selected)}"
    assert 0.05 <= gmv_share <= 0.15, f"Cold-start GMV share {gmv_share:.4f} outside [0.05, 0.15]"

    return {
        "seed": seed,
        "count": len(selected),
        "gmv_share": round(gmv_share, 6),
        "product_ids": selected,
    }


def build_and_freeze_manifest(
    canonical_dir: Path = CANONICAL_DIR,
    out_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    cold_start = select_cold_start_spus(canonical_dir=canonical_dir)
    manifest: dict[str, Any] = {
        "manifest_version": "v1.0",
        "data_span": {
            "start_date": DATA_START_DATE,
            "end_date": DATA_END_DATE,
            "horizon_days": HORIZON,
            "timestamp_mode": "wall_clock_date",
        },
        "hierarchy": {
            "core_nodes": 941,
            "levels": {
                "Total": 1,
                "Category": 8,
                "SPU": 300,
                "SPU_WH": 600,
                "Category_Channel": 32,
            },
            "disaggregated_sku_wh_nodes": 6736,
            "coherence_tolerance": COHERENCE_TOL,
        },
        "scoring": {
            "anchor_model": "M0_SeasonalNaive7_BottomUp",
            "css_weights": {"A": 0.20, "B": 0.25, "C": 0.20, "D": 0.25, "E": 0.10},
            "clip_range": [-1.0, 1.0],
            "stat_test": "HLN_DM + Paired_Block_Bootstrap + Holm_Bonferroni (alpha=0.05)",
        },
        "cv_folds": CV_FOLDS,
        "final_holdout": FINAL_HOLDOUT,
        "cold_start_suite_e": cold_start,
    }

    canonical_json = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["sha256"] = hashlib.sha256(canonical_json).hexdigest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
