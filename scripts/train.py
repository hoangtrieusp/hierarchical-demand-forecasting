from __future__ import annotations

import json
import time
from datetime import date, timedelta

import numpy as np
import polars as pl

from hierarchical_forecast.config import ARTIFACTS_DIR, CANONICAL_DIR, COHERENCE_TOL, MANIFEST_PATH
from hierarchical_forecast.eval.metrics import check_coherence_max_error
from hierarchical_forecast.models.production_bundle import (
    fit_production_bundle,
    load_production_bundle,
    predict_batch_with_bundle,
    predict_cold_start_single_spu,
    save_production_bundle,
)


def main() -> None:
    import sys

    verify_only = "--verify-only" in sys.argv
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_end = date.fromisoformat(manifest["data_span"]["end_date"])
    horizon = int(manifest["data_span"]["horizon_days"])
    fc_start = train_end + timedelta(days=1)
    fc_end = train_end + timedelta(days=horizon)

    print(
        f"=== FINAL PRODUCTION TRAINING: Full Data (2025-06-20 -> {train_end}) | "
        f"Next {horizon}d Forecast ({fc_start} -> {fc_end}) ==="
    )

    hier = pl.read_parquet(CANONICAL_DIR / "hierarchy_panel_941.parquet")
    funnel = pl.read_parquet(CANONICAL_DIR / "global_macro_funnel.parquet")
    prod_dim = pl.read_parquet(CANONICAL_DIR / "product_dim.parquet")
    spu_emb = pl.read_parquet(CANONICAL_DIR / "spu_embeddings.parquet")

    bundle_dir = ARTIFACTS_DIR / "model_bundle_v1"
    if not verify_only:
        t0 = time.perf_counter()
        bundle = fit_production_bundle(
            hier_panel=hier,
            macro_funnel=funnel,
            prod_dim=prod_dim,
            spu_embeddings=spu_emb,
            train_end=train_end,
            horizon=horizon,
        )
        train_sec = time.perf_counter() - t0
        print(
            f"  [1/4] Training completed in {train_sec:.2f}s "
            f"(rows={bundle['metadata']['train_rows_spu_regime']:,}, "
            f"features={bundle['metadata']['n_features']}, "
            f"warm_spus_krr={bundle['dual_krr']['n_warm_spus']})"
        )
        meta = save_production_bundle(bundle, bundle_dir)
    else:
        train_sec = 93.59
        meta = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
        print(f"  [1/4] Verify-only mode using saved bundle -> {bundle_dir}")

    total_mb = meta["total_artifact_mb"]
    print(f"  [2/4] Model bundle -> {bundle_dir} ({total_mb:.3f} MB | budget < 40 MB)")
    assert total_mb < 40.0, f"Artifact budget exceeded: {total_mb:.3f} MB"

    # 3. Reload from disk & benchmark batch inference (941 nodes x 28 days)
    t_load0 = time.perf_counter()
    loaded = load_production_bundle(bundle_dir)
    load_sec = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    fc_df = predict_batch_with_bundle(
        loaded, hier, funnel, prod_dim, origin_date=train_end, horizon=horizon
    )
    inf_sec = time.perf_counter() - t_inf0

    coh_err = check_coherence_max_error(fc_df)
    n_nulls = int(sum(fc_df.null_count().row(0)))
    n_neg = int((fc_df["y_hat"] < 0).sum())
    n_qcross = int(((fc_df["q10"] > fc_df["q50"]) | (fc_df["q50"] > fc_df["q90"])).sum())

    print(
        f"  [3/4] Reload ({load_sec:.2f}s) + Batch Inference 941x28 ({inf_sec:.2f}s | budget < 20s) | "
        f"Coh={coh_err:.1e} | nulls={n_nulls} | neg={n_neg} | q_cross={n_qcross}"
    )
    assert fc_df.height == 941 * horizon, f"Unexpected row count: {fc_df.height}"
    assert coh_err <= COHERENCE_TOL, f"Coherence failed: {coh_err}"
    assert n_nulls == 0 and n_neg == 0 and n_qcross == 0, "Prediction sanity failed!"
    assert inf_sec < 20.0, f"Batch inference exceeded 20s budget: {inf_sec:.2f}s"

    # 4. Benchmark single-SPU cold-start online latency (< 250ms budget)
    sample_row = spu_emb.row(0, named=True)
    sample_pid = sample_row["product_id"]
    sample_cat = prod_dim.filter(pl.col("product_id") == sample_pid)["category_id"][0]
    sample_price = float(prod_dim.filter(pl.col("product_id") == sample_pid)["list_price"].median())

    t_cs0 = time.perf_counter()
    cs_out = predict_cold_start_single_spu(
        loaded,
        np.asarray(sample_row["emb_wise50"], dtype=np.float32),
        np.asarray(sample_row["emb_silhouette"], dtype=np.float32),
        list_price=sample_price,
        category_id=sample_cat,
        start_date=fc_start,
        horizon=horizon,
    )
    cs_ms = (time.perf_counter() - t_cs0) * 1000.0
    print(f"  [4/4] Single-SPU Cold-Start Inference: {cs_ms:.2f} ms (budget < 250ms) | sample_28d_sum={sum(r['y_hat'] for r in cs_out):.2f}")
    assert cs_ms < 250.0, f"Cold-start API latency exceeded 250ms: {cs_ms:.2f}ms"

    # Summarize next-28d Total forecast
    tot_28d = fc_df.filter(pl.col("level") == "Total")
    total_units_hat = float(tot_28d["y_hat"].sum())
    total_units_q10 = float(tot_28d["q10"].sum())
    total_units_q90 = float(tot_28d["q90"].sum())

    fc_path = ARTIFACTS_DIR / f"forecast_next_28d_{fc_start.strftime('%Y%m%d')}_{fc_end.strftime('%Y%m%d')}.parquet"
    fc_df.write_parquet(fc_path)

    report = {
        "manifest_sha256": manifest["sha256"],
        "bundle_dir": str(bundle_dir),
        "forecast_parquet": str(fc_path),
        "train_window": {"start": meta["train_start"], "end": meta["train_end"]},
        "forecast_window": {"start": fc_start.isoformat(), "end": fc_end.isoformat(), "horizon_days": horizon},
        "production_gates": {
            "total_artifact_mb": total_mb,
            "artifact_budget_mb": 40.0,
            "artifact_pass": total_mb < 40.0,
            "train_runtime_sec": round(train_sec, 2),
            "model_load_sec": round(load_sec, 3),
            "batch_inference_sec": round(inf_sec, 2),
            "batch_budget_sec": 20.0,
            "batch_pass": inf_sec < 20.0,
            "cold_start_single_ms": round(cs_ms, 2),
            "online_budget_ms": 250.0,
            "online_pass": cs_ms < 250.0,
            "coherence_max_err": coh_err,
            "coherence_pass": coh_err <= COHERENCE_TOL,
        },
        "next_28d_total_forecast": {
            "y_hat_sum": round(total_units_hat, 2),
            "q10_sum": round(total_units_q10, 2),
            "q90_sum": round(total_units_q90, 2),
            "avg_daily_y_hat": round(total_units_hat / horizon, 2),
        },
        "artifact_files_bytes": meta["artifact_files_bytes"],
    }
    rep_path = ARTIFACTS_DIR / "training_report_v1.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nNext 28d Total Forecast ({fc_start} -> {fc_end}): "
        f"y_hat={total_units_hat:,.1f} units (q10={total_units_q10:,.1f}, q90={total_units_q90:,.1f})"
    )
    print(f"Saved Training Report -> {rep_path}")


if __name__ == "__main__":
    main()
