from __future__ import annotations

import json
import pathlib
from datetime import date, timedelta
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.kernel_ridge import KernelRidge

from hierarchical_forecast.features.feature_catalog_v1 import build_feature_table_for_cutoff
from hierarchical_forecast.models.lgbm_engine import (
    LGBMConfig,
    _compute_seasonal_recency_weights,
    _select_stratified_origins,
)
from hierarchical_forecast.reconciliation.bottom_up import reconcile_bottom_up

CHAMPION_LGBM_CONFIG = LGBMConfig(
    use_uncensoring=True,
    use_dynamic_scaling=True,
    use_seasonal_recency_weights=True,
    point_objective="poisson",
    n_estimators_macro=140,
    n_estimators_spu=160,
    n_estimators_quantile=80,
)

MACRO_LEVELS = ["Total", "Category", "Category_Channel"]


def _fit_regime_boosters(
    tr_sub: pl.DataFrame,
    feat_cols: list[str],
    ipw_map: dict[date, float],
    train_end: date,
    is_macro: bool,
    cfg: LGBMConfig,
) -> dict[str, lgb.Booster]:
    X_tr = tr_sub.select(feat_cols).to_numpy().astype(np.float32)
    y_tr = tr_sub["y"].to_numpy().astype(np.float32)
    s_tr = np.maximum(tr_sub["dyn_scale_t0"].to_numpy().astype(np.float64), 0.05)

    od_arr = tr_sub["origin_date"].to_numpy()
    exp_arr = tr_sub["exp_w_14"].fill_null(1.0).to_numpy()
    ipw_arr = np.array([ipw_map[d] for d in tr_sub["origin_date"].to_list()], dtype=np.float64)
    sample_w = _compute_seasonal_recency_weights(od_arr, exp_arr, ipw_arr, train_end)

    point_model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=cfg.n_estimators_macro if is_macro else cfg.n_estimators_spu,
        learning_rate=cfg.learning_rate,
        num_leaves=31 if is_macro else 63,
        min_child_samples=20 if is_macro else 50,
        max_bin=127,
        force_col_wise=True,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=8,
        verbose=-1,
    )
    point_model.fit(X_tr, y_tr, sample_weight=sample_w, init_score=np.log(s_tr))

    y_q_tr = (y_tr / s_tr).astype(np.float32)
    out: dict[str, lgb.Booster] = {"point": point_model.booster_}
    for q_name, alpha in [("q10", 0.10), ("q50", 0.50), ("q90", 0.90)]:
        qm = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=cfg.n_estimators_quantile,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            max_bin=127,
            force_col_wise=True,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=8,
            verbose=-1,
        )
        qm.fit(X_tr, y_q_tr, sample_weight=sample_w)
        out[q_name] = qm.booster_
    return out


def fit_production_bundle(
    hier_panel: pl.DataFrame,
    macro_funnel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    spu_embeddings: pl.DataFrame,
    train_end: date,
    horizon: int = 28,
    cfg: LGBMConfig = CHAMPION_LGBM_CONFIG,
    krr_alpha: float = 1.5,
    krr_wise_weight: float = 0.65,
) -> dict[str, Any]:
    """Fit full-data Champion bundle (Macro + SPU LightGBM Poisson+Quantiles + DualKRR Cold-Start)."""
    train_df = hier_panel.filter(pl.col("date") <= train_end).sort(["unique_id", "date"])
    all_dates = sorted(train_df["date"].unique().to_list())
    train_start = all_dates[0]

    macro_origins, macro_ipw = _select_stratified_origins(all_dates, horizon, is_macro=True)
    spu_origins, spu_ipw = _select_stratified_origins(all_dates, horizon, is_macro=False)
    all_origins = sorted(set(macro_origins) | set(spu_origins))

    feat_all, feat_cols = build_feature_table_for_cutoff(
        hier_panel=hier_panel,
        macro_funnel=macro_funnel,
        prod_dim=prod_dim,
        cutoff_date=train_end,
        origins=all_origins,
        horizon=horizon,
        use_uncensoring=cfg.use_uncensoring,
    )
    if cfg.selected_features is not None:
        feat_cols = [c for c in cfg.selected_features if c in feat_cols]

    train_targets = train_df.select(["unique_id", pl.col("date").alias("target_date"), "y"])
    tr_joined = feat_all.join(train_targets, on=["unique_id", "target_date"], how="inner")

    tr_macro = tr_joined.filter(
        pl.col("level").is_in(MACRO_LEVELS) & pl.col("origin_date").is_in(macro_origins)
    ).drop_nulls(subset=["rm_28", "y"])
    tr_spu = tr_joined.filter(
        (~pl.col("level").is_in(MACRO_LEVELS)) & pl.col("origin_date").is_in(spu_origins)
    ).drop_nulls(subset=["rm_28", "y"])

    macro_boosters = _fit_regime_boosters(tr_macro, feat_cols, macro_ipw, train_end, True, cfg)
    spu_boosters = _fit_regime_boosters(tr_spu, feat_cols, spu_ipw, train_end, False, cfg)

    # Fit DualKRR Cold-Start fallback on all warm SPUs <= train_end
    spu_df = train_df.filter(pl.col("level") == "SPU").with_columns(
        pl.col("unique_id").str.replace("SPU::", "").alias("product_id"),
        pl.col("date").dt.weekday().alias("dow"),
    )
    cut56 = train_end - timedelta(days=56)
    warm_targets = (
        spu_df.filter(pl.col("date") > cut56)
        .group_by("product_id")
        .agg(pl.col("y").mean().alias("mean_y_56"))
    )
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
    raw_log_p = np.log1p(spu_meta["med_price"].to_numpy().astype(np.float32))
    log_p_mean = float(np.mean(raw_log_p))
    log_p_std = float(np.std(raw_log_p) + 1e-6)
    log_p = (raw_log_p - log_p_mean) / log_p_std

    cat_oh = np.zeros((len(pids), len(cats)), dtype=np.float32)
    for idx, c in enumerate(spu_meta["category_id"].to_list()):
        cat_oh[idx, cat_to_idx[c]] = 1.0

    X_all = np.hstack(
        [
            np.sqrt(krr_wise_weight) * w_emb,
            np.sqrt(1.0 - krr_wise_weight) * s_emb,
            0.35 * log_p[:, None],
            0.50 * cat_oh,
        ]
    )
    pid_to_row = {pid: i for i, pid in enumerate(pids)}
    warm_y_map = dict(zip(warm_targets["product_id"].to_list(), warm_targets["mean_y_56"].to_list()))
    warm_pids = [p for p in warm_targets["product_id"].to_list() if p in pid_to_row]

    X_krr = np.vstack([X_all[pid_to_row[p]] for p in warm_pids])
    y_krr = np.log1p(np.array([warm_y_map[p] for p in warm_pids], dtype=np.float64))
    krr = KernelRidge(alpha=krr_alpha, kernel="rbf", gamma=0.5)
    krr.fit(X_krr, y_krr)

    spu_with_cat = spu_df.with_columns(
        pl.col("product_id").replace_strict(pid_to_cat, default="UNK").alias("category_id")
    )
    cat_dow = spu_with_cat.group_by(["category_id", "dow"]).agg(pl.col("y").mean().alias("dow_mean"))
    cat_base = spu_with_cat.group_by("category_id").agg(pl.col("y").mean().alias("cat_mean"))
    cat_dow_mult = (
        cat_dow.join(cat_base, on="category_id", how="left")
        .with_columns(
            (pl.col("dow_mean") / pl.col("cat_mean").clip(lower_bound=1e-6))
            .clip(lower_bound=0.5, upper_bound=2.0)
            .alias("dow_mult")
        )
        .select(["category_id", "dow", "dow_mult"])
    )
    dow_lookup = {
        f"{r['category_id']}|{int(r['dow'])}": float(r["dow_mult"])
        for r in cat_dow_mult.to_dicts()
    }

    return {
        "boosters": {"macro": macro_boosters, "spu": spu_boosters},
        "dual_krr": {
            "model": krr,
            "wise_weight": krr_wise_weight,
            "categories": cats,
            "log_price_mean": log_p_mean,
            "log_price_std": log_p_std,
            "dow_lookup": dow_lookup,
            "n_warm_spus": len(warm_pids),
        },
        "metadata": {
            "model_name": "M5a_LGBM_Poisson_DynScale_BottomUp_Plus_DualKRR",
            "version": "v1.0",
            "train_start": train_start.isoformat(),
            "train_end": train_end.isoformat(),
            "train_rows_macro_regime": int(tr_macro.height),
            "train_rows_spu_regime": int(tr_spu.height),
            "n_origins_macro": len(macro_origins),
            "n_origins_spu": len(spu_origins),
            "horizon_days": horizon,
            "feature_columns": feat_cols,
            "n_features": len(feat_cols),
            "reconciliation": "bottom_up",
            "point_objective": "poisson",
            "use_dynamic_scaling": cfg.use_dynamic_scaling,
            "use_uncensoring": cfg.use_uncensoring,
        },
    }


def save_production_bundle(bundle: dict[str, Any], out_dir: pathlib.Path) -> dict[str, Any]:
    """Persist LightGBM native boosters (Macro + SPU), DualKRR joblib, and metadata.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for regime in ("macro", "spu"):
        for key in ("point", "q10", "q50", "q90"):
            fname = f"{regime}_{key}.txt"
            bundle["boosters"][regime][key].save_model(str(out_dir / fname))

    joblib.dump(bundle["dual_krr"], out_dir / "dual_krr.joblib", compress=3)

    # Clean up any legacy single-regime files if present
    for old_f in ("spu_point_poisson.txt",):
        old_p = out_dir / old_f
        if old_p.exists():
            old_p.unlink()

    files_info = {}
    total_bytes = 0
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "metadata.json":
            sz = p.stat().st_size
            files_info[p.name] = sz
            total_bytes += sz

    meta = {
        **bundle["metadata"],
        "artifact_files_bytes": files_info,
        "total_artifact_mb": round(total_bytes / (1024 * 1024), 4),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_production_bundle(bundle_dir: pathlib.Path) -> dict[str, Any]:
    """Load persisted production bundle cleanly from disk."""
    meta = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    boosters: dict[str, dict[str, lgb.Booster]] = {}
    for regime in ("macro", "spu"):
        boosters[regime] = {
            key: lgb.Booster(model_file=str(bundle_dir / f"{regime}_{key}.txt"))
            for key in ("point", "q10", "q50", "q90")
        }
    dual_krr = joblib.load(bundle_dir / "dual_krr.joblib")
    return {"boosters": boosters, "dual_krr": dual_krr, "metadata": meta}


def _score_regime(va_sub: pl.DataFrame, feat_cols: list[str], bdict: dict[str, lgb.Booster]) -> pl.DataFrame:
    X_va = va_sub.select(feat_cols).to_numpy().astype(np.float32)
    s_va = np.maximum(va_sub["dyn_scale_t0"].to_numpy().astype(np.float64), 0.05)

    raw_margin = bdict["point"].predict(X_va, raw_score=True)
    y_hat = np.clip(np.exp(raw_margin + np.log(s_va)), 0.0, None)

    q10 = np.clip(bdict["q10"].predict(X_va), 0.0, None) * s_va
    q50 = np.clip(bdict["q50"].predict(X_va), 0.0, None) * s_va
    q90 = np.clip(bdict["q90"].predict(X_va), 0.0, None) * s_va
    q_mat = np.sort(np.vstack([q10, q50, q90]), axis=0)

    return va_sub.select(["unique_id", "level", pl.col("target_date").alias("date")]).with_columns(
        pl.Series("y_hat", y_hat),
        pl.Series("q10", q_mat[0]),
        pl.Series("q50", q_mat[1]),
        pl.Series("q90", q_mat[2]),
    )


def predict_batch_with_bundle(
    bundle: dict[str, Any],
    hier_panel: pl.DataFrame,
    macro_funnel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    origin_date: date,
    horizon: int = 28,
) -> pl.DataFrame:
    """Run CPU batch inference for all 941 hierarchical nodes via exact Bottom-Up reconciliation."""
    feat_cols = bundle["metadata"]["feature_columns"]
    feat_df, _ = build_feature_table_for_cutoff(
        hier_panel=hier_panel,
        macro_funnel=macro_funnel,
        prod_dim=prod_dim,
        cutoff_date=origin_date,
        origins=[origin_date],
        horizon=horizon,
        use_uncensoring=bool(bundle["metadata"]["use_uncensoring"]),
    )
    va_macro = feat_df.filter(pl.col("level").is_in(MACRO_LEVELS))
    va_spu = feat_df.filter(~pl.col("level").is_in(MACRO_LEVELS))

    raw_preds = pl.concat(
        [
            _score_regime(va_macro, feat_cols, bundle["boosters"]["macro"]),
            _score_regime(va_spu, feat_cols, bundle["boosters"]["spu"]),
        ]
    )
    return reconcile_bottom_up(raw_preds, prod_dim)


def predict_cold_start_single_spu(
    bundle: dict[str, Any],
    emb_wise50: np.ndarray,
    emb_silhouette: np.ndarray,
    list_price: float,
    category_id: str,
    start_date: date,
    horizon: int = 28,
) -> list[dict[str, Any]]:
    """Fast (<5ms) 0-day cold-start forecast for a single new SPU."""
    dk = bundle["dual_krr"]
    w = float(dk["wise_weight"])
    log_p = (float(np.log1p(list_price)) - dk["log_price_mean"]) / dk["log_price_std"]
    cats = dk["categories"]
    cat_oh = np.zeros(len(cats), dtype=np.float32)
    if category_id in cats:
        cat_oh[cats.index(category_id)] = 1.0

    x = np.hstack(
        [
            np.sqrt(w) * np.asarray(emb_wise50, dtype=np.float32),
            np.sqrt(1.0 - w) * np.asarray(emb_silhouette, dtype=np.float32),
            np.array([0.35 * log_p], dtype=np.float32),
            0.50 * cat_oh,
        ]
    )[None, :]
    base_rate = float(np.clip(np.expm1(dk["model"].predict(x)[0]), 0.0, None))

    out = []
    for h in range(horizon):
        d = start_date + timedelta(days=h)
        dow = d.isoweekday()
        mult = dk["dow_lookup"].get(f"{category_id}|{dow}", 1.0)
        out.append({"date": d.isoformat(), "y_hat": round(base_rate * mult, 4)})
    return out
