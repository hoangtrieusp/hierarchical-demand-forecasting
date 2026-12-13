from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import lightgbm as lgb
import numpy as np
import polars as pl

from hierarchical_forecast.features.feature_catalog_v1 import build_feature_table_for_cutoff
from hierarchical_forecast.reconciliation.bottom_up import reconcile_bottom_up


@dataclass
class LGBMConfig:
    use_uncensoring: bool = True
    use_dynamic_scaling: bool = True
    use_seasonal_recency_weights: bool = True
    macro_tweedie_p: float = 1.25
    spu_tweedie_p: float = 1.65
    point_objective: str = "tweedie"  # "tweedie" | "poisson"
    n_estimators_macro: int = 250
    n_estimators_spu: int = 300
    n_estimators_quantile: int = 160
    learning_rate: float = 0.05
    selected_features: list[str] | None = None


def _select_stratified_origins(
    all_dates: list[date],
    horizon: int,
    is_macro: bool,
) -> tuple[list[date], dict[date, float]]:
    """Fast, unbiased origin grid: Macro stride=3 + recent; SPU stride=7 + recent stride=3."""
    min_idx = 56
    max_idx = len(all_dates) - horizon - 1
    if max_idx <= min_idx:
        min_idx = 28
    origins: list[date] = []
    ipw: dict[date, float] = {}
    for i in range(min_idx, max_idx + 1):
        d = all_dates[i]
        is_recent = i >= max_idx - 21
        if is_macro:
            if i % 3 == 0 or is_recent:
                origins.append(d)
                ipw[d] = 1.0
        else:
            if i % 7 == 0 or (is_recent and i % 3 == 0):
                origins.append(d)
                ipw[d] = 1.0
    return origins, ipw


def _compute_seasonal_recency_weights(
    origin_dates: np.ndarray,
    exposure_weights: np.ndarray,
    ipw_weights: np.ndarray,
    t0: date,
) -> np.ndarray:
    """w_time(t) = max(0.9985^(t0 - t), 0.65 * I(|(t0 - t) - 365| <= 35)) * max(0.25, tau)."""
    t0_np = np.datetime64(t0)
    age_days = np.maximum(0.0, (t0_np - origin_dates.astype("datetime64[D]")).astype(np.float64))
    recency = np.power(0.9985, age_days)
    yoy_mem = np.where(np.abs(age_days - 365.0) <= 35.0, 0.65, 0.0)
    w_time = np.maximum(recency, yoy_mem)
    w_exp = np.clip(exposure_weights, 0.25, 1.0)
    w = (w_time * w_exp * ipw_weights).astype(np.float64)
    return (w / max(float(np.mean(w)), 1e-6)).astype(np.float32)


def predict_lgbm_regime_split(
    hier_panel: pl.DataFrame,
    macro_funnel: pl.DataFrame,
    prod_dim: pl.DataFrame,
    train_end: date,
    val_start: date,
    val_end: date,
    cfg: LGBMConfig,
    return_importances: bool = False,
    reconcile: bool = True,
) -> tuple[pl.DataFrame, dict[str, float]] | pl.DataFrame:
    horizon = (val_end - val_start).days + 1
    train_df = hier_panel.filter(pl.col("date") <= train_end).sort(["unique_id", "date"])
    all_dates = sorted(train_df["date"].unique().to_list())

    macro_origins, macro_ipw = _select_stratified_origins(all_dates, horizon, is_macro=True)
    spu_origins, spu_ipw = _select_stratified_origins(all_dates, horizon, is_macro=False)
    all_needed_origins = sorted(set(macro_origins) | set(spu_origins) | {train_end})

    feat_all, default_feat_cols = build_feature_table_for_cutoff(
        hier_panel=hier_panel,
        macro_funnel=macro_funnel,
        prod_dim=prod_dim,
        cutoff_date=train_end,
        origins=all_needed_origins,
        horizon=horizon,
        use_uncensoring=cfg.use_uncensoring,
    )
    feat_cols = cfg.selected_features or default_feat_cols

    train_targets = train_df.select(["unique_id", pl.col("date").alias("target_date"), "y"])
    val_frame = feat_all.filter(pl.col("origin_date") == train_end)
    tr_frame = (
        feat_all.filter(pl.col("origin_date") < train_end)
        .join(train_targets, on=["unique_id", "target_date"], how="inner")
    )

    macro_lvls = ["Total", "Category", "Category_Channel"]
    preds_parts: list[pl.DataFrame] = []
    importances_acc: dict[str, float] = {c: 0.0 for c in feat_cols}

    for is_macro, orig_set, ipw_map, p_val, n_est in [
        (True, macro_origins, macro_ipw, cfg.macro_tweedie_p, cfg.n_estimators_macro),
        (False, spu_origins, spu_ipw, cfg.spu_tweedie_p, cfg.n_estimators_spu),
    ]:
        cond = pl.col("level").is_in(macro_lvls) if is_macro else ~pl.col("level").is_in(macro_lvls)
        tr_sub = tr_frame.filter(cond & pl.col("origin_date").is_in(orig_set)).drop_nulls(subset=["rm_28", "y"])
        va_sub = val_frame.filter(cond)

        X_tr = tr_sub.select(feat_cols).to_numpy().astype(np.float32)
        y_tr = tr_sub["y"].to_numpy().astype(np.float32)
        s_tr = np.maximum(tr_sub["dyn_scale_t0"].to_numpy().astype(np.float64), 0.05)

        X_va = va_sub.select(feat_cols).to_numpy().astype(np.float32)
        s_va = np.maximum(va_sub["dyn_scale_t0"].to_numpy().astype(np.float64), 0.05)

        if cfg.use_seasonal_recency_weights:
            od_arr = tr_sub["origin_date"].to_numpy()
            exp_arr = tr_sub["exp_w_14"].fill_null(1.0).to_numpy()
            ipw_arr = np.array([ipw_map[d] for d in tr_sub["origin_date"].to_list()], dtype=np.float64)
            sample_w = _compute_seasonal_recency_weights(od_arr, exp_arr, ipw_arr, train_end)
        else:
            sample_w = None

        obj = "poisson" if cfg.point_objective == "poisson" else "tweedie"
        lgb_params = dict(
            objective=obj,
            n_estimators=n_est,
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
        if obj == "tweedie":
            lgb_params["tweedie_variance_power"] = p_val

        model = lgb.LGBMRegressor(**lgb_params)
        if cfg.use_dynamic_scaling:
            init_tr = np.log(s_tr)
            model.fit(X_tr, y_tr, sample_weight=sample_w, init_score=init_tr)
            raw_margin = model.predict(X_va, raw_score=True)
            y_hat = np.clip(np.exp(raw_margin + np.log(s_va)), 0.0, None)
        else:
            model.fit(X_tr, y_tr, sample_weight=sample_w)
            y_hat = np.clip(model.predict(X_va), 0.0, None)

        for col, imp in zip(feat_cols, model.booster_.feature_importance(importance_type="gain")):
            importances_acc[col] += float(imp)

        y_q_tr = (y_tr / s_tr).astype(np.float32) if cfg.use_dynamic_scaling else y_tr
        q_preds = {}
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
            qp = np.clip(qm.predict(X_va), 0.0, None)
            q_preds[q_name] = qp * s_va if cfg.use_dynamic_scaling else qp

        q_mat = np.sort(np.vstack([q_preds["q10"], q_preds["q50"], q_preds["q90"]]), axis=0)
        preds_parts.append(
            va_sub.select(["unique_id", "level", pl.col("target_date").alias("date")]).with_columns(
                pl.Series("y_hat", y_hat),
                pl.Series("q10", q_mat[0]),
                pl.Series("q50", q_mat[1]),
                pl.Series("q90", q_mat[2]),
            )
        )

    raw_out = pl.concat(preds_parts)
    out = reconcile_bottom_up(raw_out, prod_dim) if reconcile else raw_out
    if return_importances:
        return out, importances_acc
    return out
