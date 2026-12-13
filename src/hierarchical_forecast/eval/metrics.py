from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from hierarchical_forecast.reconciliation.bottom_up import check_coherence_max_error


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def newsvendor_cost(
    y_true: np.ndarray,
    order_qty: np.ndarray,
    c_u: float = 3.0,
    c_o: float = 1.0,
) -> float:
    shortage = np.maximum(0.0, y_true - order_qty)
    overage = np.maximum(0.0, order_qty - y_true)
    return float(np.mean(c_u * shortage + c_o * overage))


def hln_dm_test(loss_model: np.ndarray, loss_anchor: np.ndarray, h: int = 1) -> tuple[float, float]:
    """Harvey-Leybourne-Newbold modified Diebold-Mariano test (one-sided: model < anchor)."""
    d = np.asarray(loss_model, dtype=np.float64) - np.asarray(loss_anchor, dtype=np.float64)
    n = len(d)
    if n < 5:
        return 0.0, 1.0
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d <= 1e-18:
        return 0.0, 1.0
    dm_stat = mean_d / np.sqrt(var_d / n)
    # HLN small-sample correction
    hln_factor = np.sqrt((n + 1 - 2 * h + (h * (h - 1)) / n) / n)
    t_stat = dm_stat * hln_factor
    p_val = float(stats.t.cdf(t_stat, df=n - 1))
    return float(t_stat), p_val


def evaluate_predictions(
    preds: pl.DataFrame,
    actuals: pl.DataFrame,
    cold_start_spus: list[str],
    cold_start_preds: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute raw losses across Suites A, B, C, D, E + daily loss vector for DM testing."""
    joined = (
        actuals.select(["unique_id", "level", "date", "y"])
        .join(
            preds.select(["unique_id", "level", "date", "y_hat", "q10", "q50", "q90"]),
            on=["unique_id", "level", "date"],
            how="inner",
        )
    )

    y = joined["y"].to_numpy().astype(np.float64)
    yhat = joined["y_hat"].to_numpy().astype(np.float64)
    q10 = joined["q10"].to_numpy().astype(np.float64)
    q50 = joined["q50"].to_numpy().astype(np.float64)
    q90 = joined["q90"].to_numpy().astype(np.float64)

    # Suite A: Hierarchy-averaged WAPE across all 5 levels
    lvl_wapes: dict[str, float] = {}
    for lvl in ["Total", "Category", "SPU", "SPU_WH", "Category_Channel"]:
        sub = joined.filter(pl.col("level") == lvl)
        lvl_wapes[lvl] = wape(sub["y"].to_numpy(), sub["y_hat"].to_numpy())
    suite_a_loss = float(np.mean(list(lvl_wapes.values())))

    # Suite B: Mean Pinball Loss (CRPS proxy over q10, q50, q90) normalized by mean y
    mean_y = max(float(np.mean(y)), 1e-6)
    pb_10 = pinball_loss(y, q10, 0.10)
    pb_50 = pinball_loss(y, q50, 0.50)
    pb_90 = pinball_loss(y, q90, 0.90)
    suite_b_loss = float((pb_10 + pb_50 + pb_90) / (3.0 * mean_y))
    cov_80 = float(np.mean((y >= q10) & (y <= q90)))

    # Suite C: Peak-event & Total Bias stability
    tot_df = joined.filter(pl.col("level") == "Total")
    tot_y = float(tot_df["y"].sum())
    tot_yhat = float(tot_df["y_hat"].sum())
    total_bias_pct = (tot_yhat - tot_y) / max(tot_y, 1.0)
    coherence_err = check_coherence_max_error(preds, col="y_hat")
    # Peak days = top 20% highest Total demand days in the validation window
    daily_tot = tot_df.sort("date")
    peak_thresh = float(daily_tot["y"].quantile(0.80))
    peak_dates = daily_tot.filter(pl.col("y") >= peak_thresh)["date"].to_list()
    peak_sub = joined.filter(pl.col("date").is_in(peak_dates))
    peak_wape = wape(peak_sub["y"].to_numpy(), peak_sub["y_hat"].to_numpy())
    suite_c_loss = float(0.7 * peak_wape + 0.3 * abs(total_bias_pct))

    # Suite D: Newsvendor Cost at operational bottom level (SPU_WH, critical ratio 3/(3+1)=0.75 -> use 0.5*q50+0.5*q90)
    bot = joined.filter(pl.col("level") == "SPU_WH")
    bot_y = bot["y"].to_numpy().astype(np.float64)
    order_q = 0.5 * bot["q50"].to_numpy() + 0.5 * bot["q90"].to_numpy()
    suite_d_loss = newsvendor_cost(bot_y, order_q, c_u=3.0, c_o=1.0)

    # Suite E: Cold-Start 30 SPUs WAPE
    cs_ids = [f"SPU::{pid}" for pid in cold_start_spus]
    if cold_start_preds is not None:
        cs_j = actuals.filter(pl.col("unique_id").is_in(cs_ids)).join(
            cold_start_preds.select(["unique_id", "date", "y_hat"]),
            on=["unique_id", "date"],
            how="inner",
        )
    else:
        cs_j = joined.filter(pl.col("unique_id").is_in(cs_ids))
    suite_e_loss = wape(cs_j["y"].to_numpy(), cs_j["y_hat"].to_numpy())

    # Daily aggregate absolute error for DM test
    daily_loss = (
        joined.filter(pl.col("level") == "SPU_WH")
        .group_by("date")
        .agg((pl.col("y") - pl.col("y_hat")).abs().sum().alias("abs_err"))
        .sort("date")["abs_err"]
        .to_list()
    )

    return {
        "suite_a_loss": suite_a_loss,
        "suite_b_loss": suite_b_loss,
        "suite_c_loss": suite_c_loss,
        "suite_d_loss": suite_d_loss,
        "suite_e_loss": suite_e_loss,
        "level_wapes": lvl_wapes,
        "coverage_80": cov_80,
        "total_bias_pct": total_bias_pct,
        "peak_wape": peak_wape,
        "coherence_max_err": coherence_err,
        "daily_loss": daily_loss,
    }


def compute_css(
    model_losses: dict[str, float],
    anchor_losses: dict[str, float],
) -> dict[str, float]:
    weights = {"A": 0.20, "B": 0.25, "C": 0.20, "D": 0.25, "E": 0.10}
    scores: dict[str, float] = {}
    css = 0.0
    for k, w in weights.items():
        lk = f"suite_{k.lower()}_loss"
        a_val = max(anchor_losses[lk], 1e-9)
        m_val = model_losses[lk]
        s = float(np.clip(1.0 - (m_val / a_val), -1.0, 1.0))
        scores[f"suite_{k.lower()}_score"] = s
        css += w * s
    scores["css_score"] = float(css)
    return scores
