from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from hierarchical_forecast.eval.metrics import compute_css, hln_dm_test, pinball_loss, wape
from hierarchical_forecast.reconciliation.bottom_up import check_coherence_max_error, reconcile_bottom_up


def test_bottom_up_coherence_exact() -> None:
    prod_dim = pl.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "category_id": ["c1", "c1"],
        }
    )
    d = date(2026, 5, 1)
    preds = pl.DataFrame(
        {
            "unique_id": [
                "SPU_WH::p1::CENTRAL",
                "SPU_WH::p1::STORE",
                "SPU_WH::p2::CENTRAL",
                "SPU_WH::p2::STORE",
                "CAT_CH::c1::WEB",
                "CAT_CH::c1::POS",
                "CAT_CH::c1::SHOPEE",
                "CAT_CH::c1::TIKTOK",
            ],
            "level": [
                "SPU_WH",
                "SPU_WH",
                "SPU_WH",
                "SPU_WH",
                "Category_Channel",
                "Category_Channel",
                "Category_Channel",
                "Category_Channel",
            ],
            "date": [d] * 8,
            "y_hat": [10.0, 2.0, 5.0, 3.0, 8.0, 4.0, 2.0, 2.0],
            "q10": [5.0, 1.0, 2.0, 1.0, 4.0, 2.0, 1.0, 1.0],
            "q50": [10.0, 2.0, 5.0, 3.0, 8.0, 4.0, 2.0, 2.0],
            "q90": [15.0, 4.0, 8.0, 5.0, 12.0, 6.0, 3.0, 3.0],
        }
    )
    rec = reconcile_bottom_up(preds, prod_dim)
    err = check_coherence_max_error(rec, col="y_hat")
    assert err <= 1e-9, f"Expected exact coherence, got {err}"
    tot = rec.filter(pl.col("level") == "Total")["y_hat"][0]
    assert abs(tot - 20.0) <= 1e-9


def test_css_anchor_is_zero_and_dm_detects_improvement() -> None:
    anchor = {
        "suite_a_loss": 0.50,
        "suite_b_loss": 0.25,
        "suite_c_loss": 0.40,
        "suite_d_loss": 1.20,
        "suite_e_loss": 0.60,
    }
    assert compute_css(anchor, anchor)["css_score"] == 0.0

    better = {k: v * 0.80 for k, v in anchor.items()}
    assert abs(compute_css(better, anchor)["css_score"] - 0.20) <= 1e-9

    rng = np.random.default_rng(0)
    a_loss = rng.uniform(90, 110, size=140)
    m_loss = a_loss - rng.uniform(5, 15, size=140)
    t_stat, p_val = hln_dm_test(m_loss, a_loss)
    assert t_stat < -3.0 and p_val < 0.001
    assert wape(np.array([10.0, 20.0]), np.array([12.0, 18.0])) == 4.0 / 30.0
    assert pinball_loss(np.array([10.0]), np.array([10.0]), 0.5) == 0.0
