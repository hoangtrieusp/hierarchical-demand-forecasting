from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from hierarchical_forecast.config import REGISTRY_DB_PATH


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id VARCHAR PRIMARY KEY,
    round_name VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    manifest_sha256 VARCHAR NOT NULL,
    created_at_utc VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    css_score DOUBLE,
    suite_a_score DOUBLE,
    suite_b_score DOUBLE,
    suite_c_score DOUBLE,
    suite_d_score DOUBLE,
    suite_e_score DOUBLE,
    coherence_max_err DOUBLE,
    total_bias_pct DOUBLE,
    batch_latency_sec DOUBLE,
    artifact_mb DOUBLE,
    promoted BOOLEAN,
    params_json VARCHAR,
    metrics_json VARCHAR,
    notes VARCHAR
);
"""


def init_registry(db_path: Path = REGISTRY_DB_PATH) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.execute(SCHEMA_SQL)
    return db_path


def log_run(
    run_id: str,
    round_name: str,
    model_id: str,
    manifest_sha256: str,
    status: str = "completed",
    metrics: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    promoted: bool = False,
    notes: str = "",
    db_path: Path = REGISTRY_DB_PATH,
) -> None:
    init_registry(db_path)
    m = metrics or {}
    now_utc = datetime.now(timezone.utc).isoformat()
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO experiment_runs VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                run_id,
                round_name,
                model_id,
                manifest_sha256,
                now_utc,
                status,
                m.get("css_score"),
                m.get("suite_a_score"),
                m.get("suite_b_score"),
                m.get("suite_c_score"),
                m.get("suite_d_score"),
                m.get("suite_e_score"),
                m.get("coherence_max_err"),
                m.get("total_bias_pct"),
                m.get("batch_latency_sec"),
                m.get("artifact_mb"),
                promoted,
                json.dumps(params or {}, ensure_ascii=False),
                json.dumps(m, ensure_ascii=False),
                notes,
            ],
        )
