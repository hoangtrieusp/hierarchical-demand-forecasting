from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PROCESSED_DIR = Path(r"C:\D\TMDT_Thoi_trang\local_artifacts\processed")
CATALOG_EMBEDDINGS_PATH = Path(
    r"C:\D\fashion-multimodal-retrieval\artifacts\catalog_embeddings.parquet"
)

DATA_DIR = REPO_ROOT / "data"
CANONICAL_DIR = DATA_DIR / "canonical"
EXTERNAL_DIR = DATA_DIR / "external"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
CONFIGS_DIR = REPO_ROOT / "configs"

MANIFEST_PATH = CONFIGS_DIR / "eval_manifest_v1.json"
REGISTRY_DB_PATH = EXPERIMENTS_DIR / "registry.duckdb"

TIMEZONE = "Asia/Ho_Chi_Minh"
HORIZON = 28
DATA_START_DATE = "2025-06-20"
DATA_END_DATE = "2026-12-11"
EXPECTED_SPAN_DAYS = 540
COLD_START_SEED = 20261213
COLD_START_SPU_COUNT = 30
COHERENCE_TOL = 1e-6
