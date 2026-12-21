from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "corpus"
TESTSET_PATH = REPO_ROOT / "eval" / "testset.jsonl"
SNAPSHOT_DATE = "2026-09-30"  # latest exposure snapshot in the synthetic data mart


@dataclass(frozen=True)
class Settings:
    llm_endpoint: str = os.getenv("DEALGUARD_LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
    llm_base_url: str | None = os.getenv("DEALGUARD_LLM_BASE_URL")  # optional OpenAI-compatible server
    llm_api_key: str | None = os.getenv("DEALGUARD_LLM_API_KEY")
    warehouse_id: str | None = os.getenv("DEALGUARD_WAREHOUSE_ID")
    catalog: str = os.getenv("DEALGUARD_CATALOG", "workspace")
    schema: str = os.getenv("DEALGUARD_SCHEMA", "dealguard")
    vs_endpoint: str = os.getenv("DEALGUARD_VS_ENDPOINT", "dealguard_vs")
    vs_index: str | None = os.getenv("DEALGUARD_VS_INDEX")  # catalog.schema.index
    min_retrieval_score: float = float(os.getenv("DEALGUARD_MIN_SCORE", "0.24"))
    top_k: int = 4
    max_rows: int = 50
    max_sql_repairs: int = 2


def get_settings() -> Settings:
    return Settings()
