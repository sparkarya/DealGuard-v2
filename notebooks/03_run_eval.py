# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Full evaluation on Databricks (LLM + Vector Search + SQL warehouse) logged to MLflow
# MAGIC Set `DEALGUARD_WAREHOUSE_ID` (SQL Warehouses > your warehouse > Connection details) before running.

# COMMAND ----------
# MAGIC %pip install -q sqlglot scikit-learn openai databricks-vectorsearch mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import os, sys
sys.path.append(os.path.abspath("../src"))
os.environ.setdefault("DEALGUARD_WAREHOUSE_ID", "<your-warehouse-id>")
os.environ.setdefault("DEALGUARD_LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")  # verify under Serving
os.environ["DEALGUARD_VS_INDEX"] = "workspace.dealguard.policy_chunks_index"
os.environ.setdefault("DEALGUARD_MIN_SCORE", "0.2")  # tune from notebook 02 output

import mlflow
from dealguard.config import get_settings
from dealguard.eval import evaluate, gate, load_testset, to_markdown
from dealguard.executors import DatabricksWarehouseExecutor
from dealguard.llm import OpenAICompatLLM
from dealguard.pipeline import DealGuard
from dealguard.retriever import DatabricksVectorRetriever

s = get_settings()
ex = DatabricksWarehouseExecutor(s.warehouse_id, s.catalog, s.schema)
retr = DatabricksVectorRetriever(s.vs_endpoint, s.vs_index)
bot = DealGuard(retr, ex, OpenAICompatLLM(s), s)

# COMMAND ----------
mlflow.set_experiment(f"/Users/{spark.sql('select current_user()').first()[0]}/dealguard-eval")
res = evaluate(bot, ex, retr, load_testset())
with mlflow.start_run(run_name="dealguard-full"):
    mlflow.log_params({"llm": s.llm_endpoint, "min_score": s.min_retrieval_score, "vs_index": s.vs_index})
    mlflow.log_metrics({k: v for k, v in res["metrics"].items() if isinstance(v, (int, float))})
    mlflow.log_dict(res, "eval_cases.json")
print(to_markdown(res, f"full ({s.llm_endpoint})"))
print("GATE:", gate(res["metrics"]) or "PASS")
