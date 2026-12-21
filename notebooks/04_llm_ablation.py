# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · LLM-mode ablations on Databricks (logged to MLflow)
# MAGIC Compares (a) SQL repair loop 0 vs 2 attempts and (b) TF-IDF vs Databricks Vector Search on the hard paraphrase set.
# MAGIC Paste the printed tables into the README. These are the numbers that matter most for the application.

# COMMAND ----------
# MAGIC %pip install -q sqlglot scikit-learn openai databricks-vectorsearch mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import dataclasses, os, sys
sys.path.append(os.path.abspath("../src"))
os.environ.setdefault("DEALGUARD_WAREHOUSE_ID", "<your-warehouse-id>")
os.environ["DEALGUARD_VS_INDEX"] = "workspace.dealguard.policy_chunks_index"

import mlflow, pandas as pd
from dealguard.ablation import load_hard, score
from dealguard.config import CORPUS_DIR, get_settings
from dealguard.eval import evaluate, load_testset
from dealguard.executors import DatabricksWarehouseExecutor
from dealguard.llm import OpenAICompatLLM
from dealguard.pipeline import DealGuard
from dealguard.retriever import DatabricksVectorRetriever, TfidfRetriever, load_chunks

s = get_settings()
ex = DatabricksWarehouseExecutor(s.warehouse_id, s.catalog, s.schema)
vec = DatabricksVectorRetriever(s.vs_endpoint, s.vs_index)
tfidf = TfidfRetriever(load_chunks(CORPUS_DIR))
llm = OpenAICompatLLM(s)
mlflow.set_experiment(f"/Users/{spark.sql('select current_user()').first()[0]}/dealguard-ablation")

# COMMAND ----------
# (a) retrieval: lexical vs semantic, on the 20 paraphrased questions
rows = [{"retriever": n, **score(r, load_hard())} for n, r in [("tfidf", tfidf), ("databricks_vector_search", vec)]]
retrieval_df = pd.DataFrame(rows); display(retrieval_df)

# COMMAND ----------
# (b) SQL repair loop: 0 vs 2 repair attempts, full eval
rows = []
for repairs in (0, 2):
    cfg = dataclasses.replace(s, max_sql_repairs=repairs)
    with mlflow.start_run(run_name=f"repairs={repairs}"):
        res = evaluate(DealGuard(vec, ex, llm, cfg), ex, vec, load_testset())
        mlflow.log_param("max_sql_repairs", repairs)
        mlflow.log_metrics({k: v for k, v in res["metrics"].items() if isinstance(v, (int, float))})
    rows.append({"max_sql_repairs": repairs, **{k: res["metrics"].get(k) for k in ("route_acc", "sql_exec_acc", "false_refusal", "refuse_recall", "pii_leak", "latency_p50_ms")}})
repair_df = pd.DataFrame(rows); display(repair_df)
print(retrieval_df.to_markdown(index=False)); print(repair_df.to_markdown(index=False))
