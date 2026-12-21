# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Setup: synthetic data mart + policy chunks (Unity Catalog)
# MAGIC Run in a **Git folder** clone of this repo on Databricks Free Edition. Serverless compute is fine.

# COMMAND ----------
# MAGIC %pip install -q sqlglot scikit-learn databricks-vectorsearch mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import os, sys
sys.path.append(os.path.abspath("../src"))
from dealguard.config import CORPUS_DIR
from dealguard.data import generate
from dealguard.retriever import load_chunks

CATALOG, SCHEMA = "workspace", "dealguard"   # Free Edition default catalog is `workspace`; change if yours differs
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------
data = generate(seed=7)
for table, rows in data.items():
    (spark.createDataFrame(rows).write.mode("overwrite").option("overwriteSchema", "true")
          .saveAsTable(f"{CATALOG}.{SCHEMA}.{table}"))
    print(table, len(rows))

# COMMAND ----------
# Policy chunks table: Delta Sync vector indexes require Change Data Feed on the source table.
chunks = [dict(chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title, text=f"{c.title}. {c.text}") for c in load_chunks(CORPUS_DIR)]
fq = f"{CATALOG}.{SCHEMA}.policy_chunks"
spark.createDataFrame(chunks).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq)
spark.sql(f"ALTER TABLE {fq} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
display(spark.table(fq))
