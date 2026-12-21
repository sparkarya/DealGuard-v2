# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Vector Search index (Delta Sync, managed embeddings)
# MAGIC Free Edition allows one Vector Search endpoint and does **not** support Direct Vector Access, so we use a Delta Sync index.
# MAGIC Vector Search is being renamed "AI Search" in some docs; the client package is unchanged. Check the current docs if a call fails.

# COMMAND ----------
# MAGIC %pip install -q databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
from databricks.vector_search.client import VectorSearchClient

CATALOG, SCHEMA = "workspace", "dealguard"
ENDPOINT = "dealguard_vs"
INDEX = f"{CATALOG}.{SCHEMA}.policy_chunks_index"
EMBED_ENDPOINT = "databricks-gte-large-en"   # verify the name under Serving > Foundation models

vsc = VectorSearchClient(disable_notice=True)
try:
    vsc.create_endpoint_and_wait(name=ENDPOINT, endpoint_type="STANDARD")
except Exception as e:
    print("endpoint exists or could not be created:", str(e)[:200])

# COMMAND ----------
try:
    idx = vsc.create_delta_sync_index_and_wait(
        endpoint_name=ENDPOINT, index_name=INDEX, source_table_name=f"{CATALOG}.{SCHEMA}.policy_chunks",
        pipeline_type="TRIGGERED", primary_key="chunk_id", embedding_source_column="text",
        embedding_model_endpoint_name=EMBED_ENDPOINT)
except Exception as e:
    print("index exists or failed:", str(e)[:300]); idx = vsc.get_index(ENDPOINT, INDEX); idx.sync()

# COMMAND ----------
r = idx.similarity_search(query_text="haircut for listed equities", columns=["chunk_id", "doc_id", "text"], num_results=3)
for row in r["result"]["data_array"]:
    print(round(row[-1], 3), row[0])
print("\nNOTE: vector scores are on a different scale than TF-IDF. Re-tune DEALGUARD_MIN_SCORE from this output.")
