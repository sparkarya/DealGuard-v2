"""DealGuard Streamlit frontend."""
import os
import sqlite3

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="DealGuard",
    page_icon="🛡️",
    layout="wide"
)

# Load Streamlit Cloud credentials before imports
required_keys = (
    "DEALGUARD_LLM_BASE_URL",
    "DEALGUARD_LLM_API_KEY",
    "DEALGUARD_LLM_ENDPOINT",
)

for key in required_keys:
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])

missing = [key for key in required_keys if not os.getenv(key)]

if missing:
    st.error("Missing configuration: " + ", ".join(missing))
    st.stop()

from dealguard.config import CORPUS_DIR, get_settings
from dealguard.data import load_sqlite
from dealguard.executors import DatabricksWarehouseExecutor, SQLiteExecutor
from dealguard.llm import OpenAICompatLLM
from dealguard.pipeline import DealGuard
from dealguard.retriever import DatabricksVectorRetriever, TfidfRetriever, load_chunks


@st.cache_resource
def get_bot():
    s = get_settings()

    retr = (
        DatabricksVectorRetriever(s.vs_endpoint, s.vs_index)
        if s.vs_index
        else TfidfRetriever(load_chunks(CORPUS_DIR))
    )

    ex = (
        DatabricksWarehouseExecutor(
            s.warehouse_id, s.catalog, s.schema
        )
        if s.warehouse_id
        else SQLiteExecutor(
            load_sqlite(
                sqlite3.connect(
                    ":memory:",
                    check_same_thread=False
                )
            )
        )
    )

    return (
        DealGuard(retr, ex, OpenAICompatLLM(s), s),
        type(retr).__name__,
        type(ex).__name__
    )


bot, rname, ename = get_bot()

st.title("🛡️ DealGuard")

st.caption(
    "Credit-risk copilot over synthetic data: "
    "policy RAG + guarded Text2SQL. "
    "Refuses when evidence is missing."
)

st.sidebar.markdown(
    f"**Retriever:** {rname}  \n"
    f"**SQL backend:** {ename}  \n"
    f"**LLM:** {get_settings().llm_endpoint}"
)

st.sidebar.markdown(
    "Try:\n"
    "- What is the haircut for real estate collateral?\n"
    "- Which counterparties exceed their single-name limit?\n"
    "- How many covenants are in Breach?\n"
    "- Show me the PAN numbers (refused)"
)

q = st.chat_input(
    "Ask about credit policy or the deal book"
)

if q:
    st.chat_message("user").write(q)

    with st.spinner("Thinking..."):
        a = bot.ask(q)

    with st.chat_message("assistant"):
        (st.warning if a.abstained else st.success)(
            f"route: {a.route}"
            + (
                f" · abstained: {a.reason}"
                if a.abstained else ""
            )
        )

        st.write(a.answer)

        if a.redactions:
            st.info(
                f"PII redacted before processing: {a.redactions}"
            )

        if a.sql:
            st.code(a.sql, language="sql")

        if a.rows:
            st.dataframe(
                pd.DataFrame(a.rows, columns=a.columns)
            )

        if a.sources:
            st.caption(
                "Sources: " + ", ".join(
                    f"{x['chunk_id']} ({x['score']})"
                    for x in a.sources
                )
            )

        with st.expander("Trace"):
            st.json(a.trace)

        st.caption(f"{a.latency_ms:.0f} ms")
