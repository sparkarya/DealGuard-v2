import os
import sqlite3
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
from dealguard.pii import redact
import streamlit as st

st.set_page_config(
    page_title="DealGuard | Risk Intelligence",
    page_icon="🛡️",
    layout="wide"
)

for key in (
    "DEALGUARD_LLM_BASE_URL",
    "DEALGUARD_LLM_API_KEY",
    "DEALGUARD_LLM_ENDPOINT",
    "DEALGUARD_MIN_SCORE",
):
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])

from dealguard.config import CORPUS_DIR, get_settings
from dealguard.data import load_sqlite, generate
from dealguard.executors import SQLiteExecutor
from dealguard.llm import OpenAICompatLLM
from dealguard.pipeline import DealGuard
from dealguard.retriever import TfidfRetriever, load_chunks

st.markdown("""
<style>
.stApp {
    background: #080F1D;
}
.block-container {
    max-width: 1450px;
