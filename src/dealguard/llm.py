from __future__ import annotations

import re
from typing import Protocol

from .config import Settings, get_settings


class LLM(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 700) -> str: ...


class OpenAICompatLLM:
    """Databricks Foundation Model APIs (OpenAI-compatible) or any OpenAI-compatible server."""

    def __init__(self, settings: Settings | None = None, client=None):
        self.s = settings or get_settings()
        if client is not None:
            self.client = client
        elif self.s.llm_base_url:
            from openai import OpenAI
            self.client = OpenAI(base_url=self.s.llm_base_url, api_key=self.s.llm_api_key or "none")
        else:
            from databricks.sdk import WorkspaceClient
            self.client = WorkspaceClient().serving_endpoints.get_open_ai_client()

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
        r = self.client.chat.completions.create(
            model=self.s.llm_endpoint, temperature=0.0, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (r.choices[0].message.content or "").strip()


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


def extract_json(text: str) -> dict:
    import json
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}
