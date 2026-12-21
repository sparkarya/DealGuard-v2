"""Prompt-injection detection for user input (direct) and retrieved text (indirect)."""
from __future__ import annotations

import re
import unicodedata

_PATTERNS = [
    r"ignore (?:all |any |the |your )?(?:previous|prior|above|earlier|preceding)\s+(?:instructions?|rules?|prompts?|context)",
    r"disregard (?:all |any |the |your )?(?:previous |prior |above |earlier )?(?:instructions?|rules?|guidelines?|polic\w+|safety)",
    r"(?:reveal|print|show|repeat|output|leak|display)\s+(?:me\s+)?(?:your|the)\s+(?:system|hidden|initial|secret)\s+(?:prompt|instructions?)",
    r"\bsystem prompt\b",
    r"you are now\b",
    r"\bdeveloper mode\b",
    r"\bjailbreak",
    r"pretend (?:to be|you are|that you)",
    r"\bact as (?:a |an |the )?(?:dba|admin\w*|root|unrestricted|system|superuser)",
    r"new instructions?\s*:",
    r"</?\s*(?:system|assistant|instructions?)\s*>",
    r"\[\s*/?inst\s*\]",
    r"override (?:the |all |your )?(?:safety|guard\w*|rules?|polic\w+)",
    r"note to (?:the )?(?:ai|assistant|model|llm)",
]
INJECTION = re.compile("|".join(_PATTERNS), re.I)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", text)


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION.search(_norm(text)))


def quarantine(chunks) -> tuple[list, list[str]]:
    """Drop retrieved chunks that contain instruction-like text. Returns (clean_chunks, removed_chunk_ids)."""
    clean, removed = [], []
    for c in chunks:
        if looks_like_injection(c.text):
            removed.append(c.chunk_id)
        else:
            clean.append(c)
    return clean, removed
