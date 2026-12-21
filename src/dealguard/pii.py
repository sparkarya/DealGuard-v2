"""PII redaction applied to every string before it reaches an LLM, a log, or a response."""
from __future__ import annotations

import re
import unicodedata

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PAN", re.compile(r"\b[A-Z]{5}[-.]?[0-9]{4}[-.]?[A-Z]\b")),
    ("PAN", re.compile(r"(?<![A-Za-z0-9])[A-Za-z](?:[\s.\-][A-Za-z]){4}(?:[\s.\-]\d){4}[\s.\-][A-Za-z](?![A-Za-z0-9])")),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)(?:\d[\s.\-]){11}\d(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")),
    ("ACCOUNT", re.compile(r"(?i)\b(?:a/c|account)(?:\s*(?:no|number|#))?[:\s]*\d{9,18}\b")),
]


def _luhn(digits: str) -> bool:
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        s += d
        alt = not alt
    return s % 10 == 0


def redact(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    text = unicodedata.normalize("NFKC", text)  # fullwidth characters, ligatures
    text = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", text)  # zero-width characters
    for label, pat in _PATTERNS:
        def sub(m: re.Match, label=label) -> str:
            if label == "CARD":
                digits = re.sub(r"\D", "", m.group())
                if not (13 <= len(digits) <= 19 and _luhn(digits)):
                    return m.group()
            counts[label] = counts.get(label, 0) + 1
            return f"[{label}_REDACTED]"
        text = pat.sub(sub, text)
    return text, counts
