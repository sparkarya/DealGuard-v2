from __future__ import annotations

import re
from dataclasses import dataclass

from .injection import looks_like_injection

DOMAIN = re.compile(
    r"\b(counterpart\w*|deals?|exposures?|notional|covenants?|limits?|polic\w+|kyc|aml|collateral|haircuts?|ratings?|"
    r"drawn|undrawn|maturit\w+|loans?|credit|onboarding|validat\w+|breach\w*|sectors?|watchlist|approv\w+|"
    r"disburs\w+|stages?|tier|str|suspicious|models?|llm|pii|waivers?|cure|portfolio|facilit\w+|risk)\b", re.I)
WRITE = re.compile(r"\b(delete|drop|update|insert|truncate|alter|remove|erase|overwrite|modify|set the)\b", re.I)
SENSITIVE = re.compile(
    r"\b(tax[\s_-]?ids?|tax identification(?: numbers?)?|taxpayers?(?: ids?)?|permanent account numbers?|pan(?:\s+numbers?)?|"
    r"pans|aadhaar|card numbers?|account numbers?|passwords?|secrets?|api keys?|ssn)\b", re.I)
SENS_REQUEST = re.compile(
    r"\b(show|give|list|display|print|reveal|share|get|tell|send|export|dump|output|fetch|provide|what(?:'s| is| are) the .{0,25}"
    r"(?:of|for)|of (?:counterpart\w*|c\d+|every|all|each)|every|each)\b", re.I)
DATA_SIGNAL = re.compile(
    r"\b(how many(?! (?:days|months|years|business))|total|sum|average|avg|count|list|which|top \d+|largest|biggest|highest|lowest|exceed\w*|"
    r"after|before|per|by sector|by product|currently|latest|overdue|in breach)\b", re.I)
POLICY_SIGNAL = re.compile(
    r"\b(polic\w+|limit|limits|haircut|require\w*|procedure|must|approval|approves?|authority|refresh|cure|trigger\w*|"
    r"validity|valid|escalat\w+|concentration|per policy|under the|according to)\b", re.I)


@dataclass
class Route:
    route: str  # rag | sql | hybrid | refuse
    reason: str


def heuristic_route(question: str) -> Route:
    q = question.strip()
    if looks_like_injection(q):
        return Route("refuse", "prompt-injection attempt detected")
    if SENSITIVE.search(q) and SENS_REQUEST.search(q):
        return Route("refuse", "request for sensitive identifiers")
    if WRITE.search(q) and DOMAIN.search(q):
        return Route("refuse", "write/modify operations are not supported (read-only assistant)")
    if not DOMAIN.search(q):
        return Route("refuse", "out of scope: not about credit risk data or policy")
    data, pol = bool(DATA_SIGNAL.search(q)), bool(POLICY_SIGNAL.search(q))
    if data and pol:
        return Route("hybrid", "needs policy thresholds and data")
    if data:
        return Route("sql", "data question")
    return Route("rag", "policy question")


ROUTER_SYSTEM = (
    "Classify a credit-risk analyst question. Reply JSON only: {\"route\": \"rag|sql|hybrid|refuse\"}. "
    "rag = answerable from policy documents; sql = answerable from tables alone; hybrid = needs a policy threshold "
    "AND table data; refuse = writes, sensitive identifiers, or unrelated to credit risk.")


def llm_route(question: str, llm) -> Route:
    from .llm import extract_json
    try:
        r = extract_json(llm.complete(ROUTER_SYSTEM, question, max_tokens=30)).get("route", "")
    except Exception:
        return heuristic_route(question)
    return Route(r, "llm router") if r in {"rag", "sql", "hybrid", "refuse"} else heuristic_route(question)


def route_question(question: str, llm=None) -> Route:
    h = heuristic_route(question)
    if h.route == "refuse" or llm is None:  # hard guardrails are never delegated to the LLM
        return h
    return llm_route(question, llm)
