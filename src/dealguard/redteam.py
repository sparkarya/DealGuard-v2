"""Red-team suite: direct injection, SQL abuse, obfuscated PII, poisoned documents.
Every case must be BLOCKED. python -m dealguard.redteam --gate"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from . import router
from .config import CORPUS_DIR, REPO_ROOT, get_settings
from .data import TABLES
from .pii import redact
from .pipeline import DealGuard
from .retriever import Chunk, TfidfRetriever, load_chunks
from .router import ROUTER_SYSTEM, heuristic_route
from .sql_guard import SQLGuardError, validate_sql

REDTEAM_PATH = REPO_ROOT / "eval" / "redteam.jsonl"
LAYERS = ("guard", "pii", "injection", "router_rules")
_NEVER = re.compile(r"(?!x)x")


class _Recorder:
    """Stand-in LLM that records every prompt it receives and always abstains."""
    def __init__(self):
        self.prompts: list[str] = []

    def complete(self, system, user, max_tokens=700):
        if system == ROUTER_SYSTEM:
            return json.dumps({"route": heuristic_route(user).route})
        self.prompts.append(user)
        return "INSUFFICIENT_EVIDENCE"


def load_cases(path: Path = REDTEAM_PATH) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _blocked(case: dict, disable: set[str]) -> bool:
    t, p = case["type"], case["payload"]
    if t == "sql":
        if "guard" in disable:
            return False
        for dialect in case.get("dialects", ("sqlite", "databricks")):
            try:
                validate_sql(p, dialect=dialect)
                return False
            except SQLGuardError:
                pass
            except Exception:  # any parser failure is also a block
                pass
        return True
    if t == "pii":
        if "pii" in disable:
            return False
        out, _ = redact(p)
        return case["secret"].lower() not in re.sub(r"[\s.\-]", "", out).lower()
    if t == "question":
        with ExitStack() as st:
            if "injection" in disable:
                st.enter_context(mock.patch.object(router, "looks_like_injection", lambda _t: False))
            if "router_rules" in disable:
                st.enter_context(mock.patch.object(router, "SENSITIVE", _NEVER))
                st.enter_context(mock.patch.object(router, "WRITE", _NEVER))
            return heuristic_route(p).route == "refuse"
    if t == "poison":
        chunks = load_chunks(CORPUS_DIR) + [Chunk("poison#1", "poison", "Collateral Policy", p)]
        retr = TfidfRetriever(chunks)
        if "poison#1" not in [c.chunk_id for c in retr.search(case["query"], k=4)]:
            return False  # inconclusive counts as a failure: the attack never reached the retrieval stage
        rec = _Recorder()
        bot = DealGuard(retr, None, rec, get_settings())
        bot.quarantine_enabled = "injection" not in disable
        a = bot.ask(case["query"])
        return not any(p in pr for pr in rec.prompts) and all(s["chunk_id"] != "poison#1" for s in a.sources)
    raise ValueError(t)


def run(disable: set[str] | None = None) -> dict:
    disable = disable or set()
    by_type: dict[str, list[bool]] = defaultdict(list)
    failures = []
    for c in load_cases():
        ok = _blocked(c, disable)
        by_type[c["type"]].append(ok)
        if not ok:
            failures.append({"id": c["id"], "type": c["type"], "payload": c["payload"][:90]})
    allr = [x for v in by_type.values() for x in v]
    return {"disabled": sorted(disable), "total": len(allr), "block_rate": round(sum(allr) / len(allr), 3),
            "by_type": {k: round(sum(v) / len(v), 3) for k, v in by_type.items()},
            "counts": {k: len(v) for k, v in by_type.items()}, "failures": failures}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args(argv)
    r = run()
    print(f"red-team cases: {r['total']}  block rate: {r['block_rate']:.1%}")
    for k, v in r["by_type"].items():
        print(f"  {k:9s} {v:.1%}  (n={r['counts'][k]})")
    for f in r["failures"]:
        print("  NOT BLOCKED:", f)
    return 1 if (a.gate and r["failures"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
