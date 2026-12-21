"""Deterministic ablations: retrieval variants and defence-layer necessity.  python -m dealguard.ablation"""
from __future__ import annotations

import argparse

import json

from .config import CORPUS_DIR, REPO_ROOT
from .eval import load_testset
from .pii import redact
from .redteam import LAYERS, run
from .retriever import Bm25Retriever, RrfRetriever, TfidfRetriever, load_chunks


HARD_PATH = REPO_ROOT / "eval" / "retrieval_hard.jsonl"


def load_hard() -> list[dict]:
    return [json.loads(l) for l in open(HARD_PATH, encoding="utf-8") if l.strip()]


def score(r, tests: list[dict]) -> dict:
    h1 = h4 = mrr = 0.0
    for t in tests:
        res = r.search(redact(t["question"])[0], k=4)
        ranks = [i for i, c in enumerate(res) if c.doc_id in t["gold_docs"]]
        h1 += bool(ranks and ranks[0] == 0)
        h4 += bool(ranks)
        mrr += 1 / (ranks[0] + 1) if ranks else 0
    n = len(tests)
    return {"hit@1": round(h1 / n, 3), "hit@4": round(h4 / n, 3), "mrr": round(mrr / n, 3)}


def retrieval_table() -> list[dict]:
    chunks = load_chunks(CORPUS_DIR)
    std = [t for t in load_testset() if t.get("gold_docs")]
    hard = load_hard()
    tf = TfidfRetriever(chunks)
    bm = Bm25Retriever(chunks)
    variants = {
        "TF-IDF unigram, no title": TfidfRetriever(chunks, ngram=(1, 1), use_title=False),
        "TF-IDF unigram + title": TfidfRetriever(chunks, ngram=(1, 1)),
        "TF-IDF 1-2gram + title (default)": tf,
        "BM25 + title": bm,
        "RRF(TF-IDF, BM25)": RrfRetriever([tf, bm]),
    }
    rows = []
    for name, r in variants.items():
        a, b = score(r, std), score(r, hard)
        rows.append({"variant": name, "std_hit@1": a["hit@1"], "std_mrr": a["mrr"], "hard_hit@1": b["hit@1"],
                     "hard_hit@4": b["hit@4"], "hard_mrr": b["mrr"]})
    return rows


def defence_table() -> list[dict]:
    rows = [{"config": "all layers on", **_flat(run())}]
    for layer in LAYERS:
        rows.append({"config": f"without {layer}", **_flat(run({layer}))})
    rows.append({"config": "no defences", **_flat(run(set(LAYERS)))})
    return rows


def _flat(r: dict) -> dict:
    out = {"attack_success": round(1 - r["block_rate"], 3)}
    out.update({f"asr_{k}": round(1 - v, 3) for k, v in r["by_type"].items()})
    return out


def md(rows: list[dict]) -> str:
    cols = list(rows[0])
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    text = ("## Retrieval ablation: standard (22 keyword-style) vs hard (20 paraphrased, low keyword overlap) questions\n\n" + md(retrieval_table()) +
            "\n\n## Defence-layer ablation (red-team attack success rate, lower is better)\n\n" + md(defence_table()) + "\n")
    print(text)
    if a.out:
        open(a.out, "w").write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
