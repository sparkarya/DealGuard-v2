from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass
class Chunk:
    chunk_id: str  # e.g. credit_risk_policy#2
    doc_id: str
    title: str
    text: str
    score: float = 0.0


def load_chunks(corpus_dir: Path) -> list[Chunk]:
    """One chunk per '## ' section, with the document title prepended for retrieval context."""
    chunks: list[Chunk] = []
    for p in sorted(Path(corpus_dir).glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        title = raw.splitlines()[0].lstrip("# ").strip()
        for i, sec in enumerate(re.split(r"\n(?=## )", raw)[1:], 1):
            chunks.append(Chunk(f"{p.stem}#{i}", p.stem, title, sec.strip()))
    return chunks


class TfidfRetriever:
    """Dependency-free baseline retriever; also used for tests, CI and offline runs."""

    def __init__(self, chunks: list[Chunk], ngram: tuple[int, int] = (1, 2), use_title: bool = True):
        self.chunks = chunks
        self.vec = TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform([f"{c.title}. {c.text}" if use_title else c.text for c in chunks])

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        sims = linear_kernel(self.vec.transform([query]), self.mat).ravel()
        order = sims.argsort()[::-1][:k]
        return [Chunk(self.chunks[i].chunk_id, self.chunks[i].doc_id, self.chunks[i].title, self.chunks[i].text, float(sims[i]))
                for i in order]


class Bm25Retriever:
    """Okapi BM25 (pure Python) for ablations. Scores are unnormalised, so do not reuse the TF-IDF abstention threshold."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        import math
        from collections import Counter
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
        self.chunks, self.k1, self.b, self._SW, self._C = chunks, k1, b, SW, Counter
        self.docs = [self._tok(f"{c.title}. {c.text}") for c in chunks]
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def _tok(self, text: str) -> list[str]:
        return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in self._SW]

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        q = self._tok(query)
        scores = []
        for d, tf in zip(self.docs, self.tf):
            sc = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
                     for t in q if t in tf)
            scores.append(sc)
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [Chunk(self.chunks[i].chunk_id, self.chunks[i].doc_id, self.chunks[i].title, self.chunks[i].text, scores[i]) for i in order]


class RrfRetriever:
    """Reciprocal-rank fusion of several retrievers (hybrid lexical retrieval)."""

    def __init__(self, retrievers: list, c: int = 60):
        self.rs, self.c = retrievers, c

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.rs:
            for rank, ch in enumerate(r.search(query, k=10)):
                fused[ch.chunk_id] = fused.get(ch.chunk_id, 0) + 1 / (self.c + rank + 1)
                by_id[ch.chunk_id] = ch
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Chunk(by_id[i].chunk_id, by_id[i].doc_id, by_id[i].title, by_id[i].text, fused[i]) for i in top]


class DatabricksVectorRetriever:
    """Databricks Vector Search (Delta Sync index with managed embeddings; Free Edition compatible)."""

    def __init__(self, endpoint: str, index_name: str, client=None):
        if client is None:
            from databricks.vector_search.client import VectorSearchClient
            client = VectorSearchClient(disable_notice=True)
        self.index = client.get_index(endpoint_name=endpoint, index_name=index_name)
        self.cols = ["chunk_id", "doc_id", "title", "text"]

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        r = self.index.similarity_search(query_text=query, columns=self.cols, num_results=k)
        out = []
        for row in r.get("result", {}).get("data_array", []):
            out.append(Chunk(row[0], row[1], row[2], row[3], float(row[-1])))
        return out
