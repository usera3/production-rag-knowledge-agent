from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .documents import DocumentChunk
from .text import SparseVector, hashed_tfidf, tokenize

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover
    BM25Okapi = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:  # pragma: no cover
    TfidfVectorizer = None


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float
    bm25_score: float
    vector_score: float
    matched_terms: list[str]

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "source_path": self.chunk.source_path,
            "title": self.chunk.title,
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "matched_terms": self.matched_terms,
            "text": self.chunk.text,
        }


class HybridIndex:
    def __init__(self, chunks: list[DocumentChunk], vector_buckets: int = 512) -> None:
        self.chunks = chunks
        self.vector_buckets = vector_buckets
        self.chunk_tokens = [tokenize(chunk.text) for chunk in chunks]
        self.avg_doc_len = sum(len(tokens) for tokens in self.chunk_tokens) / max(len(self.chunk_tokens), 1)
        self.idf = self._build_idf()
        self.vectors = [hashed_tfidf(tokens, self.idf, self.vector_buckets) for tokens in self.chunk_tokens]
        self.bm25 = BM25Okapi(self.chunk_tokens) if BM25Okapi is not None and self.chunk_tokens else None
        self.vectorizer = None
        self.matrix = None
        if TfidfVectorizer is not None and chunks:
            self.vectorizer = TfidfVectorizer(tokenizer=lambda s: tokenize(s), token_pattern=None, lowercase=False)
            self.matrix = self.vectorizer.fit_transform(chunk.text for chunk in chunks)

    def _build_idf(self) -> dict[str, float]:
        total = len(self.chunks)
        doc_freq: dict[str, int] = {}
        for tokens in self.chunk_tokens:
            for term in set(tokens):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        return {term: math.log(1 + (total - freq + 0.5) / (freq + 0.5)) for term, freq in doc_freq.items()}

    def smoothed_bm25(self, query_tokens: list[str], doc_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> float:
        if not doc_tokens:
            return 0.0
        counts = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        score = 0.0
        for term in query_tokens:
            freq = counts.get(term, 0)
            if freq == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + k1 * (1 - b + b * doc_len / max(self.avg_doc_len, 1))
            score += idf * (freq * (k1 + 1) / denom)
        return score

    def search(self, query: str, top_k: int = 5, bm25_weight: float = 0.58) -> list[SearchResult]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_vector = hashed_tfidf(query_tokens, self.idf, self.vector_buckets)
        raw: list[tuple[int, float, float]] = []
        max_bm25 = 0.0
        bm25_scores = list(self.bm25.get_scores(query_tokens)) if self.bm25 is not None else [0.0] * len(self.chunks)
        if bm25_scores and max(bm25_scores) <= 0:
            bm25_scores = [self.smoothed_bm25(query_tokens, tokens) for tokens in self.chunk_tokens]
        tfidf_scores = None
        if self.vectorizer is not None and self.matrix is not None:
            tfidf_scores = self.vectorizer.transform([query]).dot(self.matrix.T).toarray()[0]
        for i, tokens in enumerate(self.chunk_tokens):
            b_score = float(bm25_scores[i]) if i < len(bm25_scores) else 0.0
            v_score = float(tfidf_scores[i]) if tfidf_scores is not None else query_vector.cosine(self.vectors[i])
            max_bm25 = max(max_bm25, b_score)
            raw.append((i, b_score, v_score))
        results: list[SearchResult] = []
        unique_query_terms = set(query_tokens)
        for i, b_score, v_score in raw:
            normalized_bm25 = b_score / max_bm25 if max_bm25 else 0.0
            score = bm25_weight * normalized_bm25 + (1 - bm25_weight) * v_score
            matched = sorted(unique_query_terms.intersection(self.chunk_tokens[i]))
            if score > 0:
                results.append(SearchResult(self.chunks[i], score, normalized_bm25, v_score, matched))
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vector_buckets": self.vector_buckets,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HybridIndex":
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.from_dict(item) for item in payload["chunks"]]
        return cls(chunks, vector_buckets=payload.get("vector_buckets", 512))
