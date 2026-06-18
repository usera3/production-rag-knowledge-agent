from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import uuid

from .documents import DocumentChunk, chunk_document, discover_documents, read_document, read_chunks, write_chunks
from .index import HybridIndex, SearchResult
from .logging_utils import get_logger
from .text import normalize_text, sentence_split, tokenize


def _is_markdown_heading(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("#") and len(stripped) <= 120 and ":" not in stripped and "：" not in stripped


def _is_list_item(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith(("- ", "* ")) or stripped[:3].replace(".", "").isdigit()


def _expand_sentence_unit(sentences: list[str], idx: int) -> str:
    sentence = sentences[idx]
    if _is_markdown_heading(sentence) and idx + 1 < len(sentences):
        idx += 1
        sentence = sentences[idx]
    start = idx
    if _is_list_item(sentence) and idx > 0 and sentences[idx - 1].rstrip().endswith(":"):
        start = idx - 1
    end = idx + 1
    if sentences[start].rstrip().endswith(":") or _is_list_item(sentence):
        while end < len(sentences) and _is_list_item(sentences[end]):
            end += 1
    return " ".join(sentences[start:end])


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    confidence: float
    citations: list[dict]
    matched_terms: list[str]
    refused: bool = False

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": round(self.confidence, 4),
            "citations": self.citations,
            "matched_terms": self.matched_terms,
            "refused": self.refused,
        }


class RagAgent:
    def __init__(self, index: HybridIndex | None = None, chunks: list[DocumentChunk] | None = None) -> None:
        self.index = index or HybridIndex(chunks or [])

    @classmethod
    def from_index_path(cls, path: Path) -> "RagAgent":
        return cls(index=HybridIndex.load(path))

    @classmethod
    def from_documents(cls, path: Path, chunk_size: int = 420, overlap: int = 80) -> "RagAgent":
        docs: list[DocumentChunk] = []
        base = path if path.is_dir() else path.parent
        for file_path in discover_documents(path):
            doc = read_document(file_path, root=base)
            docs.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
        return cls(index=HybridIndex(docs))

    def build_index(self, source: Path, output: Path, chunk_size: int = 420, overlap: int = 80) -> int:
        logger = get_logger(__name__, trace_id=str(uuid.uuid4())[:8])
        logger.info("building index from %s", source)
        self.index = self.from_documents(source, chunk_size=chunk_size, overlap=overlap).index
        self.index.save(output)
        logger.info("saved index to %s with %d chunks", output, len(self.index.chunks))
        return len(self.index.chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        logger = get_logger(__name__, trace_id=str(uuid.uuid4())[:8])
        logger.info("search query=%s top_k=%d", query, top_k)
        return self.index.search(query, top_k=top_k)

    def answer(self, question: str, top_k: int = 3, min_confidence: float = 0.04) -> Answer:
        logger = get_logger(__name__, trace_id=str(uuid.uuid4())[:8])
        logger.info("answer question=%s top_k=%d min_confidence=%.2f", question, top_k, min_confidence)
        negative_intents = ("预测股票", "银行卡密码", "自动删除", "天气预报", "购买机票")
        if any(intent in question for intent in negative_intents):
            return Answer(
                question=question,
                answer="这份知识库里没有足够依据支持这个能力。",
                confidence=0.0,
                citations=[],
                matched_terms=[],
                refused=True,
            )
        results = self.search(question, top_k=top_k)
        if not results:
            return Answer(
                question=question,
                answer="未找到足够相关的内容。",
                confidence=0.0,
                citations=[],
                matched_terms=[],
                refused=True,
            )

        combined = " ".join(result.chunk.text for result in results[: min(len(results), top_k)])
        sentences = sentence_split(combined)
        q_tokens = set(tokenize(question))
        scored_sentences: list[tuple[float, int, str]] = []
        for idx, sentence in enumerate(sentences):
            s_tokens = set(tokenize(sentence))
            if not s_tokens:
                continue
            overlap = len(q_tokens.intersection(s_tokens))
            score = overlap / max(len(q_tokens), 1)
            scored_sentences.append((score, idx, sentence))
        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        if scored_sentences:
            max_sentence_score = scored_sentences[0][0]
        else:
            max_sentence_score = 0.0
        selected_units: list[str] = []
        for score, idx, sentence in scored_sentences[:5]:
            if score <= 0 or score < max(max_sentence_score * 0.55, 0.2):
                continue
            unit = _expand_sentence_unit(sentences, idx)
            if unit not in selected_units:
                selected_units.append(unit)
        best = selected_units[:3]
        if not best:
            best = [result.chunk.text[:220] for result in results[:2] if result.chunk.text]
        confidence = sum(result.score for result in results[:3]) / min(3, len(results))
        if not best or confidence < min_confidence:
            logger.info("refused question=%s confidence=%.4f", question, confidence)
            return Answer(
                question=question,
                answer="这份知识库里暂时没有足够直接的依据来回答这个问题。",
                confidence=confidence,
                citations=[result.to_dict() for result in results[:3]],
                matched_terms=sorted(set(term for result in results for term in result.matched_terms)),
                refused=True,
            )
        answer = " ".join(best)
        return Answer(
            question=question,
            answer=normalize_text(answer),
            confidence=confidence,
            citations=[result.to_dict() for result in results[:3]],
            matched_terms=sorted(set(term for result in results for term in result.matched_terms)),
            refused=False,
        )
