from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from math import sqrt


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z0-9_]+")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")
STOPWORDS = {
    "这个",
    "项目",
    "哪些",
    "什么",
    "一个",
    "是否",
    "有没有",
    "没有",
    "包括",
    "报告",
    "用来",
    "的是",
    "以及",
    "会",
    "吗",
    "the",
    "and",
    "with",
    "what",
    "does",
    "this",
}


def normalize_text(text: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", text.replace("\ufeff", " ")).strip()


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in LATIN_RE.finditer(text):
        tokens.append(match.group(0).lower())
    try:
        import jieba
        import logging

        jieba.default_logger.setLevel(logging.WARNING)

        for block in CHINESE_RE.findall(text):
            tokens.extend(token.strip().lower() for token in jieba.cut_for_search(block) if token.strip())
    except Exception:  # pragma: no cover - fallback when jieba is absent
        tokens.extend(match.group(0).lower() for match in TOKEN_RE.finditer(text) if CHINESE_RE.fullmatch(match.group(0)))
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def sentence_split(text: str) -> list[str]:
    text = re.sub(r"\s+(?=(?:#{1,6}\s+|\d+\.\s+|- `|- [A-Za-z0-9_]))", "\n", text)
    text = re.sub(r"\s+(`?[A-Za-z0-9_]+`?\s*(?:checks|reports|returns|starts|supports)\b)", r"\n\1", text)
    text = re.sub(r"\s+(召回率|答案关键词命中率|拒答率|回答接口|本地服务|Dockerfile|运行配置)", r"\n\1", text)
    parts = re.split(r"(?<=[。！？.!?])\s+|\n+|(?<=:)\s+(?=- `)", text)
    return [normalize_text(part) for part in parts if normalize_text(part)]


def stable_hash(text: str, buckets: int) -> int:
    value = 2166136261
    for ch in text:
        value ^= ord(ch)
        value = (value * 16777619) & 0xFFFFFFFF
    return value % buckets


@dataclass(frozen=True)
class SparseVector:
    values: dict[int, float]

    def cosine(self, other: "SparseVector") -> float:
        if not self.values or not other.values:
            return 0.0
        common = set(self.values).intersection(other.values)
        dot = sum(self.values[i] * other.values[i] for i in common)
        left = sqrt(sum(v * v for v in self.values.values()))
        right = sqrt(sum(v * v for v in other.values.values()))
        if left == 0 or right == 0:
            return 0.0
        return dot / (left * right)


def hashed_tfidf(tokens: list[str], idf: dict[str, float], buckets: int = 512) -> SparseVector:
    counts = Counter(tokens)
    total = max(sum(counts.values()), 1)
    values: dict[int, float] = {}
    for token, count in counts.items():
        idx = stable_hash(token, buckets)
        values[idx] = values.get(idx, 0.0) + (count / total) * idf.get(token, 1.0)
    return SparseVector(values)
