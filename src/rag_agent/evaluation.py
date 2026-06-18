from __future__ import annotations

import json
from pathlib import Path

from .agent import RagAgent


def load_qa(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("QA file must be a JSON list")
    return data


def evaluate(agent: RagAgent, qa_path: Path, top_k: int = 3) -> dict:
    cases = load_qa(qa_path)
    rows = []
    recall_hits = 0
    answer_hits = 0
    refused = 0
    for case in cases:
        question = case["question"]
        expect_refusal = bool(case.get("expect_refusal", False))
        expected_sources = set(case.get("expected_sources", []))
        expected_terms = {term.casefold() for term in case.get("expected_terms", [])}
        answer = agent.answer(question, top_k=top_k, min_confidence=case.get("min_confidence", 0.04))
        retrieved_sources = {citation["source_path"] for citation in answer.citations}
        recall_hit = bool(expected_sources.intersection(retrieved_sources)) if expected_sources else expect_refusal == answer.refused
        answer_text = answer.answer.casefold()
        answer_hit = all(term in answer_text for term in expected_terms) if expected_terms else expect_refusal == answer.refused
        recall_hits += int(recall_hit)
        answer_hits += int(answer_hit)
        refused += int(answer.refused)
        rows.append(
            {
                "question": question,
                "recall_hit": recall_hit,
                "answer_hit": answer_hit,
                "refused": answer.refused,
                "expected_refusal": expect_refusal,
                "confidence": round(answer.confidence, 4),
                "expected_sources": sorted(expected_sources),
                "retrieved_sources": sorted(retrieved_sources),
            }
        )
    total = max(len(cases), 1)
    return {
        "total": len(cases),
        "recall_at_k": round(recall_hits / total, 4),
        "answer_term_hit_rate": round(answer_hits / total, 4),
        "refusal_rate": round(refused / total, 4),
        "rows": rows,
    }
