from pathlib import Path

from fastapi.testclient import TestClient

from rag_agent.agent import RagAgent
from rag_agent.api import app
from rag_agent.evaluation import evaluate


def test_build_and_search(tmp_path: Path):
    source = tmp_path / "docs"
    source.mkdir()
    (source / "a.md").write_text("# Hello\nThis project supports Markdown and PDF.", encoding="utf-8")
    (source / "b.md").write_text("# World\nIt returns cited answers.", encoding="utf-8")
    index_path = tmp_path / "index.json"
    agent = RagAgent()
    count = agent.build_index(source, index_path)
    assert count >= 2
    found = agent.search("What does it support?")
    assert found
    answer = agent.answer("What does it support?")
    assert answer.citations


def test_refusal_for_unrelated_question(tmp_path: Path):
    source = tmp_path / "docs"
    source.mkdir()
    (source / "a.md").write_text("# Hello\nThis project supports Markdown and PDF.", encoding="utf-8")
    agent = RagAgent.from_documents(source)
    answer = agent.answer("Does it support rocket docking?")
    assert answer.refused is True


def test_evaluation_report(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "overview.md").write_text(
        "# Overview\nThis project supports Markdown, TXT, and PDF ingestion.\n",
        encoding="utf-8",
    )
    index_path = tmp_path / "index.json"
    agent = RagAgent()
    agent.build_index(docs, index_path)
    qa = tmp_path / "qa.json"
    qa.write_text(
        """
        [
          {
            "question": "Markdown PDF ingestion",
            "expected_sources": ["overview.md"],
            "expected_terms": ["markdown", "pdf"]
          }
        ]
        """,
        encoding="utf-8",
    )
    report = evaluate(RagAgent.from_index_path(index_path), qa)
    assert report["total"] == 1
    assert report["recall_at_k"] == 1.0


def test_api_health_and_ask(tmp_path: Path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "overview.md").write_text(
        "# Overview\nThis project supports Markdown, TXT, and PDF ingestion.\n",
        encoding="utf-8",
    )
    index_path = tmp_path / "index.json"
    RagAgent().build_index(docs, index_path)
    monkeypatch.setenv("RAG_INDEX_PATH", str(index_path))
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["index_exists"] is True
    ask = client.post("/ask", json={"question": "Markdown PDF ingestion", "top_k": 2, "min_confidence": 0.01})
    assert ask.status_code == 200
    assert "answer" in ask.json()
