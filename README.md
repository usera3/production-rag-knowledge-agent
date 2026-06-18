# Production RAG Knowledge Agent

![demo](static/demo-answer.png)
![refusal](static/demo-refusal.png)

Local-first RAG assistant with hybrid retrieval, cited answers, refusal logic, and offline evaluation.

## Highlights

- Markdown / TXT / PDF ingestion
- overlapping chunking
- BM25 + TF-IDF hybrid retrieval
- cited answers with confidence-based refusal
- offline QA evaluation
- FastAPI service and browser demo

## Benchmark

Latest sample benchmark on 30 cases:

| metric | value |
| --- | --- |
| `recall_at_k` | `1.00` |
| `answer_term_hit_rate` | `1.00` |
| `refusal_rate` | `0.1667` |

## Demo

The browser demo shows:

- a live health badge
- answered questions with matched terms
- ranked citations
- refusal behavior for unsupported questions

Open the service at `http://127.0.0.1:8000/`.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m rag_agent.cli ingest examples/docs
python -m rag_agent.cli ask "回答接口返回哪些字段？"
python -m rag_agent.cli eval eval/sample_qa.json --output eval/report.json
python -m rag_agent.cli serve
```

## API

- `GET /health`
- `POST /ask`
- `POST /search`
- `POST /ingest`

## Project Shape

- `src/rag_agent/` core library and CLI
- `examples/docs/` sample knowledge base
- `eval/` benchmark set and report
- `static/` browser demo and screenshots
- `tests/` automated checks

## Why it fits a portfolio

- reproducible
- measurable
- demoable
- safe under unsupported queries

## Notes

- `RAG_INDEX_PATH`, `RAG_HOST`, `RAG_PORT`, and `RAG_LOG_LEVEL` control runtime behavior.
- Docker builds the index during image creation and starts `uvicorn` on port 8000.
