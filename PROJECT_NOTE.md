# Project Note

## Demo order

1. `python -m rag_agent.cli ingest examples/docs`
2. `python -m rag_agent.cli ask "这个项目支持哪些文档格式？"`
3. `python -m rag_agent.cli eval eval/sample_qa.json`
4. `python -m rag_agent.cli serve`
5. Open `http://127.0.0.1:8000/`

## Screenshots to capture

- home page with health status
- cited answer view
- raw ranked search results
- refusal example for an unrelated question
- evaluation report output

## Resume bullets this repo can support

- Built a local-first RAG assistant with hybrid retrieval, cited answers, and refusal behavior.
- Added offline evaluation with recall and answer-hit metrics.
- Shipped a FastAPI service, Docker image, and browser demo page.
- Structured the project for reproducible public release.

