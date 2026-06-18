FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY static ./static
COPY examples ./examples
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e . \
    && python -m rag_agent.cli ingest examples/docs --index data/index/hybrid_index.json

EXPOSE 8000
CMD ["uvicorn", "rag_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
