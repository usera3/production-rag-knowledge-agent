from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agent import RagAgent
from .config import DEFAULT_INDEX_PATH, PROJECT_ROOT, load_settings
from .logging_utils import get_logger


app = FastAPI(title="Production RAG Knowledge Agent", version="0.1.0")
logger = get_logger(__name__)


class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    min_confidence: float = 0.04


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


def current_index_path() -> Path:
    return load_settings().index_path


def load_agent(index_path: Path | None = None) -> RagAgent:
    index_path = index_path or current_index_path()
    if not index_path.exists():
        raise HTTPException(status_code=404, detail=f"Index not found: {index_path}")
    return RagAgent.from_index_path(index_path)


@app.get("/health")
def health(request: Request) -> dict:
    settings = load_settings()
    index_path = current_index_path()
    return {
        "status": "ok",
        "index_exists": index_path.exists(),
        "index_path": str(index_path),
        "host": request.url.hostname or settings.host,
        "port": request.url.port or settings.port,
    }


@app.get("/")
def home() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "static" / "index.html")


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    logger.info("api ask question=%s top_k=%d", req.question, req.top_k)
    agent = load_agent()
    return agent.answer(req.question, top_k=req.top_k, min_confidence=req.min_confidence).to_dict()


@app.post("/search")
def search(req: SearchRequest) -> list[dict]:
    logger.info("api search query=%s top_k=%d", req.query, req.top_k)
    agent = load_agent()
    return [result.to_dict() for result in agent.search(req.query, top_k=req.top_k)]


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...), chunk_size: int = Form(420), overlap: int = Form(80)) -> dict:
    logger.info("api ingest files=%d chunk_size=%d overlap=%d", len(files), chunk_size, overlap)
    index_path = current_index_path()
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for file in files:
            out = tmp_path / file.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(await file.read())
        agent = RagAgent()
        count = agent.build_index(tmp_path, index_path, chunk_size=chunk_size, overlap=overlap)
    return {"indexed_chunks": count, "index_path": str(index_path)}
