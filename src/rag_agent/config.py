from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    index_path: Path
    host: str
    port: int
    log_level: str


def load_settings() -> Settings:
    _load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        index_path=resolve_project_path(os.getenv("RAG_INDEX_PATH", "data/index/hybrid_index.json")),
        host=os.getenv("RAG_HOST", "127.0.0.1"),
        port=int(os.getenv("RAG_PORT", "8000")),
        log_level=os.getenv("RAG_LOG_LEVEL", "INFO").upper(),
    )


SETTINGS = load_settings()
DEFAULT_INDEX_PATH = SETTINGS.index_path
