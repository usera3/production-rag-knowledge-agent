from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .text import normalize_text


SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    path: str
    title: str
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source_id: str
    source_path: str
    title: str
    text: str
    start_char: int
    end_char: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentChunk":
        return cls(**data)


def read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - only triggered without optional dep
        raise RuntimeError("PDF support requires pypdf. Install pypdf or use txt/md files.") from exc
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_document(path: Path, root: Path | None = None) -> SourceDocument:
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path}")
    if path.suffix.lower() == ".pdf":
        text = read_pdf(path)
    else:
        text = path.read_text(encoding="utf-8")
    base = root or path.parent
    source_path = str(path.relative_to(base)) if path.is_relative_to(base) else str(path)
    return SourceDocument(
        source_id=source_path.replace("\\", "/"),
        path=source_path.replace("\\", "/"),
        title=path.stem.replace("-", " ").replace("_", " ").strip(),
        text=normalize_text(text),
    )


def discover_documents(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_SUFFIXES else []
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def chunk_document(doc: SourceDocument, chunk_size: int = 900, overlap: int = 160) -> list[DocumentChunk]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    text = doc.text
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            split_at = max(text.rfind("。", start, end), text.rfind(".", start, end), text.rfind("\n", start, end))
            if split_at > start + chunk_size * 0.45:
                end = split_at + 1
        chunk_text = normalize_text(text[start:end])
        if chunk_text:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.source_id}#{idx}",
                    source_id=doc.source_id,
                    source_path=doc.path,
                    title=doc.title,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                )
            )
            idx += 1
        if end >= len(text):
            break
        start = max(end - overlap, 0)
    return chunks


def write_chunks(path: Path, chunks: list[DocumentChunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([chunk.to_dict() for chunk in chunks], ensure_ascii=False, indent=2), encoding="utf-8")


def read_chunks(path: Path) -> list[DocumentChunk]:
    return [DocumentChunk.from_dict(item) for item in json.loads(path.read_text(encoding="utf-8"))]

