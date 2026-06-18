from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import RagAgent
from .config import DEFAULT_INDEX_PATH
from .evaluation import evaluate


def cmd_ingest(args: argparse.Namespace) -> int:
    agent = RagAgent()
    count = agent.build_index(Path(args.source), Path(args.index), chunk_size=args.chunk_size, overlap=args.overlap)
    print(json.dumps({"indexed_chunks": count, "index_path": str(args.index)}, ensure_ascii=False, indent=2))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    agent = RagAgent.from_index_path(Path(args.index))
    results = [result.to_dict() for result in agent.search(args.query, top_k=args.top_k)]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    agent = RagAgent.from_index_path(Path(args.index))
    answer = agent.answer(args.question, top_k=args.top_k, min_confidence=args.min_confidence)
    print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    index_path = Path(args.index).resolve()
    agent = RagAgent.from_index_path(index_path)
    report = evaluate(agent, Path(args.qa).resolve(), top_k=args.top_k)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Production RAG Knowledge Agent")
    parser.set_defaults(func=None)
    sub = parser.add_subparsers()

    ingest = sub.add_parser("ingest", help="Build an index from a document folder or file.")
    ingest.add_argument("source")
    ingest.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    ingest.add_argument("--chunk-size", type=int, default=420)
    ingest.add_argument("--overlap", type=int, default=80)
    ingest.set_defaults(func=cmd_ingest)

    search = sub.add_parser("search", help="Search indexed chunks.")
    search.add_argument("query")
    search.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    search.add_argument("--top-k", type=int, default=5)
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", help="Ask a question and return a cited answer.")
    ask.add_argument("question")
    ask.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--min-confidence", type=float, default=0.04)
    ask.set_defaults(func=cmd_ask)

    eval_cmd = sub.add_parser("eval", help="Evaluate retrieval quality with a QA file.")
    eval_cmd.add_argument("qa")
    eval_cmd.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    eval_cmd.add_argument("--top-k", type=int, default=3)
    eval_cmd.add_argument("--output")
    eval_cmd.set_defaults(func=cmd_eval)

    serve = sub.add_parser("serve", help="Run the FastAPI app with uvicorn.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=lambda args: _serve(args))

    return parser


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rag_agent.api:app", host=args.host, port=args.port, reload=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.func is None:
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
