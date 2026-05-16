"""CLI entry point.

Two commands, both print a single JSON object to stdout (no other text):
  ingest --docs <folder>             chunk + embed + persist FAISS index
  query  --question <text> [--k N]   retrieve, ask LLM, audit, return JSON
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Silence chatty HuggingFace download bars before any import that triggers them.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import typer

PROJECT_ROOT = Path(__file__).parent.resolve()
AUDIT_PATH = PROJECT_ROOT / "audit.log"

app = typer.Typer(
    add_completion=False,
    help="Compliance Document Intelligence — local RAG over AML/KYC policies.",
    no_args_is_help=True,
)


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _print_json(obj: dict | str) -> None:
    if isinstance(obj, str):
        sys.stdout.write(obj + "\n")
    else:
        sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    sys.stdout.flush()


@app.command()
def ingest(
    docs: Path = typer.Option(..., "--docs", help="Path to the policies folder."),
) -> None:
    """Chunk, embed, and persist policy documents into the local FAISS store."""
    from src.config import get_settings
    from src.ingest import run_ingest

    settings = get_settings()
    try:
        summary = run_ingest(docs, settings)
    except FileNotFoundError as e:
        _print_json({"status": "error", "error": str(e)})
        raise typer.Exit(code=1)
    except Exception as e:
        _print_json({"status": "error", "error": f"Ingest failed: {e}"})
        raise typer.Exit(code=1)

    _print_json({"status": "ok", **summary})


@app.command()
def query(
    question: str = typer.Option(..., "--question", help="Compliance question to ask."),
    k: int = typer.Option(3, "--k", help="Number of chunks to retrieve. Default: 3."),
) -> None:
    """Answer a compliance question. Always prints a structured JSON response to stdout."""
    from src.config import get_settings
    from src.query import run_query

    try:
        settings = get_settings()
        response = run_query(
            question=question, k=k, settings=settings, audit_path=AUDIT_PATH
        )
        _print_json(response.model_dump(mode="json"))
    except Exception as e:
        # last-resort safety net so stdout is always a valid JSON object
        _print_json(
            {
                "question": question,
                "answer": "",
                "citations": [],
                "model": "unknown",
                "latency_ms": 0,
                "timestamp": _iso_utc_now(),
                "error": f"Unhandled error: {e}",
            }
        )


if __name__ == "__main__":
    app()
