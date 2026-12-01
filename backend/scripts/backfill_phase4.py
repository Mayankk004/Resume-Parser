"""Phase 4 backfill script: chunk existing resumes and batch-embed pending chunks.

Supports:
  1. Creating section chunks + embeddings for completed resumes that have no chunks yet.
  2. Retrying existing `pending` or `failed` chunks (e.g. after transient upload failures).

Usage:
    backend/.venv/Scripts/python.exe backend/scripts/backfill_phase4.py --database-url "<NEON_BRANCH_URL>"
    backend/.venv/Scripts/python.exe backend/scripts/backfill_phase4.py --database-url "<NEON_BRANCH_URL>" --only-pending
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

from sqlalchemy import create_engine, text

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import _normalize_pg_url  # noqa: E402
from utils.chunker import build_resume_chunks  # noqa: E402
from utils.config_search import CHUNK_BATCH_SIZE  # noqa: E402
from utils.embeddings import generate_document_embeddings_batch  # noqa: E402


def _parse_json_field(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return default
    return default


def _format_vec(vec: List[float]) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"


def backfill_chunks(
    database_url: str,
    only_pending: bool = False,
    batch_size: int = CHUNK_BATCH_SIZE,
) -> Dict[str, int]:
    engine = create_engine(_normalize_pg_url(database_url), pool_pre_ping=True)
    inserted_chunks = 0
    embedded_chunks = 0
    failed_chunks = 0

    try:
        # 1. Insert missing chunks for completed resumes that currently have zero resume_chunk rows
        if not only_pending:
            with engine.begin() as conn:
                resumes = conn.execute(
                    text(
                        "SELECT r.id, r.skills, r.work_experience, r.education, r.certifications, r.projects "
                        "FROM resume r "
                        "WHERE r.status = 'completed' "
                        "AND NOT EXISTS (SELECT 1 FROM resume_chunk c WHERE c.resume_id = r.id) "
                        "ORDER BY r.id"
                    )
                ).mappings().all()

                for r in resumes:
                    payload = {
                        "skills": _parse_json_field(r["skills"], {}),
                        "work_experience": _parse_json_field(r["work_experience"], []),
                        "education": _parse_json_field(r["education"], []),
                        "certifications": _parse_json_field(r["certifications"], []),
                        "projects": _parse_json_field(r["projects"], []),
                    }
                    chunks = build_resume_chunks(payload)
                    for ch in chunks:
                        conn.execute(
                            text(
                                "INSERT INTO resume_chunk (resume_id, chunk_type, chunk_text, status) "
                                "VALUES (:rid, :ctype, :ctext, 'pending')"
                            ),
                            {
                                "rid": r["id"],
                                "ctype": ch["chunk_type"],
                                "ctext": ch["chunk_text"],
                            },
                        )
                        inserted_chunks += 1

        # 2. Batch-embed all pending/failed chunks (or embedding IS NULL)
        with engine.connect() as conn:
            pending_rows = conn.execute(
                text(
                    "SELECT id, chunk_text FROM resume_chunk "
                    "WHERE status IN ('pending', 'failed') OR embedding IS NULL "
                    "ORDER BY id"
                )
            ).mappings().all()

        for start in range(0, len(pending_rows), max(1, batch_size)):
            batch = pending_rows[start : start + max(1, batch_size)]
            texts = [row["chunk_text"] for row in batch]
            try:
                vectors = generate_document_embeddings_batch(texts, batch_size=len(texts))
                with engine.begin() as conn:
                    for row, vec in zip(batch, vectors):
                        conn.execute(
                            text(
                                "UPDATE resume_chunk "
                                "SET embedding = CAST(:emb AS vector), status = 'completed' "
                                "WHERE id = :cid"
                            ),
                            {"emb": _format_vec(vec), "cid": row["id"]},
                        )
                        embedded_chunks += 1
            except Exception as exc:
                print(f"[WARN] Batch chunk embedding failed ({len(batch)} items): {exc}")
                failed_chunks += len(batch)

        print(
            f"[OK] Phase 4 backfill complete: inserted={inserted_chunks}, "
            f"embedded={embedded_chunks}, remaining_pending={failed_chunks}."
        )
        return {
            "inserted": inserted_chunks,
            "embedded": embedded_chunks,
            "remaining_pending": failed_chunks,
        }
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill and batch-embed resume_chunk rows.")
    parser.add_argument(
        "--database-url",
        default=os.getenv("BRANCH_DATABASE_URL") or os.getenv("DATABASE_URL_UNPOOLED", ""),
        help="Target Postgres URL (defaults to BRANCH_DATABASE_URL or DATABASE_URL_UNPOOLED).",
    )
    parser.add_argument(
        "--only-pending",
        action="store_true",
        help="Skip scanning resumes for missing chunks and only retry pending/failed chunks.",
    )
    parser.add_argument("--batch-size", type=int, default=CHUNK_BATCH_SIZE)
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("Provide --database-url or set BRANCH_DATABASE_URL / DATABASE_URL_UNPOOLED.")
    backfill_chunks(args.database_url, only_pending=args.only_pending, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
