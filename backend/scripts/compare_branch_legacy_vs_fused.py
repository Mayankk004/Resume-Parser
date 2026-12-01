"""Run 3 sample queries side by side in LEGACY vs FUSED mode against a Neon branch DB.

Does NOT run any migrations or write to any database. Uses read-only queries + cached/live
Gemini query embedding and prompt parsing. Masks email/phone and outputs ranking comparison.

Usage:
    backend/.venv/Scripts/python.exe backend/scripts/compare_branch_legacy_vs_fused.py --database-url "<NEON_BRANCH_URL>"
"""

from __future__ import annotations

import argparse
from datetime import date
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import _normalize_pg_url  # noqa: E402
from models import Resume  # noqa: E402
from routes.resume import _cosine_distance_py, _score_candidate, _to_resume_response  # noqa: E402
from utils.bm25_search import FieldWeightedBM25Index  # noqa: E402
from utils.chunk_search import search_chunks_pg  # noqa: E402
from utils.config_search import CHUNK_MIN_SIMILARITY, FUSED_CHUNK_TOP_N  # noqa: E402
from utils.embeddings import generate_query_embedding  # noqa: E402
from utils.fused_search import FusedConfig, run_fused_search  # noqa: E402
from utils.gemini_finder import extract_prompt_info  # noqa: E402
from utils.normalizer import decompose_query_v2  # noqa: E402
from utils.search_v2 import evaluate_must_have_filters  # noqa: E402

SAMPLE_QUERIES: List[str] = [
    "Python developer with RAG and LLM agent orchestration experience",
    "Senior Backend engineer required: Python and PostgreSQL, minimum 3 years experience",
    "Machine Learning engineer with Docker, FastAPI, and NLP evaluation experience",
]


def _run_legacy_top5(db_resumes: List[Resume], query_emb: List[float], extracted: Dict[str, Any], prompt: str):
    pairs = [
        (r, max(0.0, 1.0 - _cosine_distance_py(list(r.embedding), query_emb)))
        for r in db_resumes
        if r.embedding is not None
    ]
    pairs.sort(key=lambda pair: pair[1], reverse=True)
    scored = [
        _score_candidate(r, extracted, sim, prompt)
        for r, sim in pairs[:10]
    ]
    scored.sort(key=lambda item: (item.match_score, item.semantic_score, item.keyword_score), reverse=True)
    return scored[:5]


def compare_branch(database_url: str, queries: List[str], top_k: int = 5) -> None:
    engine = create_engine(_normalize_pg_url(database_url), pool_pre_ping=True)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with SessionLocal() as db:
        # Sanity verify migrations 002 + 003 exist on the branch
        cols = db.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'resume' AND column_name IN ('years_of_experience', 'gpa_normalized', 'canonical_skills')"
            )
        ).fetchall()
        has_chunks = db.execute(text("SELECT to_regclass('public.resume_chunk')")).scalar()
        print(f"Branch check: phase2_cols={[c[0] for c in cols]}, resume_chunk={has_chunks}")

        all_resumes = db.query(Resume).filter(Resume.status == "completed").order_by(Resume.id).all()
        print(f"Completed resumes on branch: {len(all_resumes)}\n")
        bm25_idx = FieldWeightedBM25Index([(r.id, r) for r in all_resumes])

        for idx, query in enumerate(queries, start=1):
            print("=" * 96)
            print(f"[Query {idx}] {query}")
            q_emb = generate_query_embedding(query)
            extracted = extract_prompt_info(query)
            q_class = decompose_query_v2(query, extracted)

            legacy_items = _run_legacy_top5(all_resumes, q_emb, extracted, query)

            eligible_ids = [
                r.id for r in all_resumes
                if evaluate_must_have_filters(r, q_class, unknown_policy="include_with_penalty")[0]
            ]
            chunk_cands = search_chunks_pg(
                db,
                q_emb,
                chunk_limit=max(FUSED_CHUNK_TOP_N * 6, 300),
                min_similarity=CHUNK_MIN_SIMILARITY,
                eligible_resume_ids=eligible_ids,
            )
            fused_out = run_fused_search(
                resumes=all_resumes,
                prompt_text=query,
                extracted_prompt_info=extracted,
                bm25_index=bm25_idx,
                chunk_candidates=chunk_cands,
                to_response_fn=_to_resume_response,
                top_k=top_k,
                config=FusedConfig(),
                query_classification=q_class,
            )

            print("  LEGACY (Top 5 of Stage-1 LIMIT 10):")
            for rank, item in enumerate(legacy_items, start=1):
                print(
                    f"    #{rank} id={item.resume.id:<3} score={item.match_score:>5.1f}% "
                    f"sem={item.semantic_score:>5.1f}% kw={item.keyword_score} "
                    f"matched={item.matched_skills[:5]} missing={item.missing_skills[:4]}"
                )

            f_results = fused_out["results"]
            f_note = (
                "Showing only candidates with relevant evidence"
                if 0 < len(f_results) < top_k
                else ("No results passed filters/evidence cutoff" if len(f_results) == 0 else None)
            )
            print(
                f"  FUSED (returned={len(f_results)}/{top_k}, excluded={len(fused_out['excluded_candidates'])}"
                + (f", note={f_note!r}" if f_note else "")
                + "):"
            )
            for rank, item in enumerate(f_results, start=1):
                bc = item.best_chunk or {}
                print(
                    f"    #{rank} id={item.resume.id:<3} band={item.score_band:<6} rel={item.relative_score:>5.1f} "
                    f"bm25={item.bm25_score:.2f}(r={item.bm25_rank}) chk_r={item.chunk_rank} "
                    f"best_chunk={bc.get('type')}:{bc.get('title')}"
                )
                print(
                    f"       why={item.why_matched}"
                )
                print(
                    f"       matched={item.matched_skills[:6]} missing={item.missing_skills[:4]} flags={item.flags}"
                )
            if not f_results:
                for excl in fused_out["excluded_candidates"][:5]:
                    print(f"       excluded id={excl['id']} ({excl.get('stage')}): {excl.get('reasons')}")
        print("=" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Legacy vs Fused search on a Neon branch.")
    parser.add_argument(
        "--database-url",
        default=os.getenv("BRANCH_DATABASE_URL", ""),
        help="Neon branch PostgreSQL connection string (falls back to BRANCH_DATABASE_URL).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query", action="append", default=[], help="Repeatable query string to evaluate.")
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("Pass --database-url or set BRANCH_DATABASE_URL.")
    queries = args.query if args.query else SAMPLE_QUERIES
    compare_branch(args.database_url, queries=queries, top_k=args.top_k)


if __name__ == "__main__":
    main()
