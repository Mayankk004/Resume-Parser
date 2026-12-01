"""Deterministic Phase 2 backfill script (ZERO LLM calls).

Reads already-stored resume JSON fields (`skills`, `work_experience`,
`projects`, `certifications`, `gpa`) and populates `years_of_experience`,
`gpa_normalized`, `gpa_scale`, and `canonical_skills` purely in Python.

Usage:
    backend/.venv/Scripts/python.exe backend/scripts/backfill_phase2.py --database-url "<NEON_BRANCH_URL>"
    backend/.venv/Scripts/python.exe backend/scripts/backfill_phase2.py --database-url "<NEON_BRANCH_URL>" --dry-run
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from sqlalchemy import create_engine, text

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import _normalize_pg_url  # noqa: E402
from utils.normalizer import compute_phase2_fields  # noqa: E402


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


def backfill_database(
    database_url: str,
    as_of_date: Optional[date] = None,
    dry_run: bool = False,
) -> int:
    engine = create_engine(_normalize_pg_url(database_url), pool_pre_ping=True)
    updated = 0
    try:
        with engine.begin() as conn:
            rows = conn.execute(
                text(
                    "SELECT id, skills, work_experience, education, certifications, projects, gpa "
                    "FROM resume ORDER BY id"
                )
            ).mappings().all()

            for row in rows:
                payload: Dict[str, Any] = {
                    "skills": _parse_json_field(row["skills"], {}),
                    "work_experience": _parse_json_field(row["work_experience"], []),
                    "education": _parse_json_field(row["education"], []),
                    "certifications": _parse_json_field(row["certifications"], []),
                    "projects": _parse_json_field(row["projects"], []),
                    "gpa": row["gpa"],
                }
                computed = compute_phase2_fields(payload, as_of_date=as_of_date)

                if dry_run:
                    print(
                        f"[DRY-RUN] id={row['id']} yoe={computed['years_of_experience']} "
                        f"gpa_norm={computed['gpa_normalized']} scale={computed['gpa_scale']} "
                        f"skills={len(computed['canonical_skills'])}"
                    )
                else:
                    conn.execute(
                        text(
                            "UPDATE resume SET "
                            "years_of_experience = :yoe, "
                            "gpa_normalized = :gpa_norm, "
                            "gpa_scale = :gpa_scale, "
                            "canonical_skills = CAST(:skills_json AS jsonb) "
                            "WHERE id = :rid"
                        ),
                        {
                            "yoe": computed["years_of_experience"],
                            "gpa_norm": computed["gpa_normalized"],
                            "gpa_scale": computed["gpa_scale"],
                            "skills_json": json.dumps(computed["canonical_skills"]),
                            "rid": row["id"],
                        },
                    )
                updated += 1

        mode = "dry-run inspected" if dry_run else "backfilled"
        print(f"[OK] Phase 2 backfill {mode} {updated} resume row(s) with zero LLM calls.")
        return updated
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Phase 2 columns deterministically (no LLM calls).")
    parser.add_argument(
        "--database-url",
        default=os.getenv("BRANCH_DATABASE_URL") or os.getenv("DATABASE_URL_UNPOOLED", ""),
        help="Target Postgres URL (defaults to BRANCH_DATABASE_URL or DATABASE_URL_UNPOOLED).",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="Optional reference date YYYY-MM-DD for experience durations (defaults to today).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Compute and print without writing DB updates.")
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("Provide --database-url or set BRANCH_DATABASE_URL / DATABASE_URL_UNPOOLED.")
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    backfill_database(args.database_url, as_of_date=as_of, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
