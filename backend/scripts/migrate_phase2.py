"""Run or roll back the additive Phase 2 migration against a target database URL.

Never runs automatically against main; requires explicit --database-url or
BRANCH_DATABASE_URL / DATABASE_URL_UNPOOLED env var.

Usage:
    backend/.venv/Scripts/python.exe backend/scripts/migrate_phase2.py --action up --database-url "<NEON_BRANCH_UNPOOLED_URL>"
    backend/.venv/Scripts/python.exe backend/scripts/migrate_phase2.py --action down --database-url "<NEON_BRANCH_UNPOOLED_URL>"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from sqlalchemy import create_engine, text

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parent
MIGRATIONS_DIR = BACKEND_DIR / "migrations"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import _normalize_pg_url  # noqa: E402


def apply_migration(database_url: str, action: str) -> None:
    sql_file = (
        MIGRATIONS_DIR / "002_phase2_structured_columns_up.sql"
        if action == "up"
        else MIGRATIONS_DIR / "002_phase2_structured_columns_down.sql"
    )
    sql_text = sql_file.read_text(encoding="utf-8")
    statements = [
        stmt.strip()
        for stmt in sql_text.split(";")
        if stmt.strip() and not all(ln.strip().startswith("--") or not ln.strip() for ln in stmt.splitlines())
    ]

    engine = create_engine(_normalize_pg_url(database_url), pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))
        print(f"[OK] Phase 2 migration ({action}) applied successfully ({len(statements)} statements).")
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply or roll back Phase 2 additive migration.")
    parser.add_argument("--action", choices=("up", "down"), required=True)
    parser.add_argument(
        "--database-url",
        default=os.getenv("BRANCH_DATABASE_URL") or os.getenv("DATABASE_URL_UNPOOLED", ""),
        help="Target direct/unpooled Postgres URL (defaults to BRANCH_DATABASE_URL or DATABASE_URL_UNPOOLED).",
    )
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("Provide --database-url or set BRANCH_DATABASE_URL / DATABASE_URL_UNPOOLED.")
    apply_migration(args.database_url, args.action)


if __name__ == "__main__":
    main()
