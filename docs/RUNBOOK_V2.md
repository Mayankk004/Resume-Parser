# Resume Parser Search v2 / Fused Migration & Validation Runbook

This runbook documents the additive schema migrations, deterministic and embedding backfills, branch validation steps, environment toggles, and safe rollback order for migrating a **Neon branch** from `SEARCH_MODE=legacy` to `SEARCH_MODE=fused`.

> **Safety rules**
> - Run against a **Neon branch first**, never directly on `main`.
> - `SEARCH_MODE` defaults to `"legacy"` in code (`backend/utils/config_search.py`). Do not switch production traffic until step 5 succeeds on the branch.
> - Use the branch's **unpooled** Postgres URL (`DATABASE_URL_UNPOOLED` / `--database-url`) for DDL migrations (`002`, `003`).

---

## 1. Prerequisites

From the repository root (`Resume-Parser-main`):

```powershell
$BRANCH_URL = "<NEON_BRANCH_UNPOOLED_POSTGRES_URL>"
```

Ensure `backend/.venv` is active or invoke `.\backend\.venv\Scripts\python.exe` directly, and ensure `GEMINI_API_KEY` is present in `backend/.env` before running the Phase 4 backfill or the live branch comparison script.

---

## 2. Apply Additive Migrations on the Neon Branch

Apply Phase 2 structured columns (`years_of_experience`, `gpa_normalized`, `gpa_scale`, `canonical_skills`) and Phase 4 chunk table (`resume_chunk` + HNSW cosine index):

```powershell
# 1) Phase 2 structured columns & GIN index on canonical_skills
.\backend\.venv\Scripts\python.exe backend/scripts/migrate_phase2.py --action up --database-url "$BRANCH_URL"

# 2) Phase 4 resume_chunk table & HNSW index (m=16, ef_construction=64)
.\backend\.venv\Scripts\python.exe backend/scripts/migrate_phase4.py --action up --database-url "$BRANCH_URL"
```

---

## 3. Backfill Existing Branch Data

Run both idempotent backfills in order:

```powershell
# 1) Phase 2 deterministic backfill (ZERO LLM calls; parses stored JSON + dates/GPA)
# Optional preview first:
.\backend\.venv\Scripts\python.exe backend/scripts/backfill_phase2.py --database-url "$BRANCH_URL" --dry-run
# Execute update:
.\backend\.venv\Scripts\python.exe backend/scripts/backfill_phase2.py --database-url "$BRANCH_URL"

# 2) Phase 4 section chunk creation + batch gemini-embedding-001 embedding
.\backend\.venv\Scripts\python.exe backend/scripts/backfill_phase4.py --database-url "$BRANCH_URL"

# Optional retry if any transient API errors left status='pending' or 'failed':
.\backend\.venv\Scripts\python.exe backend/scripts/backfill_phase4.py --database-url "$BRANCH_URL" --only-pending
```

---

## 4. Validate Side-by-Side Legacy vs. Fused Search on the Branch

Run 3 representative queries against the migrated/backfilled Neon branch in both `legacy` and `fused` modes:

```powershell
.\backend\.venv\Scripts\python.exe backend/scripts/compare_branch_legacy_vs_fused.py --database-url "$BRANCH_URL" --top-k 5
```

Confirm:
- `branch check` reports `phase2_cols` present and `resume_chunk` table populated.
- Fused results include per-candidate `rrf_score`, `bm25_rank`, `chunk_rank`, `best_chunk_type`, `matched_terms_by_field`, and `unknown_fields`, and enforce hard filters before fusion.

---

## 5. Rollout Environment Settings

Once branch validation passes and you are ready to enable fused search on a branch/staging runtime:

```env
SEARCH_MODE=fused
UNKNOWN_FIELD_POLICY=include_with_penalty
```

Available `SEARCH_MODE` values: `legacy` (default), `v2`, `bm25`, `chunk`, `fused`.
Available `UNKNOWN_FIELD_POLICY` values: `include_with_penalty` (default), `exclude`.

---

## 6. Rollback Procedure

Because all migrations are additive and `Resume.embedding` + `SEARCH_MODE="legacy"` remain intact:

1. **Instant code rollback (zero downtime):** unset `SEARCH_MODE` or set `SEARCH_MODE=legacy`.
2. **Schema rollback (reverse order: 003 down first, then 002 down):**

```powershell
# Drop resume_chunk indexes & table (leaves resume table untouched)
.\backend\.venv\Scripts\python.exe backend/scripts/migrate_phase4.py --action down --database-url "$BRANCH_URL"

# Drop Phase 2 columns & GIN index from resume table
.\backend\.venv\Scripts\python.exe backend/scripts/migrate_phase2.py --action down --database-url "$BRANCH_URL"
```
