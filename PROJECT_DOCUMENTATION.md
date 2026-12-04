# ResumeParserAI — Architecture & Code Documentation

A technical architecture and module reference for **ResumeParserAI** (`v3.0.0`), covering batch PDF ingestion, deterministic metadata normalization, section-chunked `pgvector` + field-weighted BM25 retrieval, evaluation, and Neon Cloud integration.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph Frontend["Frontend (React 19 / Vercel)"]
        UI["Dashboard / Upload / Search UI"]
        UploadComp["UploadForm.js"]
        SearchComp["SearchPage.js"]
        ResultComp["SearchResult.js"]
        RTClient["realtimeClient.js (@neon/realtime-react)"]
    end

    subgraph Backend["FastAPI Backend (Render / Docker)"]
        Router["routes/resume.py (v3.0.0 API)"]
        BG["BackgroundTasks (Batch PDF Worker)"]
        Parser["utils/gemini_parser.py + parser_helpers.py"]
        Norm["utils/normalizer.py + skill_aliases.json"]
        Chunker["utils/chunker.py + utils/chunk_search.py"]
        BM25["utils/bm25_search.py + utils/tokenizer.py"]
        Finder["utils/gemini_finder.py (temp=0 + cache)"]
        Fused["utils/fused_search.py (RRF + cutoffs + bands)"]
        Embed["utils/embeddings.py (gemini-embedding-001, 768d)"]
    end

    subgraph Neon["Neon Cloud & Gemini"]
        PG[("Neon Postgres + pgvector HNSW\n(resume + resume_chunk)")]
        S3[("Neon Object Storage\n(S3 PDF bucket)")]
        RT["Neon Realtime WebSockets"]
        Gemini["Google Gemini API"]
    end

    UploadComp -->|"1. POST /api/v1/resume/ (up to 10 PDFs)"| Router
    Router -->|"2. Queue batch"| BG
    BG -->|"3. Parse PDF"| Parser --> Gemini
    BG -->|"4. Compute YoE, GPA, canonical skills"| Norm
    BG -->|"5. Store raw PDF"| S3
    BG -->|"6. Upsert resume + chunks"| PG
    BG -->|"7. Embed whole + section chunks"| Embed --> Gemini
    RTClient <-->|"Live sealed query (no vectors)"| RT

    SearchComp -->|"8. POST /api/v1/search-resume/"| Router
    Router -->|"9. Query embedding + decomposed criteria"| Embed & Finder
    Finder -->|"10. Classify must-have vs nice-to-have"| Norm
    Router -->|"11. Hard filters across all candidates"| PG
    Router -->|"12. Top-50 BM25 + Top-50 chunk HNSW"| BM25 & Chunker
    BM25 & Chunker -->|"13. Weighted RRF + evidence bands"| Fused --> ResultComp
```

---

## 2. Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **API Server** | **FastAPI** + Uvicorn + `slowapi` | Async REST endpoints, `20/min` search rate limiting, background PDF batch workers |
| **Database & Vectors** | **Neon PostgreSQL** + **`pgvector`** | Stores structured JSON, normalized columns (`GIN`), whole-resume (`768d` HNSW) & section chunks (`resume_chunk` HNSW `m=16`, `ef_construction=64`) |
| **Object Storage** | **Neon Object Storage** (`boto3`) | S3-compatible PDF persistence and presigned PDF download URLs |
| **Realtime Sync** | **Neon Realtime** (`@neon/realtime-react`) | WebSocket live table updates via HMAC-sealed read-only queries (`seal_live_query`, excluding vector columns to cut egress) |
| **LLM & Embeddings** | **Google GenAI** (`gemini-3.5-flash-lite`, `gemini-embedding-001`) | Structured PDF extraction, `temperature=0` query decomposition (cached), 768-dim L2-normalized embeddings |
| **Lexical Engine** | **`rank-bm25`** (`BM25Okapi`) + custom tech tokenizer | Field-weighted lexical search preserving `c++`, `c#`, `.net`, `node.js`, `ci/cd` |
| **Frontend** | **React 19** + React Router v7 + Axios | Candidate upload, realtime dashboard, and explainable search UI |

---

## 3. End-to-End Flows

### 3.1 Batch PDF Upload & Indexing (`POST /api/v1/resume/`)
1. Accepts up to `10` PDF files per request and immediately returns a `batch_id` (`BatchUploadResponse`), trackable via `GET /api/v1/resume/batch/{batch_id}` and Neon Realtime.
2. `_process_batch_background` runs per PDF:
   - Extracts structured JSON via `gemini_parser.py` (with PyMuPDF/heuristic fallback in `parser_helpers.py`).
   - Uploads the PDF to Neon Object Storage (`storage.py`) and obtains `storage_key`.
   - Computes deterministic Phase 2 metadata (`years_of_experience`, `gpa_normalized`, `gpa_scale`, `canonical_skills`) via `normalizer.compute_phase2_fields` (zero LLM calls).
   - Generates a whole-resume 768-dim L2-normalized embedding (`Resume.embedding`) and upserts the `Resume` row by `email`.
   - Builds per-section chunks (`build_resume_chunks` in `chunker.py`: `project`, `experience`, `skills`, `education`, and `summary` for thin `<= 25`-word bios), embeds them in batches of `20` with retries (`sync_resume_chunks_on_upsert`), and falls back cleanly to `status='pending'` on transient quota errors.
   - Invalidates the cached in-memory BM25 registry (`invalidate_bm25_index`).

### 3.2 Hybrid Search Pipeline (`POST /api/v1/search-resume/`, `SEARCH_MODE=fused`)
1. **Query Embedding & Cached Decomposition:** Generates a query embedding (`RETRIEVAL_QUERY`) and extracts structured criteria via `gemini_finder.extract_prompt_info` (`temperature=0`, normalized-text cache, heuristic fallback).
2. **Must-Have vs. Nice-to-Have Classification (`normalizer.decompose_query_v2`):**
   - Canonicalizes skills via `skill_aliases.json` (`191` aliases → `124` canonical skills).
   - Promotes explicit clauses (`required`/`must`, `"N+ years"`, `"N yrs"`, `"N years (of) experience"`, explicit GPA bounds with per-scale mapping like `{"4.0": 3.7, "10.0": 8.5}`) into `must_have`.
3. **Pre-Fusion Hard Filtering (`search_v2.evaluate_must_have_filters`):**
   - Filters **all completed candidates** before retrieval (removing v1's Stage-1 top-10 bottleneck).
   - Compares GPA on the candidate's own scale when requested (`8.7/10` passes `>= 8.5/10` without linear `10→4` rejection).
   - Applies `UNKNOWN_FIELD_POLICY` (`include_with_penalty`: keeps `NULL` YoE or ambiguous GPA like bare `4.2` with a warning flag and `0.85x` multiplicative score penalty per unknown field).
4. **Dual Retrieval:**
   - **Field-Weighted BM25 (`bm25_search.py`):** Scores `projects (3.4)`, `titles (3.2)`, `experience (3.0)`, `skills (0.65)`, `education (0.30)`, `summary (0.25)` (`k1=1.5`, `b=0.35`), adds `+1.25` per corroborated skill, multiplies skills-only matches by `0.30`, and excludes standalone generic role words (`engineer`, `developer`, `senior`). Takes top `50`.
   - **Section Chunk Vector Search (`chunk_search.py`):** Queries pgvector HNSW over `resume_chunk`, drops chunks below `CHUNK_MIN_SIMILARITY = 0.62`, applies section weights (`project: 1.00`, `experience: 0.95`, `skills: 0.72`, `education: 0.60`, `summary: 0.45`), and scores each candidate as `best + 0.30 * second_best`. Takes top `50`.
5. **Weighted RRF, Evidence Cutoffs & Bands (`fused_search.py`):**
   - **Min-evidence cutoff:** Excludes candidates whose BM25 hit is skills-list-only with no chunk ≥ `0.62`.
   - **Weighted RRF:** `0.8 / (60 + r_bm25) + 1.2 / (60 + r_chunk) + 0.004 * nice_ratio`.
   - **Relative tail cutoff:** Drops trailing candidates with `bm25 < 0.25x` top BM25 **and** `chunk_score < 0.65x` top chunk score.
   - Normalizes top returned score to `100` (`"Relative to this search"`) while deriving `score_band` (`Strong` / `Good` / `Fair`) strictly from proof.

---

## 4. Key Files Reference

### Backend (`backend/`)
- `main.py` — FastAPI app (`v3.0.0`), CORS/TrustedHost middleware, rate limiter, `/health` & `/` routes.
- `database.py` — Pooled runtime (`DATABASE_URL`) vs. direct DDL (`DATABASE_URL_UNPOOLED`) Neon engine + SQLite fallback.
- `models.py` & `schemas.py` — `Resume` & `ResumeChunk` ORM models (`ON DELETE CASCADE`) and API response schemas.
- `routes/resume.py` — API router (`/api/v1/resume/`, `/resumes/`, `/search-resume/`, `/config/status`, `/resumes/live`).
- `utils/config_search.py` — Search mode selection (`legacy` | `v2` | `bm25` | `chunk` | `fused`), weights, cutoffs, stopwords, and `GENERIC_ROLE_WORDS`.
- `utils/normalizer.py` & `utils/skill_aliases.json` — Deterministic skills, YoE, scale-aware GPA, and query classifier.
- `utils/tokenizer.py` & `utils/bm25_search.py` — Tech-aware tokenizer, `FieldWeightedBM25Index`, and thread-safe `BM25IndexRegistry`.
- `utils/chunker.py`, `utils/chunk_search.py`, `utils/embeddings.py` — Per-section chunk builder, pgvector retrieval/aggregation, and batch `gemini-embedding-001` calls.
- `utils/search_v2.py` & `utils/fused_search.py` — Hard filters, RRF scoring, evidence bands, cutoffs, and explanation builder.
- `utils/gemini_parser.py`, `utils/gemini_finder.py`, `utils/parser_helpers.py` — Gemini PDF/query extraction and local fallbacks.
- `utils/storage.py` & `utils/realtime.py` — Neon S3 presigned URLs and Realtime query sealing.
- `migrations/` & `scripts/` — Additive `002`/`003` up/down SQL migrations, backfills (`backfill_phase2.py`, `backfill_phase4.py`), and `compare_branch_legacy_vs_fused.py`.
- `eval/` & `tests/` — 24-query dev/test benchmark (`run_eval.py`, `queries.json`, `fixtures/synthetic_resumes.json`, baselines) and 46 `unittest` tests.

### Frontend (`frontend/src/`)
- `api.js` — Axios client pointing to `REACT_APP_API_URL`.
- `UploadForm.js` & `DashboardPage.js` — Batch upload, job polling, and live Neon Realtime candidate table.
- `SearchPage.js`, `SearchResult.js`, `components/CandidateProfile.js` — Prompt UI, relative `0–100` score & evidence bands, matched/missing badges, best chunk snippets, warning flags, and legacy compatibility.
- `realtimeClient.js` — `@neon/realtime-react` client helper.

---

## 5. Rollback & Operations
See [docs/RUNBOOK_V2.md](docs/RUNBOOK_V2.md) for full branch-first migration, backfill retry (`--only-pending`), and rollback steps. Instant code rollback requires only setting `SEARCH_MODE=legacy`.
