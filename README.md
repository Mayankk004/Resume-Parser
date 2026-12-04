# ResumeParserAI

**ResumeParserAI** is a full-stack AI resume parsing and hybrid retrieval platform powered by **Google Gemini**, **Neon PostgreSQL (`pgvector` HNSW + Object Storage + Realtime)**, **FastAPI**, and **React**. Recruiters can batch-upload PDF resumes, track live processing updates, and search candidates in plain natural language with evidence-backed explanations.

- **Live Frontend (Vercel):** https://resume-parser-ai-five.vercel.app
- **Live API (Render):** https://resume-parser-backend-mk20.onrender.com
- **Migration & Rollout Runbook:** [docs/RUNBOOK_V2.md](docs/RUNBOOK_V2.md)

---

## Key Features

- **Multimodal PDF Parsing & Batch Ingestion:** Uploads up to **10 PDFs per batch** asynchronously (`BackgroundTasks`) via Google **Gemini Structured Outputs** (or **PyMuPDF** heuristic fallback) and stores source PDFs in **Neon S3-compatible Object Storage** with presigned download links.
- **Deterministic Candidate Normalization (Zero LLM Cost):** Computes canonical skill sets (`191` aliases → `124` canonical skills while excluding coursework tags and out-of-context prose), non-overlapping **years of experience**, and scale-aware **GPA normalization** (`4.0` / `10.0` / `100.0`, flagging ambiguous scales).
- **Hybrid BM25 + Section-Chunked `pgvector` Search (`SEARCH_MODE=fused`):**
  - Splits each resume into granular chunks (`project`, `experience`, `skills`, `education`, `summary`) embedded with **`gemini-embedding-001` (768 dims)** and indexed in PostgreSQL (`resume_chunk` HNSW cosine index).
  - Applies deterministic hard filters (`must_have` skills, minimum years of experience, per-scale GPA bounds) **across all candidates before ranking** (eliminating single-vector top-10 bottlenecks).
  - Fuses **field-weighted `BM25Okapi`** (`projects` / `titles` / `experience` >5x `skills`, corroboration bonuses, skills-only penalties) with **section-chunk similarity** via **weighted Reciprocal Rank Fusion (RRF)** (`k=60`).
  - Drops weak/skills-only buzzword matches via minimum-evidence (`>= 0.62` chunk similarity or non-skills lexical proof) and signal-spread cutoffs—returning `0` results when no candidate qualifies.
- **Explainable Recruiter UI & Realtime Live Status:** Displays relative `0–100` ranking scores, evidence-gated **`Strong` / `Good` / `Fair`** bands, matched/missing skills, strongest matching chunk snippet, and unknown-field warnings, synced over **Neon Realtime WebSockets** (`@neon/realtime`).
- **One-Flag Rollback:** Keeps `Resume.embedding` intact and `DEFAULT_SEARCH_MODE="legacy"` in code so `SEARCH_MODE=legacy` restores v1 behavior with zero schema changes.

---

## Search Modes & Eval Benchmark

Evaluated across **24 labeled queries** (`12` dev / `12` test) and **35 synthetic trap resumes + live DB** (`eval-v1`):

| Metric | v1 (`legacy`) | v2 (`fused` — Production) |
| :--- | :---: | :---: |
| **Mean NDCG@5** | `0.9360` | **`0.9748`** |
| **Mean NDCG@10** | `0.9477` | **`0.9707`** |
| **Mean Recall@10** | `0.9228` | **`0.9471`** |
| **Adversarial Trap Assertions** | `17 / 23` | **`23 / 23`** |
| **Irrelevant (`grade=0`) Returned / Query** | `5.92` (`4.79` combined) | **`4.50` (`3.42` combined)** |

Supported `SEARCH_MODE` values: `legacy` (default in code), `v2`, `bm25`, `chunk`, `fused` (active in `render.yaml`).

---

## Tech Stack

- **Backend:** FastAPI (`v3.0.0`), Python 3.11+, SQLAlchemy, `rank-bm25`, PyMuPDF (`fitz`), `slowapi`, `boto3`
- **AI & Embeddings:** Google `google-genai` (`gemini-3.5-flash-lite` structured parsing & `temp=0` cached query decomposition, `gemini-embedding-001` 768-dim L2-normalized vectors)
- **Database & Storage:** Neon PostgreSQL + `pgvector` (HNSW `vector_cosine_ops` + GIN on `canonical_skills`), Neon Object Storage, Neon Realtime
- **Frontend:** React 19, React Router v7, Axios, `@neon/realtime-react`, Lucide Icons
- **Deployment & Tests:** Docker, Render (`render.yaml`), Vercel (`frontend/`), Python `unittest` (`46` tests), Jest (`3` tests)

---

## Local Setup & Commands

### Prerequisites
- Python 3.11+ & Node.js 18+
- Neon PostgreSQL database with `pgvector` (or local SQLite fallback in `legacy` mode)
- Google Gemini API key (`GEMINI_API_KEY`)

### 1. Backend
```bash
git clone https://github.com/Mayankk004/Resume-Parser.git
cd Resume-Parser/backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Fill DATABASE_URL, DATABASE_URL_UNPOOLED, GEMINI_API_KEY, etc.
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Migrations, Backfills & Eval (Fused Mode)
See [docs/RUNBOOK_V2.md](docs/RUNBOOK_V2.md) for branch-first migration, backfill, and rollback commands:
```bash
python backend/scripts/migrate_phase2.py --action up --database-url "$DATABASE_URL_UNPOOLED"
python backend/scripts/backfill_phase2.py --database-url "$DATABASE_URL_UNPOOLED"
python backend/scripts/migrate_phase4.py --action up --database-url "$DATABASE_URL_UNPOOLED"
python backend/scripts/backfill_phase4.py --database-url "$DATABASE_URL_UNPOOLED"
```

### 3. Frontend
```bash
cd frontend
npm install
npm start
```

### 4. Tests & Offline Eval
```bash
python -m unittest discover -s backend/tests -p "test_*.py" -v
cd frontend && npm test -- --watchAll=false
python backend/eval/run_eval.py --mode fused
```
