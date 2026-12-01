# Evaluation Label & Fixture Changelog (`draft` -> `approved` / `eval-v1`)

**Date:** `2026-11-30` | **Frozen Tag:** `eval-v1` | **Reference Date (`EVAL_AS_OF_DATE`):** `2026-11-30`

## 1. Grading Standard & Metadata Updates
- Froze `label_status` from `"draft"` to `"approved"` in `eval/queries.json`, `eval/run_eval.py` output, and `eval/label_review.md`.
- Applied a uniform **grade-1 rule**: a candidate earns `1` only when meeting **roughly half or more of core requirements**; candidates below that bar are graded `0`.
- Added fixed `EVAL_AS_OF_DATE = 2026-11-30` in `eval/run_eval.py` (`baseline_legacy.json`) and `eval/queries.json` for deterministic experience duration calculations.

## 2. Fixture Updates (`eval/fixtures/synthetic_resumes.json`)
- **Added `syn_35` (`gpa_scale_ambiguous_python_backend`)**: Synthetic Backend Engineer (`Apr 2021 - Present`, ~5.7y as of `2026-11-30`) with `Python`, `FastAPI`, `PostgreSQL`, `Docker`, `Redis`, `AWS`, and `gpa: "4.2"` (ambiguous scale). Zero real PII (`@synthetic.example.com`, `+1-555-0135`).
- **Reframed `syn_12`**: Kept `syn_12` (Java/Spring Boot, `gpa: "4.2"`) strictly as a role-mismatch negative control for Python queries (`q_10`), rather than presenting it as an ambiguous-GPA test.
- **Verified `syn_30` against `q_14`**: Confirmed `syn_30` mentions `"ONNX Runtime + TensorRT C++/Python inference pipeline"` in `projects`, with zero Rust, distributed storage, or vector indexing (`< half` of core requirements); label remains `0` on `q_14`.

## 3. Label Changes (`draft` -> `approved`)

| Query | Resume ID | Old Grade | New Grade | Reason |
|---|---|---:|---:|---|
| `q_01` | `syn_33` | 1 | **0** | PM RAG UX study lacks technical RAG build (`< half` of `"rag based project"`). |
| `q_03` | `syn_35` | — | **2** | New fixture: Backend Python/FastAPI/PostgreSQL/Redis/AWS engineer. |
| `q_03` | `db:5` | 1 | **0** | ML Engineer with Python/FastAPI only; misses PostgreSQL, Redis, AWS, and Backend role (`< half`). |
| `q_04` | `syn_11` | 1 | **2** | `Aug 2022 - Present` (~4.3y as of `2026-11-30`) meets `"minimum 3 years"` Python/PostgreSQL backend requirement. |
| `q_04` | `syn_01` | 2 | **1** | Aligned with `syn_31` (`1`): >=6.5y Python/PostgreSQL stack, adjacent Senior AI Engineer title rather than Backend Engineer. |
| `q_04` | `syn_35` | — | **2** | New fixture: `Apr 2021 - Present` (~5.7y >= 3y) Python/FastAPI/PostgreSQL Backend Engineer. |
| `q_04` | `db:5` | 1 | **0** | ML Engineer with Python/FastAPI only; lacks PostgreSQL and Backend role (`< half`). |
| `q_05` | `syn_22` | 1 | **0** | Vue/Angular developer matches only TypeScript out of React/TypeScript/Next.js/Tailwind (`< half`). |
| `q_06` | `syn_21` | 1 | **0** | Frontend React/TypeScript engineer misses Node.js, PostgreSQL, and Full Stack role (`< half`). |
| `q_07` | `db:3` | 1 | **0** | Backend Docker/AWS engineer lacks Kubernetes, Terraform, CI/CD, and SRE (`< half`). |
| `q_09` | `db:3` | 1 | **0** | Backend pgvector service lacks ML Engineer role, PyTorch, and Transformers (`< half`). |
| `q_10` | `syn_06` | 1 | **2** | GPA `3.74/4.0` qualifies (`>= 3.7/4.0`) with Backend Python/FastAPI/PostgreSQL; missing dates irrelevant to GPA query. |
| `q_10` | `syn_01` | 2 | **1** | Consistent role-fit rule with `syn_31`: GPA `3.88/4.0` + Python/PG, Senior AI Engineer title rather than Backend Engineer. |
| `q_10` | `syn_31` | 0 | **1** | Consistent role-fit rule with `syn_01`: GPA `3.93/4.0` + Python/PG, Staff Search & Relevance title rather than Backend Engineer. |
| `q_10` | `syn_35` | — | **1** | New fixture: Backend Python/FastAPI/PostgreSQL role fits, GPA `4.2` scale ambiguous (`cannot verify >= 3.7/4.0 or 8.5/10`). |
| `q_11` | `db:10` | 1 | **0** | ChromaDB/LlamaIndex RAG app lacks BM25, Elasticsearch, nDCG, and Search Eng role (`< half`). |
| `q_12` | `syn_06` | 1 | **0** | Backend engineer using Pytest/Docker lacks QA/SDET role and Playwright (`< half`). |
| `q_12` | `syn_21` | 1 | **0** | Frontend React developer using Playwright lacks QA/SDET role, Pytest, and Docker (`< half`). |
| `q_12` | `db:10` | 1 | **0** | Docker/GitHub Actions/unit tests lacks QA/SDET role, Playwright, and Pytest (`< half`). |
| `q_15` | `syn_35` | — | **2** | New fixture: Backend Python/FastAPI/PostgreSQL engineer. |
| `q_15` | `db:5` | 1 | **0** | ML Engineer with Python/FastAPI lacks `postgres` and Backend role (`< half`). |
| `q_16` | `db:3` | 1 | **0** | Backend Docker/AWS engineer lacks `k8s`, Helm, Terraform, and Platform SRE (`< half`). |
| `q_17` | `syn_21` | 1 | **0** | Frontend React/TS lacks `nodejs`, `postgres`, and Full-stack role (`< half`). |
| `q_17` | `syn_22` | 1 | **0** | Vue/Angular + TS/Node lacks `react`, `postgres`, and Full-stack role (`< half`). |
| `q_18` | `syn_07` | 1 | **0** | Dense Faiss RAG; lacks both rare tokens `pgvector HNSW` and `LangGraph`. |
| `q_18` | `syn_31` | 1 | **0** | PostgreSQL vector search; lacks both `pgvector HNSW` and `LangGraph`. |
| `q_18` | `db:5` | 1 | **0** | LangChain RAG; lacks both `pgvector HNSW` and `LangGraph`. |
| `q_18` | `db:10` | 1 | **0** | ChromaDB/LlamaIndex RAG; lacks both `pgvector HNSW` and `LangGraph`. |
| `q_19` | `syn_18` | 1 | **0** | GKE Platform Engineer lacks both `ArgoCD` GitOps and `Istio` mTLS (`< half`). |
| `q_21` | `syn_01` | 2 | **1** | Consistent role-fit rule with `syn_31` (`1`): ~6.5y Python/PG, Senior AI Engineer title rather than Backend Engineer. |
| `q_21` | `syn_35` | — | **2** | New fixture: `Apr 2021 - Present` (~5.7y >= 5y as of `2026-11-30`), Python/FastAPI/PostgreSQL Backend Engineer. |
| `q_21` | `db:8` | 1 | **0** | Data Engineer (~4y) misses both >=5y and Backend Engineer role (`< half`). |
| `q_21` | `db:9` | 1 | **0** | Full-stack (~3y) misses both >=5y and Senior Backend Engineer role (`< half`). |
| `q_24` | `syn_35` | — | **1** | New fixture: Python/Docker/FastAPI Backend developer (no ML/retrieval or evaluation). |
| `q_24` | `db:3` | 1 | **1** | Reason cleaned to: `"1: Python/Docker/FastAPI + pgvector HNSW retrieval service, lacks evaluation harness"`. |

## 4. Query Split Grouping & Rebalance (`12 dev` / `12 test`)
- Grouped related queries into the same split:
  - `q_03`, `q_15` -> both `dev`
  - `q_06`, `q_17` -> both `test`
  - `q_07`, `q_16`, `q_19` -> all `test` (alongside `q_22` SRE)
  - `q_14`, `q_20` -> both `dev`
- Split assignment changes:
  - Moved `test -> dev`: `q_14`, `q_18`, `q_20`
  - Moved `dev -> test`: `q_07`, `q_17`, `q_19`
- Balanced counts: **`dev` = 12** (`q_01, q_03, q_05, q_09, q_11, q_13, q_14, q_15, q_18, q_20, q_21, q_23`), **`test` = 12** (`q_02, q_04, q_06, q_07, q_08, q_10, q_12, q_16, q_17, q_19, q_22, q_24`).

## 5. Trap Assertion Updates (`eval/queries.json`)
- Updated `trap_q03_alias_syn15_in_top5` (`k=5`) -> `trap_q03_alias_syn15_in_top10` (`k=10`) since 7 candidates share grade 2 on `q_03`.
- Updated `trap_q15_alias_query_canonical_in_top5` (`k=5`) -> `trap_q15_alias_query_canonical_in_top10` (`k=10`) since 6+ candidates share grade 2 on `q_15`.
- Reframed `trap_q10_ambiguous_gpa_not_top5` -> `trap_q10_role_mismatch_syn12_not_top5` (`trap_type: role_mismatch_not_python_backend`) for `syn_12` (Java role mismatch, not GPA).
- Added ambiguous-GPA assertions on `q_10` for `syn_35` (`gpa="4.2"`): `trap_q10_ambiguous_gpa_syn35_below_syn09` and `trap_q10_ambiguous_gpa_syn35_below_syn10`.
- Synchronized `split` fields on assertions matching `q_07` and `q_19` (`test`).

## 6. Post-`eval-v1` Correction
- Restored `q_12` / `syn_06` from `0` -> **`1`**: Pytest + Docker meets roughly half of the core `Playwright, Pytest, CI/CD, and Docker` requirements (`QA Automation Engineer or SDET`).
- Updated `eval/queries.json` and `eval/label_review.md` accordingly (`eval-v1` tag kept local / unpushed).

