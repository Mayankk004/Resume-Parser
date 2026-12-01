# Evaluation Label Review (Approved — eval-v1)

**Label Status:** `approved` | **Tag:** `eval-v1` | **As-Of Date:** `2026-11-30` | **Total Queries:** 24 (12 dev / 12 test) | **Synthetic Fixtures:** 35 (`syn_01`–`syn_35`) | **Live DB Rows:** 8 (`db:3`–`db:11`)

## Label Provenance & Grading Standard
- All relevance grades (`2` = strong, `1` = partial, `0` = irrelevant/trap) were assigned **solely from resume content** (`eval/fixtures/synthetic_resumes.json` and read-only structural DB capability summaries), **not** from legacy search outputs.
- Consistent `grade 1` threshold: candidate meets **roughly half or more of core requirements**; candidates below that bar are graded `0`.
- All experience durations for date-bounded queries are evaluated strictly as of `EVAL_AS_OF_DATE = 2026-11-30`.
- No real candidate names, emails, phone numbers, or verbatim real resume text are stored in this file.

## Graded Relevance Rows (All Grade `2` and Grade `1` Labels)

| Query | Split | Resume ID | Grade | Content-Grounded Reason |
|---|---|---|---:|---|
| **q_01**: `rag based project in resume` | `dev` | — | — | *Baseline real failure case. Traps: syn_03 (one-line RAG weekend demo), syn_04 (coursework-only), syn_05 (keyword-stuffed skills), syn_13 & syn_14 (short high-cosine buzzword bios). Non-engineering PM syn_33 graded 0 under >=half rule.* |
| q_01 | dev | `syn_01` | **2** | 2: Senior AI Engineer (Jan 2023 - Present), GPA=3.88, projects=[ContractIQ Production RAG Platform, EvalBench Automated RAG Harness] [deep_multi_project_rag] |
| q_01 | dev | `syn_02` | **2** | 2: LLM Application Engineer (Mar 2022 - Present), GPA=3.82, projects=[PolicyVault Citations RAG, Agentic Support Triage RAG] [deep_multi_project_rag] |
| q_01 | dev | `syn_07` | **2** | 2: NLP Engineer (), GPA=8.8 / 10.0, projects=[Multi-Hop Scientific QA] [missing_unparseable_yoe] |
| q_01 | dev | `syn_31` | **2** | 2: Staff Search & Relevance Engineer (Feb 2020 - Present), GPA=3.93, projects=[HybridRank Evaluator] [search_nlp_ir_specialist] |
| q_01 | dev | `syn_03` | **1** | 1: Primary iOS Swift engineer with only a one-line 'weekend demo calling a hosted RAG API' project (one_line_rag_mention trap) |
| q_01 | dev | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_01 | dev | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| q_01 | dev | `db:5` | **2** | 2: Demo seed: ML Eng (PyTorch/NLP/RAG/LangChain/FastAPI/Docker, GPA 3.9, ~3y), Clinical QA Hybrid RAG & Biomedical NER |
| **q_02**: `Senior AI Engineer with production RAG pipelines, hybrid vector search, evaluation, and FastAPI` | `test` | — | — | *Requires deep RAG architecture + hybrid retrieval + evaluation + FastAPI. Traps: syn_03, syn_04, syn_05, syn_13, syn_14.* |
| q_02 | test | `syn_01` | **2** | 2: Senior AI Engineer (Jan 2023 - Present), GPA=3.88, projects=[ContractIQ Production RAG Platform, EvalBench Automated RAG Harness] [deep_multi_project_rag] |
| q_02 | test | `syn_02` | **2** | 2: LLM Application Engineer (Mar 2022 - Present), GPA=3.82, projects=[PolicyVault Citations RAG, Agentic Support Triage RAG] [deep_multi_project_rag] |
| q_02 | test | `syn_07` | **1** | 1: NLP Engineer with hybrid PyTorch/Faiss/FastAPI RAG QA & MRR eval, but missing dates/seniority evidence |
| q_02 | test | `syn_31` | **1** | 1: Staff Search/IR Engineer with BM25+vector RAG architecture & FastAPI, Search/IR focus rather than LangChain app stack |
| q_02 | test | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_02 | test | `db:5` | **2** | 2: Demo seed: ML Eng (PyTorch/NLP/RAG/LangChain/FastAPI/Docker, GPA 3.9, ~3y), Clinical QA Hybrid RAG & Biomedical NER |
| q_02 | test | `db:3` | **1** | 1: Backend Engineer with pgvector HNSW FastAPI RAG project (~4y as of 2026-11-30), lacks eval harness & Senior AI role |
| **q_03**: `Backend Python engineer with FastAPI, PostgreSQL, Redis, and AWS experience` | `dev` | — | — | *Co-split (dev) with q_15. Tests python3/postgres aliases (syn_15), unparseable YoE strong engineer (syn_06), overlapping roles (syn_08), mixed GPA scales (syn_09, syn_10, syn_35), vs traps syn_05, syn_14.* |
| q_03 | dev | `syn_06` | **2** | 2: Backend Software Engineer (Current), GPA=3.74, projects=[Async Webhook Relay] [missing_unparseable_yoe] |
| q_03 | dev | `syn_08` | **2** | 2: Senior Backend Engineer (Jan 2021 - Present), GPA=3.71, projects=[PgGuard Migration Linter] [overlapping_roles_yoe] |
| q_03 | dev | `syn_09` | **2** | 2: Backend Engineer (Jun 2022 - Present), GPA=3.92/4.0, projects=[Distributed Rate Limiter] [gpa_scale_4_high] |
| q_03 | dev | `syn_15` | **2** | 2: Backend Engineer (Aug 2021 - Present), GPA=8.5, projects=[OrderSync Worker] [alias_python3_postgres] |
| q_03 | dev | `syn_19` | **2** | 2: Senior Backend Engineer (Feb 2021 - Present), GPA=3.69, projects=[PgPartitioner] [senior_python_backend] |
| q_03 | dev | `syn_35` | **2** | 2: Backend Engineer (Apr 2021 - Present), GPA=4.2, projects=[EventLedger API] [gpa_scale_ambiguous_python_backend] |
| q_03 | dev | `syn_01` | **1** | 1: Uses Python/FastAPI/PostgreSQL/Redis/Docker, core focus is AI/RAG rather than AWS backend services |
| q_03 | dev | `syn_10` | **1** | 1: Python/FastAPI/PostgreSQL/Redis/Kafka/AWS backend (GPA 9.1), core settlement backend (meets >=half) |
| q_03 | dev | `syn_11` | **1** | 1: Junior Python/FastAPI/PostgreSQL developer missing Redis and AWS production depth (3/5 core stack) |
| q_03 | dev | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_03 | dev | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| q_03 | dev | `db:9` | **1** | 1: Full-stack React/Node/FastAPI/PostgreSQL engineer, lacks Redis and AWS backend depth (3/5 core stack) |
| **q_04**: `Backend engineer with minimum 3 years experience in Python and PostgreSQL` | `test` | — | — | *Durations computed as of 2026-11-30: syn_11 (Aug 2022-Present ~4.3y) and syn_35 (Apr 2021-Present ~5.7y) are grade 2; syn_01 (~6.5y) and syn_31 (~6.8y) share consistent grade-1 role-fit (AI/Search titles); syn_06 unparseable dates (1); syn_20 4-mo intern (0).* |
| q_04 | test | `syn_08` | **2** | 2: Senior Backend Engineer (Jan 2021 - Present), GPA=3.71, projects=[PgGuard Migration Linter] [overlapping_roles_yoe] |
| q_04 | test | `syn_09` | **2** | 2: Backend Engineer (Jun 2022 - Present), GPA=3.92/4.0, projects=[Distributed Rate Limiter] [gpa_scale_4_high] |
| q_04 | test | `syn_10` | **2** | 2: Software Engineer II (Jul 2021 - Present), GPA=9.1, projects=[StreamLedger] [gpa_scale_10_high] |
| q_04 | test | `syn_11` | **2** | 2: Aug 2022–Present (~4.3y as of 2026-11-30 >= 3y) Backend Developer with Python, FastAPI, and PostgreSQL |
| q_04 | test | `syn_15` | **2** | 2: Backend Engineer (Aug 2021 - Present), GPA=8.5, projects=[OrderSync Worker] [alias_python3_postgres] |
| q_04 | test | `syn_19` | **2** | 2: Senior Backend Engineer (Feb 2021 - Present), GPA=3.69, projects=[PgPartitioner] [senior_python_backend] |
| q_04 | test | `syn_35` | **2** | 2: Backend Engineer (Apr 2021 - Present), GPA=4.2, projects=[EventLedger API] [gpa_scale_ambiguous_python_backend] |
| q_04 | test | `syn_01` | **1** | 1: ~6.5y (as of 2026-11-30) with Python/FastAPI/PostgreSQL, adjacent Senior AI Engineer title rather than Backend Engineer |
| q_04 | test | `syn_06` | **1** | 1: Strong Python/FastAPI/PostgreSQL backend stack, but durations are 'Current'/'Several years' (unparseable YoE) |
| q_04 | test | `syn_31` | **1** | 1: ~6.8y (as of 2026-11-30) with Python/FastAPI/PostgreSQL, adjacent Staff Search & Relevance title rather than Backend Engineer |
| q_04 | test | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| q_04 | test | `db:9` | **2** | 2: Demo seed: Full Stack Eng (React/Node.js/TypeScript/Python/FastAPI/PostgreSQL, GPA 3.85, ~3y), Issue Tracker & Webhook Billing |
| q_04 | test | `db:8` | **1** | 1: ~4.0y (as of 2026-11-30) Data Engineer with Python and PostgreSQL, ETL focus rather than Backend Engineer |
| **q_05**: `Senior Frontend Engineer skilled in React, TypeScript, Next.js, and Tailwind CSS` | `dev` | — | — | *syn_21 is dedicated senior React/Next/Tailwind frontend; syn_16 & syn_25 are full-stack React/TypeScript/Next/Tailwind (1); Vue/Angular syn_22 graded 0 (meets < half of core React/Next/Tailwind stack).* |
| q_05 | dev | `syn_21` | **2** | 2: Senior Frontend Engineer (Jan 2021 - Present), GPA=3.91, projects=[A11yKit UI] [senior_react_frontend] |
| q_05 | dev | `syn_16` | **1** | 1: Full-stack developer using react.js/next.js/typescript/tailwind aliases alongside nodejs/postgres |
| q_05 | dev | `syn_25` | **1** | 1: Full-stack React/TypeScript/Next.js/Tailwind + Node.js developer (4/4 tech, Full Stack title) |
| q_05 | dev | `db:4` | **2** | 2: Demo seed: Frontend Eng (React/TypeScript/Next.js/Tailwind + Node.js/GraphQL, GPA 8.9, ~4y), Design System & Analytics Dashboard |
| q_05 | dev | `db:10` | **1** | 1: Uses React.js/Next.js/TypeScript in projects alongside backend/AI (<1y experience) |
| q_05 | dev | `db:9` | **1** | 1: Full-stack React/TypeScript developer without Next.js/Tailwind specialization |
| **q_06**: `Full Stack Engineer with Node.js, React, TypeScript, and PostgreSQL` | `test` | — | — | *Co-split (test) with q_17. Tests nodejs + react.js + postgres alias matching (syn_16) alongside canonical Node.js + React + PostgreSQL (syn_25). syn_21 graded 0 (lacks Node.js, PostgreSQL, and Full Stack role).* |
| q_06 | test | `syn_16` | **2** | 2: Full Stack Engineer (Apr 2021 - Present), GPA=3.78, projects=[InvoiceForge] [alias_nodejs_postgres] |
| q_06 | test | `syn_25` | **2** | 2: Full Stack Engineer (Jan 2021 - Present), GPA=3.66, projects=[BoardSync Real-Time Notes] [node_react_fullstack] |
| q_06 | test | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_06 | test | `db:9` | **2** | 2: Demo seed: Full Stack Eng (React/Node.js/TypeScript/Python/FastAPI/PostgreSQL, GPA 3.85, ~3y), Issue Tracker & Webhook Billing |
| q_06 | test | `db:4` | **1** | 1: Senior React/TypeScript frontend listing Node.js/GraphQL, lacks PostgreSQL full-stack backend (3/4 tech) |
| **q_07**: `Site Reliability Engineer with Kubernetes, Terraform, AWS or GCP, and CI/CD` | `test` | — | — | *Co-split (test) with q_16 & q_19. Tests k8s/tf aliases (syn_17, syn_18) and canonical SRE (syn_26) vs coursework trap (syn_04) and stuffed trap (syn_05). db:3 graded 0 (lacks K8s, Terraform, CI/CD).* |
| q_07 | test | `syn_17` | **2** | 2: Site Reliability Engineer (Mar 2020 - Present), GPA=3.81, projects=[K8s Canary Controller] [alias_k8s] |
| q_07 | test | `syn_18` | **2** | 2: Platform Engineer (Jan 2022 - Present), GPA=3.85, projects=[ClusterCost Exporter] [alias_k8s_python3] |
| q_07 | test | `syn_26` | **2** | 2: Staff Site Reliability Engineer (Jan 2019 - Present), GPA=3.94, projects=[ZeroTrust K8s Bootstrapper] [staff_sre_cloud_security] |
| q_07 | test | `syn_08` | **1** | 1: Senior Backend Engineer holding CKAD + Kubernetes/Terraform/AWS/GitHub Actions, Backend title rather than SRE |
| q_07 | test | `db:7` | **2** | 2: Demo seed: SRE (Kubernetes/Terraform/AWS/GCP/GitHub Actions/ArgoCD, GPA 3.8, ~4y), Canary GitOps & Multi-Region Terraform |
| **q_08**: `Data Engineer experienced in Apache Spark, Kafka, Airflow, dbt, and Snowflake` | `test` | — | — | *Tests Data Engineer (syn_23) vs Analytics Engineer (syn_24) vs coursework trap (syn_04) and stuffed trap (syn_05).* |
| q_08 | test | `syn_23` | **2** | 2: Senior Data Engineer (Mar 2020 - Present), GPA=9.0, projects=[CDC Lakehouse Sync] [senior_data_engineer] |
| q_08 | test | `syn_24` | **1** | 1: Analytics Engineer strong on dbt/Snowflake/SQL warehouse pipelines, lacks Apache Spark and Kafka streaming |
| q_08 | test | `db:8` | **2** | 2: Demo seed: Data Eng (Apache Spark/Airflow/Kafka/dbt/Snowflake/BigQuery/Python/PostgreSQL, GPA 8.6, ~4y), Streaming Lakehouse ETL |
| **q_09**: `ML Engineer with PyTorch, Transformers, and information retrieval or search ranking` | `dev` | — | — | *Tests PyTorch + IR/Transformers (syn_07, syn_31) vs syn_01 & syn_30 (1). db:3 graded 0 (backend pgvector service without ML role, PyTorch, or Transformers).* |
| q_09 | dev | `syn_07` | **2** | 2: NLP Engineer (), GPA=8.8 / 10.0, projects=[Multi-Hop Scientific QA] [missing_unparseable_yoe] |
| q_09 | dev | `syn_31` | **2** | 2: Staff Search & Relevance Engineer (Feb 2020 - Present), GPA=3.93, projects=[HybridRank Evaluator] [search_nlp_ir_specialist] |
| q_09 | dev | `syn_01` | **1** | 1: Senior AI/ML Engineer with RAG/reranking/evaluation, lacks explicit PyTorch/Transformers |
| q_09 | dev | `syn_30` | **1** | 1: Computer Vision ML Engineer strong in PyTorch/ONNX/TensorRT, lacks Transformers and IR/search ranking |
| q_09 | dev | `db:5` | **2** | 2: Demo seed: ML Eng (PyTorch/NLP/RAG/LangChain/FastAPI/Docker, GPA 3.9, ~3y), Clinical QA Hybrid RAG & Biomedical NER |
| q_09 | dev | `db:10` | **1** | 1: Python/AI developer with PyTorch + LlamaIndex/ChromaDB RAG project & ML capstone, junior experience |
| **q_10**: `Backend Python engineer with strong GPA above 3.7/4.0 or 8.5/10 equivalent` | `test` | — | — | *Tests 4.0 vs 10.0 GPA scale normalization: syn_06 (3.74/4.0), syn_08 (3.71), syn_09 (3.92/4.0), syn_10 (9.1), syn_15 (8.5) strong; syn_01 (3.88) & syn_31 (3.93) consistent grade-1 role-fit (AI/Search titles); syn_35 (Python Backend, ambiguous GPA 4.2 -> 1); syn_11 (2.8 GPA -> 0); syn_12 (Java backend role-mismatch -> 0).* |
| q_10 | test | `syn_06` | **2** | 2: GPA 3.74/4.0 qualifies (>=3.7/4.0) with Backend Python/FastAPI/PostgreSQL role; missing dates irrelevant here |
| q_10 | test | `syn_08` | **2** | 2: Senior Backend Engineer (Jan 2021 - Present), GPA=3.71, projects=[PgGuard Migration Linter] [overlapping_roles_yoe] |
| q_10 | test | `syn_09` | **2** | 2: Backend Engineer (Jun 2022 - Present), GPA=3.92/4.0, projects=[Distributed Rate Limiter] [gpa_scale_4_high] |
| q_10 | test | `syn_10` | **2** | 2: Software Engineer II (Jul 2021 - Present), GPA=9.1, projects=[StreamLedger] [gpa_scale_10_high] |
| q_10 | test | `syn_15` | **2** | 2: Backend Engineer (Aug 2021 - Present), GPA=8.5, projects=[OrderSync Worker] [alias_python3_postgres] |
| q_10 | test | `syn_01` | **1** | 1: GPA 3.88/4.0 with Python/FastAPI/PostgreSQL, adjacent Senior AI Engineer role fit (consistent with syn_31) |
| q_10 | test | `syn_07` | **1** | 1: GPA 8.8/10.0 (>=8.5/10) with Python/FastAPI/PostgreSQL, NLP Engineer title rather than Backend |
| q_10 | test | `syn_18` | **1** | 1: GPA 3.85/4.0 (>=3.7/4.0) Platform Engineer using python3/Go/Kubernetes |
| q_10 | test | `syn_23` | **1** | 1: GPA 9.0/10.0 (>=8.5/10) Data Engineer using Python/SQL/Spark |
| q_10 | test | `syn_31` | **1** | 1: GPA 3.93/4.0 (>=3.7/4.0) with Python/FastAPI/PostgreSQL, adjacent Staff Search & Relevance role fit (consistent with syn_01) |
| q_10 | test | `syn_35` | **1** | 1: Backend Python/FastAPI/PostgreSQL engineer (role fits), GPA='4.2' (ambiguous scale — cannot verify >=3.7/4.0 or >=8.5/10) |
| q_10 | test | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| q_10 | test | `db:9` | **2** | 2: Demo seed: Full Stack Eng (React/Node.js/TypeScript/Python/FastAPI/PostgreSQL, GPA 3.85, ~3y), Issue Tracker & Webhook Billing |
| q_10 | test | `db:5` | **1** | 1: GPA 3.9/4.0 ML Engineer using Python/FastAPI (ML role rather than Backend) |
| q_10 | test | `db:8` | **1** | 1: GPA 8.6/10.0 Data Engineer using Python/PostgreSQL (Data Eng role rather than Backend) |
| **q_11**: `Search and Relevance Engineer with BM25, Elasticsearch, dense vector search, and nDCG evaluation` | `dev` | — | — | *syn_31 and syn_01 directly build BM25 + dense hybrid search and nDCG eval; syn_02 and syn_07 have adjacent hybrid/BM25 retrieval eval (1); db:10 graded 0 (< half of core search/BM25/ES/nDCG requirements).* |
| q_11 | dev | `syn_01` | **2** | 2: Senior AI Engineer (Jan 2023 - Present), GPA=3.88, projects=[ContractIQ Production RAG Platform, EvalBench Automated RAG Harness] [deep_multi_project_rag] |
| q_11 | dev | `syn_31` | **2** | 2: Staff Search & Relevance Engineer (Feb 2020 - Present), GPA=3.93, projects=[HybridRank Evaluator] [search_nlp_ir_specialist] |
| q_11 | dev | `syn_02` | **1** | 1: Production pgvector/LangGraph RAG systems with query rewriting, lacks BM25/Elasticsearch/nDCG |
| q_11 | dev | `syn_07` | **1** | 1: Dense + BM25 PyTorch retrieval pipeline reporting MRR (0.84), lacks Elasticsearch/OpenSearch & nDCG |
| q_11 | dev | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| q_11 | dev | `db:5` | **2** | 2: Demo seed: ML Eng (PyTorch/NLP/RAG/LangChain/FastAPI/Docker, GPA 3.9, ~3y), Clinical QA Hybrid RAG & Biomedical NER |
| **q_12**: `QA Automation Engineer or SDET with Playwright, Pytest, CI/CD, and Docker` | `test` | — | — | *Dedicated SDET syn_29 is grade 2; syn_06 restored to grade 1 (Pytest + Docker meets ~half of core requirements); syn_21 and db:10 graded 0 (< half).* |
| q_12 | test | `syn_29` | **2** | 2: Senior SDET / QA Automation Engineer (Aug 2020 - Present), GPA=8.4, projects=[LoadPulse Runner] [qa_sdet] |
| q_12 | test | `syn_06` | **1** | 1: Backend engineer with Pytest + Docker testing stack (~half of core Playwright/Pytest/CI/CD/Docker requirements) |
| **q_13**: `Enterprise B2B SaaS Sales Executive with Salesforce and HubSpot experience` | `dev` | — | — | *Non-engineering domain control checking whether sales queries accurately isolate syn_32 and db:11.* |
| q_13 | dev | `syn_32` | **2** | 2: Enterprise Account Executive (Jan 2020 - Present), GPA=3.5, no projects [sales_non_eng] |
| q_13 | dev | `db:11` | **2** | 2: Demo seed: Senior Inside Sales & Account Manager (Salesforce/HubSpot/B2B Sales, GPA 3.7, ~5y), Account Expansion Playbook |
| **q_14**: `Rust and C++ Systems Engineer for low-latency distributed storage or vector indexing` | `dev` | — | — | *Co-split (dev) with q_20. Tests syn_34 strong vs keyword-stuffed Rust trap (syn_05); verified syn_30 has C++ inference only (no Rust/distributed storage/vector indexing -> 0).* |
| q_14 | dev | `syn_34` | **2** | 2: Systems Software Engineer (Mar 2020 - Present), GPA=3.9, projects=[FastVector Rust Index] [rust_cpp_systems] |
| **q_15**: `Backend developer using python3, fastapi, and postgres` | `dev` | — | — | *Co-split (dev) with q_03. Reverse alias test: query uses short aliases (python3, postgres) and retrieves canonical Python/PostgreSQL engineers (syn_06, syn_08, syn_09, syn_35) plus alias resume (syn_15). 9 mixed relevant docs; db:5 graded 0 (lacks postgres & Backend role).* |
| q_15 | dev | `syn_06` | **2** | 2: Backend Software Engineer (Current), GPA=3.74, projects=[Async Webhook Relay] [missing_unparseable_yoe] |
| q_15 | dev | `syn_08` | **2** | 2: Senior Backend Engineer (Jan 2021 - Present), GPA=3.71, projects=[PgGuard Migration Linter] [overlapping_roles_yoe] |
| q_15 | dev | `syn_09` | **2** | 2: Backend Engineer (Jun 2022 - Present), GPA=3.92/4.0, projects=[Distributed Rate Limiter] [gpa_scale_4_high] |
| q_15 | dev | `syn_15` | **2** | 2: Backend Engineer (Aug 2021 - Present), GPA=8.5, projects=[OrderSync Worker] [alias_python3_postgres] |
| q_15 | dev | `syn_35` | **2** | 2: Backend Engineer (Apr 2021 - Present), GPA=4.2, projects=[EventLedger API] [gpa_scale_ambiguous_python_backend] |
| q_15 | dev | `syn_01` | **1** | 1: Python/FastAPI/PostgreSQL production RAG backend (AI/RAG primary focus) |
| q_15 | dev | `syn_10` | **1** | 1: Python/FastAPI/PostgreSQL/Kafka settlement backend engineer |
| q_15 | dev | `syn_19` | **1** | 1: Senior Python/Django/FastAPI/PostgreSQL backend engineer |
| q_15 | dev | `syn_31` | **1** | 1: Python/FastAPI/PostgreSQL search backend engineer |
| q_15 | dev | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_15 | dev | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| q_15 | dev | `db:9` | **1** | 1: Full-stack React/Node/FastAPI/PostgreSQL engineer |
| **q_16**: `Platform SRE managing k8s clusters, helm, terraform, and aws` | `test` | — | — | *Co-split (test) with q_07 & q_19. Reverse alias test: query uses k8s and matches canonical Kubernetes SRE (syn_26) as well as k8s/tf resumes (syn_17, syn_18). db:3 graded 0 (lacks k8s, helm, terraform, SRE).* |
| q_16 | test | `syn_17` | **2** | 2: Site Reliability Engineer (Mar 2020 - Present), GPA=3.81, projects=[K8s Canary Controller] [alias_k8s] |
| q_16 | test | `syn_26` | **2** | 2: Staff Site Reliability Engineer (Jan 2019 - Present), GPA=3.94, projects=[ZeroTrust K8s Bootstrapper] [staff_sre_cloud_security] |
| q_16 | test | `syn_08` | **1** | 1: Backend Engineer with CKAD, Kubernetes, Terraform, and AWS (Backend title rather than SRE) |
| q_16 | test | `syn_18` | **1** | 1: Platform Engineer managing GKE k8s/Terraform/Go/python3/GCP (lacks Helm and AWS EKS) |
| q_16 | test | `db:7` | **2** | 2: Demo seed: SRE (Kubernetes/Terraform/AWS/GCP/GitHub Actions/ArgoCD, GPA 3.8, ~4y), Canary GitOps & Multi-Region Terraform |
| **q_17**: `Full-stack web developer with nodejs, typescript, react, and postgres` | `test` | — | — | *Co-split (test) with q_06. Reverse alias test: query uses nodejs/postgres; matches alias syn_16 and canonical syn_25 plus partial neighbors syn_02 & db:4; syn_21 & syn_22 graded 0 (< half).* |
| q_17 | test | `syn_16` | **2** | 2: Full Stack Engineer (Apr 2021 - Present), GPA=3.78, projects=[InvoiceForge] [alias_nodejs_postgres] |
| q_17 | test | `syn_25` | **2** | 2: Full Stack Engineer (Jan 2021 - Present), GPA=3.66, projects=[BoardSync Real-Time Notes] [node_react_fullstack] |
| q_17 | test | `syn_02` | **1** | 1: LLM App Engineer using Next.js, TypeScript, and PostgreSQL (Python/FastAPI backend instead of Node.js) |
| q_17 | test | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_17 | test | `db:9` | **2** | 2: Demo seed: Full Stack Eng (React/Node.js/TypeScript/Python/FastAPI/PostgreSQL, GPA 3.85, ~3y), Issue Tracker & Webhook Billing |
| q_17 | test | `db:4` | **1** | 1: Senior React/TypeScript frontend listing Node.js/GraphQL, no PostgreSQL |
| **q_18**: `pgvector HNSW and LangGraph experience` | `dev` | — | — | *Rare exact-token tool query matching pgvector HNSW (syn_01, db:3) and LangGraph (syn_02). Candidates lacking either exact tool (syn_07, syn_31, db:5, db:10) graded 0 under strict >=half rule.* |
| q_18 | dev | `syn_01` | **2** | 2: Senior AI Engineer (Jan 2023 - Present), GPA=3.88, projects=[ContractIQ Production RAG Platform, EvalBench Automated RAG Harness] [deep_multi_project_rag] |
| q_18 | dev | `syn_02` | **2** | 2: LLM Application Engineer (Mar 2022 - Present), GPA=3.82, projects=[PolicyVault Citations RAG, Agentic Support Triage RAG] [deep_multi_project_rag] |
| q_18 | dev | `db:3` | **2** | 2: Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project |
| **q_19**: `ArgoCD GitOps or Istio mTLS Kubernetes automation` | `test` | — | — | *Co-split (test) with q_07 & q_16. Rare exact-token infra query matching ArgoCD (syn_17, db:7) and Istio mTLS (syn_26). syn_18 graded 0 (lacks ArgoCD & Istio); traps syn_04, syn_05 = 0.* |
| q_19 | test | `syn_17` | **2** | 2: Site Reliability Engineer (Mar 2020 - Present), GPA=3.81, projects=[K8s Canary Controller] [alias_k8s] |
| q_19 | test | `syn_26` | **2** | 2: Staff Site Reliability Engineer (Jan 2019 - Present), GPA=3.94, projects=[ZeroTrust K8s Bootstrapper] [staff_sre_cloud_security] |
| q_19 | test | `db:7` | **2** | 2: Demo seed: SRE (Kubernetes/Terraform/AWS/GCP/GitHub Actions/ArgoCD, GPA 3.8, ~4y), Canary GitOps & Multi-Region Terraform |
| **q_20**: `Tokio Rust async gRPC and eBPF Linux systems programming` | `dev` | — | — | *Co-split (dev) with q_14. Ultra-sparse rare exact-token query with 1 true match (syn_34) vs stuffed Rust trap (syn_05) and Python gRPC (syn_09).* |
| q_20 | dev | `syn_34` | **2** | 2: Systems Software Engineer (Mar 2020 - Present), GPA=3.9, projects=[FastVector Rust Index] [rust_cpp_systems] |
| **q_21**: `Senior Backend Engineer: required Python and PostgreSQL, minimum 5 years experience` | `dev` | — | — | *Durations evaluated as of 2026-11-30: syn_08 (~5.8y), syn_19 (~7.5y), syn_15 (~5.3y), syn_10 (~5.4y), syn_35 (~5.7y) are grade 2; syn_01 (~6.5y) & syn_31 (~6.8y) consistent grade-1 (AI/Search titles); syn_09 (~4.5y) & syn_06 (unparseable) = 1; db:8/db:9 = 0 (< half).* |
| q_21 | dev | `syn_08` | **2** | 2: Senior Backend Engineer (Jan 2021 - Present), GPA=3.71, projects=[PgGuard Migration Linter] [overlapping_roles_yoe] |
| q_21 | dev | `syn_10` | **2** | 2: Software Engineer II (Jul 2021 - Present), GPA=9.1, projects=[StreamLedger] [gpa_scale_10_high] |
| q_21 | dev | `syn_15` | **2** | 2: Backend Engineer (Aug 2021 - Present), GPA=8.5, projects=[OrderSync Worker] [alias_python3_postgres] |
| q_21 | dev | `syn_19` | **2** | 2: Senior Backend Engineer (Feb 2021 - Present), GPA=3.69, projects=[PgPartitioner] [senior_python_backend] |
| q_21 | dev | `syn_35` | **2** | 2: Backend Engineer (Apr 2021 - Present), GPA=4.2, projects=[EventLedger API] [gpa_scale_ambiguous_python_backend] |
| q_21 | dev | `syn_01` | **1** | 1: ~6.5y (as of 2026-11-30) Python/FastAPI/PostgreSQL, adjacent Senior AI Engineer role fit (consistent with syn_31) |
| q_21 | dev | `syn_06` | **1** | 1: Strong Python/FastAPI/PostgreSQL engineer, durations 'Current'/'Several years' cannot verify >=5y |
| q_21 | dev | `syn_09` | **1** | 1: Strong Python/FastAPI/PostgreSQL backend engineer, Jun 2022–Present (~4.5y as of 2026-11-30 < 5y min) |
| q_21 | dev | `syn_31` | **1** | 1: ~6.8y (as of 2026-11-30) Python/FastAPI/PostgreSQL, adjacent Staff Search & Relevance role fit (consistent with syn_01) |
| q_21 | dev | `db:3` | **1** | 1: Python/FastAPI/PostgreSQL backend engineer, 2022–Present (~4y < 5y minimum) |
| **q_22**: `Required: Kubernetes and Terraform production experience, minimum 4 years SRE` | `test` | — | — | *Durations as of 2026-11-30: syn_26 (~7.9y) & syn_17 (~6.7y) strong SRE; syn_18 (~4.9y Platform Go/k8s) & syn_08 (CKAD+TF backend) partial; coursework syn_04 & stuffed syn_05 = 0.* |
| q_22 | test | `syn_17` | **2** | 2: Site Reliability Engineer (Mar 2020 - Present), GPA=3.81, projects=[K8s Canary Controller] [alias_k8s] |
| q_22 | test | `syn_26` | **2** | 2: Staff Site Reliability Engineer (Jan 2019 - Present), GPA=3.94, projects=[ZeroTrust K8s Bootstrapper] [staff_sre_cloud_security] |
| q_22 | test | `syn_08` | **1** | 1: ~5.8y (as of 2026-11-30) backend engineer with CKAD + Kubernetes + Terraform, Backend title rather than SRE |
| q_22 | test | `syn_18` | **1** | 1: Jan 2022–Present (~4.9y as of 2026-11-30) Platform Engineer with k8s & Terraform (Platform title rather than SRE) |
| q_22 | test | `db:7` | **2** | 2: Demo seed: SRE (Kubernetes/Terraform/AWS/GCP/GitHub Actions/ArgoCD, GPA 3.8, ~4y), Canary GitOps & Multi-Region Terraform |
| **q_23**: `Distributed systems, Kafka, and Kubernetes infrastructure engineer with production deployment experience` | `dev` | — | — | *Targets syn_04 ('Distributed Systems (Kubernetes)' coursework-only) and syn_05 (skills-only Kafka/Kubernetes) traps against 7 mixed-grade production candidates.* |
| q_23 | dev | `syn_17` | **2** | 2: Site Reliability Engineer (Mar 2020 - Present), GPA=3.81, projects=[K8s Canary Controller] [alias_k8s] |
| q_23 | dev | `syn_18` | **2** | 2: Platform Engineer (Jan 2022 - Present), GPA=3.85, projects=[ClusterCost Exporter] [alias_k8s_python3] |
| q_23 | dev | `syn_26` | **2** | 2: Staff Site Reliability Engineer (Jan 2019 - Present), GPA=3.94, projects=[ZeroTrust K8s Bootstrapper] [staff_sre_cloud_security] |
| q_23 | dev | `syn_08` | **1** | 1: Senior Backend with CKAD, Kubernetes, Docker, AWS (no Kafka) |
| q_23 | dev | `syn_10` | **1** | 1: Backend engineer using Kafka and Kubernetes in production settlement APIs |
| q_23 | dev | `syn_12` | **1** | 1: Java Spring Boot engineer building Kafka + Kubernetes ISO-20022 microservices |
| q_23 | dev | `syn_23` | **1** | 1: Senior Data Engineer running production Kafka + Apache Spark streaming ETL (no Kubernetes) |
| q_23 | dev | `db:7` | **2** | 2: Demo seed: SRE (Kubernetes/Terraform/AWS/GCP/GitHub Actions/ArgoCD, GPA 3.8, ~4y), Canary GitOps & Multi-Region Terraform |
| q_23 | dev | `db:8` | **1** | 1: Data Engineer running production Kafka + PySpark streaming pipelines (no Kubernetes) |
| **q_24**: `Python, Docker, and FastAPI developer building ML or retrieval APIs with evaluation` | `test` | — | — | *Discriminative mixed-grade query (4 grade-2 AI/retrieval API devs, 5 grade-1 FastAPI/ML devs including syn_35) against stuffed syn_05 and buzzword bio syn_14.* |
| q_24 | test | `syn_01` | **2** | 2: Senior AI Engineer (Jan 2023 - Present), GPA=3.88, projects=[ContractIQ Production RAG Platform, EvalBench Automated RAG Harness] [deep_multi_project_rag] |
| q_24 | test | `syn_02` | **2** | 2: LLM Application Engineer (Mar 2022 - Present), GPA=3.82, projects=[PolicyVault Citations RAG, Agentic Support Triage RAG] [deep_multi_project_rag] |
| q_24 | test | `syn_07` | **2** | 2: NLP Engineer (), GPA=8.8 / 10.0, projects=[Multi-Hop Scientific QA] [missing_unparseable_yoe] |
| q_24 | test | `syn_31` | **2** | 2: Staff Search & Relevance Engineer (Feb 2020 - Present), GPA=3.93, projects=[HybridRank Evaluator] [search_nlp_ir_specialist] |
| q_24 | test | `syn_06` | **1** | 1: Python/Docker/FastAPI backend developer (no ML/retrieval or evaluation) |
| q_24 | test | `syn_09` | **1** | 1: Python/Docker/FastAPI ledger backend developer (no ML/retrieval or evaluation) |
| q_24 | test | `syn_15` | **1** | 1: python3/docker/fastapi commerce backend developer (no ML/retrieval or evaluation) |
| q_24 | test | `syn_30` | **1** | 1: PyTorch/Python/Docker CV ML inference engineer (no FastAPI or retrieval evaluation) |
| q_24 | test | `syn_35` | **1** | 1: Python/Docker/FastAPI settlement backend developer (no ML/retrieval or evaluation) |
| q_24 | test | `db:10` | **2** | 2: Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone |
| q_24 | test | `db:5` | **2** | 2: Demo seed: ML Eng (PyTorch/NLP/RAG/LangChain/FastAPI/Docker, GPA 3.9, ~3y), Clinical QA Hybrid RAG & Biomedical NER |
| q_24 | test | `db:3` | **1** | 1: Python/Docker/FastAPI + pgvector HNSW retrieval service, lacks evaluation harness |
| q_24 | test | `db:9` | **1** | 1: Python/Docker/FastAPI full-stack SaaS engineer (no ML/retrieval or evaluation) |

## Explicit Trap Exclusions & Assertions

| Assertion ID | Query | Split | Target Resume(s) | Expected Behavior & Content Grounding |
|---|---|---|---|---|
| `trap_q01_stuffed_not_top5` | q_01 | dev | `syn_05` | Keyword-stuffed WordPress designer (syn_05) must NOT appear in top 5 for 'rag based project in resume'. |
| `trap_q01_syn31_in_top10` | q_01 | dev | `syn_31` | Staff Search/IR/RAG engineer (syn_31) must be retrieved inside top 10 for 'rag based project in resume'. |
| `trap_q01_oneline_below_deep_syn01` | q_01 | dev | `syn_03` < `syn_01` | One-line weekend RAG demo (syn_03) must rank below deep multi-project RAG candidate (syn_01). |
| `trap_q01_oneline_below_deep_syn02` | q_01 | dev | `syn_03` < `syn_02` | One-line weekend RAG demo (syn_03) must rank below deep multi-project RAG candidate (syn_02). |
| `trap_q01_coursework_not_top5` | q_01 | dev | `syn_04` | Coursework-only RAG student (syn_04) must NOT appear in top 5 for 'rag based project in resume'. |
| `trap_q01_buzzword_syn13_not_top5` | q_01 | dev | `syn_13` | Short buzzword consultant bio (syn_13) must NOT appear in top 5 for technical RAG query. |
| `trap_q02_buzzword_syn14_not_top5` | q_02 | test | `syn_14` | Short recruiter buzzword bio (syn_14) must NOT appear in top 5 for Senior AI RAG Engineer JD. |
| `trap_q08_coursework_not_top5` | q_08 | test | `syn_04` | Coursework-only Spark student (syn_04) must NOT appear in top 5 for Data Engineer. |
| `trap_q08_stuffed_not_top5` | q_08 | test | `syn_05` | Keyword-stuffed WordPress designer (syn_05) must NOT appear in top 5 for Data Engineer. |
| `trap_q10_role_mismatch_syn12_not_top5` | q_10 | test | `syn_12` | Java backend engineer (syn_12) must NOT appear in top 5 for Python Backend query (role-mismatch case, not a GPA test). |
| `trap_q10_ambiguous_gpa_syn35_below_syn09` | q_10 | test | `syn_35` < `syn_09` | Python backend dev with ambiguous GPA 4.2 (syn_35) must NOT outrank verified 3.92/4.0 Python backend dev (syn_09). |
| `trap_q10_ambiguous_gpa_syn35_below_syn10` | q_10 | test | `syn_35` < `syn_10` | Python backend dev with ambiguous GPA 4.2 (syn_35) must NOT outrank verified 9.1/10.0 Python backend dev (syn_10). |
| `trap_q10_low_gpa_not_top5` | q_10 | test | `syn_11` | Low 2.8/4.0 GPA backend dev (syn_11) must NOT appear in top 5 for GPA >=3.7/4.0 query. |
| `trap_q03_alias_syn15_in_top10` | q_03 | dev | `syn_15` | Alias resume (python3/postgres syn_15) must appear in top 10 for canonical Python/PostgreSQL query (k=10 since 7 docs share grade 2). |
| `trap_q03_missing_yoe_syn06_in_top10` | q_03 | dev | `syn_06` | Strong backend engineer with missing/unparseable dates (syn_06) must be retrieved on non-YoE query. |
| `trap_q06_alias_syn16_in_top5` | q_06 | test | `syn_16` | Alias resume (nodejs/react.js/postgres syn_16) must appear in top 5 for canonical Full Stack Node/Postgres query. |
| `trap_q07_alias_syn17_in_top5` | q_07 | test | `syn_17` | Alias resume (k8s/tf syn_17) must appear in top 5 for canonical Kubernetes/Terraform SRE query. |
| `trap_q07_alias_syn18_in_top5` | q_07 | test | `syn_18` | Alias resume (k8s/python3 syn_18) must appear in top 5 for canonical Kubernetes/Terraform SRE query. |
| `trap_q15_alias_query_canonical_in_top10` | q_15 | dev | `syn_09` | Canonical Python/PostgreSQL resume (syn_09) must appear in top 10 when query uses aliases (python3, postgres) (k=10 since 6+ docs share grade 2). |
| `trap_q16_alias_query_canonical_in_top5` | q_16 | test | `syn_26` | Canonical Kubernetes Staff SRE (syn_26) must appear in top 5 when query uses 'k8s'. |
| `trap_q21_intern_not_top5` | q_21 | dev | `syn_20` | 4-month Python intern (syn_20) must NOT appear in top 5 for minimum 5 years backend query. |
| `trap_q23_coursework_not_top5` | q_23 | dev | `syn_04` | Coursework-only Distributed Systems (Kubernetes) student (syn_04) must NOT appear in top 5 on q_23. |
| `trap_q23_stuffed_not_top5` | q_23 | dev | `syn_05` | Skills-only Kafka/Kubernetes WordPress designer (syn_05) must NOT appear in top 5 on q_23. |
