"""Generate backend/eval/label_review.md from queries.json and synthetic_resumes.json.

Produces one auditable row per (query, resume, grade) for all non-zero grades
(grade 2 and all grade 1 rows) plus explicit trap exclusions (grade 0),
grounded strictly in resume content and never containing real resume PII.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

EVAL_DIR = Path(__file__).resolve().parent
FIXTURES_PATH = EVAL_DIR / "fixtures" / "synthetic_resumes.json"
QUERIES_PATH = EVAL_DIR / "queries.json"
OUTPUT_MD_PATH = EVAL_DIR / "label_review.md"

# Non-PII structural capability summaries for read-only DB rows (IDs only).
DB_NON_PII_SUMMARIES: Dict[str, str] = {
    "db:3": "Demo seed: Backend Eng (Python/FastAPI/PostgreSQL/AWS/Redis, GPA 8.7, ~4y), Semantic Doc Search pgvector HNSW RAG project",
    "db:4": "Demo seed: Frontend Eng (React/TypeScript/Next.js/Tailwind + Node.js/GraphQL, GPA 8.9, ~4y), Design System & Analytics Dashboard",
    "db:5": "Demo seed: ML Eng (PyTorch/NLP/RAG/LangChain/FastAPI/Docker, GPA 3.9, ~3y), Clinical QA Hybrid RAG & Biomedical NER",
    "db:7": "Demo seed: SRE (Kubernetes/Terraform/AWS/GCP/GitHub Actions/ArgoCD, GPA 3.8, ~4y), Canary GitOps & Multi-Region Terraform",
    "db:8": "Demo seed: Data Eng (Apache Spark/Airflow/Kafka/dbt/Snowflake/BigQuery/Python/PostgreSQL, GPA 8.6, ~4y), Streaming Lakehouse ETL",
    "db:9": "Demo seed: Full Stack Eng (React/Node.js/TypeScript/Python/FastAPI/PostgreSQL, GPA 3.85, ~3y), Issue Tracker & Webhook Billing",
    "db:10": "Live DB candidate (no PII logged): Full-stack/AI dev (<1y listed 2026 roles, GPA=0), FastAPI/PostgreSQL/React/Next.js + production LlamaIndex/ChromaDB RAG Q&A project & ML capstone",
    "db:11": "Demo seed: Senior Inside Sales & Account Manager (Salesforce/HubSpot/B2B Sales, GPA 3.7, ~5y), Account Expansion Playbook",
}

# Query-specific rationale overrides for partial (1) or specific (2) nuances.
PAIR_REASONS: Dict[tuple[str, str], str] = {
    ("q_01", "syn_03"): "1: Primary iOS Swift engineer with only a one-line 'weekend demo calling a hosted RAG API' project (one_line_rag_mention trap)",
    ("q_02", "syn_07"): "1: NLP Engineer with hybrid PyTorch/Faiss/FastAPI RAG QA & MRR eval, but missing dates/seniority evidence",
    ("q_02", "syn_31"): "1: Staff Search/IR Engineer with BM25+vector RAG architecture & FastAPI, Search/IR focus rather than LangChain app stack",
    ("q_02", "db:3"): "1: Backend Engineer with pgvector HNSW FastAPI RAG project (~4y as of 2026-11-30), lacks eval harness & Senior AI role",
    ("q_03", "syn_01"): "1: Uses Python/FastAPI/PostgreSQL/Redis/Docker, core focus is AI/RAG rather than AWS backend services",
    ("q_03", "syn_10"): "1: Python/FastAPI/PostgreSQL/Redis/Kafka/AWS backend (GPA 9.1), core settlement backend (meets >=half)",
    ("q_03", "syn_11"): "1: Junior Python/FastAPI/PostgreSQL developer missing Redis and AWS production depth (3/5 core stack)",
    ("q_03", "db:9"): "1: Full-stack React/Node/FastAPI/PostgreSQL engineer, lacks Redis and AWS backend depth (3/5 core stack)",
    ("q_04", "syn_01"): "1: ~6.5y (as of 2026-11-30) with Python/FastAPI/PostgreSQL, adjacent Senior AI Engineer title rather than Backend Engineer",
    ("q_04", "syn_06"): "1: Strong Python/FastAPI/PostgreSQL backend stack, but durations are 'Current'/'Several years' (unparseable YoE)",
    ("q_04", "syn_11"): "2: Aug 2022–Present (~4.3y as of 2026-11-30 >= 3y) Backend Developer with Python, FastAPI, and PostgreSQL",
    ("q_04", "syn_31"): "1: ~6.8y (as of 2026-11-30) with Python/FastAPI/PostgreSQL, adjacent Staff Search & Relevance title rather than Backend Engineer",
    ("q_04", "db:8"): "1: ~4.0y (as of 2026-11-30) Data Engineer with Python and PostgreSQL, ETL focus rather than Backend Engineer",
    ("q_05", "syn_16"): "1: Full-stack developer using react.js/next.js/typescript/tailwind aliases alongside nodejs/postgres",
    ("q_05", "syn_25"): "1: Full-stack React/TypeScript/Next.js/Tailwind + Node.js developer (4/4 tech, Full Stack title)",
    ("q_05", "db:9"): "1: Full-stack React/TypeScript developer without Next.js/Tailwind specialization",
    ("q_05", "db:10"): "1: Uses React.js/Next.js/TypeScript in projects alongside backend/AI (<1y experience)",
    ("q_06", "db:4"): "1: Senior React/TypeScript frontend listing Node.js/GraphQL, lacks PostgreSQL full-stack backend (3/4 tech)",
    ("q_07", "syn_08"): "1: Senior Backend Engineer holding CKAD + Kubernetes/Terraform/AWS/GitHub Actions, Backend title rather than SRE",
    ("q_08", "syn_24"): "1: Analytics Engineer strong on dbt/Snowflake/SQL warehouse pipelines, lacks Apache Spark and Kafka streaming",
    ("q_09", "syn_01"): "1: Senior AI/ML Engineer with RAG/reranking/evaluation, lacks explicit PyTorch/Transformers",
    ("q_09", "syn_30"): "1: Computer Vision ML Engineer strong in PyTorch/ONNX/TensorRT, lacks Transformers and IR/search ranking",
    ("q_09", "db:10"): "1: Python/AI developer with PyTorch + LlamaIndex/ChromaDB RAG project & ML capstone, junior experience",
    ("q_10", "syn_01"): "1: GPA 3.88/4.0 with Python/FastAPI/PostgreSQL, adjacent Senior AI Engineer role fit (consistent with syn_31)",
    ("q_10", "syn_06"): "2: GPA 3.74/4.0 qualifies (>=3.7/4.0) with Backend Python/FastAPI/PostgreSQL role; missing dates irrelevant here",
    ("q_10", "syn_07"): "1: GPA 8.8/10.0 (>=8.5/10) with Python/FastAPI/PostgreSQL, NLP Engineer title rather than Backend",
    ("q_10", "syn_18"): "1: GPA 3.85/4.0 (>=3.7/4.0) Platform Engineer using python3/Go/Kubernetes",
    ("q_10", "syn_23"): "1: GPA 9.0/10.0 (>=8.5/10) Data Engineer using Python/SQL/Spark",
    ("q_10", "syn_31"): "1: GPA 3.93/4.0 (>=3.7/4.0) with Python/FastAPI/PostgreSQL, adjacent Staff Search & Relevance role fit (consistent with syn_01)",
    ("q_10", "syn_35"): "1: Backend Python/FastAPI/PostgreSQL engineer (role fits), GPA='4.2' (ambiguous scale — cannot verify >=3.7/4.0 or >=8.5/10)",
    ("q_10", "db:5"): "1: GPA 3.9/4.0 ML Engineer using Python/FastAPI (ML role rather than Backend)",
    ("q_10", "db:8"): "1: GPA 8.6/10.0 Data Engineer using Python/PostgreSQL (Data Eng role rather than Backend)",
    ("q_11", "syn_02"): "1: Production pgvector/LangGraph RAG systems with query rewriting, lacks BM25/Elasticsearch/nDCG",
    ("q_11", "syn_07"): "1: Dense + BM25 PyTorch retrieval pipeline reporting MRR (0.84), lacks Elasticsearch/OpenSearch & nDCG",
    ("q_12", "syn_06"): "1: Backend engineer with Pytest + Docker testing stack (~half of core Playwright/Pytest/CI/CD/Docker requirements)",
    ("q_15", "syn_01"): "1: Python/FastAPI/PostgreSQL production RAG backend (AI/RAG primary focus)",
    ("q_15", "syn_10"): "1: Python/FastAPI/PostgreSQL/Kafka settlement backend engineer",
    ("q_15", "syn_19"): "1: Senior Python/Django/FastAPI/PostgreSQL backend engineer",
    ("q_15", "syn_31"): "1: Python/FastAPI/PostgreSQL search backend engineer",
    ("q_15", "db:9"): "1: Full-stack React/Node/FastAPI/PostgreSQL engineer",
    ("q_16", "syn_18"): "1: Platform Engineer managing GKE k8s/Terraform/Go/python3/GCP (lacks Helm and AWS EKS)",
    ("q_16", "syn_08"): "1: Backend Engineer with CKAD, Kubernetes, Terraform, and AWS (Backend title rather than SRE)",
    ("q_17", "syn_02"): "1: LLM App Engineer using Next.js, TypeScript, and PostgreSQL (Python/FastAPI backend instead of Node.js)",
    ("q_17", "db:4"): "1: Senior React/TypeScript frontend listing Node.js/GraphQL, no PostgreSQL",
    ("q_21", "syn_01"): "1: ~6.5y (as of 2026-11-30) Python/FastAPI/PostgreSQL, adjacent Senior AI Engineer role fit (consistent with syn_31)",
    ("q_21", "syn_06"): "1: Strong Python/FastAPI/PostgreSQL engineer, durations 'Current'/'Several years' cannot verify >=5y",
    ("q_21", "syn_09"): "1: Strong Python/FastAPI/PostgreSQL backend engineer, Jun 2022–Present (~4.5y as of 2026-11-30 < 5y min)",
    ("q_21", "syn_31"): "1: ~6.8y (as of 2026-11-30) Python/FastAPI/PostgreSQL, adjacent Staff Search & Relevance role fit (consistent with syn_01)",
    ("q_21", "db:3"): "1: Python/FastAPI/PostgreSQL backend engineer, 2022–Present (~4y < 5y minimum)",
    ("q_22", "syn_08"): "1: ~5.8y (as of 2026-11-30) backend engineer with CKAD + Kubernetes + Terraform, Backend title rather than SRE",
    ("q_22", "syn_18"): "1: Jan 2022–Present (~4.9y as of 2026-11-30) Platform Engineer with k8s & Terraform (Platform title rather than SRE)",
    ("q_23", "syn_08"): "1: Senior Backend with CKAD, Kubernetes, Docker, AWS (no Kafka)",
    ("q_23", "syn_10"): "1: Backend engineer using Kafka and Kubernetes in production settlement APIs",
    ("q_23", "syn_12"): "1: Java Spring Boot engineer building Kafka + Kubernetes ISO-20022 microservices",
    ("q_23", "syn_23"): "1: Senior Data Engineer running production Kafka + Apache Spark streaming ETL (no Kubernetes)",
    ("q_23", "db:8"): "1: Data Engineer running production Kafka + PySpark streaming pipelines (no Kubernetes)",
    ("q_24", "syn_06"): "1: Python/Docker/FastAPI backend developer (no ML/retrieval or evaluation)",
    ("q_24", "syn_09"): "1: Python/Docker/FastAPI ledger backend developer (no ML/retrieval or evaluation)",
    ("q_24", "syn_15"): "1: python3/docker/fastapi commerce backend developer (no ML/retrieval or evaluation)",
    ("q_24", "syn_30"): "1: PyTorch/Python/Docker CV ML inference engineer (no FastAPI or retrieval evaluation)",
    ("q_24", "syn_35"): "1: Python/Docker/FastAPI settlement backend developer (no ML/retrieval or evaluation)",
    ("q_24", "db:3"): "1: Python/Docker/FastAPI + pgvector HNSW retrieval service, lacks evaluation harness",
    ("q_24", "db:9"): "1: Python/Docker/FastAPI full-stack SaaS engineer (no ML/retrieval or evaluation)",
}


def _summarize_synthetic(item: Dict[str, Any]) -> str:
    work = item.get("work_experience") or []
    latest_role = (
        f"{work[0].get('position', 'Role')} ({work[0].get('duration', 'no date')})"
        if work
        else "no work history"
    )
    proj_names = [p.get("name", "") for p in (item.get("projects") or []) if p.get("name")]
    proj_part = f"projects=[{', '.join(proj_names)}]" if proj_names else "no projects"
    gpa = item.get("gpa")
    gpa_part = f"GPA={gpa}" if gpa else "GPA=none"
    tags = item.get("trap_tags") or []
    tag_part = f" [{','.join(tags)}]" if tags else ""
    return f"{latest_role}, {gpa_part}, {proj_part}{tag_part}"


def generate_markdown() -> str:
    with FIXTURES_PATH.open("r", encoding="utf-8") as f:
        fixtures = {item["fixture_id"]: item for item in json.load(f)}
    with QUERIES_PATH.open("r", encoding="utf-8") as f:
        qdata = json.load(f)

    lines: List[str] = [
        "# Evaluation Label Review (Approved — eval-v1)",
        "",
        f"**Label Status:** `{qdata.get('label_status', 'approved')}` | "
        f"**Tag:** `{qdata.get('eval_version', 'eval-v1')}` | "
        f"**As-Of Date:** `{qdata.get('eval_as_of_date', '2026-11-30')}` | "
        f"**Total Queries:** {len(qdata['queries'])} "
        f"({sum(1 for q in qdata['queries'] if q.get('split') == 'dev')} dev / "
        f"{sum(1 for q in qdata['queries'] if q.get('split') == 'test')} test) | "
        f"**Synthetic Fixtures:** {len(fixtures)} (`syn_01`–`syn_{len(fixtures):02d}`) | **Live DB Rows:** 8 (`db:3`–`db:11`)",
        "",
        "## Label Provenance & Grading Standard",
        "- All relevance grades (`2` = strong, `1` = partial, `0` = irrelevant/trap) were assigned **solely from resume content** (`eval/fixtures/synthetic_resumes.json` and read-only structural DB capability summaries), **not** from legacy search outputs.",
        "- Consistent `grade 1` threshold: candidate meets **roughly half or more of core requirements**; candidates below that bar are graded `0`.",
        "- All experience durations for date-bounded queries are evaluated strictly as of `EVAL_AS_OF_DATE = 2026-11-30`.",
        "- No real candidate names, emails, phone numbers, or verbatim real resume text are stored in this file.",
        "",
        "## Graded Relevance Rows (All Grade `2` and Grade `1` Labels)",
        "",
        "| Query | Split | Resume ID | Grade | Content-Grounded Reason |",
        "|---|---|---|---:|---|",
    ]

    for q in qdata["queries"]:
        qid = q["query_id"]
        split = q.get("split", "dev")
        q_short = q["query"].replace("|", "\\|")
        lines.append(f"| **{qid}**: `{q_short}` | `{split}` | — | — | *{q.get('notes', '')}* |")

        all_labels: List[tuple[str, int]] = []
        all_labels.extend(
            sorted(q.get("synthetic_labels", {}).items(), key=lambda x: (-x[1], x[0]))
        )
        all_labels.extend(
            sorted(q.get("combined_db_labels", {}).items(), key=lambda x: (-x[1], x[0]))
        )

        for rid, grade in all_labels:
            if grade == 0:
                continue
            if (qid, rid) in PAIR_REASONS:
                reason = PAIR_REASONS[(qid, rid)]
            elif rid.startswith("db:"):
                reason = f"{grade}: {DB_NON_PII_SUMMARIES[rid]}"
            else:
                reason = f"{grade}: {_summarize_synthetic(fixtures[rid])}"
            lines.append(f"| {qid} | {split} | `{rid}` | **{grade}** | {reason.replace('|', '\\|')} |")

    lines.extend(
        [
            "",
            "## Explicit Trap Exclusions & Assertions",
            "",
            "| Assertion ID | Query | Split | Target Resume(s) | Expected Behavior & Content Grounding |",
            "|---|---|---|---|---|",
        ]
    )

    for t in qdata.get("trap_assertions", []):
        qid = t["query_id"]
        split = t.get("split", "dev")
        if t["rule"] == "ranked_below":
            targets = f"`{t['lower_id']}` < `{t['higher_id']}`"
        else:
            targets = f"`{t['eval_id']}`"
        desc = t["description"].replace("|", "\\|")
        lines.append(f"| `{t['assertion_id']}` | {qid} | {split} | {targets} | {desc} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    md = generate_markdown()
    OUTPUT_MD_PATH.write_text(md, encoding="utf-8")
    print(f"Wrote {OUTPUT_MD_PATH} ({len(md.splitlines())} lines)")


if __name__ == "__main__":
    main()
