"""Baseline evaluation harness for Resume Parser search quality.

Evaluates the legacy hybrid retrieval pipeline (whole-resume Gemini embedding
cosine pre-filter LIMIT 10 + Gemini query decomposition + keyword re-ranking)
against:
  1. A 34-resume synthetic corpus (`eval/fixtures/synthetic_resumes.json`)
     loaded strictly into memory (never touching production Postgres tables).
     Reports: nDCG@5, nDCG@10, MRR, Recall@10 (capped by Stage-1 LIMIT 10
     pre-filter), KG@5 (known-good in top 5), grade-0 count in top 5, and
     explicit PASS/FAIL trap assertions.
  2. Combined corpus (synthetic fixtures + read-only live Postgres rows)
     reporting precision@min(5, num_relevant) and grade-0 count in top 5
     without persisting any real resume text or PII to disk.

Summaries are reported overall and separately for `dev` and `test` query splits.

Usage:
    backend/.venv/Scripts/python.exe backend/eval/run_eval.py
    backend/.venv/Scripts/python.exe backend/eval/run_eval.py --no-db
    backend/.venv/Scripts/python.exe backend/eval/run_eval.py --refresh-cache
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Ensure backend/ imports resolve regardless of caller working directory.
EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import SessionLocal  # noqa: E402
from models import Resume  # noqa: E402
from routes.resume import (  # noqa: E402
    _cosine_distance_py,
    _score_candidate,
    prepare_resume_text,
)
from utils.embeddings import (  # noqa: E402
    generate_document_embedding,
    generate_query_embedding,
)
from utils.gemini_finder import extract_prompt_info  # noqa: E402

DEFAULT_FIXTURES_PATH = EVAL_DIR / "fixtures" / "synthetic_resumes.json"
DEFAULT_QUERIES_PATH = EVAL_DIR / "queries.json"
DEFAULT_CACHE_PATH = EVAL_DIR / ".cache" / "eval_cache.json"
DEFAULT_OUTPUT_PATH = EVAL_DIR / "baseline_legacy.json"

# Fixed reference date for all duration / years-of-experience math in evals.
EVAL_AS_OF_DATE = date(2026, 11, 30)


# ---------------------------------------------------------------------------
# IR Metric Functions
# ---------------------------------------------------------------------------

def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff k using exponential gain."""
    if k <= 0:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2**rel - 1) / math.log2(idx + 1)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], grades: Dict[str, int], k: int = 5) -> float:
    """Compute Normalized DCG@k for graded relevance labels (e.g. 0, 1, 2)."""
    actual_rels = [grades.get(cid, 0) for cid in ranked_ids[:k]]
    ideal_rels = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 1.0 if not any(g > 0 for g in grades.values()) else 0.0
    return dcg_at_k(actual_rels, k) / idcg


def mrr(ranked_ids: Sequence[str], grades: Dict[str, int], min_grade: int = 1) -> float:
    """Compute Mean Reciprocal Rank (single-query RR) for first item >= min_grade."""
    for idx, cid in enumerate(ranked_ids, start=1):
        if grades.get(cid, 0) >= min_grade:
            return 1.0 / idx
    return 0.0


def recall_at_k(
    ranked_ids: Sequence[str],
    grades: Dict[str, int],
    k: int = 10,
    min_grade: int = 1,
) -> float:
    """Compute fraction of all relevant candidates (grade >= min_grade) in top k."""
    relevant_ids = {cid for cid, g in grades.items() if g >= min_grade}
    if not relevant_ids:
        return 1.0
    hits = sum(1 for cid in ranked_ids[:k] if cid in relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(
    ranked_ids: Sequence[str],
    grades: Dict[str, int],
    k: int = 5,
    min_grade: int = 1,
) -> float:
    """Compute Precision@k over top k slots (items with grade >= min_grade)."""
    if k <= 0:
        return 0.0
    top = list(ranked_ids[:k])
    if not top:
        return 0.0
    hits = sum(1 for cid in top if grades.get(cid, 0) >= min_grade)
    return hits / k


def precision_at_min_k_relevant(
    ranked_ids: Sequence[str],
    grades: Dict[str, int],
    k: int = 5,
    min_grade: int = 1,
) -> float:
    """Compute precision@min(k, num_relevant) so sparse queries avoid artificial ceilings."""
    num_relevant = sum(1 for g in grades.values() if g >= min_grade)
    if num_relevant == 0:
        return 1.0
    cutoff = min(k, num_relevant)
    return precision_at_k(ranked_ids, grades, k=cutoff, min_grade=min_grade)


def grade0_count_in_top_k(
    ranked_ids: Sequence[str],
    grades: Dict[str, int],
    k: int = 5,
) -> int:
    """Count irrelevant (grade == 0) documents in ranked_ids[:k]."""
    return sum(1 for cid in ranked_ids[:k] if grades.get(cid, 0) == 0)


def known_good_in_top_k(
    ranked_ids: Sequence[str],
    grades: Dict[str, int],
    k: int = 5,
) -> float:
    """Return 1.0 if at least one top-grade ('known-good') item is in ranked_ids[:k]."""
    positive_grades = [g for g in grades.values() if g > 0]
    if not positive_grades:
        return 1.0
    target_grade = 2 if 2 in positive_grades else max(positive_grades)
    known_good_ids = {cid for cid, g in grades.items() if g == target_grade}
    return 1.0 if any(cid in known_good_ids for cid in ranked_ids[:k]) else 0.0


# ---------------------------------------------------------------------------
# Trap Assertions Evaluator
# ---------------------------------------------------------------------------

def evaluate_trap_assertions(
    assertions: Sequence[Dict[str, Any]],
    results_by_qid: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    """Evaluate explicit pass/fail trap assertions against ranked top-10 IDs."""
    evaluated: List[Dict[str, Any]] = []
    for spec in assertions:
        qid = spec["query_id"]
        ranked = results_by_qid.get(qid, [])
        rule = spec["rule"]
        passed = False
        detail = ""

        if rule == "not_in_top_k":
            eid = spec["eval_id"]
            k = int(spec["k"])
            top_k = ranked[:k]
            passed = eid not in top_k
            rank_pos = ranked.index(eid) + 1 if eid in ranked else None
            detail = (
                f"{eid} not in top {k}"
                if passed
                else f"FAIL: {eid} ranked #{rank_pos} (inside top {k}: {top_k})"
            )
        elif rule == "in_top_k":
            eid = spec["eval_id"]
            k = int(spec["k"])
            top_k = ranked[:k]
            passed = eid in top_k
            rank_pos = ranked.index(eid) + 1 if eid in ranked else None
            detail = (
                f"{eid} ranked #{rank_pos} (<= {k})"
                if passed
                else f"FAIL: {eid} missing from top {k} (top {k}: {top_k})"
            )
        elif rule == "ranked_below":
            lower_id = spec["lower_id"]
            higher_id = spec["higher_id"]
            lower_idx = ranked.index(lower_id) if lower_id in ranked else None
            higher_idx = ranked.index(higher_id) if higher_id in ranked else None
            if higher_idx is not None and (lower_idx is None or higher_idx < lower_idx):
                passed = True
                detail = (
                    f"{higher_id} (#{higher_idx + 1}) > "
                    f"{lower_id} ({'#' + str(lower_idx + 1) if lower_idx is not None else 'outside top10'})"
                )
            else:
                passed = False
                detail = (
                    f"FAIL: {higher_id} ({'#' + str(higher_idx + 1) if higher_idx is not None else 'outside top10'}) "
                    f"not ahead of {lower_id} ({'#' + str(lower_idx + 1) if lower_idx is not None else 'outside top10'})"
                )
        else:  # pragma: no cover - defensive schema error
            raise ValueError(f"Unknown trap assertion rule: {rule}")

        evaluated.append(
            {
                "assertion_id": spec["assertion_id"],
                "query_id": qid,
                "split": spec.get("split", "unknown"),
                "trap_type": spec["trap_type"],
                "rule": rule,
                "passed": passed,
                "detail": detail,
                "description": spec["description"],
            }
        )
    return evaluated


# ---------------------------------------------------------------------------
# Deterministic Local Cache (Synthetic Docs + Queries Only)
# ---------------------------------------------------------------------------

def _sha256_key(namespace: str, payload: str) -> str:
    digest = hashlib.sha256(f"{namespace}::{payload}".encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


def _retry_with_backoff(fn: Callable[[], Any], max_attempts: int = 5) -> Any:
    """Execute API call with exponential backoff to handle transient 429 limits."""
    delay = 1.5
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - network error fallback
            last_exc = exc
            if attempt == max_attempts:
                break
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)
    raise RuntimeError(f"Failed after {max_attempts} attempts: {last_exc}") from last_exc


class EvalCache:
    """Disk-backed cache for embeddings and query decomposition outputs."""

    def __init__(self, path: Path, refresh: bool = False) -> None:
        self.path = path
        self.refresh = refresh
        self._data: Dict[str, Any] = {
            "doc_embeddings": {},
            "query_embeddings": {},
            "prompt_info": {},
        }
        if not refresh and path.exists():
            with path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            for section in self._data:
                if isinstance(loaded.get(section), dict):
                    self._data[section] = loaded[section]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)
        tmp_path.replace(self.path)

    def get_doc_embedding(self, text: str) -> Tuple[List[float], bool]:
        key = _sha256_key("doc_emb_v1", text)
        cached = self._data["doc_embeddings"].get(key)
        if cached is not None and not self.refresh:
            return cached, True
        vec = _retry_with_backoff(lambda: generate_document_embedding(text))
        self._data["doc_embeddings"][key] = vec
        self._save()
        time.sleep(0.15)
        return vec, False

    def get_query_embedding(self, query: str) -> Tuple[List[float], bool]:
        key = _sha256_key("query_emb_v1", query)
        cached = self._data["query_embeddings"].get(key)
        if cached is not None and not self.refresh:
            return cached, True
        vec = _retry_with_backoff(lambda: generate_query_embedding(query))
        self._data["query_embeddings"][key] = vec
        self._save()
        time.sleep(0.15)
        return vec, False

    def get_prompt_info(self, query: str) -> Tuple[Dict[str, Any], bool]:
        key = _sha256_key("prompt_info_v1", query)
        cached = self._data["prompt_info"].get(key)
        if cached is not None and not self.refresh:
            return cached, True
        info = _retry_with_backoff(lambda: extract_prompt_info(query))
        self._data["prompt_info"][key] = info
        self._save()
        time.sleep(0.25)
        return info, False


# ---------------------------------------------------------------------------
# Corpus Construction (In-Memory Synthetic + Read-Only Live DB)
# ---------------------------------------------------------------------------

@dataclass
class CandidateRecord:
    eval_id: str
    source: str  # "synthetic" | "db"
    trap_tags: List[str]
    resume: Resume
    embedding: List[float]


def load_synthetic_corpus(
    fixtures_path: Path,
    cache: EvalCache,
) -> Tuple[List[CandidateRecord], int]:
    """Load synthetic fixtures purely in memory and ensure cached doc embeddings."""
    with fixtures_path.open("r", encoding="utf-8") as f:
        raw_items: List[Dict[str, Any]] = json.load(f)

    records: List[CandidateRecord] = []
    cache_misses = 0
    now = datetime.now(timezone.utc)

    for idx, item in enumerate(raw_items, start=1):
        fixture_id = item["fixture_id"]
        resume_text = prepare_resume_text(item)
        emb, hit = cache.get_doc_embedding(resume_text)
        if not hit:
            cache_misses += 1

        # Negative synthetic ORM IDs guarantee isolation from Postgres primary keys.
        resume_obj = Resume(
            id=-idx,
            name=item["name"],
            email=item.get("email"),
            phone_number=item.get("phone_number"),
            skills=item.get("skills", {}),
            work_experience=item.get("work_experience", []),
            education=item.get("education", []),
            certifications=item.get("certifications", []),
            projects=item.get("projects", []),
            gpa=item.get("gpa"),
            model_type="gemini",
            status="completed",
            file_name=f"{fixture_id}.pdf",
            storage_key=None,
            created_at=now,
        )
        records.append(
            CandidateRecord(
                eval_id=fixture_id,
                source="synthetic",
                trap_tags=list(item.get("trap_tags", [])),
                resume=resume_obj,
                embedding=emb,
            )
        )

    return records, cache_misses


def load_db_corpus_readonly() -> List[CandidateRecord]:
    """Read live Postgres resumes strictly read-only in memory without storing PII."""
    db = SessionLocal()
    try:
        rows = (
            db.query(Resume)
            .filter(Resume.status == "completed")
            .order_by(Resume.id)
            .all()
        )
        records: List[CandidateRecord] = []
        for row in rows:
            if row.embedding is None:
                continue
            db.expunge(row)
            records.append(
                CandidateRecord(
                    eval_id=f"db:{row.id}",
                    source="db",
                    trap_tags=[],
                    resume=row,
                    embedding=[float(x) for x in row.embedding],
                )
            )
        return records
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Legacy Retrieval Simulator (Mirrors routes/resume.py Exactly)
# ---------------------------------------------------------------------------

def run_legacy_pipeline(
    query: str,
    corpus: Sequence[CandidateRecord],
    cache: EvalCache,
    prefilter_limit: int = 10,
) -> Dict[str, Any]:
    """Run legacy two-stage search: cosine LIMIT 10 -> Gemini prompt parse + _score_candidate."""
    query_emb, q_emb_hit = cache.get_query_embedding(query)
    extracted_info, q_llm_hit = cache.get_prompt_info(query)

    scored_distances: List[Tuple[CandidateRecord, float]] = []
    for rec in corpus:
        dist = _cosine_distance_py(query_emb, rec.embedding)
        scored_distances.append((rec, dist))

    # Stage 1: identical to ORDER BY cosine_distance ASC LIMIT 10
    scored_distances.sort(key=lambda pair: pair[1])
    top_candidates = scored_distances[:prefilter_limit]

    # Stage 2: identical to _score_candidate + sort in process_resume_search_rag
    ranked_rows: List[Dict[str, Any]] = []
    for rec, dist in top_candidates:
        semantic_similarity = max(0.0, 1.0 - dist)
        match_item = _score_candidate(rec.resume, extracted_info, semantic_similarity, query)
        ranked_rows.append(
            {
                "eval_id": rec.eval_id,
                "source": rec.source,
                "trap_tags": rec.trap_tags,
                "match_score": match_item.match_score,
                "semantic_score": match_item.semantic_score,
                "keyword_score": match_item.keyword_score,
                "matched_skills": match_item.matched_skills,
                "missing_skills": match_item.missing_skills,
            }
        )

    ranked_rows.sort(
        key=lambda row: (row["match_score"], row["semantic_score"], row["keyword_score"]),
        reverse=True,
    )
    return {
        "extracted_criteria": extracted_info,
        "cache_hits": {"query_embedding": q_emb_hit, "prompt_info": q_llm_hit},
        "ranked_top10": ranked_rows,
    }


# ---------------------------------------------------------------------------
# Aggregation & Reporting
# ---------------------------------------------------------------------------

def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def _summarize_slice(entries: Sequence[Dict[str, Any]], has_combined: bool) -> Dict[str, Any]:
    syn_summary = {
        "query_count": len(entries),
        "mean_ndcg_at_5": round(_mean(r["synthetic"]["metrics"]["ndcg_at_5"] for r in entries), 4),
        "mean_ndcg_at_10": round(_mean(r["synthetic"]["metrics"]["ndcg_at_10"] for r in entries), 4),
        "mean_mrr": round(_mean(r["synthetic"]["metrics"]["mrr"] for r in entries), 4),
        "mean_recall_at_10": round(_mean(r["synthetic"]["metrics"]["recall_at_10"] for r in entries), 4),
        "mean_known_good_in_top_5": round(
            _mean(r["synthetic"]["metrics"]["known_good_in_top_5"] for r in entries), 4
        ),
        "total_grade0_in_top_5": sum(r["synthetic"]["metrics"]["grade0_in_top_5"] for r in entries),
        "mean_grade0_in_top_5": round(
            _mean(r["synthetic"]["metrics"]["grade0_in_top_5"] for r in entries), 4
        ),
    }
    comb_summary: Optional[Dict[str, Any]] = None
    if has_combined:
        comb_summary = {
            "mean_p_at_min5_rel": round(
                _mean(r["combined"]["p_at_min5_rel"] for r in entries), 4
            ),
            "total_grade0_in_top_5": sum(r["combined"]["grade0_in_top_5"] for r in entries),
            "mean_grade0_in_top_5": round(
                _mean(r["combined"]["grade0_in_top_5"] for r in entries), 4
            ),
        }
    return {"synthetic": syn_summary, "combined": comb_summary}


def evaluate_suite(
    queries_path: Path = DEFAULT_QUERIES_PATH,
    fixtures_path: Path = DEFAULT_FIXTURES_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    include_db: bool = True,
    refresh_cache: bool = False,
) -> Dict[str, Any]:
    with queries_path.open("r", encoding="utf-8") as f:
        query_suite = json.load(f)

    cache = EvalCache(cache_path, refresh=refresh_cache)
    syn_corpus, doc_cache_misses = load_synthetic_corpus(fixtures_path, cache)
    db_corpus = load_db_corpus_readonly() if include_db else []
    combined_corpus = list(syn_corpus) + list(db_corpus)
    has_combined = bool(include_db and db_corpus)

    per_query_results: List[Dict[str, Any]] = []
    syn_top10_by_qid: Dict[str, List[str]] = {}

    for q_spec in query_suite["queries"]:
        qid = q_spec["query_id"]
        q_text = q_spec["query"]
        q_split = q_spec.get("split", "dev")
        syn_grades: Dict[str, int] = dict(q_spec.get("synthetic_labels", {}))

        # 1) Synthetic-only evaluation (n=34)
        syn_run = run_legacy_pipeline(q_text, syn_corpus, cache, prefilter_limit=10)
        syn_ranked_ids = [row["eval_id"] for row in syn_run["ranked_top10"]]
        syn_top10_by_qid[qid] = syn_ranked_ids

        syn_metrics = {
            "ndcg_at_5": round(ndcg_at_k(syn_ranked_ids, syn_grades, k=5), 4),
            "ndcg_at_10": round(ndcg_at_k(syn_ranked_ids, syn_grades, k=10), 4),
            "mrr": round(mrr(syn_ranked_ids, syn_grades), 4),
            "recall_at_10": round(recall_at_k(syn_ranked_ids, syn_grades, k=10), 4),
            "known_good_in_top_5": round(known_good_in_top_k(syn_ranked_ids, syn_grades, k=5), 4),
            "grade0_in_top_5": grade0_count_in_top_k(syn_ranked_ids, syn_grades, k=5),
        }

        top5_traps = [
            {"eval_id": row["eval_id"], "trap_tags": row["trap_tags"], "grade": syn_grades.get(row["eval_id"], 0)}
            for row in syn_run["ranked_top10"][:5]
            if syn_grades.get(row["eval_id"], 0) == 0 and row["trap_tags"]
        ]

        entry: Dict[str, Any] = {
            "query_id": qid,
            "split": q_split,
            "query": q_text,
            "category": q_spec.get("category"),
            "label_status": q_spec.get("label_status", query_suite.get("label_status", "draft")),
            "extracted_criteria": syn_run["extracted_criteria"],
            "synthetic": {
                "metrics": syn_metrics,
                "num_relevant": sum(1 for g in syn_grades.values() if g >= 1),
                "top5_ids": syn_ranked_ids[:5],
                "top10_scored": [
                    {
                        "eval_id": row["eval_id"],
                        "grade": syn_grades.get(row["eval_id"], 0),
                        "match_score": row["match_score"],
                        "semantic_score": row["semantic_score"],
                        "keyword_score": row["keyword_score"],
                        "trap_tags": row["trap_tags"],
                    }
                    for row in syn_run["ranked_top10"]
                ],
                "irrelevant_traps_in_top5": top5_traps,
            },
        }

        # 2) Combined fixture + live DB evaluation (precision@min(5, num_relevant) + grade-0 count)
        if has_combined:
            comb_grades: Dict[str, int] = dict(syn_grades)
            comb_grades.update(q_spec.get("combined_db_labels", {}))
            comb_run = run_legacy_pipeline(q_text, combined_corpus, cache, prefilter_limit=10)
            comb_ranked_ids = [row["eval_id"] for row in comb_run["ranked_top10"]]
            num_comb_rel = sum(1 for g in comb_grades.values() if g >= 1)
            p_min = round(precision_at_min_k_relevant(comb_ranked_ids, comb_grades, k=5), 4)
            g0_top5 = grade0_count_in_top_k(comb_ranked_ids, comb_grades, k=5)
            entry["combined"] = {
                "p_at_min5_rel": p_min,
                "precision_cutoff": min(5, num_comb_rel) if num_comb_rel > 0 else 0,
                "num_relevant": num_comb_rel,
                "grade0_in_top_5": g0_top5,
                "top5_ids": comb_ranked_ids[:5],
                "top5_scored": [
                    {
                        "eval_id": row["eval_id"],
                        "source": row["source"],
                        "grade": comb_grades.get(row["eval_id"], 0),
                        "match_score": row["match_score"],
                        "semantic_score": row["semantic_score"],
                        "keyword_score": row["keyword_score"],
                    }
                    for row in comb_run["ranked_top10"][:5]
                ],
            }

        per_query_results.append(entry)

    # Evaluate explicit trap assertions
    trap_results = evaluate_trap_assertions(
        query_suite.get("trap_assertions", []),
        syn_top10_by_qid,
    )
    trap_summary = {
        "passed": sum(1 for t in trap_results if t["passed"]),
        "total": len(trap_results),
        "dev_passed": sum(1 for t in trap_results if t["split"] == "dev" and t["passed"]),
        "dev_total": sum(1 for t in trap_results if t["split"] == "dev"),
        "test_passed": sum(1 for t in trap_results if t["split"] == "test" and t["passed"]),
        "test_total": sum(1 for t in trap_results if t["split"] == "test"),
    }

    dev_entries = [r for r in per_query_results if r["split"] == "dev"]
    test_entries = [r for r in per_query_results if r["split"] == "test"]
    all_summary = _summarize_slice(per_query_results, has_combined)
    dev_summary = _summarize_slice(dev_entries, has_combined)
    test_summary = _summarize_slice(test_entries, has_combined)

    report: Dict[str, Any] = {
        "pipeline": "legacy_v1_whole_resume_cosine_limit10_plus_gemini_prompt",
        "eval_as_of_date": EVAL_AS_OF_DATE.isoformat(),
        "recall_at_10_note": (
            "Recall@10 is measured on the legacy two-stage pipeline whose Stage-1 SQL pre-filter "
            "enforces LIMIT 10 by whole-resume cosine distance; any candidate outside Stage-1 top 10 "
            "cannot be recovered in Stage-2."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_status": query_suite.get("label_status", "draft"),
        "corpus": {
            "synthetic_count": len(syn_corpus),
            "db_count": len(db_corpus) if include_db else 0,
            "combined_count": len(combined_corpus),
            "doc_embedding_cache_misses": doc_cache_misses,
        },
        "summary": {
            "all": all_summary,
            "dev": dev_summary,
            "test": test_summary,
            "trap_assertions": trap_summary,
        },
        "trap_assertions": trap_results,
        "queries": per_query_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def print_report(report: Dict[str, Any]) -> None:
    print("\n=== LEGACY SEARCH BASELINE EVALUATION ===")
    print(
        f"Pipeline: {report['pipeline']} | Labels: {report['label_status']} | "
        f"Synthetic: {report['corpus']['synthetic_count']} | DB: {report['corpus']['db_count']}"
    )
    print(f"Note: {report['recall_at_10_note']}")
    has_combined = report["summary"]["all"]["combined"] is not None
    header = (
        f"{'ID':<5} {'Split':<5} {'nDCG@5':>7} {'nDCG@10':>8} {'MRR':>6} "
        f"{'Rec@10*':>8} {'KG@5':>5} {'G0@5':>5}"
        + (f" {'CombP@min':>9} {'CG0@5':>6}" if has_combined else "")
        + "  Query"
    )
    width = 122 if has_combined else 104
    print("-" * width)
    print(header)
    print("-" * width)

    for q in report["queries"]:
        m = q["synthetic"]["metrics"]
        comb_cols = ""
        if has_combined:
            c = q["combined"]
            comb_cols = f" {c['p_at_min5_rel']:>9.4f} {c['grade0_in_top_5']:>6d}"
        short_q = (q["query"][:38] + "...") if len(q["query"]) > 41 else q["query"]
        print(
            f"{q['query_id']:<5} {q['split']:<5} {m['ndcg_at_5']:>7.4f} {m['ndcg_at_10']:>8.4f} "
            f"{m['mrr']:>6.4f} {m['recall_at_10']:>8.4f} {m['known_good_in_top_5']:>5.2f} "
            f"{m['grade0_in_top_5']:>5d}{comb_cols}  {short_q}"
        )

    print("-" * width)
    for label, slice_key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
        slice_sum = report["summary"][slice_key]
        s = slice_sum["synthetic"]
        comb_cols = ""
        if has_combined and slice_sum["combined"] is not None:
            c = slice_sum["combined"]
            comb_cols = f" {c['mean_p_at_min5_rel']:>9.4f} {c['mean_grade0_in_top_5']:>6.2f}"
        print(
            f"{'AVG':<5} {label:<5} {s['mean_ndcg_at_5']:>7.4f} {s['mean_ndcg_at_10']:>8.4f} "
            f"{s['mean_mrr']:>6.4f} {s['mean_recall_at_10']:>8.4f} {s['mean_known_good_in_top_5']:>5.2f} "
            f"{s['mean_grade0_in_top_5']:>5.2f}{comb_cols}  ({s['query_count']} queries)"
        )
    print("* Rec@10 capped by Stage-1 LIMIT 10 cosine pre-filter in legacy mode.")
    print("=" * width)

    ts = report["summary"]["trap_assertions"]
    print(
        f"\n=== TRAP ASSERTIONS: {ts['passed']}/{ts['total']} PASSED "
        f"(dev: {ts['dev_passed']}/{ts['dev_total']}, test: {ts['test_passed']}/{ts['test_total']}) ==="
    )
    for t in report["trap_assertions"]:
        status = "PASS" if t["passed"] else "FAIL"
        print(f"  [{status}] ({t['split']:<4}) {t['query_id']} {t['assertion_id']}: {t['detail']}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Resume Parser search evaluation.")
    parser.add_argument("--no-db", action="store_true", help="Skip combined live-DB metrics.")
    parser.add_argument("--refresh-cache", action="store_true", help="Ignore cached embeddings/LLM parses.")
    args = parser.parse_args()

    report = evaluate_suite(include_db=not args.no_db, refresh_cache=args.refresh_cache)
    print_report(report)
    print(f"Saved numeric/ID-only results to: {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
