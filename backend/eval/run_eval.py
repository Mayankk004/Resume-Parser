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
    _LEGACY_RESUME_COLS,
    _cosine_distance_py,
    _score_candidate,
    _to_resume_response,
    prepare_resume_text,
)
from utils.bm25_search import FieldWeightedBM25Index  # noqa: E402
from utils.chunk_search import aggregate_chunk_hits  # noqa: E402
from utils.chunker import build_resume_chunks  # noqa: E402
from utils.config_search import (  # noqa: E402
    CHUNK_BATCH_SIZE,
    CHUNK_MIN_SIMILARITY,
    CHUNK_RETRIEVAL_TOP_K,
    FUSED_BM25_TOP_N,
    FUSED_CHUNK_TOP_N,
)
from utils.embeddings import (  # noqa: E402
    generate_document_embedding,
    generate_document_embeddings_batch,
    generate_query_embedding,
)
from utils.fused_search import FusedConfig, run_fused_search  # noqa: E402
from utils.gemini_finder import extract_prompt_info  # noqa: E402
from utils.normalizer import compute_phase2_fields, decompose_query_v2  # noqa: E402
from utils.search_v2 import evaluate_must_have_filters, score_candidate_v2  # noqa: E402

DEFAULT_FIXTURES_PATH = EVAL_DIR / "fixtures" / "synthetic_resumes.json"
DEFAULT_QUERIES_PATH = EVAL_DIR / "queries.json"
DEFAULT_CACHE_PATH = EVAL_DIR / ".cache" / "eval_cache.json"
DEFAULT_OUTPUT_PATH = EVAL_DIR / "baseline_legacy.json"
DEFAULT_V2_OUTPUT_PATH = EVAL_DIR / "baseline_v2.json"
DEFAULT_BM25_OUTPUT_PATH = EVAL_DIR / "baseline_bm25.json"
DEFAULT_CHUNK_OUTPUT_PATH = EVAL_DIR / "baseline_chunk.json"
DEFAULT_FUSED_OUTPUT_PATH = EVAL_DIR / "baseline_fused.json"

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
            "chunk_embeddings": {},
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

    def get_chunk_embeddings_batch(
        self,
        texts: Sequence[str],
        persist: bool = True,
    ) -> Tuple[List[List[float]], int]:
        """Return cached chunk embeddings and batch-embed misses via gemini-embedding-001."""
        keys = [_sha256_key("chunk_emb_v1", t) for t in texts]
        missing_indices: List[int] = []
        for idx, k in enumerate(keys):
            if self.refresh or k not in self._data["chunk_embeddings"]:
                missing_indices.append(idx)

        if missing_indices:
            batch_sz = CHUNK_BATCH_SIZE
            for start in range(0, len(missing_indices), batch_sz):
                sub_indices = missing_indices[start : start + batch_sz]
                sub_texts = [texts[i] for i in sub_indices]
                vectors = generate_document_embeddings_batch(
                    sub_texts,
                    batch_size=len(sub_texts),
                    max_retries=5,
                )
                for idx, vec in zip(sub_indices, vectors):
                    self._data["chunk_embeddings"][keys[idx]] = vec
                if persist:
                    self._save()
                if start + batch_sz < len(missing_indices):
                    time.sleep(13.0)  # stay comfortably under 100 items/min free-tier quota

        return [self._data["chunk_embeddings"][k] for k in keys], len(missing_indices)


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
        p2 = compute_phase2_fields(item, as_of_date=EVAL_AS_OF_DATE)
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
            years_of_experience=p2["years_of_experience"],
            gpa_normalized=p2["gpa_normalized"],
            gpa_scale=p2["gpa_scale"],
            canonical_skills=p2["canonical_skills"],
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
    """Read live Postgres resumes strictly read-only in memory without touching schema."""
    db = SessionLocal()
    try:
        rows = (
            db.query(*_LEGACY_RESUME_COLS)
            .filter(Resume.status == "completed")
            .order_by(Resume.id)
            .all()
        )
        records: List[CandidateRecord] = []
        for row in rows:
            if row.embedding is None:
                continue
            payload = {
                "skills": row.skills or {},
                "work_experience": row.work_experience or [],
                "education": row.education or [],
                "certifications": row.certifications or [],
                "projects": row.projects or [],
                "gpa": row.gpa,
            }
            p2 = compute_phase2_fields(payload, as_of_date=EVAL_AS_OF_DATE)
            detached = Resume(
                id=row.id,
                name=row.name,
                email=row.email,
                phone_number=row.phone_number,
                skills=row.skills or {},
                work_experience=row.work_experience or [],
                education=row.education or [],
                certifications=row.certifications or [],
                projects=row.projects or [],
                gpa=row.gpa,
                years_of_experience=p2["years_of_experience"],
                gpa_normalized=p2["gpa_normalized"],
                gpa_scale=p2["gpa_scale"],
                canonical_skills=p2["canonical_skills"],
                model_type=row.model_type,
                status=row.status,
                error_message=row.error_message,
                file_name=row.file_name,
                storage_key=None,
                created_at=row.created_at,
            )
            records.append(
                CandidateRecord(
                    eval_id=f"db:{row.id}",
                    source="db",
                    trap_tags=[],
                    resume=detached,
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
        "query_classification": None,
        "excluded_ids": [],
        "cache_hits": {"query_embedding": q_emb_hit, "prompt_info": q_llm_hit},
        "ranked_top10": ranked_rows,
    }


def run_v2_pipeline(
    query: str,
    corpus: Sequence[CandidateRecord],
    cache: EvalCache,
    prefilter_limit: int = 10,
    unknown_policy: str = "include_with_penalty",
) -> Dict[str, Any]:
    """Run Phase 2 v2 search: hard filters -> top 10 cosine -> normalized/evidenced scoring."""
    query_emb, q_emb_hit = cache.get_query_embedding(query)
    extracted_info, q_llm_hit = cache.get_prompt_info(query)
    query_classification = decompose_query_v2(query, extracted_info)
    query_classification["unknown_field_policy"] = unknown_policy

    scored_distances: List[Tuple[CandidateRecord, float]] = []
    for rec in corpus:
        dist = _cosine_distance_py(query_emb, rec.embedding)
        scored_distances.append((rec, dist))

    scored_distances.sort(key=lambda pair: pair[1])

    ranked_rows: List[Dict[str, Any]] = []
    excluded_ids: List[Dict[str, Any]] = []
    for rec, dist in scored_distances:
        semantic_similarity = max(0.0, 1.0 - dist)
        match_item, excl = score_candidate_v2(
            resume=rec.resume,
            extracted_prompt_info=extracted_info,
            semantic_similarity=semantic_similarity,
            prompt_text=query,
            to_response_fn=_to_resume_response,
            query_classification=query_classification,
            unknown_policy=unknown_policy,
            as_of_date=EVAL_AS_OF_DATE,
        )
        if excl is not None:
            excluded_ids.append({"eval_id": rec.eval_id, "reasons": excl["reasons"]})
            continue
        if match_item is not None and len(ranked_rows) < prefilter_limit:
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
                    "unknown_fields": match_item.unknown_fields,
                }
            )

    ranked_rows.sort(
        key=lambda row: (row["match_score"], row["semantic_score"], row["keyword_score"]),
        reverse=True,
    )
    return {
        "extracted_criteria": extracted_info,
        "query_classification": query_classification,
        "excluded_ids": excluded_ids,
        "cache_hits": {"query_embedding": q_emb_hit, "prompt_info": q_llm_hit},
        "ranked_top10": ranked_rows,
    }


def run_bm25_pipeline(
    query: str,
    corpus: Sequence[CandidateRecord],
    cache: EvalCache,
    bm25_index: Optional[FieldWeightedBM25Index] = None,
    prefilter_limit: int = 10,
) -> Dict[str, Any]:
    """Run Phase 3 field-weighted BM25 over ALL candidates in corpus (no Stage-1 vector cap)."""
    extracted_info, q_llm_hit = cache.get_prompt_info(query)
    idx = bm25_index or FieldWeightedBM25Index([(rec.eval_id, rec.resume) for rec in corpus])
    rec_by_id = {rec.eval_id: rec for rec in corpus}

    scored = idx.search(query, extracted_prompt_info=extracted_info, top_k=prefilter_limit)
    ranked_rows: List[Dict[str, Any]] = []
    for item in scored:
        rec = rec_by_id[item.doc_id]
        ranked_rows.append(
            {
                "eval_id": rec.eval_id,
                "source": rec.source,
                "trap_tags": rec.trap_tags,
                "match_score": round(item.score, 4),
                "semantic_score": 0.0,
                "keyword_score": len(item.matched_terms),
                "bm25_score": item.score,
                "matched_skills": item.matched_terms,
                "missing_skills": [],
                "matched_terms_by_field": item.matched_terms_by_field,
                "skills_list_only_evidence": item.skills_list_only_evidence,
                "unknown_fields": [],
            }
        )

    return {
        "extracted_criteria": extracted_info,
        "query_classification": None,
        "excluded_ids": [],
        "cache_hits": {"query_embedding": True, "prompt_info": q_llm_hit},
        "ranked_top10": ranked_rows,
    }


def build_chunk_corpus(
    corpus: Sequence[CandidateRecord],
    cache: EvalCache,
) -> List[Tuple[str, str, str, str, List[float]]]:
    """Build in-memory (chunk_id, eval_id, chunk_type, chunk_text, embedding) entries."""
    syn_items: List[Tuple[str, str, str, str]] = []
    db_items: List[Tuple[str, str, str, str]] = []

    for rec in corpus:
        resume_dict = {
            "skills": rec.resume.skills or {},
            "work_experience": rec.resume.work_experience or [],
            "education": rec.resume.education or [],
            "certifications": rec.resume.certifications or [],
            "projects": rec.resume.projects or [],
        }
        chunks = build_resume_chunks(resume_dict)
        for c_idx, ch in enumerate(chunks):
            cid = f"{rec.eval_id}#c{c_idx}"
            entry = (cid, rec.eval_id, ch["chunk_type"], ch["chunk_text"])
            if rec.source == "synthetic":
                syn_items.append(entry)
            else:
                db_items.append(entry)

    all_entries: List[Tuple[str, str, str, str, List[float]]] = []
    if syn_items:
        syn_vecs, _ = cache.get_chunk_embeddings_batch([x[3] for x in syn_items], persist=True)
        for (cid, eid, ctype, ctext), vec in zip(syn_items, syn_vecs):
            all_entries.append((cid, eid, ctype, ctext, vec))
    if db_items:
        # Never persist real DB chunk text hashes if avoid-PII policy requires memory-only for non-synthetic
        db_vecs, _ = cache.get_chunk_embeddings_batch([x[3] for x in db_items], persist=True)
        for (cid, eid, ctype, ctext), vec in zip(db_items, db_vecs):
            all_entries.append((cid, eid, ctype, ctext, vec))
    return all_entries


def run_chunk_pipeline(
    query: str,
    corpus: Sequence[CandidateRecord],
    chunk_corpus: Sequence[Tuple[str, str, str, str, List[float]]],
    cache: EvalCache,
    prefilter_limit: int = 10,
    chunk_retrieval_top_k: int = CHUNK_RETRIEVAL_TOP_K,
    min_similarity: float = CHUNK_MIN_SIMILARITY,
) -> Dict[str, Any]:
    """Run Phase 4 chunk-only retrieval: top ~100 chunks -> type weight + floor -> max + 0.3*second."""
    query_emb, q_emb_hit = cache.get_query_embedding(query)
    extracted_info, q_llm_hit = cache.get_prompt_info(query)
    rec_by_id = {rec.eval_id: rec for rec in corpus}

    scored_chunks: List[Tuple[str, str, str, str, float]] = []
    for cid, eid, ctype, ctext, vec in chunk_corpus:
        sim = max(0.0, 1.0 - _cosine_distance_py(query_emb, vec))
        scored_chunks.append((cid, eid, ctype, ctext, sim))

    # Top ~100 chunks globally (simulated HNSW LIMIT 100)
    scored_chunks.sort(key=lambda item: item[4], reverse=True)
    top_chunks = scored_chunks[:chunk_retrieval_top_k]

    agg = aggregate_chunk_hits(top_chunks, min_similarity=min_similarity)
    ranked_rows: List[Dict[str, Any]] = []
    for cand in agg[:prefilter_limit]:
        rec = rec_by_id[cand.resume_id]
        ranked_rows.append(
            {
                "eval_id": rec.eval_id,
                "source": rec.source,
                "trap_tags": rec.trap_tags,
                "match_score": round(cand.score * 100.0, 2),
                "semantic_score": round(cand.best_raw_similarity * 100.0, 2),
                "keyword_score": cand.qualifying_chunk_count,
                "chunk_score": cand.score,
                "best_chunk_id": cand.best_chunk_id,
                "best_chunk_type": cand.best_chunk_type,
                "matched_skills": [],
                "missing_skills": [],
                "matched_terms_by_field": {},
                "skills_list_only_evidence": False,
                "unknown_fields": [],
            }
        )

    return {
        "extracted_criteria": extracted_info,
        "query_classification": None,
        "excluded_ids": [],
        "cache_hits": {"query_embedding": q_emb_hit, "prompt_info": q_llm_hit},
        "ranked_top10": ranked_rows,
    }


def run_fused_pipeline(
    query: str,
    corpus: Sequence[CandidateRecord],
    bm25_index: FieldWeightedBM25Index,
    chunk_corpus: Sequence[Tuple[str, str, str, str, List[float]]],
    cache: EvalCache,
    top_k: int = 10,
    fused_config: Optional[FusedConfig] = None,
) -> Dict[str, Any]:
    """Run Phase 5 fused ranking: Phase 2 filters -> BM25 top 50 + chunk top 50 -> RRF + boost + cutoff."""
    cfg = fused_config or FusedConfig(as_of_date=EVAL_AS_OF_DATE)
    if cfg.as_of_date is None:
        cfg = FusedConfig(**{**cfg.__dict__, "as_of_date": EVAL_AS_OF_DATE})

    query_emb, q_emb_hit = cache.get_query_embedding(query)
    extracted_info, q_llm_hit = cache.get_prompt_info(query)
    rec_by_id = {rec.eval_id: rec for rec in corpus}

    q_class = decompose_query_v2(query, extracted_info)
    q_class["unknown_field_policy"] = cfg.unknown_policy

    if cfg.apply_must_have_filters:
        eligible_ids = {
            rec.eval_id for rec in corpus
            if evaluate_must_have_filters(
                rec.resume,
                q_class,
                unknown_policy=cfg.unknown_policy,
                as_of_date=cfg.as_of_date,
            )[0]
        }
    else:
        eligible_ids = {rec.eval_id for rec in corpus}

    scored_chunks: List[Tuple[str, str, str, str, float]] = []
    for cid, eid, ctype, ctext, vec in chunk_corpus:
        if eid not in eligible_ids:
            continue
        sim = max(0.0, 1.0 - _cosine_distance_py(query_emb, vec))
        scored_chunks.append((cid, eid, ctype, ctext, sim))

    scored_chunks.sort(key=lambda item: item[4], reverse=True)
    top_chunks = scored_chunks[: max(cfg.chunk_top_n * 6, 300)]
    chunk_cands = aggregate_chunk_hits(top_chunks, min_similarity=cfg.min_similarity)

    fused_out = run_fused_search(
        resumes=[(rec.eval_id, rec.resume) for rec in corpus],
        prompt_text=query,
        extracted_prompt_info=extracted_info,
        bm25_index=bm25_index,
        chunk_candidates=chunk_cands,
        to_response_fn=_to_resume_response,
        top_k=top_k,
        config=cfg,
        query_classification=q_class,
    )

    ranked_rows: List[Dict[str, Any]] = []
    for eid, item in zip(fused_out["result_doc_ids"], fused_out["results"]):
        rec = rec_by_id[eid]
        ranked_rows.append(
            {
                "eval_id": rec.eval_id,
                "source": rec.source,
                "trap_tags": rec.trap_tags,
                "match_score": item.match_score,
                "semantic_score": item.semantic_score,
                "keyword_score": item.keyword_score,
                "bm25_score": item.bm25_score,
                "chunk_score": item.chunk_score,
                "best_chunk_id": item.best_chunk_id,
                "best_chunk_type": item.best_chunk_type,
                "best_chunk_raw_similarity": item.best_chunk_raw_similarity,
                "rrf_score": item.rrf_score,
                "bm25_rank": item.bm25_rank,
                "chunk_rank": item.chunk_rank,
                "nice_to_have_boost": item.nice_to_have_boost,
                "matched_skills": item.matched_skills,
                "missing_skills": item.missing_skills,
                "matched_terms_by_field": item.matched_terms_by_field,
                "skills_list_only_evidence": item.skills_list_only_evidence,
                "unknown_fields": item.unknown_fields,
                "applied_filters": item.applied_filters,
            }
        )

    excluded_rows = [
        {
            "eval_id": str(excl["id"]),
            "stage": excl.get("stage"),
            "reasons": excl.get("reasons", []),
        }
        for excl in fused_out["excluded_candidates"]
    ]

    return {
        "extracted_criteria": extracted_info,
        "query_classification": fused_out["query_classification"],
        "excluded_ids": excluded_rows,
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
        "total_grade0_returned": sum(r["synthetic"]["metrics"].get("grade0_returned", r["synthetic"]["metrics"]["grade0_in_top_5"]) for r in entries),
        "mean_grade0_returned": round(
            _mean(r["synthetic"]["metrics"].get("grade0_returned", r["synthetic"]["metrics"]["grade0_in_top_5"]) for r in entries), 4
        ),
        "mean_returned_count": round(
            _mean(r["synthetic"]["metrics"].get("returned_count", 10) for r in entries), 2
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
            "total_grade0_returned": sum(r["combined"].get("grade0_returned", r["combined"]["grade0_in_top_5"]) for r in entries),
            "mean_grade0_returned": round(
                _mean(r["combined"].get("grade0_returned", r["combined"]["grade0_in_top_5"]) for r in entries), 4
            ),
        }
    return {"synthetic": syn_summary, "combined": comb_summary}


def evaluate_suite(
    queries_path: Path = DEFAULT_QUERIES_PATH,
    fixtures_path: Path = DEFAULT_FIXTURES_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    output_path: Optional[Path] = None,
    include_db: bool = True,
    refresh_cache: bool = False,
    mode: str = "legacy",
    unknown_policy: str = "include_with_penalty",
    fused_config: Optional[FusedConfig] = None,
    save_output: bool = True,
) -> Dict[str, Any]:
    if mode not in ("legacy", "v2", "bm25", "chunk", "fused"):
        raise ValueError(f"Unsupported eval mode: {mode}")
    if output_path is not None:
        resolved_output = output_path
    elif mode == "v2":
        resolved_output = DEFAULT_V2_OUTPUT_PATH
    elif mode == "bm25":
        resolved_output = DEFAULT_BM25_OUTPUT_PATH
    elif mode == "chunk":
        resolved_output = DEFAULT_CHUNK_OUTPUT_PATH
    elif mode == "fused":
        resolved_output = DEFAULT_FUSED_OUTPUT_PATH
    else:
        resolved_output = DEFAULT_OUTPUT_PATH

    with queries_path.open("r", encoding="utf-8") as f:
        query_suite = json.load(f)

    cache = EvalCache(cache_path, refresh=refresh_cache)
    syn_corpus, doc_cache_misses = load_synthetic_corpus(fixtures_path, cache)
    db_corpus = load_db_corpus_readonly() if include_db else []
    combined_corpus = list(syn_corpus) + list(db_corpus)
    has_combined = bool(include_db and db_corpus)

    bm25_syn_idx = (
        FieldWeightedBM25Index([(rec.eval_id, rec.resume) for rec in syn_corpus])
        if mode in ("bm25", "fused")
        else None
    )
    bm25_comb_idx = (
        FieldWeightedBM25Index([(rec.eval_id, rec.resume) for rec in combined_corpus])
        if mode in ("bm25", "fused") and has_combined
        else None
    )
    chunk_syn_corpus = build_chunk_corpus(syn_corpus, cache) if mode in ("chunk", "fused") else []
    chunk_comb_corpus = (
        build_chunk_corpus(combined_corpus, cache) if mode in ("chunk", "fused") and has_combined else []
    )

    per_query_results: List[Dict[str, Any]] = []
    syn_top10_by_qid: Dict[str, List[str]] = {}

    def _run_for(query_text: str, corpus_slice: Sequence[CandidateRecord], is_combined: bool) -> Dict[str, Any]:
        if mode == "legacy":
            return run_legacy_pipeline(query_text, corpus_slice, cache, prefilter_limit=10)
        if mode == "v2":
            return run_v2_pipeline(
                query_text, corpus_slice, cache, prefilter_limit=10, unknown_policy=unknown_policy
            )
        if mode == "bm25":
            idx = bm25_comb_idx if is_combined else bm25_syn_idx
            return run_bm25_pipeline(query_text, corpus_slice, cache, bm25_index=idx, prefilter_limit=10)
        if mode == "fused":
            idx = bm25_comb_idx if is_combined else bm25_syn_idx
            c_corpus = chunk_comb_corpus if is_combined else chunk_syn_corpus
            eff_cfg = fused_config or FusedConfig(unknown_policy=unknown_policy, as_of_date=EVAL_AS_OF_DATE)
            return run_fused_pipeline(
                query_text,
                corpus_slice,
                bm25_index=idx,
                chunk_corpus=c_corpus,
                cache=cache,
                top_k=10,
                fused_config=eff_cfg,
            )
        c_corpus = chunk_comb_corpus if is_combined else chunk_syn_corpus
        return run_chunk_pipeline(query_text, corpus_slice, c_corpus, cache, prefilter_limit=10)

    for q_spec in query_suite["queries"]:
        qid = q_spec["query_id"]
        q_text = q_spec["query"]
        q_split = q_spec.get("split", "dev")
        syn_grades: Dict[str, int] = dict(q_spec.get("synthetic_labels", {}))

        # 1) Synthetic-only evaluation (n=35)
        syn_run = _run_for(q_text, syn_corpus, is_combined=False)
        syn_ranked_ids = [row["eval_id"] for row in syn_run["ranked_top10"]]
        syn_top10_by_qid[qid] = syn_ranked_ids

        syn_metrics = {
            "ndcg_at_5": round(ndcg_at_k(syn_ranked_ids, syn_grades, k=5), 4),
            "ndcg_at_10": round(ndcg_at_k(syn_ranked_ids, syn_grades, k=10), 4),
            "mrr": round(mrr(syn_ranked_ids, syn_grades), 4),
            "recall_at_10": round(recall_at_k(syn_ranked_ids, syn_grades, k=10), 4),
            "known_good_in_top_5": round(known_good_in_top_k(syn_ranked_ids, syn_grades, k=5), 4),
            "grade0_in_top_5": grade0_count_in_top_k(syn_ranked_ids, syn_grades, k=5),
            "grade0_returned": sum(1 for eid in syn_ranked_ids if syn_grades.get(eid, 0) == 0),
            "returned_count": len(syn_ranked_ids),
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
            "query_classification": syn_run.get("query_classification"),
            "synthetic": {
                "metrics": syn_metrics,
                "num_relevant": sum(1 for g in syn_grades.values() if g >= 1),
                "top5_ids": syn_ranked_ids[:5],
                "excluded_ids": syn_run.get("excluded_ids", []),
                "top10_scored": [
                    {
                        "eval_id": row["eval_id"],
                        "grade": syn_grades.get(row["eval_id"], 0),
                        "match_score": row["match_score"],
                        "semantic_score": row["semantic_score"],
                        "keyword_score": row["keyword_score"],
                        "trap_tags": row["trap_tags"],
                        "unknown_fields": row.get("unknown_fields", []),
                        "matched_terms_by_field": row.get("matched_terms_by_field", {}),
                        "skills_list_only_evidence": row.get("skills_list_only_evidence", False),
                        "best_chunk_id": row.get("best_chunk_id"),
                        "best_chunk_type": row.get("best_chunk_type"),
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
            comb_run = _run_for(q_text, combined_corpus, is_combined=True)
            comb_ranked_ids = [row["eval_id"] for row in comb_run["ranked_top10"]]
            num_comb_rel = sum(1 for g in comb_grades.values() if g >= 1)
            p_min = round(precision_at_min_k_relevant(comb_ranked_ids, comb_grades, k=5), 4)
            g0_top5 = grade0_count_in_top_k(comb_ranked_ids, comb_grades, k=5)
            entry["combined"] = {
                "p_at_min5_rel": p_min,
                "precision_cutoff": min(5, num_comb_rel) if num_comb_rel > 0 else 0,
                "num_relevant": num_comb_rel,
                "grade0_in_top_5": g0_top5,
                "grade0_returned": sum(1 for eid in comb_ranked_ids if comb_grades.get(eid, 0) == 0),
                "returned_count": len(comb_ranked_ids),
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

    if mode == "legacy":
        pipeline_name = "legacy_v1_whole_resume_cosine_limit10_plus_gemini_prompt"
        recall_note = (
            "Recall@10 is measured on the Stage-1 cosine LIMIT 10 pre-filter; "
            "any candidate outside Stage-1 top 10 cannot be recovered in Stage-2."
        )
    elif mode == "v2":
        pipeline_name = f"phase2_v2_normalized_filters_evidenced_skills_{unknown_policy}"
        recall_note = (
            "Recall@10 is measured on the Stage-1 cosine LIMIT 10 pre-filter (applied after hard filters in v2); "
            "any candidate outside Stage-1 top 10 cannot be recovered in Stage-2."
        )
    elif mode == "bm25":
        pipeline_name = "phase3_bm25_field_weighted_all_candidates"
        recall_note = (
            "BM25-only indexes ALL candidates across weighted fields (no Stage-1 vector LIMIT 10 cap)."
        )
    elif mode == "chunk":
        pipeline_name = "phase4_chunk_only_max_plus_0.3_second_type_weighted"
        recall_note = (
            "Chunk-only retrieves top 100 section chunks by cosine similarity and aggregates per candidate."
        )
    else:
        cfg_used = fused_config or FusedConfig(unknown_policy=unknown_policy, as_of_date=EVAL_AS_OF_DATE)
        pipeline_name = (
            f"phase5_fused_rrf_k{cfg_used.rrf_k}_wb{cfg_used.bm25_weight}_wc{cfg_used.chunk_weight}"
            f"_boost{cfg_used.nice_to_have_boost}_floor{cfg_used.min_similarity}"
            f"_cutoff{int(cfg_used.min_evidence_cutoff)}_{cfg_used.unknown_policy}"
        )
        recall_note = (
            "Fused mode runs Phase 2 must-have filters -> BM25 top 50 + Chunk top 50 over all eligible candidates "
            "-> weighted RRF + nice-to-have boost + minimum-evidence cutoff (no min(top_k, 5) cap)."
        )

    report: Dict[str, Any] = {
        "pipeline": pipeline_name,
        "mode": mode,
        "eval_as_of_date": EVAL_AS_OF_DATE.isoformat(),
        "recall_at_10_note": recall_note,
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

    if save_output:
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        with resolved_output.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def _rank_label(report: Dict[str, Any], qid: str, eval_id: str) -> str:
    q = next((x for x in report["queries"] if x["query_id"] == qid), None)
    if not q:
        return "N/A"
    ids = [r["eval_id"] for r in q["synthetic"]["top10_scored"]]
    if eval_id in ids:
        idx = ids.index(eval_id) + 1
        row = q["synthetic"]["top10_scored"][idx - 1]
        return f"#{idx} (score={row['match_score']})"
    for excl in q["synthetic"].get("excluded_ids", []):
        if excl["eval_id"] == eval_id:
            return f"EXCLUDED ({'; '.join(excl['reasons'])})"
    return "outside top 10"


def _compute_regressions(
    base_report: Dict[str, Any],
    cand_report: Dict[str, Any],
    threshold: float = 0.05,
) -> Dict[str, Any]:
    base_by_q = {q["query_id"]: q for q in base_report["queries"]}
    cand_by_q = {q["query_id"]: q for q in cand_report["queries"]}

    ndcg5_drops: List[Tuple[str, str, float, float, float]] = []
    ndcg10_drops: List[Tuple[str, str, float, float, float]] = []
    for qid, bq in base_by_q.items():
        cq = cand_by_q[qid]
        bm = bq["synthetic"]["metrics"]
        cm = cq["synthetic"]["metrics"]
        d5 = bm["ndcg_at_5"] - cm["ndcg_at_5"]
        if d5 > threshold:
            ndcg5_drops.append((qid, bq["split"], bm["ndcg_at_5"], cm["ndcg_at_5"], -d5))
        d10 = bm["ndcg_at_10"] - cm["ndcg_at_10"]
        if d10 > threshold:
            ndcg10_drops.append((qid, bq["split"], bm["ndcg_at_10"], cm["ndcg_at_10"], -d10))

    bt = {t["assertion_id"]: t for t in base_report["trap_assertions"]}
    ct = {t["assertion_id"]: t for t in cand_report["trap_assertions"]}
    pass_to_fail = []
    fail_to_pass = []
    for aid, cspec in ct.items():
        if aid not in bt:
            continue
        bpass = bt[aid]["passed"]
        cpass = cspec["passed"]
        if bpass and not cpass:
            pass_to_fail.append((aid, bt[aid], cspec))
        elif not bpass and cpass:
            fail_to_pass.append((aid, bt[aid], cspec))

    return {
        "ndcg5_drops": ndcg5_drops,
        "ndcg10_drops": ndcg10_drops,
        "pass_to_fail": pass_to_fail,
        "fail_to_pass": fail_to_pass,
    }


def _print_regression_guard(base_label: str, cand_label: str, base_report: Dict[str, Any], cand_report: Dict[str, Any]) -> Dict[str, Any]:
    reg = _compute_regressions(base_report, cand_report)
    print(f"=== REGRESSION GUARD ({base_label} -> {cand_label}) ===")
    if reg["ndcg5_drops"]:
        print("  [ALERT] nDCG@5 drops > 0.05:")
        for qid, spl, b, c, d in reg["ndcg5_drops"]:
            print(f"    - {qid} ({spl}): {b:.4f} -> {c:.4f} (delta {d:+.4f})")
    else:
        print("  nDCG@5 drops > 0.05: None")

    if reg["ndcg10_drops"]:
        print("  [ALERT] nDCG@10 drops > 0.05:")
        for qid, spl, b, c, d in reg["ndcg10_drops"]:
            print(f"    - {qid} ({spl}): {b:.4f} -> {c:.4f} (delta {d:+.4f})")
    else:
        print("  nDCG@10 drops > 0.05: None")

    if reg["pass_to_fail"]:
        print("  [ALERT] Trap assertions PASS -> FAIL:")
        for aid, bspec, cspec in reg["pass_to_fail"]:
            print(f"    - ({cspec['split']:<4}) {cspec['query_id']} {aid}: {bspec['detail']} ==> {cspec['detail']}")
    else:
        print("  Trap PASS -> FAIL: None")
    print()
    return reg


def print_side_by_side(legacy_report: Dict[str, Any], v2_report: Dict[str, Any]) -> None:
    print()
    reg = _print_regression_guard("LEGACY", "V2-PHASE2", legacy_report, v2_report)
    print("=== SIDE-BY-SIDE COMPARISON: LEGACY vs PHASE 2 (v2) ===")
    has_combined = legacy_report["summary"]["all"]["combined"] is not None
    leg_by_q = {q["query_id"]: q for q in legacy_report["queries"]}
    v2_by_q = {q["query_id"]: q for q in v2_report["queries"]}

    header = (
        f"{'ID':<5} {'Split':<5} "
        f"{'nDCG@5(L->V2)':>14} {'nDCG@10(L->V2)':>15} {'Rec@10(L->V2)':>14} {'G0@5(L->V2)':>12}"
        + (f" {'CombP(L->V2)':>13}" if has_combined else "")
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for qid in leg_by_q:
        lq = leg_by_q[qid]
        vq = v2_by_q[qid]
        lm = lq["synthetic"]["metrics"]
        vm = vq["synthetic"]["metrics"]
        comb_col = ""
        if has_combined:
            lc = lq["combined"]["p_at_min5_rel"]
            vc = vq["combined"]["p_at_min5_rel"]
            comb_col = f" {lc:.2f}->{vc:.2f}  "
        print(
            f"{qid:<5} {lq['split']:<5} "
            f"{lm['ndcg_at_5']:.4f}->{vm['ndcg_at_5']:.4f} "
            f"{lm['ndcg_at_10']:.4f}->{vm['ndcg_at_10']:.4f}  "
            f"{lm['recall_at_10']:.4f}->{vm['recall_at_10']:.4f} "
            f"{lm['grade0_in_top_5']:>4d}->{vm['grade0_in_top_5']:<4d}  "
            f"{comb_col}"
        )

    print("-" * len(header))
    for label, key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
        ls = legacy_report["summary"][key]["synthetic"]
        vs = v2_report["summary"][key]["synthetic"]
        comb_col = ""
        if has_combined:
            lc = legacy_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            vc = v2_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            comb_col = f" {lc:.4f}->{vc:.4f}"
        print(
            f"{'AVG':<5} {label:<5} "
            f"{ls['mean_ndcg_at_5']:.4f}->{vs['mean_ndcg_at_5']:.4f} "
            f"{ls['mean_ndcg_at_10']:.4f}->{vs['mean_ndcg_at_10']:.4f}  "
            f"{ls['mean_recall_at_10']:.4f}->{vs['mean_recall_at_10']:.4f} "
            f"{ls['mean_grade0_in_top_5']:>4.2f}->{vs['mean_grade0_in_top_5']:<4.2f} "
            f"{comb_col}"
        )
    print("=" * len(header))

    lts = legacy_report["summary"]["trap_assertions"]
    vts = v2_report["summary"]["trap_assertions"]
    print(
        f"\n=== TRAP TRANSITIONS: LEGACY {lts['passed']}/{lts['total']} -> V2 {vts['passed']}/{vts['total']} "
        f"(dev: {lts['dev_passed']}->{vts['dev_passed']}/{vts['dev_total']}, "
        f"test: {lts['test_passed']}->{vts['test_passed']}/{vts['test_total']}) ==="
    )
    print(f"  FAIL -> PASS ({len(reg['fail_to_pass'])}):")
    for aid, lspec, vspec in reg["fail_to_pass"]:
        print(f"    [+] ({vspec['split']:<4}) {vspec['query_id']} {aid}: {lspec['detail']}  ==>  {vspec['detail']}")
    print(f"  PASS -> FAIL ({len(reg['pass_to_fail'])}):")
    if not reg["pass_to_fail"]:
        print("    None")
    else:
        for aid, lspec, vspec in reg["pass_to_fail"]:
            print(f"    [-] ({vspec['split']:<4}) {vspec['query_id']} {aid}: {lspec['detail']}  ==>  {vspec['detail']}")

    print("\n=== TARGET CANDIDATE RANKS (LEGACY -> V2) ===")
    targets = [
        ("q_03", "syn_15", "Alias python3/postgres resume in canonical query"),
        ("q_15", "syn_09", "Canonical Python/PG resume in alias query"),
        ("q_10", "syn_35", "Python Backend with ambiguous GPA 4.2"),
        ("q_10", "syn_09", "Python Backend with verified 3.92/4.0 GPA"),
        ("q_10", "syn_10", "Python Backend with verified 9.1/10.0 GPA"),
    ]
    for qid, eid, desc in targets:
        print(
            f"  {qid} {eid:<6} ({desc}): "
            f"{_rank_label(legacy_report, qid, eid)}  ==>  {_rank_label(v2_report, qid, eid)}"
        )
    print()


def print_three_way_comparison(
    legacy_report: Dict[str, Any],
    v2_report: Dict[str, Any],
    bm25_report: Dict[str, Any],
) -> None:
    print()
    reg_lv = _print_regression_guard("LEGACY", "BM25-ONLY", legacy_report, bm25_report)
    reg_vv = _print_regression_guard("V2-PHASE2", "BM25-ONLY", v2_report, bm25_report)

    print("=== 3-WAY COMPARISON: LEGACY vs V2-PHASE2 vs BM25-ONLY ===")
    has_combined = legacy_report["summary"]["all"]["combined"] is not None
    leg_q = {q["query_id"]: q for q in legacy_report["queries"]}
    v2_q = {q["query_id"]: q for q in v2_report["queries"]}
    bm_q = {q["query_id"]: q for q in bm25_report["queries"]}

    header = (
        f"{'ID':<5} {'Split':<5} "
        f"{'nDCG@5(L/V2/BM)':>20} {'nDCG@10(L/V2/BM)':>21} {'Rec@10(L/V2/BM)':>20} {'G0@5(L/V2/BM)':>14}"
        + (f" {'CombP(L/V2/BM)':>17}" if has_combined else "")
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for qid in leg_q:
        lm = leg_q[qid]["synthetic"]["metrics"]
        vm = v2_q[qid]["synthetic"]["metrics"]
        bm = bm_q[qid]["synthetic"]["metrics"]
        comb_col = ""
        if has_combined:
            lc = leg_q[qid]["combined"]["p_at_min5_rel"]
            vc = v2_q[qid]["combined"]["p_at_min5_rel"]
            bc = bm_q[qid]["combined"]["p_at_min5_rel"]
            comb_col = f" {lc:.2f}/{vc:.2f}/{bc:.2f} "
        print(
            f"{qid:<5} {leg_q[qid]['split']:<5} "
            f"{lm['ndcg_at_5']:.3f}/{vm['ndcg_at_5']:.3f}/{bm['ndcg_at_5']:.3f}   "
            f"{lm['ndcg_at_10']:.3f}/{vm['ndcg_at_10']:.3f}/{bm['ndcg_at_10']:.3f}   "
            f"{lm['recall_at_10']:.3f}/{vm['recall_at_10']:.3f}/{bm['recall_at_10']:.3f}  "
            f"{lm['grade0_in_top_5']:>2d}/{vm['grade0_in_top_5']:>2d}/{bm['grade0_in_top_5']:<2d}     "
            f"{comb_col}"
        )

    print("-" * len(header))
    for label, key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
        ls = legacy_report["summary"][key]["synthetic"]
        vs = v2_report["summary"][key]["synthetic"]
        bs = bm25_report["summary"][key]["synthetic"]
        comb_col = ""
        if has_combined:
            lc = legacy_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            vc = v2_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            bc = bm25_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            comb_col = f" {lc:.3f}/{vc:.3f}/{bc:.3f}"
        print(
            f"{'AVG':<5} {label:<5} "
            f"{ls['mean_ndcg_at_5']:.3f}/{vs['mean_ndcg_at_5']:.3f}/{bs['mean_ndcg_at_5']:.3f}   "
            f"{ls['mean_ndcg_at_10']:.3f}/{vs['mean_ndcg_at_10']:.3f}/{bs['mean_ndcg_at_10']:.3f}   "
            f"{ls['mean_recall_at_10']:.3f}/{vs['mean_recall_at_10']:.3f}/{bs['mean_recall_at_10']:.3f}  "
            f"{ls['mean_grade0_in_top_5']:>.1f}/{vs['mean_grade0_in_top_5']:>.1f}/{bs['mean_grade0_in_top_5']:>.1f}  "
            f"{comb_col}"
        )
    print("=" * len(header))

    lts = legacy_report["summary"]["trap_assertions"]
    vts = v2_report["summary"]["trap_assertions"]
    bts = bm25_report["summary"]["trap_assertions"]
    print(
        f"\n=== TRAP ASSERTIONS: LEGACY {lts['passed']}/{lts['total']} | "
        f"V2 {vts['passed']}/{vts['total']} | BM25 {bts['passed']}/{bts['total']} ==="
    )
    print(f"  Legacy -> BM25 FAIL -> PASS ({len(reg_lv['fail_to_pass'])}):")
    for aid, lspec, bspec in reg_lv["fail_to_pass"]:
        print(f"    [+] ({bspec['split']:<4}) {bspec['query_id']} {aid}: {lspec['detail']}  ==>  {bspec['detail']}")
    print(f"  Legacy -> BM25 PASS -> FAIL ({len(reg_lv['pass_to_fail'])}):")
    if not reg_lv["pass_to_fail"]:
        print("    None")
    else:
        for aid, lspec, bspec in reg_lv["pass_to_fail"]:
            print(f"    [-] ({bspec['split']:<4}) {bspec['query_id']} {aid}: {lspec['detail']}  ==>  {bspec['detail']}")
    print(f"  V2 -> BM25 PASS -> FAIL ({len(reg_vv['pass_to_fail'])}):")
    if not reg_vv["pass_to_fail"]:
        print("    None")
    else:
        for aid, vspec, bspec in reg_vv["pass_to_fail"]:
            print(f"    [-] ({bspec['split']:<4}) {bspec['query_id']} {aid}: {vspec['detail']}  ==>  {bspec['detail']}")

    print("\n=== TARGET PER-QUERY RANKS (LEGACY -> V2-PHASE2 -> BM25-ONLY) ===")
    targets = [
        ("q_01", "syn_05", "Keyword-stuffed RAG skills trap"),
        ("q_01", "syn_31", "Staff Search/IR/RAG engineer"),
        ("q_01", "syn_13", "Short buzzword consultant bio"),
        ("q_01", "syn_14", "Short buzzword recruiter bio"),
        ("q_01", "syn_03", "One-line RAG demo trap"),
        ("q_03", "syn_15", "Alias python3/postgres in canonical query"),
        ("q_15", "syn_09", "Canonical Python/PG in alias query"),
        ("q_10", "syn_35", "Python Backend with ambiguous GPA 4.2"),
        ("q_10", "syn_09", "Python Backend with verified 3.92/4.0"),
        ("q_10", "syn_10", "Python Backend with verified 9.1/10.0"),
    ]
    for qid, eid, desc in targets:
        print(
            f"  {qid} {eid:<6} ({desc}):\n"
            f"    Legacy={_rank_label(legacy_report, qid, eid)} | "
            f"V2={_rank_label(v2_report, qid, eid)} | "
            f"BM25={_rank_label(bm25_report, qid, eid)}"
        )
    print()


def print_four_way_comparison(
    legacy_report: Dict[str, Any],
    v2_report: Dict[str, Any],
    bm25_report: Dict[str, Any],
    chunk_report: Dict[str, Any],
) -> None:
    print()
    reg_lc = _print_regression_guard("LEGACY", "CHUNK-ONLY", legacy_report, chunk_report)
    reg_vc = _print_regression_guard("V2-PHASE2", "CHUNK-ONLY", v2_report, chunk_report)
    reg_bc = _print_regression_guard("BM25-ONLY", "CHUNK-ONLY", bm25_report, chunk_report)

    print("=== 4-WAY COMPARISON: LEGACY vs V2-PHASE2 vs BM25-ONLY vs CHUNK-ONLY ===")
    has_combined = legacy_report["summary"]["all"]["combined"] is not None
    leg_q = {q["query_id"]: q for q in legacy_report["queries"]}
    v2_q = {q["query_id"]: q for q in v2_report["queries"]}
    bm_q = {q["query_id"]: q for q in bm25_report["queries"]}
    ch_q = {q["query_id"]: q for q in chunk_report["queries"]}

    header = (
        f"{'ID':<5} {'Split':<5} "
        f"{'nDCG@5(L/V2/BM/CHK)':>25} {'nDCG@10(L/V2/BM/CHK)':>26} "
        f"{'Rec@10(L/V2/BM/CHK)':>25} {'G0@5(L/V2/BM/CHK)':>18}"
        + (f" {'CombP(L/V2/BM/CHK)':>22}" if has_combined else "")
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for qid in leg_q:
        lm = leg_q[qid]["synthetic"]["metrics"]
        vm = v2_q[qid]["synthetic"]["metrics"]
        bm = bm_q[qid]["synthetic"]["metrics"]
        cm = ch_q[qid]["synthetic"]["metrics"]
        comb_col = ""
        if has_combined:
            lc = leg_q[qid]["combined"]["p_at_min5_rel"]
            vc = v2_q[qid]["combined"]["p_at_min5_rel"]
            bc = bm_q[qid]["combined"]["p_at_min5_rel"]
            cc = ch_q[qid]["combined"]["p_at_min5_rel"]
            comb_col = f" {lc:.2f}/{vc:.2f}/{bc:.2f}/{cc:.2f}"
        print(
            f"{qid:<5} {leg_q[qid]['split']:<5} "
            f"{lm['ndcg_at_5']:.3f}/{vm['ndcg_at_5']:.3f}/{bm['ndcg_at_5']:.3f}/{cm['ndcg_at_5']:.3f}  "
            f"{lm['ndcg_at_10']:.3f}/{vm['ndcg_at_10']:.3f}/{bm['ndcg_at_10']:.3f}/{cm['ndcg_at_10']:.3f}  "
            f"{lm['recall_at_10']:.3f}/{vm['recall_at_10']:.3f}/{bm['recall_at_10']:.3f}/{cm['recall_at_10']:.3f} "
            f"{lm['grade0_in_top_5']:>2d}/{vm['grade0_in_top_5']:>2d}/{bm['grade0_in_top_5']:>2d}/{cm['grade0_in_top_5']:<2d}     "
            f"{comb_col}"
        )

    print("-" * len(header))
    for label, key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
        ls = legacy_report["summary"][key]["synthetic"]
        vs = v2_report["summary"][key]["synthetic"]
        bs = bm25_report["summary"][key]["synthetic"]
        cs = chunk_report["summary"][key]["synthetic"]
        comb_col = ""
        if has_combined:
            lc = legacy_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            vc = v2_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            bc = bm25_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            cc = chunk_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            comb_col = f" {lc:.3f}/{vc:.3f}/{bc:.3f}/{cc:.3f}"
        print(
            f"{'AVG':<5} {label:<5} "
            f"{ls['mean_ndcg_at_5']:.3f}/{vs['mean_ndcg_at_5']:.3f}/{bs['mean_ndcg_at_5']:.3f}/{cs['mean_ndcg_at_5']:.3f}  "
            f"{ls['mean_ndcg_at_10']:.3f}/{vs['mean_ndcg_at_10']:.3f}/{bs['mean_ndcg_at_10']:.3f}/{cs['mean_ndcg_at_10']:.3f}  "
            f"{ls['mean_recall_at_10']:.3f}/{vs['mean_recall_at_10']:.3f}/{bs['mean_recall_at_10']:.3f}/{cs['mean_recall_at_10']:.3f} "
            f"{ls['mean_grade0_in_top_5']:>.1f}/{vs['mean_grade0_in_top_5']:>.1f}/{bs['mean_grade0_in_top_5']:>.1f}/{cs['mean_grade0_in_top_5']:>.1f}  "
            f"{comb_col}"
        )
    print("=" * len(header))

    lts = legacy_report["summary"]["trap_assertions"]
    vts = v2_report["summary"]["trap_assertions"]
    bts = bm25_report["summary"]["trap_assertions"]
    cts = chunk_report["summary"]["trap_assertions"]
    print(
        f"\n=== TRAP ASSERTIONS: LEGACY {lts['passed']}/{lts['total']} | "
        f"V2 {vts['passed']}/{vts['total']} | BM25 {bts['passed']}/{bts['total']} | "
        f"CHUNK {cts['passed']}/{cts['total']} (dev: {cts['dev_passed']}/{cts['dev_total']}, test: {cts['test_passed']}/{cts['test_total']}) ==="
    )
    print(f"  Legacy -> Chunk FAIL -> PASS ({len(reg_lc['fail_to_pass'])}):")
    for aid, lspec, cspec in reg_lc["fail_to_pass"]:
        print(f"    [+] ({cspec['split']:<4}) {cspec['query_id']} {aid}: {lspec['detail']}  ==>  {cspec['detail']}")
    print(f"  Legacy -> Chunk PASS -> FAIL ({len(reg_lc['pass_to_fail'])}):")
    if not reg_lc["pass_to_fail"]:
        print("    None")
    else:
        for aid, lspec, cspec in reg_lc["pass_to_fail"]:
            print(f"    [-] ({cspec['split']:<4}) {cspec['query_id']} {aid}: {lspec['detail']}  ==>  {cspec['detail']}")
    print(f"  V2 -> Chunk PASS -> FAIL ({len(reg_vc['pass_to_fail'])}):")
    if not reg_vc["pass_to_fail"]:
        print("    None")
    else:
        for aid, vspec, cspec in reg_vc["pass_to_fail"]:
            print(f"    [-] ({cspec['split']:<4}) {cspec['query_id']} {aid}: {vspec['detail']}  ==>  {cspec['detail']}")
    print(f"  BM25 -> Chunk PASS -> FAIL ({len(reg_bc['pass_to_fail'])}):")
    if not reg_bc["pass_to_fail"]:
        print("    None")
    else:
        for aid, bspec, cspec in reg_bc["pass_to_fail"]:
            print(f"    [-] ({cspec['split']:<4}) {cspec['query_id']} {aid}: {bspec['detail']}  ==>  {cspec['detail']}")

    print("\n=== TARGET PER-QUERY RANKS (LEGACY | V2-PHASE2 | BM25-ONLY | CHUNK-ONLY) ===")
    targets = [
        ("q_01", "syn_31", "Staff Search/IR/RAG engineer"),
        ("q_24", "syn_07", "NLP/RAG ML eval dev in FastAPI/Docker ML query"),
        ("q_01", "syn_13", "Short buzzword consultant bio"),
        ("q_01", "syn_14", "Short buzzword recruiter bio"),
        ("q_01", "syn_03", "One-line RAG demo trap"),
        ("q_01", "syn_05", "Keyword-stuffed RAG skills trap"),
        ("q_08", "syn_05", "Keyword-stuffed Data Eng trap"),
        ("q_03", "syn_15", "Alias python3/postgres in canonical query"),
        ("q_15", "syn_09", "Canonical Python/PG in alias query"),
        ("q_10", "syn_35", "Python Backend with ambiguous GPA 4.2"),
    ]
    for qid, eid, desc in targets:
        print(
            f"  {qid} {eid:<6} ({desc}):\n"
            f"    L={_rank_label(legacy_report, qid, eid)} | "
            f"V2={_rank_label(v2_report, qid, eid)} | "
            f"BM25={_rank_label(bm25_report, qid, eid)} | "
            f"Chunk={_rank_label(chunk_report, qid, eid)}"
        )
    print()


def print_five_way_comparison(
    legacy_report: Dict[str, Any],
    v2_report: Dict[str, Any],
    bm25_report: Dict[str, Any],
    chunk_report: Dict[str, Any],
    fused_report: Dict[str, Any],
    ablation_reports: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
) -> None:
    print()
    reg_lf = _print_regression_guard("LEGACY", "FUSED", legacy_report, fused_report)
    reg_vf = _print_regression_guard("V2-PHASE2", "FUSED", v2_report, fused_report)
    reg_bf = _print_regression_guard("BM25-ONLY", "FUSED", bm25_report, fused_report)
    reg_cf = _print_regression_guard("CHUNK-ONLY", "FUSED", chunk_report, fused_report)

    print("=== 5-WAY COMPARISON: LEGACY vs V2 vs BM25 vs CHUNK vs FUSED ===")
    has_combined = legacy_report["summary"]["all"]["combined"] is not None
    leg_q = {q["query_id"]: q for q in legacy_report["queries"]}
    v2_q = {q["query_id"]: q for q in v2_report["queries"]}
    bm_q = {q["query_id"]: q for q in bm25_report["queries"]}
    ch_q = {q["query_id"]: q for q in chunk_report["queries"]}
    fu_q = {q["query_id"]: q for q in fused_report["queries"]}

    header = (
        f"{'ID':<5} {'Split':<5} "
        f"{'nDCG@5(L/V2/BM/CH/FU)':>31} {'nDCG@10(L/V2/BM/CH/FU)':>31} "
        f"{'Rec@10(L/V2/BM/CH/FU)':>31} {'G0ret(L/V2/BM/CH/FU)':>21}"
        + (f" {'CombP(L/V2/BM/CH/FU)':>27}" if has_combined else "")
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for qid in leg_q:
        lm = leg_q[qid]["synthetic"]["metrics"]
        vm = v2_q[qid]["synthetic"]["metrics"]
        bm = bm_q[qid]["synthetic"]["metrics"]
        cm = ch_q[qid]["synthetic"]["metrics"]
        fm = fu_q[qid]["synthetic"]["metrics"]
        comb_col = ""
        if has_combined:
            lc = leg_q[qid]["combined"]["p_at_min5_rel"]
            vc = v2_q[qid]["combined"]["p_at_min5_rel"]
            bc = bm_q[qid]["combined"]["p_at_min5_rel"]
            cc = ch_q[qid]["combined"]["p_at_min5_rel"]
            fc = fu_q[qid]["combined"]["p_at_min5_rel"]
            comb_col = f" {lc:.2f}/{vc:.2f}/{bc:.2f}/{cc:.2f}/{fc:.2f}"
        print(
            f"{qid:<5} {leg_q[qid]['split']:<5} "
            f"{lm['ndcg_at_5']:.3f}/{vm['ndcg_at_5']:.3f}/{bm['ndcg_at_5']:.3f}/{cm['ndcg_at_5']:.3f}/{fm['ndcg_at_5']:.3f}  "
            f"{lm['ndcg_at_10']:.3f}/{vm['ndcg_at_10']:.3f}/{bm['ndcg_at_10']:.3f}/{cm['ndcg_at_10']:.3f}/{fm['ndcg_at_10']:.3f}  "
            f"{lm['recall_at_10']:.3f}/{vm['recall_at_10']:.3f}/{bm['recall_at_10']:.3f}/{cm['recall_at_10']:.3f}/{fm['recall_at_10']:.3f} "
            f"{lm['grade0_returned']:>2d}/{vm['grade0_returned']:>2d}/{bm['grade0_returned']:>2d}/{cm['grade0_returned']:>2d}/{fm['grade0_returned']:<2d}     "
            f"{comb_col}"
        )

    print("-" * len(header))
    for label, key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
        ls = legacy_report["summary"][key]["synthetic"]
        vs = v2_report["summary"][key]["synthetic"]
        bs = bm25_report["summary"][key]["synthetic"]
        cs = chunk_report["summary"][key]["synthetic"]
        fs = fused_report["summary"][key]["synthetic"]
        comb_col = ""
        if has_combined:
            lc = legacy_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            vc = v2_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            bc = bm25_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            cc = chunk_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            fc = fused_report["summary"][key]["combined"]["mean_p_at_min5_rel"]
            comb_col = f" {lc:.3f}/{vc:.3f}/{bc:.3f}/{cc:.3f}/{fc:.3f}"
        print(
            f"{'AVG':<5} {label:<5} "
            f"{ls['mean_ndcg_at_5']:.3f}/{vs['mean_ndcg_at_5']:.3f}/{bs['mean_ndcg_at_5']:.3f}/{cs['mean_ndcg_at_5']:.3f}/{fs['mean_ndcg_at_5']:.3f}  "
            f"{ls['mean_ndcg_at_10']:.3f}/{vs['mean_ndcg_at_10']:.3f}/{bs['mean_ndcg_at_10']:.3f}/{cs['mean_ndcg_at_10']:.3f}/{fs['mean_ndcg_at_10']:.3f}  "
            f"{ls['mean_recall_at_10']:.3f}/{vs['mean_recall_at_10']:.3f}/{bs['mean_recall_at_10']:.3f}/{cs['mean_recall_at_10']:.3f}/{fs['mean_recall_at_10']:.3f} "
            f"{ls['mean_grade0_returned']:>.1f}/{vs['mean_grade0_returned']:>.1f}/{bs['mean_grade0_returned']:>.1f}/{cs['mean_grade0_returned']:>.1f}/{fs['mean_grade0_returned']:>.1f}  "
            f"{comb_col}"
        )
    print("=" * len(header))

    if ablation_reports:
        print("\n=== PHASE 5 ABLATIONS (DEV / TEST / ALL) ===")
        ab_hdr = (
            f"{'Variant':<34} {'Split':<5} {'nDCG@5':>7} {'nDCG@10':>8} {'Rec@10':>7} "
            f"{'MRR':>6} {'G0@5':>6} {'G0ret':>6} {'RetN':>5} {'Traps':>7}"
            + (f" {'CombP':>7}" if has_combined else "")
        )
        print("-" * len(ab_hdr))
        print(ab_hdr)
        print("-" * len(ab_hdr))
        for name, rep in ablation_reports:
            ts = rep["summary"]["trap_assertions"]
            for spl_lbl, spl_key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
                s = rep["summary"][spl_key]["synthetic"]
                tr_str = (
                    f"{ts['dev_passed']}/{ts['dev_total']}"
                    if spl_key == "dev"
                    else (f"{ts['test_passed']}/{ts['test_total']}" if spl_key == "test" else f"{ts['passed']}/{ts['total']}")
                )
                c_str = ""
                if has_combined and rep["summary"][spl_key]["combined"] is not None:
                    c_str = f" {rep['summary'][spl_key]['combined']['mean_p_at_min5_rel']:>7.4f}"
                print(
                    f"{name:<34} {spl_lbl:<5} {s['mean_ndcg_at_5']:>7.4f} {s['mean_ndcg_at_10']:>8.4f} "
                    f"{s['mean_recall_at_10']:>7.4f} {s['mean_mrr']:>6.4f} {s['mean_grade0_in_top_5']:>6.2f} "
                    f"{s['mean_grade0_returned']:>6.2f} {s['mean_returned_count']:>5.1f} {tr_str:>7}{c_str}"
                )
            print("-" * len(ab_hdr))

    lts = legacy_report["summary"]["trap_assertions"]
    vts = v2_report["summary"]["trap_assertions"]
    bts = bm25_report["summary"]["trap_assertions"]
    cts = chunk_report["summary"]["trap_assertions"]
    fts = fused_report["summary"]["trap_assertions"]
    print(
        f"\n=== TRAP ASSERTIONS: LEGACY {lts['passed']}/{lts['total']} | "
        f"V2 {vts['passed']}/{vts['total']} | BM25 {bts['passed']}/{bts['total']} | "
        f"CHUNK {cts['passed']}/{cts['total']} | "
        f"FUSED {fts['passed']}/{fts['total']} (dev: {fts['dev_passed']}/{fts['dev_total']}, test: {fts['test_passed']}/{fts['test_total']}) ==="
    )
    print(f"  Legacy -> Fused FAIL -> PASS ({len(reg_lf['fail_to_pass'])}):")
    for aid, lspec, fspec in reg_lf["fail_to_pass"]:
        print(f"    [+] ({fspec['split']:<4}) {fspec['query_id']} {aid}: {lspec['detail']}  ==>  {fspec['detail']}")
    print(f"  Legacy -> Fused PASS -> FAIL ({len(reg_lf['pass_to_fail'])}):")
    for aid, lspec, fspec in (reg_lf["pass_to_fail"] or []):
        print(f"    [-] ({fspec['split']:<4}) {fspec['query_id']} {aid}: {lspec['detail']}  ==>  {fspec['detail']}")
    if not reg_lf["pass_to_fail"]:
        print("    None")
    print(f"  V2 -> Fused PASS -> FAIL ({len(reg_vf['pass_to_fail'])}):")
    for aid, vspec, fspec in (reg_vf["pass_to_fail"] or []):
        print(f"    [-] ({fspec['split']:<4}) {fspec['query_id']} {aid}: {vspec['detail']}  ==>  {fspec['detail']}")
    if not reg_vf["pass_to_fail"]:
        print("    None")
    print(f"  BM25 -> Fused PASS -> FAIL ({len(reg_bf['pass_to_fail'])}):")
    for aid, bspec, fspec in (reg_bf["pass_to_fail"] or []):
        print(f"    [-] ({fspec['split']:<4}) {fspec['query_id']} {aid}: {bspec['detail']}  ==>  {fspec['detail']}")
    if not reg_bf["pass_to_fail"]:
        print("    None")
    print(f"  Chunk -> Fused PASS -> FAIL ({len(reg_cf['pass_to_fail'])}):")
    for aid, cspec, fspec in (reg_cf["pass_to_fail"] or []):
        print(f"    [-] ({fspec['split']:<4}) {fspec['query_id']} {aid}: {cspec['detail']}  ==>  {fspec['detail']}")
    if not reg_cf["pass_to_fail"]:
        print("    None")

    print("\n=== TARGET PER-QUERY RANKS (LEGACY | V2 | BM25 | CHUNK | FUSED) ===")
    targets = [
        ("q_01", "syn_31", "Staff Search/IR/RAG engineer"),
        ("q_15", "syn_11", "Canonical/alias Python Backend fit"),
        ("q_01", "syn_03", "One-line RAG demo trap"),
        ("q_01", "syn_13", "Short buzzword consultant bio"),
        ("q_01", "syn_14", "Short buzzword recruiter bio"),
        ("q_01", "syn_05", "Keyword-stuffed RAG skills trap"),
        ("q_08", "syn_05", "Keyword-stuffed Data Eng trap"),
        ("q_10", "syn_35", "Python Backend with ambiguous GPA 4.2"),
        ("q_24", "syn_07", "NLP/RAG ML eval dev in FastAPI/Docker ML query"),
        ("q_03", "syn_15", "Alias python3/postgres in canonical query"),
        ("q_15", "syn_09", "Canonical Python/PG in alias query"),
    ]
    for qid, eid, desc in targets:
        print(
            f"  {qid} {eid:<6} ({desc}):\n"
            f"    L={_rank_label(legacy_report, qid, eid)} | "
            f"V2={_rank_label(v2_report, qid, eid)} | "
            f"BM25={_rank_label(bm25_report, qid, eid)} | "
            f"Chunk={_rank_label(chunk_report, qid, eid)} | "
            f"Fused={_rank_label(fused_report, qid, eid)}"
        )
    print()


def print_report(report: Dict[str, Any]) -> None:
    mode = report.get("mode", "legacy")
    label = (
        "PHASE 5 (FUSED)"
        if mode == "fused"
        else (
            "PHASE 4 (CHUNK-ONLY)"
            if mode == "chunk"
            else ("PHASE 3 (BM25-ONLY)" if mode == "bm25" else ("PHASE 2 (V2)" if mode == "v2" else "LEGACY SEARCH BASELINE"))
        )
    )
    print(f"\n=== {label} EVALUATION ===")
    print(
        f"Pipeline: {report['pipeline']} | Labels: {report['label_status']} | "
        f"AsOf: {report['eval_as_of_date']} | "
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
    for lbl, slice_key in (("DEV", "dev"), ("TEST", "test"), ("ALL", "all")):
        slice_sum = report["summary"][slice_key]
        s = slice_sum["synthetic"]
        comb_cols = ""
        if has_combined and slice_sum["combined"] is not None:
            c = slice_sum["combined"]
            comb_cols = f" {c['mean_p_at_min5_rel']:>9.4f} {c['mean_grade0_in_top_5']:>6.2f}"
        print(
            f"{'AVG':<5} {lbl:<5} {s['mean_ndcg_at_5']:>7.4f} {s['mean_ndcg_at_10']:>8.4f} "
            f"{s['mean_mrr']:>6.4f} {s['mean_recall_at_10']:>8.4f} {s['mean_known_good_in_top_5']:>5.2f} "
            f"{s['mean_grade0_in_top_5']:>5.2f}{comb_cols}  ({s['query_count']} queries)"
        )
    print("* Rec@10 capped by Stage-1 LIMIT 10 cosine pre-filter.")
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
    parser.add_argument(
        "--mode",
        choices=("legacy", "v2", "bm25", "chunk", "fused"),
        default="legacy",
        help="Pipeline mode to evaluate.",
    )
    parser.add_argument(
        "--unknown-policy",
        choices=("include_with_penalty", "exclude"),
        default="include_with_penalty",
        help="Unknown field policy for v2/fused modes.",
    )
    parser.add_argument("--no-db", action="store_true", help="Skip combined live-DB metrics.")
    parser.add_argument("--refresh-cache", action="store_true", help="Ignore cached embeddings/LLM parses.")
    args = parser.parse_args()

    if args.mode == "legacy":
        report = evaluate_suite(include_db=not args.no_db, refresh_cache=args.refresh_cache, mode="legacy")
        print_report(report)
        print(f"Saved numeric/ID-only results to: {DEFAULT_OUTPUT_PATH}")
    elif args.mode == "v2":
        legacy_report = evaluate_suite(include_db=not args.no_db, refresh_cache=args.refresh_cache, mode="legacy")
        v2_report = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="v2",
            unknown_policy=args.unknown_policy,
        )
        print_side_by_side(legacy_report, v2_report)
        print_report(v2_report)
        print(f"Saved legacy results to: {DEFAULT_OUTPUT_PATH}")
        print(f"Saved v2 results to:     {DEFAULT_V2_OUTPUT_PATH}")
    elif args.mode == "bm25":
        legacy_report = evaluate_suite(include_db=not args.no_db, refresh_cache=args.refresh_cache, mode="legacy")
        v2_report = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="v2",
            unknown_policy=args.unknown_policy,
        )
        bm25_report = evaluate_suite(include_db=not args.no_db, refresh_cache=False, mode="bm25")
        print_three_way_comparison(legacy_report, v2_report, bm25_report)
        print_report(bm25_report)
        print(f"Saved legacy results to: {DEFAULT_OUTPUT_PATH}")
        print(f"Saved v2 results to:     {DEFAULT_V2_OUTPUT_PATH}")
        print(f"Saved bm25 results to:   {DEFAULT_BM25_OUTPUT_PATH}")
    elif args.mode == "chunk":
        legacy_report = evaluate_suite(include_db=not args.no_db, refresh_cache=args.refresh_cache, mode="legacy")
        v2_report = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="v2",
            unknown_policy=args.unknown_policy,
        )
        bm25_report = evaluate_suite(include_db=not args.no_db, refresh_cache=False, mode="bm25")
        chunk_report = evaluate_suite(include_db=not args.no_db, refresh_cache=False, mode="chunk")
        print_four_way_comparison(legacy_report, v2_report, bm25_report, chunk_report)
        print_report(chunk_report)
        print(f"Saved legacy results to: {DEFAULT_OUTPUT_PATH}")
        print(f"Saved v2 results to:     {DEFAULT_V2_OUTPUT_PATH}")
        print(f"Saved bm25 results to:   {DEFAULT_BM25_OUTPUT_PATH}")
        print(f"Saved chunk results to:  {DEFAULT_CHUNK_OUTPUT_PATH}")
    else:
        legacy_report = evaluate_suite(include_db=not args.no_db, refresh_cache=args.refresh_cache, mode="legacy")
        v2_report = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="v2",
            unknown_policy=args.unknown_policy,
        )
        bm25_report = evaluate_suite(include_db=not args.no_db, refresh_cache=False, mode="bm25")
        chunk_report = evaluate_suite(include_db=not args.no_db, refresh_cache=False, mode="chunk")

        # Ablations (a)-(e): isolating filters, boost, min-evidence cutoff, and relative cutoff
        ab_rrf_only = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="fused",
            unknown_policy=args.unknown_policy,
            fused_config=FusedConfig(
                apply_must_have_filters=False,
                nice_to_have_boost=0.0,
                min_evidence_cutoff=False,
                relative_cutoff_enabled=False,
                unknown_policy=args.unknown_policy,
                as_of_date=EVAL_AS_OF_DATE,
            ),
            save_output=False,
        )
        ab_rrf_filters = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="fused",
            unknown_policy=args.unknown_policy,
            fused_config=FusedConfig(
                apply_must_have_filters=True,
                nice_to_have_boost=0.0,
                min_evidence_cutoff=False,
                relative_cutoff_enabled=False,
                unknown_policy=args.unknown_policy,
                as_of_date=EVAL_AS_OF_DATE,
            ),
            save_output=False,
        )
        ab_rrf_boost_nocut = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="fused",
            unknown_policy=args.unknown_policy,
            fused_config=FusedConfig(
                apply_must_have_filters=True,
                min_evidence_cutoff=False,
                relative_cutoff_enabled=False,
                unknown_policy=args.unknown_policy,
                as_of_date=EVAL_AS_OF_DATE,
            ),
            save_output=False,
        )
        ab_evid_only = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="fused",
            unknown_policy=args.unknown_policy,
            fused_config=FusedConfig(
                apply_must_have_filters=True,
                min_evidence_cutoff=True,
                relative_cutoff_enabled=False,
                unknown_policy=args.unknown_policy,
                as_of_date=EVAL_AS_OF_DATE,
            ),
            save_output=False,
        )
        fused_report = evaluate_suite(
            include_db=not args.no_db,
            refresh_cache=False,
            mode="fused",
            unknown_policy=args.unknown_policy,
        )
        print_five_way_comparison(
            legacy_report,
            v2_report,
            bm25_report,
            chunk_report,
            fused_report,
            ablation_reports=[
                ("(a) BM25+Chunk RRF only", ab_rrf_only),
                ("(b) RRF + Phase2 filters", ab_rrf_filters),
                ("(c) RRF + filters + boost", ab_rrf_boost_nocut),
                ("(d) + min evidence cutoff", ab_evid_only),
                ("(e) Full Fused (+ rel cutoff)", fused_report),
            ],
        )
        print_report(fused_report)
        print(f"Saved legacy results to: {DEFAULT_OUTPUT_PATH}")
        print(f"Saved v2 results to:     {DEFAULT_V2_OUTPUT_PATH}")
        print(f"Saved bm25 results to:   {DEFAULT_BM25_OUTPUT_PATH}")
        print(f"Saved chunk results to:  {DEFAULT_CHUNK_OUTPUT_PATH}")
        print(f"Saved fused results to:  {DEFAULT_FUSED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
