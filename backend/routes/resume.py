"""API routes for batch PDF ingestion, Neon Object Storage, pgvector search, and Neon Realtime."""

import math
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy import inspect as sa_inspect, or_
from sqlalchemy.orm import Session, load_only

from database import DB_BACKEND, SessionLocal, get_db
from models import Resume, ResumeChunk
from rate_limiter import limiter
from schemas import (
    BatchFileStatus,
    BatchUploadResponse,
    ResumeResponse,
    SearchMatchItem,
    SearchRequest,
    SearchResponse,
)
from utils.bm25_search import bm25_result_to_match_item, get_bm25_registry, invalidate_bm25_index
from utils.chunk_search import (
    chunk_result_to_match_item,
    has_resume_chunk_table,
    search_chunks_pg,
    sync_resume_chunks_on_upsert,
)
from utils.config_search import (
    CHUNK_MIN_SIMILARITY,
    FUSED_CHUNK_TOP_N,
    get_search_mode,
    get_unknown_field_policy,
)
from utils.embeddings import generate_document_embedding, generate_query_embedding
from utils.fused_search import FusedConfig, run_fused_search
from utils.gemini_finder import extract_prompt_info
from utils.gemini_parser import extract_resume_from_pdf_bytes
from utils.normalizer import compute_phase2_fields, decompose_query_v2
from utils.parser_helpers import flatten_to_tokens, parse_gpa
from utils.realtime import is_realtime_configured, seal_live_query
from utils.search_v2 import evaluate_must_have_filters, score_candidate_v2
from utils.storage import (
    delete_pdf_from_storage,
    get_bucket_name,
    get_presigned_pdf_url,
    is_storage_configured,
    upload_pdf_to_storage,
)

router = APIRouter()

MAX_BATCH_FILES = 10
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB

# Read-only deterministic query for Neon Realtime (excludes 768-dim embedding to minimize egress)
LIVE_RESUMES_SQL = (
    "SELECT id, name, email, phone_number, skills, work_experience, education, "
    "certifications, projects, gpa, model_type, status, error_message, file_name, "
    "storage_key, created_at FROM resume ORDER BY id DESC LIMIT 100"
)

_BATCH_LOCK = threading.Lock()
_BATCH_JOBS: Dict[str, List[Dict[str, Any]]] = {}

_LEGACY_RESUME_COLS = (
    Resume.id,
    Resume.name,
    Resume.email,
    Resume.phone_number,
    Resume.skills,
    Resume.work_experience,
    Resume.education,
    Resume.certifications,
    Resume.projects,
    Resume.gpa,
    Resume.model_type,
    Resume.status,
    Resume.error_message,
    Resume.file_name,
    Resume.storage_key,
    Resume.embedding,
    Resume.created_at,
)


def _has_phase2_columns(db: Session) -> bool:
    """Detect whether additive Phase 2 columns exist in the active DB schema."""
    try:
        bind = db.get_bind()
        cols = {col["name"] for col in sa_inspect(bind).get_columns(Resume.__tablename__)}
        return {"years_of_experience", "gpa_normalized", "gpa_scale", "canonical_skills"}.issubset(cols)
    except Exception:
        return False


def _resume_query(db: Session):
    """Build a Resume query that never fails if additive Phase 2 columns aren't migrated yet."""
    if _has_phase2_columns(db):
        return db.query(Resume)
    return db.query(Resume).options(load_only(*_LEGACY_RESUME_COLS))


def _format_item(item: Any) -> str:
    if isinstance(item, dict):
        parts = [f"{k}: {v}" for k, v in item.items() if v not in (None, "", [], {})]
        return " | ".join(parts)
    if isinstance(item, list):
        return ", ".join(str(x) for x in item if x)
    return str(item or "")


def prepare_resume_text(data: dict) -> str:
    """Flatten structured resume fields into rich text for Gemini document embedding."""
    skills = data.get("skills") or {}
    if isinstance(skills, dict):
        skill_parts = []
        for cat, items in skills.items():
            if isinstance(items, list):
                skill_parts.append(f"{cat}: {', '.join(str(x) for x in items)}")
            elif items:
                skill_parts.append(f"{cat}: {items}")
        skills_str = "; ".join(skill_parts)
    elif isinstance(skills, list):
        skills_str = ", ".join(str(x) for x in skills)
    else:
        skills_str = str(skills)

    work_exp_str = "\n  ".join(_format_item(x) for x in (data.get("work_experience") or []))
    edu_str = "\n  ".join(_format_item(x) for x in (data.get("education") or []))
    cert_str = ", ".join(_format_item(x) for x in (data.get("certifications") or []))
    proj_str = "\n  ".join(_format_item(x) for x in (data.get("projects") or []))

    return "\n".join([
        f"Name: {data.get('name', '')}",
        f"Email: {data.get('email', '')}",
        f"Phone: {data.get('phone_number', '')}",
        f"Skills: {skills_str}",
        f"Work Experience:\n  {work_exp_str}",
        f"Education:\n  {edu_str}",
        f"Certifications: {cert_str}",
        f"Projects:\n  {proj_str}",
        f"GPA: {data.get('gpa', '')}",
    ]).strip()


def _to_resume_response(resume: Resume) -> ResumeResponse:
    state = sa_inspect(resume, raiseerr=False)
    if state is not None and state.unloaded:
        data = {
            "id": resume.id,
            "name": resume.name,
            "email": resume.email,
            "phone_number": resume.phone_number,
            "skills": resume.skills,
            "work_experience": resume.work_experience,
            "education": resume.education,
            "certifications": resume.certifications,
            "projects": resume.projects,
            "gpa": resume.gpa,
            "years_of_experience": None if "years_of_experience" in state.unloaded else resume.years_of_experience,
            "gpa_normalized": None if "gpa_normalized" in state.unloaded else resume.gpa_normalized,
            "gpa_scale": None if "gpa_scale" in state.unloaded else resume.gpa_scale,
            "canonical_skills": [] if "canonical_skills" in state.unloaded else (resume.canonical_skills or []),
            "model_type": resume.model_type,
            "status": resume.status,
            "error_message": resume.error_message,
            "file_name": resume.file_name,
            "storage_key": resume.storage_key,
            "created_at": resume.created_at,
        }
        resp = ResumeResponse(**data)
    else:
        resp = ResumeResponse.model_validate(resume)

    if resume.storage_key and is_storage_configured():
        try:
            resp.pdf_url = get_presigned_pdf_url(resume.storage_key)
        except Exception as exc:
            print(f"[WARN] Could not presign URL for {resume.storage_key}: {exc}")
    return resp


def _update_batch_item(batch_id: str, index: int, **updates: Any) -> None:
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(batch_id)
        if job and 0 <= index < len(job):
            job[index].update(updates)


def _with_rate_limit_backoff(fn, *args, max_retries: int = 3, **kwargs):
    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "resource_exhausted" in msg or "quota" in msg
            if is_rate_limit and attempt < max_retries:
                print(f"[WARN] Gemini rate limit hit; retrying in {delay:.0f}s...")
                time.sleep(delay)
                delay *= 2
                continue
            raise


def upsert_resume_with_embedding(
    db: Session,
    extracted: Dict[str, Any],
    embedding: List[float],
    storage_key: Optional[str] = None,
) -> Resume:
    """Atomically upsert structured resume, Object Storage key, Phase 2 fields, and 768-dim embedding."""
    parsed_email = extracted.get("email")
    phase2 = compute_phase2_fields(extracted)
    has_p2 = _has_phase2_columns(db)
    existing: Optional[Resume] = None
    if parsed_email:
        existing = _resume_query(db).filter(Resume.email == parsed_email).first()

    if existing:
        old_key = existing.storage_key
        existing.name = extracted.get("name") or existing.name
        existing.phone_number = extracted.get("phone_number")
        existing.skills = extracted.get("skills") or {}
        existing.work_experience = extracted.get("work_experience") or []
        existing.education = extracted.get("education") or []
        existing.certifications = extracted.get("certifications") or []
        existing.projects = extracted.get("projects") or []
        existing.gpa = extracted.get("gpa") or "0"
        if has_p2:
            existing.years_of_experience = phase2["years_of_experience"]
            existing.gpa_normalized = phase2["gpa_normalized"]
            existing.gpa_scale = phase2["gpa_scale"]
            existing.canonical_skills = phase2["canonical_skills"]
        existing.model_type = extracted.get("model_type", "gemini")
        existing.status = "completed"
        existing.error_message = None
        existing.file_name = extracted.get("file_name") or existing.file_name
        if storage_key:
            existing.storage_key = storage_key
        existing.embedding = embedding
        db.commit()
        db.refresh(existing)
        invalidate_bm25_index()
        sync_resume_chunks_on_upsert(db, existing.id, extracted)
        if storage_key and old_key and old_key != storage_key:
            delete_pdf_from_storage(old_key)
        return existing

    create_kwargs: Dict[str, Any] = dict(
        name=extracted.get("name") or "Unknown Candidate",
        email=parsed_email,
        phone_number=extracted.get("phone_number"),
        skills=extracted.get("skills") or {},
        work_experience=extracted.get("work_experience") or [],
        education=extracted.get("education") or [],
        certifications=extracted.get("certifications") or [],
        projects=extracted.get("projects") or [],
        gpa=extracted.get("gpa") or "0",
        model_type=extracted.get("model_type", "gemini"),
        status="completed",
        error_message=None,
        file_name=extracted.get("file_name"),
        storage_key=storage_key,
        embedding=embedding,
    )
    if has_p2:
        create_kwargs.update(phase2)
    resume_obj = Resume(**create_kwargs)
    db.add(resume_obj)
    db.commit()
    db.refresh(resume_obj)
    invalidate_bm25_index()
    sync_resume_chunks_on_upsert(db, resume_obj.id, extracted)
    return resume_obj


def _process_batch_background(batch_id: str, file_payloads: List[Tuple[str, bytes]]) -> None:
    """Process an uploaded PDF batch sequentially: Gemini parse -> S3 upload -> atomic Postgres upsert."""
    for idx, (file_name, pdf_bytes) in enumerate(file_payloads):
        _update_batch_item(batch_id, idx, status="processing")
        db = SessionLocal()
        uploaded_key: Optional[str] = None
        try:
            extracted = _with_rate_limit_backoff(
                extract_resume_from_pdf_bytes,
                pdf_bytes,
                file_name=file_name,
            )
            doc_text = prepare_resume_text(extracted)
            embedding = _with_rate_limit_backoff(generate_document_embedding, doc_text)
            if is_storage_configured():
                uploaded_key = upload_pdf_to_storage(pdf_bytes, file_name)

            saved = upsert_resume_with_embedding(db, extracted, embedding, storage_key=uploaded_key)

            _update_batch_item(
                batch_id,
                idx,
                status="completed",
                resume_id=saved.id,
                candidate_name=saved.name,
                error=None,
            )
            print(f"[INFO] Batch {batch_id}: indexed '{file_name}' as ID {saved.id} ({saved.name}).")
        except Exception as exc:
            db.rollback()
            if uploaded_key:
                delete_pdf_from_storage(uploaded_key)
            _update_batch_item(
                batch_id,
                idx,
                status="failed",
                error=str(exc),
            )
            print(f"[ERROR] Batch {batch_id}: failed '{file_name}': {exc}")
        finally:
            db.close()


@router.get("/config/status")
def get_system_status(db: Session = Depends(get_db)):
    """Return active backend stack status and candidate counts without exposing secrets."""
    total_resumes = db.query(Resume).count()
    completed_resumes = db.query(Resume).filter(Resume.status == "completed").count()
    with _BATCH_LOCK:
        active_queue = sum(
            1
            for items in _BATCH_JOBS.values()
            for item in items
            if item["status"] in ("queued", "processing")
        )

    realtime_url = os.getenv("NEON_REALTIME_URL", "").strip()
    return {
        "database": DB_BACKEND,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "vector_backend": "pgvector" if DB_BACKEND == "postgresql" else "sqlite_local",
        "storage_configured": is_storage_configured(),
        "storage_bucket": get_bucket_name() if is_storage_configured() else None,
        "realtime_configured": is_realtime_configured(),
        "realtime_url": realtime_url if is_realtime_configured() else None,
        "total_resumes": total_resumes,
        "completed_resumes": completed_resumes,
        "processing_resumes": active_queue,
    }


@router.post("/resumes/live")
def seal_resumes_live_query():
    """Seal the read-only candidate repository query for Neon Realtime subscription."""
    if not is_realtime_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neon Realtime is not configured.",
        )
    debug_mode = os.getenv("DEBUG", "False").lower() in ("true", "1", "t")
    sealed = seal_live_query(LIVE_RESUMES_SQL, debug_mode=debug_mode)
    return {
        "realtimeUrl": os.getenv("NEON_REALTIME_URL", "").strip(),
        "sealedQuery": sealed,
    }


@router.get("/resumes/", response_model=List[ResumeResponse])
def list_resumes(db: Session = Depends(get_db)):
    """List all parsed resumes ordered by newest first."""
    rows = _resume_query(db).order_by(Resume.id.desc()).all()
    return [_to_resume_response(row) for row in rows]


def get_resume_by_id(db: Session, resume_id: int) -> Optional[Resume]:
    """Fetch a single resume record from the database by ID."""
    return _resume_query(db).filter(Resume.id == resume_id).first()


@router.get("/resume/{resume_id}", response_model=ResumeResponse)
def get_resume(resume_id: int, db: Session = Depends(get_db)):
    """Retrieve a parsed resume by ID with a presigned Neon Object Storage PDF URL if stored."""
    resume = get_resume_by_id(db, resume_id)
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume not found",
        )
    return _to_resume_response(resume)


@router.delete("/resume/{resume_id}")
def delete_resume(resume_id: int, db: Session = Depends(get_db)):
    """Delete a resume record from PostgreSQL and its PDF object from Neon Object Storage."""
    resume = get_resume_by_id(db, resume_id)
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume not found",
        )
    storage_key = resume.storage_key
    if has_resume_chunk_table(db):
        db.query(ResumeChunk).filter(ResumeChunk.resume_id == resume_id).delete(synchronize_session=False)
    db.delete(resume)
    db.commit()
    invalidate_bm25_index()
    if storage_key:
        delete_pdf_from_storage(storage_key)
    return {"status": "deleted", "id": resume_id}


@router.post("/resume/", response_model=BatchUploadResponse)
@limiter.limit("10/minute")
async def upload_resumes(
    request: Request,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    """Accept up to 10 PDF resumes (max 5 MB each) and process them asynchronously in memory."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file is required.",
        )
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum {MAX_BATCH_FILES} files allowed per batch upload.",
        )

    file_payloads: List[Tuple[str, bytes]] = []
    initial_statuses: List[Dict[str, Any]] = []

    for uploaded in files:
        file_name = os.path.basename(uploaded.filename or "resume.pdf")
        content_type = (uploaded.content_type or "").lower()
        if not file_name.lower().endswith(".pdf") and content_type != "application/pdf":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file '{file_name}'. Only PDF files are supported.",
            )

        raw_bytes = await uploaded.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{file_name}' is empty.",
            )
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File '{file_name}' exceeds the 5 MB limit.",
            )

        file_payloads.append((file_name, raw_bytes))
        initial_statuses.append({
            "file_name": file_name,
            "status": "queued",
            "resume_id": None,
            "candidate_name": None,
            "error": None,
        })

    batch_id = uuid.uuid4().hex
    with _BATCH_LOCK:
        _BATCH_JOBS[batch_id] = initial_statuses

    background_tasks.add_task(_process_batch_background, batch_id, file_payloads)

    return BatchUploadResponse(
        batch_id=batch_id,
        files=[BatchFileStatus(**item) for item in initial_statuses],
    )


@router.get("/resume/batch/{batch_id}", response_model=BatchUploadResponse)
def get_batch_status(batch_id: str):
    """Return live per-file processing status for a batch upload."""
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(batch_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Batch ID not found.",
            )
        snapshot = [BatchFileStatus(**item) for item in job]

    return BatchUploadResponse(batch_id=batch_id, files=snapshot)


def _cosine_distance_py(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return 1.0 - sim


def _score_candidate(
    resume: Resume,
    extracted_prompt_info: Dict[str, Any],
    semantic_similarity: float,
    prompt_text: str,
) -> SearchMatchItem:
    """Compute hybrid semantic + structured criteria match score with matched/missing skills."""
    candidate_fields = {
        "skills": flatten_to_tokens(resume.skills),
        "work_experience": flatten_to_tokens(resume.work_experience),
        "education": flatten_to_tokens(resume.education),
        "certifications": flatten_to_tokens(resume.certifications),
        "projects": flatten_to_tokens(resume.projects),
    }
    all_candidate_tokens: Set[str] = set()
    for token_set in candidate_fields.values():
        all_candidate_tokens.update(token_set)

    matched_skills: List[str] = []
    missing_skills: List[str] = []
    matched_criteria: List[str] = []
    keyword_hits = 0
    total_criteria = 0

    for req_skill in extracted_prompt_info.get("skills") or []:
        req_clean = str(req_skill).strip()
        if not req_clean:
            continue
        total_criteria += 1
        if req_clean.lower() in all_candidate_tokens:
            keyword_hits += 1
            matched_skills.append(req_clean)
            matched_criteria.append(req_clean)
        else:
            missing_skills.append(req_clean)

    for field_name in ("work_experience", "education", "certifications", "projects"):
        for req in extracted_prompt_info.get(field_name) or []:
            req_clean = str(req).strip()
            if not req_clean:
                continue
            total_criteria += 1
            if req_clean.lower() in all_candidate_tokens:
                keyword_hits += 1
                if req_clean not in matched_criteria:
                    matched_criteria.append(req_clean)

    prompt_words = {
        w for w in re.findall(r"[a-z0-9+#.]{2,}", prompt_text.lower())
        if w not in {"with", "and", "for", "the", "looking", "candidate", "developer", "engineer", "years"}
    }
    direct_overlap = prompt_words & all_candidate_tokens
    for word in sorted(direct_overlap):
        if word not in {c.lower() for c in matched_criteria}:
            matched_criteria.append(word)

    req_gpa = parse_gpa(extracted_prompt_info.get("gpa"))
    cand_gpa = parse_gpa(resume.gpa)
    if req_gpa is not None:
        total_criteria += 1
        if cand_gpa is not None and cand_gpa >= req_gpa:
            keyword_hits += 1
            matched_criteria.append(f"GPA {cand_gpa} >= {req_gpa}")

    semantic_clamped = max(0.0, min(semantic_similarity, 1.0))
    if total_criteria > 0:
        criteria_ratio = keyword_hits / total_criteria
        blended = round((0.50 * semantic_clamped + 0.50 * criteria_ratio) * 100, 1)
    else:
        blended = round(semantic_clamped * 100, 1)

    return SearchMatchItem(
        resume=_to_resume_response(resume),
        match_score=blended,
        semantic_score=round(semantic_clamped * 100, 1),
        keyword_score=keyword_hits + len(direct_overlap),
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        matched_criteria=matched_criteria[:12],
    )


@router.post("/search-resume/", response_model=SearchResponse)
@limiter.limit("20/minute")
async def process_resume_search_rag(
    request: Request,
    payload: SearchRequest,
    db: Session = Depends(get_db),
):
    """Search candidates using legacy or Phase 2 (v2) pipeline depending on SEARCH_MODE."""
    search_mode = get_search_mode()
    unknown_policy = get_unknown_field_policy()
    total_completed = db.query(Resume.id).filter(Resume.status == "completed").count()
    if total_completed == 0:
        return SearchResponse(
            query=payload.user_prompt,
            search_mode=search_mode,
            extracted_criteria={},
            total_candidates=0,
            results=[],
            message="No resumes indexed yet. Upload PDF resumes or seed demo candidates first.",
        )

    query_embedding = _with_rate_limit_backoff(generate_query_embedding, payload.user_prompt)
    extracted_prompt_info = extract_prompt_info(payload.user_prompt)

    if search_mode == "legacy":
        candidate_pairs: List[Tuple[Resume, float]] = []
        if DB_BACKEND == "postgresql":
            distance_col = Resume.embedding.cosine_distance(query_embedding).label("distance")
            rows = (
                _resume_query(db)
                .add_columns(distance_col)
                .filter(Resume.status == "completed", Resume.embedding.isnot(None))
                .order_by(distance_col)
                .limit(10)
                .all()
            )
            candidate_pairs = [(res, max(0.0, 1.0 - float(dist))) for res, dist in rows]
        else:
            rows = (
                _resume_query(db)
                .filter(Resume.status == "completed", Resume.embedding.isnot(None))
                .all()
            )
            scored_py = [
                (res, max(0.0, 1.0 - _cosine_distance_py(list(res.embedding), query_embedding)))
                for res in rows
            ]
            scored_py.sort(key=lambda pair: pair[1], reverse=True)
            candidate_pairs = scored_py[:10]

        ranked = [
            _score_candidate(
                resume=res,
                extracted_prompt_info=extracted_prompt_info,
                semantic_similarity=sim,
                prompt_text=payload.user_prompt,
            )
            for res, sim in candidate_pairs
        ]
        ranked.sort(
            key=lambda item: (item.match_score, item.semantic_score, item.keyword_score),
            reverse=True,
        )
        top_results = ranked[: min(payload.top_k, 5)]
        return SearchResponse(
            query=payload.user_prompt,
            search_mode="legacy",
            extracted_criteria=extracted_prompt_info,
            total_candidates=total_completed,
            results=top_results,
            message=None if top_results else "No matching candidates with embeddings found.",
        )

    if search_mode == "bm25":
        if DB_BACKEND != "postgresql":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="BM25 / v2 mode requires PostgreSQL; SQLite stays on SEARCH_MODE=legacy.",
            )
        bm25_idx = get_bm25_registry().get_index(db, _resume_query)
        scored_bm25 = bm25_idx.search(
            payload.user_prompt,
            extracted_prompt_info=extracted_prompt_info,
            top_k=min(payload.top_k, 10),
        )
        top_results = [
            bm25_result_to_match_item(item, _to_resume_response)
            for item in scored_bm25[: min(payload.top_k, 5)]
        ]
        return SearchResponse(
            query=payload.user_prompt,
            search_mode="bm25",
            extracted_criteria=extracted_prompt_info,
            total_candidates=total_completed,
            results=top_results,
            message=None if top_results else "No matching candidates found via BM25.",
        )

    if search_mode == "chunk":
        if DB_BACKEND != "postgresql":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chunk search mode requires PostgreSQL; SQLite stays on SEARCH_MODE=legacy.",
            )
        chunk_cands = search_chunks_pg(db, query_embedding)
        top_cands = chunk_cands[: min(payload.top_k, 5)]
        res_by_id = {
            r.id: r
            for r in _resume_query(db).filter(Resume.id.in_([c.resume_id for c in top_cands])).all()
        } if top_cands else {}
        top_results = [
            chunk_result_to_match_item(cand, res_by_id[cand.resume_id], _to_resume_response)
            for cand in top_cands
            if cand.resume_id in res_by_id
        ]
        return SearchResponse(
            query=payload.user_prompt,
            search_mode="chunk",
            extracted_criteria=extracted_prompt_info,
            total_candidates=total_completed,
            results=top_results,
            message=None if top_results else "No matching candidate chunks found above similarity threshold.",
        )

    if search_mode == "fused":
        if DB_BACKEND != "postgresql":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Fused search mode requires PostgreSQL; SQLite stays on SEARCH_MODE=legacy.",
            )
        query_classification = decompose_query_v2(payload.user_prompt, extracted_prompt_info)
        query_classification["unknown_field_policy"] = unknown_policy

        bm25_idx = get_bm25_registry().get_index(db, _resume_query)
        all_resumes = [doc.resume for doc in bm25_idx.docs]
        eligible_ids = [
            res.id for res in all_resumes
            if evaluate_must_have_filters(res, query_classification, unknown_policy=unknown_policy)[0]
        ]
        chunk_cands = search_chunks_pg(
            db,
            query_embedding,
            chunk_limit=max(FUSED_CHUNK_TOP_N * 6, 300),
            min_similarity=CHUNK_MIN_SIMILARITY,
            eligible_resume_ids=eligible_ids,
        )
        fused_out = run_fused_search(
            resumes=all_resumes,
            prompt_text=payload.user_prompt,
            extracted_prompt_info=extracted_prompt_info,
            bm25_index=bm25_idx,
            chunk_candidates=chunk_cands,
            to_response_fn=_to_resume_response,
            top_k=payload.top_k,
            config=FusedConfig(unknown_policy=unknown_policy),
            query_classification=query_classification,
        )
        top_results = fused_out["results"]
        results_note = (
            "Showing only candidates with relevant evidence"
            if 0 < len(top_results) < payload.top_k
            else None
        )
        return SearchResponse(
            query=payload.user_prompt,
            search_mode="fused",
            extracted_criteria=extracted_prompt_info,
            query_classification=fused_out["query_classification"],
            excluded_candidates=fused_out["excluded_candidates"],
            total_candidates=total_completed,
            requested_top_k=payload.top_k,
            is_relative_scoring=True,
            results_note=results_note,
            results=top_results,
            message=None if top_results else "No matching candidates met required criteria and evidence threshold.",
        )

    # Phase 2 v2 path: query classification + structured filters BEFORE top-10 cap + evidenced scoring
    if DB_BACKEND != "postgresql":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="v2 search mode requires PostgreSQL; SQLite stays on SEARCH_MODE=legacy.",
        )
    query_classification = decompose_query_v2(payload.user_prompt, extracted_prompt_info)
    query_classification["unknown_field_policy"] = unknown_policy

    all_pairs: List[Tuple[Resume, float]] = []
    if DB_BACKEND == "postgresql":
        distance_col = Resume.embedding.cosine_distance(query_embedding).label("distance")
        rows = (
            _resume_query(db)
            .add_columns(distance_col)
            .filter(Resume.status == "completed", Resume.embedding.isnot(None))
            .order_by(distance_col)
            .all()
        )
        all_pairs = [(res, max(0.0, 1.0 - float(dist))) for res, dist in rows]
    else:
        rows = (
            _resume_query(db)
            .filter(Resume.status == "completed", Resume.embedding.isnot(None))
            .all()
        )
        all_pairs = [
            (res, max(0.0, 1.0 - _cosine_distance_py(list(res.embedding), query_embedding)))
            for res in rows
        ]
        all_pairs.sort(key=lambda pair: pair[1], reverse=True)

    eligible_scored: List[SearchMatchItem] = []
    excluded_candidates: List[Dict[str, Any]] = []
    for res, sim in all_pairs:
        match_item, excl = score_candidate_v2(
            resume=res,
            extracted_prompt_info=extracted_prompt_info,
            semantic_similarity=sim,
            prompt_text=payload.user_prompt,
            to_response_fn=_to_resume_response,
            query_classification=query_classification,
            unknown_policy=unknown_policy,
        )
        if excl is not None:
            excluded_candidates.append(excl)
        elif match_item is not None and len(eligible_scored) < 10:
            eligible_scored.append(match_item)

    eligible_scored.sort(
        key=lambda item: (item.match_score, item.semantic_score, item.keyword_score),
        reverse=True,
    )

    top_results = eligible_scored[: min(payload.top_k, 5)]
    return SearchResponse(
        query=payload.user_prompt,
        search_mode="v2",
        extracted_criteria=extracted_prompt_info,
        query_classification=query_classification,
        excluded_candidates=excluded_candidates,
        total_candidates=total_completed,
        results=top_results,
        message=None if top_results else "No matching candidates satisfy the required criteria.",
    )
