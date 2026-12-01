"""Phase 4 per-section chunk retrieval, type-weighted aggregation, and upload sync helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session

from models import Resume, ResumeChunk
from schemas import ResumeResponse, SearchMatchItem
from utils.chunker import build_resume_chunks
from utils.config_search import (
    CHUNK_BATCH_SIZE,
    CHUNK_MIN_SIMILARITY,
    CHUNK_RETRIEVAL_TOP_K,
    CHUNK_SECOND_BEST_WEIGHT,
    CHUNK_TYPE_WEIGHTS,
)
from utils.embeddings import generate_document_embeddings_batch


@dataclass
class ChunkHit:
    chunk_id: Any
    resume_id: Any
    chunk_type: str
    chunk_text: str
    raw_similarity: float
    weighted_similarity: float


@dataclass
class CandidateChunkScore:
    resume_id: Any
    score: float
    best_chunk_id: Any
    best_chunk_type: str
    best_chunk_snippet: str
    best_raw_similarity: float
    qualifying_chunk_count: int
    best_chunk_title: str = ""


def extract_chunk_title(chunk_type: str, chunk_text: str) -> str:
    """Extract human-readable section title from a prefixed chunk string."""
    cleaned = " ".join((chunk_text or "").split())
    if chunk_type in ("project", "experience"):
        # Format from chunker: "Project: <name>. <desc>" or "Experience: <role at company>. <desc>"
        prefix = "Project:" if chunk_type == "project" else "Experience:"
        body = cleaned[len(prefix):].strip() if cleaned.startswith(prefix) else cleaned
        head = body.split(". ", 1)[0].strip().rstrip(".")
        return head[:90] if head else chunk_type.title()
    if chunk_type == "skills":
        return "Skills & Certifications"
    if chunk_type == "education":
        return "Education & Coursework"
    if chunk_type == "summary":
        return "Summary / Bio"
    return (chunk_type or "section").title()


def _truncate_snippet(text: str, max_len: int = 180) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def aggregate_chunk_hits(
    hits: Sequence[Tuple[Any, Any, str, str, float]],
    type_weights: Optional[Dict[str, float]] = None,
    second_best_weight: float = CHUNK_SECOND_BEST_WEIGHT,
    min_similarity: float = CHUNK_MIN_SIMILARITY,
) -> List[CandidateChunkScore]:
    """Filter chunks below min_similarity, weight by chunk_type, and aggregate max + 0.3*second."""
    weights = dict(type_weights or CHUNK_TYPE_WEIGHTS)
    grouped: Dict[Any, List[ChunkHit]] = defaultdict(list)

    for chunk_id, resume_id, chunk_type, chunk_text, raw_sim in hits:
        sim = float(raw_sim)
        if sim < min_similarity:
            continue
        w = float(weights.get(chunk_type, 0.5))
        grouped[resume_id].append(
            ChunkHit(
                chunk_id=chunk_id,
                resume_id=resume_id,
                chunk_type=chunk_type,
                chunk_text=chunk_text,
                raw_similarity=sim,
                weighted_similarity=sim * w,
            )
        )

    aggregated: List[CandidateChunkScore] = []
    for resume_id, cand_hits in grouped.items():
        cand_hits.sort(key=lambda h: (h.weighted_similarity, h.raw_similarity), reverse=True)
        best = cand_hits[0]
        second = cand_hits[1] if len(cand_hits) >= 2 else None
        score = best.weighted_similarity + (second_best_weight * second.weighted_similarity if second else 0.0)
        aggregated.append(
            CandidateChunkScore(
                resume_id=resume_id,
                score=round(score, 4),
                best_chunk_id=best.chunk_id,
                best_chunk_type=best.chunk_type,
                best_chunk_snippet=_truncate_snippet(best.chunk_text),
                best_raw_similarity=round(best.raw_similarity, 4),
                qualifying_chunk_count=len(cand_hits),
                best_chunk_title=extract_chunk_title(best.chunk_type, best.chunk_text),
            )
        )

    aggregated.sort(key=lambda c: (c.score, c.best_raw_similarity), reverse=True)
    return aggregated


def has_resume_chunk_table(db: Session) -> bool:
    """Return True if resume_chunk table exists in the active database."""
    try:
        bind = db.get_bind()
        return bool(sa_inspect(bind).has_table(ResumeChunk.__tablename__))
    except Exception:
        return False


def sync_resume_chunks_on_upsert(
    db: Session,
    resume_id: int,
    resume_data: Dict[str, Any],
    embed_batch_fn: Callable[..., List[List[float]]] = generate_document_embeddings_batch,
) -> str:
    """Create or replace resume_chunk rows on upload; falls back cleanly to status='pending'."""
    if not has_resume_chunk_table(db):
        return "skipped_unmigrated"

    chunks = build_resume_chunks(resume_data)
    db.query(ResumeChunk).filter(ResumeChunk.resume_id == resume_id).delete(synchronize_session=False)

    if not chunks:
        db.commit()
        return "empty"

    texts = [ch["chunk_text"] for ch in chunks]
    try:
        vectors = embed_batch_fn(texts, batch_size=CHUNK_BATCH_SIZE)
        if len(vectors) != len(chunks):
            raise RuntimeError("Batch embedding returned mismatched vector count.")
        for ch, vec in zip(chunks, vectors):
            db.add(
                ResumeChunk(
                    resume_id=resume_id,
                    chunk_type=ch["chunk_type"],
                    chunk_text=ch["chunk_text"],
                    embedding=vec,
                    status="completed",
                )
            )
        db.commit()
        return "completed"
    except Exception as exc:
        print(f"[WARN] Chunk embedding failed for resume_id={resume_id} ({exc}); marking chunks pending.")
        db.rollback()
        db.query(ResumeChunk).filter(ResumeChunk.resume_id == resume_id).delete(synchronize_session=False)
        for ch in chunks:
            db.add(
                ResumeChunk(
                    resume_id=resume_id,
                    chunk_type=ch["chunk_type"],
                    chunk_text=ch["chunk_text"],
                    embedding=None,
                    status="pending",
                )
            )
        db.commit()
        return "pending"


def search_chunks_pg(
    db: Session,
    query_embedding: List[float],
    chunk_limit: int = CHUNK_RETRIEVAL_TOP_K,
    min_similarity: float = CHUNK_MIN_SIMILARITY,
    eligible_resume_ids: Optional[Sequence[int]] = None,
) -> List[CandidateChunkScore]:
    """Retrieve top chunk_limit completed ResumeChunk rows by cosine distance and aggregate per candidate."""
    if eligible_resume_ids is not None and len(eligible_resume_ids) == 0:
        return []
    distance_col = ResumeChunk.embedding.cosine_distance(query_embedding).label("distance")
    query = db.query(
        ResumeChunk.id,
        ResumeChunk.resume_id,
        ResumeChunk.chunk_type,
        ResumeChunk.chunk_text,
        distance_col,
    ).filter(ResumeChunk.status == "completed", ResumeChunk.embedding.isnot(None))
    if eligible_resume_ids is not None:
        query = query.filter(ResumeChunk.resume_id.in_(list(eligible_resume_ids)))
    rows = query.order_by(distance_col).limit(chunk_limit).all()
    hits = [
        (cid, rid, ctype, ctext, max(0.0, 1.0 - float(dist)))
        for cid, rid, ctype, ctext, dist in rows
    ]
    return aggregate_chunk_hits(hits, min_similarity=min_similarity)


def chunk_result_to_match_item(
    cand: CandidateChunkScore,
    resume: Resume,
    to_response_fn: Callable[[Resume], ResumeResponse],
) -> SearchMatchItem:
    return SearchMatchItem(
        resume=to_response_fn(resume),
        match_score=round(cand.score * 100.0, 1),
        semantic_score=round(cand.best_raw_similarity * 100.0, 1),
        keyword_score=cand.qualifying_chunk_count,
        matched_skills=[],
        missing_skills=[],
        matched_criteria=[f"{cand.best_chunk_type}: {cand.best_chunk_snippet[:90]}"],
        chunk_score=cand.score,
        best_chunk_id=cand.best_chunk_id,
        best_chunk_type=cand.best_chunk_type,
        best_chunk_snippet=cand.best_chunk_snippet,
    )
