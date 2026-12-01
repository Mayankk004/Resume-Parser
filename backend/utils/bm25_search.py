"""Phase 3 field-weighted BM25 search using rank_bm25 across all candidates."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rank_bm25 import BM25Okapi
from sqlalchemy import func
from sqlalchemy.orm import Session

from models import Resume
from schemas import ResumeResponse, SearchMatchItem
from utils.config_search import (
    BM25_CORROBORATED_SKILL_BONUS,
    BM25_FIELD_WEIGHTS,
    BM25_OKAPI_B,
    BM25_OKAPI_K1,
    BM25_SKILLS_ONLY_MULTIPLIER,
)
from utils.normalizer import _COURSEWORK_TAG_RE, decompose_query_v2, normalize_skill_token
from utils.tokenizer import tokenize_tech_text

BM25_FIELDS: Tuple[str, ...] = ("projects", "experience", "titles", "skills", "education", "summary")
logger = logging.getLogger(__name__)


def is_thin_summary_bio(resume: Resume) -> bool:
    """Detect minimal one-line bio/summary resumes that lack projects, education, and certs."""
    has_projects = bool(resume.projects)
    has_education = bool(resume.education)
    has_certs = bool(resume.certifications)
    work = resume.work_experience or []
    if has_projects or has_education or has_certs or len(work) > 1:
        return False
    if not work:
        logger.info("Thin summary bio detected (no projects/education/certs/work): resume_id=%s", getattr(resume, "id", None))
        return True
    first = work[0]
    desc = ""
    if isinstance(first, dict):
        desc = str(
            first.get("description")
            or first.get("Description")
            or first.get("details")
            or first.get("Details")
            or ""
        )
    else:
        desc = str(first)
    is_thin = len(desc.split()) <= 25
    if is_thin:
        logger.info(
            "Thin summary bio detected (single short work entry <=25 words): resume_id=%s words=%d",
            getattr(resume, "id", None),
            len(desc.split()),
        )
    return is_thin


def extract_resume_fields_for_bm25(resume: Resume) -> Dict[str, str]:
    """Extract separate raw text strings per resume field for field-weighted BM25."""
    titles_parts: List[str] = []
    exp_parts: List[str] = []
    summary_parts: List[str] = []
    thin_bio = is_thin_summary_bio(resume)

    for entry in resume.work_experience or []:
        if isinstance(entry, dict):
            role = (
                entry.get("position")
                or entry.get("Position")
                or entry.get("title")
                or entry.get("Title")
                or entry.get("role")
                or entry.get("Role")
            )
            company = entry.get("company") or entry.get("Company")
            desc = (
                entry.get("description")
                or entry.get("Description")
                or entry.get("details")
                or entry.get("Details")
            )
            if thin_bio:
                summary_parts.extend(str(p) for p in (role, company, desc) if p)
            else:
                if role:
                    titles_parts.append(str(role))
                if company:
                    exp_parts.append(str(company))
                if desc:
                    exp_parts.append(str(desc))
        elif entry:
            (summary_parts if thin_bio else exp_parts).append(str(entry))

    proj_parts: List[str] = []
    for proj in resume.projects or []:
        if isinstance(proj, dict):
            name = proj.get("name") or proj.get("Name")
            desc = proj.get("description") or proj.get("Description")
            if name:
                proj_parts.append(str(name))
            if desc:
                proj_parts.append(str(desc))
        elif proj:
            proj_parts.append(str(proj))

    skills_parts: List[str] = []
    coursework_parts: List[str] = []
    raw_skills = resume.skills

    def _route_skill_val(val: Any, is_coursework_cat: bool) -> None:
        text = str(val or "").strip()
        if not text:
            return
        if is_coursework_cat or _COURSEWORK_TAG_RE.search(text):
            coursework_parts.append(text)
        else:
            skills_parts.append(text)

    if isinstance(raw_skills, dict):
        for cat, items in raw_skills.items():
            cw_cat = "coursework" in str(cat).lower()
            if isinstance(items, list):
                for x in items:
                    if x:
                        _route_skill_val(x, cw_cat)
            elif items:
                _route_skill_val(items, cw_cat)
    elif isinstance(raw_skills, list):
        for x in raw_skills:
            if x:
                _route_skill_val(x, False)
    elif raw_skills:
        _route_skill_val(raw_skills, False)

    for cert in resume.certifications or []:
        if isinstance(cert, dict):
            skills_parts.extend(str(v) for v in cert.values() if v)
        elif cert:
            skills_parts.append(str(cert))

    edu_parts: List[str] = list(coursework_parts)
    for edu in resume.education or []:
        if isinstance(edu, dict):
            for k in ("degree", "Degree", "institution", "Institution"):
                if edu.get(k):
                    edu_parts.append(str(edu[k]))
        elif edu:
            edu_parts.append(str(edu))

    return {
        "titles": " ".join(titles_parts),
        "projects": " ".join(proj_parts),
        "experience": " ".join(exp_parts),
        "skills": ", ".join(skills_parts),
        "education": " ".join(edu_parts),
        "summary": " ".join(summary_parts),
    }


@dataclass
class BM25CandidateDoc:
    doc_id: Any
    resume: Resume
    field_tokens: Dict[str, List[str]]
    field_token_sets: Dict[str, Set[str]]


@dataclass
class BM25CandidateScore:
    doc_id: Any
    resume: Resume
    score: float
    raw_field_scores: Dict[str, float]
    matched_terms_by_field: Dict[str, List[str]]
    matched_terms: List[str]
    skills_list_only_evidence: bool
    corroborated_terms: List[str]


def _format_display_term(tok: str) -> str:
    return tok.replace("_", " ")


class FieldWeightedBM25Index:
    """In-memory per-field BM25Okapi index over ALL resumes in a corpus."""

    def __init__(
        self,
        resumes_with_ids: Sequence[Tuple[Any, Resume]],
        field_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.field_weights = dict(field_weights or BM25_FIELD_WEIGHTS)
        self.docs: List[BM25CandidateDoc] = []
        self._field_indexes: Dict[str, Optional[BM25Okapi]] = {}

        field_corpora: Dict[str, List[List[str]]] = {f: [] for f in BM25_FIELDS}

        for doc_id, resume in resumes_with_ids:
            fields_text = extract_resume_fields_for_bm25(resume)
            ftokens = {
                f: tokenize_tech_text(fields_text[f], include_phrases=True, is_query=False)
                for f in BM25_FIELDS
            }
            ftoken_sets = {f: set(ftokens[f]) for f in BM25_FIELDS}
            self.docs.append(
                BM25CandidateDoc(
                    doc_id=doc_id,
                    resume=resume,
                    field_tokens=ftokens,
                    field_token_sets=ftoken_sets,
                )
            )
            for f in BM25_FIELDS:
                field_corpora[f].append(ftokens[f])

        for f in BM25_FIELDS:
            corpus = field_corpora[f]
            if corpus and any(len(doc) > 0 for doc in corpus):
                self._field_indexes[f] = BM25Okapi(
                    corpus,
                    k1=BM25_OKAPI_K1,
                    b=BM25_OKAPI_B,
                )
            else:
                self._field_indexes[f] = None

    def build_query_tokens(
        self,
        query: str,
        extracted_prompt_info: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        tokens = tokenize_tech_text(query, include_phrases=True, is_query=True)
        if extracted_prompt_info:
            q_class = decompose_query_v2(query, extracted_prompt_info)
            existing = set(tokens)
            for skill in q_class.get("all_canonical_skills") or []:
                norm = normalize_skill_token(skill).replace(" ", "_")
                if norm and norm not in existing:
                    tokens.append(norm)
                    existing.add(norm)
        return tokens

    def search(
        self,
        query: str,
        extracted_prompt_info: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> List[BM25CandidateScore]:
        """Score ALL indexed candidates via field-weighted BM25 + corroboration/skills-only rules."""
        if not self.docs:
            return []

        q_tokens = self.build_query_tokens(query, extracted_prompt_info=extracted_prompt_info)
        q_token_set = set(q_tokens)

        field_scores_by_field: Dict[str, List[float]] = {}
        for f in BM25_FIELDS:
            bm25 = self._field_indexes[f]
            if bm25 is None or not q_tokens:
                field_scores_by_field[f] = [0.0] * len(self.docs)
            else:
                # BM25Okapi can produce slightly negative IDF on small corpora when df > N/2; clamp >= 0
                raw = [max(0.0, float(s)) for s in bm25.get_scores(q_tokens)]
                field_scores_by_field[f] = raw

        results: List[BM25CandidateScore] = []
        for idx, doc in enumerate(self.docs):
            matched_by_field: Dict[str, List[str]] = {}
            raw_scores: Dict[str, float] = {}
            weighted_sum = 0.0

            for f in BM25_FIELDS:
                hits = sorted(q_token_set & doc.field_token_sets[f])
                matched_by_field[f] = [_format_display_term(t) for t in hits]
                raw_val = field_scores_by_field[f][idx]
                # Even if IDF clamped to 0 on a >50%-DF token, keep minimal recall signal when matched
                if hits and raw_val == 0.0:
                    raw_val = 0.15 * len(hits)
                raw_scores[f] = round(raw_val, 4)
                weighted_sum += self.field_weights.get(f, 1.0) * raw_val

            proj_exp_hits = (q_token_set & (doc.field_token_sets["projects"] | doc.field_token_sets["experience"]))
            evid_all_hits = proj_exp_hits | (q_token_set & doc.field_token_sets["titles"])
            skills_hits = q_token_set & doc.field_token_sets["skills"]
            edu_hits = q_token_set & doc.field_token_sets["education"]
            summary_hits = q_token_set & doc.field_token_sets["summary"]

            corroborated = sorted(skills_hits & proj_exp_hits)
            any_hit = bool(evid_all_hits or skills_hits or edu_hits or summary_hits)
            skills_list_only_evidence = bool((skills_hits or edu_hits or summary_hits) and not evid_all_hits)

            final_score = weighted_sum
            if corroborated:
                final_score += BM25_CORROBORATED_SKILL_BONUS * len(corroborated)
            if skills_list_only_evidence:
                final_score *= BM25_SKILLS_ONLY_MULTIPLIER
            if not any_hit:
                final_score = 0.0

            flat_matched = sorted(
                {term for terms in matched_by_field.values() for term in terms}
            )
            results.append(
                BM25CandidateScore(
                    doc_id=doc.doc_id,
                    resume=doc.resume,
                    score=round(final_score, 4),
                    raw_field_scores=raw_scores,
                    matched_terms_by_field={k: v for k, v in matched_by_field.items() if v},
                    matched_terms=flat_matched,
                    skills_list_only_evidence=skills_list_only_evidence,
                    corroborated_terms=[_format_display_term(t) for t in corroborated],
                )
            )

        results.sort(
            key=lambda r: (
                r.score,
                not r.skills_list_only_evidence,
                len(r.corroborated_terms),
                len(r.matched_terms),
            ),
            reverse=True,
        )
        return results[:top_k] if top_k is not None else results


class BM25IndexRegistry:
    """Thread-safe lazy/cached BM25 index synced to completed Postgres resumes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index: Optional[FieldWeightedBM25Index] = None
        self._signature: Optional[Tuple[int, Optional[int], Optional[str]]] = None
        self._dirty: bool = True

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True
            self._index = None

    @staticmethod
    def _compute_signature(db: Session) -> Tuple[int, Optional[int], Optional[str]]:
        count_val, max_id, max_created = (
            db.query(
                func.count(Resume.id),
                func.max(Resume.id),
                func.max(Resume.created_at),
            )
            .filter(Resume.status == "completed")
            .one()
        )
        return (
            int(count_val or 0),
            int(max_id) if max_id is not None else None,
            max_created.isoformat() if max_created is not None else None,
        )

    def get_index(self, db: Session, query_builder: Callable[[Session], Any]) -> FieldWeightedBM25Index:
        with self._lock:
            sig = self._compute_signature(db)
            if self._index is None or self._dirty or sig != self._signature:
                rows = (
                    query_builder(db)
                    .filter(Resume.status == "completed")
                    .order_by(Resume.id)
                    .all()
                )
                self._index = FieldWeightedBM25Index([(row.id, row) for row in rows])
                self._signature = sig
                self._dirty = False
            return self._index


_BM25_REGISTRY = BM25IndexRegistry()


def get_bm25_registry() -> BM25IndexRegistry:
    return _BM25_REGISTRY


def invalidate_bm25_index() -> None:
    _BM25_REGISTRY.invalidate()


def bm25_result_to_match_item(
    item: BM25CandidateScore,
    to_response_fn: Callable[[Resume], ResumeResponse],
) -> SearchMatchItem:
    return SearchMatchItem(
        resume=to_response_fn(item.resume),
        match_score=round(item.score, 2),
        semantic_score=0.0,
        keyword_score=len(item.matched_terms),
        bm25_score=item.score,
        matched_skills=item.matched_terms,
        missing_skills=[],
        matched_criteria=[
            f"{field}: {', '.join(terms)}"
            for field, terms in item.matched_terms_by_field.items()
        ][:12],
        matched_terms_by_field=item.matched_terms_by_field,
        skills_list_only_evidence=item.skills_list_only_evidence,
    )
