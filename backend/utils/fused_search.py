"""Phase 5 fused search: Phase 2 hard filters -> BM25 top 50 + Chunk top 50 -> weighted RRF + nice-to-have boost."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from models import Resume
from schemas import ResumeResponse, SearchMatchItem
from utils.bm25_search import BM25CandidateScore, FieldWeightedBM25Index
from utils.chunk_search import CandidateChunkScore, extract_chunk_title
from utils.config_search import (
    CHUNK_MIN_SIMILARITY,
    DEFAULT_UNKNOWN_FIELD_POLICY,
    FUSED_BM25_TOP_N,
    FUSED_BM25_WEIGHT,
    FUSED_CHUNK_TOP_N,
    FUSED_CHUNK_WEIGHT,
    FUSED_MIN_EVIDENCE_CUTOFF_ENABLED,
    FUSED_NICE_TO_HAVE_BOOST,
    FUSED_RELATIVE_CUTOFF_ENABLED,
    FUSED_RRF_K,
    FUSED_SPREAD_BM25_RATIO,
    FUSED_SPREAD_CHUNK_RATIO,
    FUSED_UNKNOWN_PENALTY_FACTOR,
)
from utils.normalizer import (
    decompose_query_v2,
    evaluate_gpa_against_requirement,
    extract_evidenced_skills,
    normalize_skill_token,
)
from utils.search_v2 import (
    _normalized_tokens,
    _resume_to_dict,
    _skills_non_coursework_tokens,
    evaluate_must_have_filters,
    get_resume_phase2_fields,
    match_role_or_phrase_criterion,
)

NON_SKILLS_BM25_FIELDS: Tuple[str, ...] = ("projects", "experience", "titles", "education", "summary")


@dataclass(frozen=True)
class FusedConfig:
    """Tunable parameters and ablation flags for Phase 5 fused search."""

    rrf_k: int = FUSED_RRF_K
    bm25_weight: float = FUSED_BM25_WEIGHT
    chunk_weight: float = FUSED_CHUNK_WEIGHT
    bm25_top_n: int = FUSED_BM25_TOP_N
    chunk_top_n: int = FUSED_CHUNK_TOP_N
    nice_to_have_boost: float = FUSED_NICE_TO_HAVE_BOOST
    min_similarity: float = CHUNK_MIN_SIMILARITY
    min_evidence_cutoff: bool = FUSED_MIN_EVIDENCE_CUTOFF_ENABLED
    relative_cutoff_enabled: bool = FUSED_RELATIVE_CUTOFF_ENABLED
    relative_cutoff_ratio: float = FUSED_SPREAD_BM25_RATIO
    chunk_spread_ratio: float = FUSED_SPREAD_CHUNK_RATIO
    unknown_penalty_factor: float = FUSED_UNKNOWN_PENALTY_FACTOR
    apply_must_have_filters: bool = True
    unknown_policy: str = DEFAULT_UNKNOWN_FIELD_POLICY
    as_of_date: Optional[date] = None


def passes_minimum_evidence_cutoff(
    bm25_res: Optional[BM25CandidateScore],
    chunk_res: Optional[CandidateChunkScore],
    min_similarity: float = CHUNK_MIN_SIMILARITY,
) -> Tuple[bool, str]:
    """Require either a BM25 lexical match outside the skills list OR a chunk >= calibrated floor."""
    has_non_skills_lexical = False
    if bm25_res is not None:
        has_non_skills_lexical = any(
            bool(bm25_res.matched_terms_by_field.get(field))
            for field in NON_SKILLS_BM25_FIELDS
        )

    has_chunk_above_floor = bool(
        chunk_res is not None
        and chunk_res.qualifying_chunk_count >= 1
        and chunk_res.best_raw_similarity >= min_similarity
    )

    if has_non_skills_lexical or has_chunk_above_floor:
        return True, ""

    if bm25_res is not None and bm25_res.matched_terms_by_field.get("skills"):
        return (
            False,
            f"Skills-list-only match with no chunk similarity >= {min_similarity:.2f}",
        )
    return (
        False,
        f"No lexical match outside skills list and no chunk similarity >= {min_similarity:.2f}",
    )


def compute_nice_to_have_details(
    resume: Resume,
    p2: Dict[str, Any],
    classification: Dict[str, Any],
    unknown_fields: List[str],
) -> Dict[str, Any]:
    """Compute nice-to-have fulfillment ratio in [0, 1], legacy depth ratio, and skill evidence details."""
    resume_dict = _resume_to_dict(resume)
    cand_canonical_skills = set(p2.get("canonical_skills") or [])
    evidenced_skill_set = extract_evidenced_skills(resume_dict)

    work_tokens = _normalized_tokens(resume.work_experience)
    project_tokens = _normalized_tokens(resume.projects)
    cert_tokens = _normalized_tokens(resume.certifications)
    evidenced_tokens = work_tokens | project_tokens | cert_tokens
    skills_section_tokens = _skills_non_coursework_tokens(resume.skills)
    all_searchable_no_coursework = evidenced_tokens | cand_canonical_skills | skills_section_tokens

    must = classification.get("must_have") or {}
    nice = classification.get("nice_to_have") or {}

    matched_skills: List[str] = []
    missing_skills: List[str] = []
    evidenced_matched: List[str] = []
    matched_criteria: List[str] = []
    matched_must_haves: List[str] = []
    matched_nice_to_haves: List[str] = []

    all_target_skills = classification.get("all_canonical_skills") or []
    must_skills_norm = {normalize_skill_token(s) for s in (must.get("skills") or []) if normalize_skill_token(s)}

    nice_total = 0.0
    nice_hits = 0.0
    skills_only_hits = 0

    for req_skill in all_target_skills:
        norm_req = normalize_skill_token(req_skill)
        if not norm_req:
            continue
        in_evidence = norm_req in evidenced_skill_set or norm_req in evidenced_tokens
        in_skills = norm_req in cand_canonical_skills or norm_req in skills_section_tokens
        is_soft_skill = norm_req not in must_skills_norm

        if in_evidence:
            matched_skills.append(norm_req)
            evidenced_matched.append(norm_req)
            label = f"{norm_req} (evidenced)"
            matched_criteria.append(label)
            if is_soft_skill:
                matched_nice_to_haves.append(label)
            else:
                matched_must_haves.append(label)
        elif in_skills:
            skills_only_hits += 1
            matched_skills.append(norm_req)
            label = f"{norm_req} (skills-only)"
            matched_criteria.append(label)
            if is_soft_skill:
                matched_nice_to_haves.append(label)
            else:
                matched_must_haves.append(label)
        else:
            missing_skills.append(norm_req)

        # Reward evidenced mastery as part of nice-to-have preference even for shared target skills
        weight = 1.0 if is_soft_skill else 0.5
        nice_total += weight
        if in_evidence:
            nice_hits += weight
        elif in_skills:
            nice_hits += 0.35 * weight

    for field_name in ("work_experience", "projects", "certifications"):
        for req in nice.get(field_name) or []:
            req_clean = str(req).strip()
            if not req_clean:
                continue
            target_pool = project_tokens if field_name == "projects" else all_searchable_no_coursework
            if field_name == "projects" and not (resume.projects or []):
                nice_total += 1.0
                continue
            is_full, weight = match_role_or_phrase_criterion(req_clean, target_pool)
            if is_full is None:
                continue
            nice_total += 1.0
            nice_hits += weight
            if is_full:
                if req_clean not in matched_criteria:
                    matched_criteria.append(req_clean)
                lbl = f"{field_name}: {req_clean}"
                if lbl not in matched_nice_to_haves:
                    matched_nice_to_haves.append(lbl)
            elif weight >= 0.45:
                lbl = f"{field_name}: {req_clean}"
                if lbl not in matched_nice_to_haves:
                    matched_nice_to_haves.append(lbl)

    target_yoe = must.get("min_years") if must.get("min_years") is not None else nice.get("min_years")
    if target_yoe is not None:
        cand_yoe = p2.get("years_of_experience")
        nice_total += 0.75
        if cand_yoe is None:
            if "years_of_experience" not in unknown_fields:
                unknown_fields.append("years_of_experience")
            matched_criteria.append("YoE: unknown (penalized)")
        elif cand_yoe >= float(target_yoe):
            nice_hits += 0.75
            yoe_lbl = f"YoE {cand_yoe:.1f}y >= {float(target_yoe):g}y"
            matched_criteria.append(yoe_lbl)
            if must.get("min_years") is not None:
                matched_must_haves.append(yoe_lbl)
            else:
                matched_nice_to_haves.append(yoe_lbl)

    target_gpa = (
        must.get("min_gpa_normalized")
        if must.get("min_gpa_normalized") is not None
        else nice.get("min_gpa_normalized")
    )
    target_gpa_by_scale = (
        must.get("min_gpa_by_scale")
        if must.get("min_gpa_normalized") is not None
        else nice.get("min_gpa_by_scale")
    ) or {}
    if target_gpa is not None:
        cand_gpa = p2.get("gpa_normalized")
        cand_scale = p2.get("gpa_scale")
        nice_total += 1.0
        if cand_gpa is None:
            if "gpa_normalized" not in unknown_fields:
                unknown_fields.append("gpa_normalized")
            matched_criteria.append("GPA: unknown/ambiguous scale (penalized)")
        else:
            gpa_ok, excess_4, gpa_cmp = evaluate_gpa_against_requirement(
                cand_gpa, cand_scale, float(target_gpa), min_gpa_by_scale=target_gpa_by_scale
            )
            if gpa_ok:
                nice_hits += min(1.0, 0.75 + 0.5 * max(0.0, excess_4))
                gpa_lbl = f"GPA {gpa_cmp}"
                matched_criteria.append(gpa_lbl)
                if must.get("min_gpa_normalized") is not None:
                    matched_must_haves.append(gpa_lbl)
                else:
                    matched_nice_to_haves.append(gpa_lbl)

    nice_ratio = (nice_hits / nice_total) if nice_total > 0 else 0.0

    return {
        "nice_ratio": round(nice_ratio, 4),
        "nice_total": nice_total,
        "must_total": len(must_skills_norm) + (1 if must.get("min_years") is not None else 0) + (1 if must.get("min_gpa_normalized") is not None else 0),
        "all_target_skill_count": len([s for s in all_target_skills if normalize_skill_token(s)]),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "evidenced_skills": evidenced_matched,
        "matched_criteria": matched_criteria,
        "matched_must_haves": matched_must_haves,
        "matched_nice_to_haves": matched_nice_to_haves,
        "skills_only_hits": skills_only_hits,
    }


SECTION_PRIORITY: Tuple[str, ...] = ("projects", "titles", "experience", "skills", "education", "summary")


def compute_evidence_score_band(
    matched_must_haves: Sequence[str],
    must_total: int,
    nice_ratio: float,
    nice_total: float,
    evidenced_skills: Sequence[str],
    all_target_skill_count: int,
    chunk_res: Optional[CandidateChunkScore],
    bm25_res: Optional[BM25CandidateScore],
    skills_only_flag: bool,
    unknown_fields: Sequence[str],
    min_similarity: float = CHUNK_MIN_SIMILARITY,
) -> str:
    """Assign Strong / Good / Fair strictly from candidate evidence rather than result-set rank."""
    chunk_cleared = bool(chunk_res is not None and chunk_res.best_raw_similarity >= min_similarity)
    has_work_or_project_lexical = bool(
        bm25_res
        and any(bm25_res.matched_terms_by_field.get(f) for f in ("projects", "titles", "experience"))
    )
    must_satisfied = must_total == 0 or len(matched_must_haves) >= must_total
    ev_skill_ratio = (len(evidenced_skills) / all_target_skill_count) if all_target_skill_count > 0 else None

    # Weak-evidence guards: never show "Strong" without corroborated multi-signal backing
    has_weak_guard = (
        skills_only_flag
        or bool(unknown_fields)
        or not chunk_cleared
        or not must_satisfied
        or (ev_skill_ratio is not None and ev_skill_ratio < 0.50)
    )

    if not has_weak_guard:
        strong_section = has_work_or_project_lexical or (
            chunk_res is not None and chunk_res.best_chunk_type in ("project", "experience")
        )
        sufficient_coverage = (
            nice_ratio >= 0.55
            if (all_target_skill_count > 0 or nice_total > 0)
            else (chunk_res is not None and chunk_res.best_raw_similarity >= max(min_similarity + 0.05, 0.67))
        )
        if strong_section and sufficient_coverage:
            return "Strong"

    # Good requires non-skills-only evidence plus either chunk above floor or work/project lexical match
    if not skills_only_flag and (chunk_cleared or has_work_or_project_lexical):
        if all_target_skill_count > 0:
            if len(evidenced_skills) >= 1 or (nice_ratio >= 0.30 and must_satisfied):
                return "Good"
        elif has_work_or_project_lexical and chunk_cleared:
            return "Good"

    return "Fair"


def build_top_matching_terms(matched_terms_by_field: Dict[str, List[str]], limit: int = 8) -> List[Dict[str, Any]]:
    """Aggregate matched terms with the ordered sections in which each term appeared."""
    term_sections: Dict[str, List[str]] = {}
    for section in SECTION_PRIORITY:
        for term in matched_terms_by_field.get(section) or []:
            term_sections.setdefault(term, [])
            if section not in term_sections[term]:
                term_sections[term].append(section)

    ordered = sorted(
        term_sections.items(),
        key=lambda kv: (SECTION_PRIORITY.index(kv[1][0]), -len(kv[1]), kv[0]),
    )
    return [{"term": term, "sections": sections} for term, sections in ordered[:limit]]


def build_result_flags(skills_only_flag: bool, unknown_fields: Sequence[str]) -> List[str]:
    """Produce human-readable reliability/warning flags for search explanations."""
    flags: List[str] = []
    if skills_only_flag:
        flags.append("skills-list-only evidence")
    if "years_of_experience" in unknown_fields:
        flags.append("unknown years of experience")
    if "gpa_normalized" in unknown_fields:
        flags.append("unknown or ambiguous GPA")
    return flags


def build_why_matched_summary(
    matched_must_haves: Sequence[str],
    matched_nice_to_haves: Sequence[str],
    best_chunk: Optional[Dict[str, Any]],
    top_matching_terms: Sequence[Dict[str, Any]],
    flags: Sequence[str],
) -> str:
    """Construct a short single-line human-readable explanation of why a candidate ranked here."""
    parts: List[str] = []
    if matched_must_haves:
        parts.append(f"Met {', '.join(matched_must_haves[:3])}")
    if matched_nice_to_haves:
        parts.append(f"Matched {', '.join(matched_nice_to_haves[:3])}")
    if best_chunk and best_chunk.get("title"):
        parts.append(f"Strongest {best_chunk.get('type', 'section')}: {best_chunk['title']}")
    elif top_matching_terms:
        terms_preview = ", ".join(f"{t['term']} ({'/'.join(t['sections'][:2])})" for t in top_matching_terms[:3])
        parts.append(f"Terms: {terms_preview}")
    if flags:
        parts.append(f"Note: {', '.join(flags)}")
    return " · ".join(parts) if parts else "Matched query requirements"


def normalize_relative_scores(entries: Sequence[Tuple[Any, ...]]) -> None:
    """Normalize display scores to 0-100 within the returned set (top=100); bands stay evidence-based."""
    if not entries:
        return
    top_raw = max(float(entry[0]) for entry in entries)
    for entry in entries:
        raw_val = float(entry[0])
        item: SearchMatchItem = entry[6]
        rel = round(max(0.0, min(100.0, (raw_val / top_raw) * 100.0)), 1) if top_raw > 0 else 0.0
        item.relative_score = rel
        item.match_score = rel
        item.score_label = "Relative to this search"


def run_fused_search(
    resumes: Sequence[Union[Resume, Tuple[Any, Resume]]],
    prompt_text: str,
    extracted_prompt_info: Dict[str, Any],
    bm25_index: FieldWeightedBM25Index,
    chunk_candidates: Sequence[CandidateChunkScore],
    to_response_fn: Callable[[Resume], ResumeResponse],
    top_k: int = 5,
    config: Optional[FusedConfig] = None,
    query_classification: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute full Phase 5 fused ranking over all eligible candidates without hard top-5 cap."""
    cfg = config or FusedConfig()
    classification = query_classification or decompose_query_v2(prompt_text, extracted_prompt_info)
    classification = dict(classification)
    classification["unknown_field_policy"] = cfg.unknown_policy

    doc_pairs: List[Tuple[Any, Resume]] = [
        (entry[0], entry[1]) if isinstance(entry, tuple) else (entry.id, entry)
        for entry in resumes
    ]

    resume_by_id: Dict[Any, Resume] = {cid: res for cid, res in doc_pairs}
    p2_by_id: Dict[Any, Dict[str, Any]] = {}
    unknown_by_id: Dict[Any, List[str]] = {}
    eligible_ids: Set[Any] = set()
    excluded_candidates: List[Dict[str, Any]] = []

    for cid, res in doc_pairs:
        if cfg.apply_must_have_filters:
            included, why_excluded, unknown_fields, p2 = evaluate_must_have_filters(
                res,
                classification,
                unknown_policy=cfg.unknown_policy,
                as_of_date=cfg.as_of_date,
            )
            if not included:
                excluded_candidates.append(
                    {
                        "id": cid,
                        "name": res.name,
                        "stage": "must_have_filter",
                        "reasons": why_excluded,
                    }
                )
                continue
        else:
            p2 = get_resume_phase2_fields(res, as_of_date=cfg.as_of_date)
            unknown_fields = []

        eligible_ids.add(cid)
        p2_by_id[cid] = p2
        unknown_by_id[cid] = list(unknown_fields)

    # BM25 top ~50 over ALL eligible candidates (with non-zero lexical match)
    all_bm25 = bm25_index.search(prompt_text, extracted_prompt_info=extracted_prompt_info)
    bm25_top: List[BM25CandidateScore] = [
        item for item in all_bm25
        if item.doc_id in eligible_ids and item.score > 0.0 and bool(item.matched_terms)
    ][: cfg.bm25_top_n]
    bm25_by_id: Dict[Any, BM25CandidateScore] = {item.doc_id: item for item in bm25_top}
    bm25_rank_by_id: Dict[Any, int] = {item.doc_id: idx for idx, item in enumerate(bm25_top, start=1)}

    # Chunk top ~50 over ALL eligible candidates (already filtered >= min_similarity during aggregation)
    chunk_top: List[CandidateChunkScore] = [
        cand for cand in chunk_candidates
        if cand.resume_id in eligible_ids
        and cand.qualifying_chunk_count >= 1
        and cand.best_raw_similarity >= cfg.min_similarity
    ][: cfg.chunk_top_n]
    chunk_by_id: Dict[Any, CandidateChunkScore] = {cand.resume_id: cand for cand in chunk_top}
    chunk_rank_by_id: Dict[Any, int] = {cand.resume_id: idx for idx, cand in enumerate(chunk_top, start=1)}

    candidate_pool_ids = list(dict.fromkeys([*(item.doc_id for item in bm25_top), *(cand.resume_id for cand in chunk_top)]))

    scored_entries: List[Tuple[float, float, bool, float, float, Any, SearchMatchItem]] = []

    for cid in candidate_pool_ids:
        res = resume_by_id.get(cid)
        if res is None:
            continue

        bm25_res = bm25_by_id.get(cid)
        chunk_res = chunk_by_id.get(cid)

        if cfg.min_evidence_cutoff:
            ok_evidence, cutoff_reason = passes_minimum_evidence_cutoff(
                bm25_res=bm25_res,
                chunk_res=chunk_res,
                min_similarity=cfg.min_similarity,
            )
            if not ok_evidence:
                excluded_candidates.append(
                    {
                        "id": cid,
                        "name": res.name,
                        "stage": "min_evidence_cutoff",
                        "reasons": [cutoff_reason],
                    }
                )
                continue

        b_rank = bm25_rank_by_id.get(cid)
        c_rank = chunk_rank_by_id.get(cid)
        rrf_val = 0.0
        if b_rank is not None:
            rrf_val += cfg.bm25_weight / (cfg.rrf_k + b_rank)
        if c_rank is not None:
            rrf_val += cfg.chunk_weight / (cfg.rrf_k + c_rank)

        unknown_fields = list(unknown_by_id.get(cid, []))
        p2 = p2_by_id[cid]
        details = compute_nice_to_have_details(res, p2, classification, unknown_fields)
        boost_val = cfg.nice_to_have_boost * details["nice_ratio"]

        # Apply unknown-field penalty multiplicatively in include_with_penalty mode
        if unknown_fields and cfg.unknown_policy == "include_with_penalty":
            penalty_mult = cfg.unknown_penalty_factor ** len(unknown_fields)
            final_raw = (rrf_val + boost_val) * penalty_mult
        else:
            final_raw = rrf_val + boost_val

        matched_by_field = dict(bm25_res.matched_terms_by_field) if bm25_res else {}
        skills_only_flag = bool(
            bm25_res.skills_list_only_evidence
            if bm25_res is not None
            else (details["skills_only_hits"] > 0 and not details["evidenced_skills"])
        )
        matched_criteria = list(details["matched_criteria"])
        if bm25_res and bm25_res.corroborated_terms:
            matched_criteria.append(f"BM25 corroborated: {', '.join(bm25_res.corroborated_terms[:5])}")

        top_terms = build_top_matching_terms(matched_by_field)
        flags = build_result_flags(skills_only_flag, unknown_fields)
        best_chunk_obj: Optional[Dict[str, Any]] = None
        if chunk_res:
            chunk_title = chunk_res.best_chunk_title or extract_chunk_title(
                chunk_res.best_chunk_type, chunk_res.best_chunk_snippet
            )
            best_chunk_obj = {
                "id": chunk_res.best_chunk_id,
                "type": chunk_res.best_chunk_type,
                "title": chunk_title,
                "snippet": chunk_res.best_chunk_snippet,
            }
            matched_criteria.append(f"Best chunk ({chunk_res.best_chunk_type}: {chunk_title})")

        why_line = build_why_matched_summary(
            details["matched_must_haves"],
            details["matched_nice_to_haves"],
            best_chunk_obj,
            top_terms,
            flags,
        )
        evidence_band = compute_evidence_score_band(
            matched_must_haves=details["matched_must_haves"],
            must_total=details["must_total"],
            nice_ratio=details["nice_ratio"],
            nice_total=details["nice_total"],
            evidenced_skills=details["evidenced_skills"],
            all_target_skill_count=details["all_target_skill_count"],
            chunk_res=chunk_res,
            bm25_res=bm25_res,
            skills_only_flag=skills_only_flag,
            unknown_fields=unknown_fields,
            min_similarity=cfg.min_similarity,
        )

        resp = to_response_fn(res)
        resp.years_of_experience = p2.get("years_of_experience")
        resp.gpa_normalized = p2.get("gpa_normalized")
        resp.gpa_scale = p2.get("gpa_scale")
        resp.canonical_skills = p2.get("canonical_skills") or []

        must_cfg = classification.get("must_have") or {}
        applied_filters: Dict[str, Any] = {
            "must_have_skills": must_cfg.get("skills") or [],
            "min_years": must_cfg.get("min_years"),
            "min_gpa_normalized": must_cfg.get("min_gpa_normalized"),
            "unknown_field_policy": cfg.unknown_policy,
            "unknown_fields": list(unknown_fields),
            "passed_must_have": True,
            "passed_min_evidence_cutoff": True,
            "passed_relative_cutoff": True,
        }

        match_item = SearchMatchItem(
            resume=resp,
            match_score=0.0,  # populated by normalize_relative_scores (top=100)
            semantic_score=0.0,  # Phase 6: never expose raw cosine/RRF as percentages in fused mode
            keyword_score=len(bm25_res.matched_terms) if bm25_res else len(details["evidenced_skills"]),
            bm25_score=bm25_res.score if bm25_res else 0.0,
            matched_skills=details["matched_skills"],
            missing_skills=details["missing_skills"],
            matched_criteria=matched_criteria[:14],
            evidenced_skills=details["evidenced_skills"],
            matched_terms_by_field=matched_by_field,
            skills_list_only_evidence=skills_only_flag,
            unknown_fields=unknown_fields,
            chunk_score=chunk_res.score if chunk_res else None,
            best_chunk_id=chunk_res.best_chunk_id if chunk_res else None,
            best_chunk_type=chunk_res.best_chunk_type if chunk_res else None,
            best_chunk_snippet=chunk_res.best_chunk_snippet if chunk_res else None,
            best_chunk_raw_similarity=chunk_res.best_raw_similarity if chunk_res else None,
            rrf_score=round(rrf_val, 6),
            bm25_rank=b_rank,
            chunk_rank=c_rank,
            nice_to_have_boost=round(boost_val, 6),
            applied_filters=applied_filters,
            matched_must_haves=details["matched_must_haves"],
            matched_nice_to_haves=details["matched_nice_to_haves"],
            top_matching_terms=top_terms,
            best_chunk=best_chunk_obj,
            flags=flags,
            why_matched=why_line,
            score_band=evidence_band,
        )

        scored_entries.append(
            (
                final_raw,
                rrf_val,
                not skills_only_flag,
                bm25_res.score if bm25_res else 0.0,
                chunk_res.score if chunk_res else 0.0,
                cid,
                match_item,
            )
        )

    # Track eligible candidates omitted from both BM25 top 50 and Chunk top 50 cleanly if requested in explanations
    seen_pool = set(candidate_pool_ids)
    for cid in eligible_ids:
        if cid not in seen_pool:
            res = resume_by_id[cid]
            excluded_candidates.append(
                {
                    "id": cid,
                    "name": res.name,
                    "stage": "retrieval_pool",
                    "reasons": [
                        f"Outside BM25 top {cfg.bm25_top_n} and no chunk >= {cfg.min_similarity:.2f} in top {cfg.chunk_top_n}"
                    ],
                }
            )

    scored_entries.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4]), reverse=True)

    if cfg.relative_cutoff_enabled and scored_entries:
        top_bm25 = max(float(entry[3]) for entry in scored_entries)
        top_chunk_score = max(float(entry[4]) for entry in scored_entries)
        bm25_floor = top_bm25 * cfg.relative_cutoff_ratio
        chunk_floor = top_chunk_score * cfg.chunk_spread_ratio
        kept_entries = []
        for entry in scored_entries:
            bm25_val = float(entry[3])
            ch_val = float(entry[4])
            passes_bm25 = top_bm25 > 0 and bm25_val >= bm25_floor
            passes_chunk = top_chunk_score > 0 and ch_val >= chunk_floor
            if passes_bm25 or passes_chunk:
                kept_entries.append(entry)
            else:
                cid = entry[5]
                res = resume_by_id[cid]
                bm_rel = (bm25_val / top_bm25) if top_bm25 > 0 else 0.0
                ch_rel = (ch_val / top_chunk_score) if top_chunk_score > 0 else 0.0
                excluded_candidates.append(
                    {
                        "id": cid,
                        "name": res.name,
                        "stage": "relative_cutoff",
                        "reasons": [
                            f"Below signal spread cutoff (bm25={bm_rel:.2f}x < {cfg.relative_cutoff_ratio:.2f}x and chunk_score={ch_rel:.2f}x < {cfg.chunk_spread_ratio:.2f}x)"
                        ],
                    }
                )
        scored_entries = kept_entries

    top_slice = scored_entries[:top_k]
    normalize_relative_scores(top_slice)
    results = [entry[6] for entry in top_slice]
    result_doc_ids = [entry[5] for entry in top_slice]

    return {
        "query_classification": classification,
        "excluded_candidates": excluded_candidates,
        "results": results,
        "result_doc_ids": result_doc_ids,
    }
