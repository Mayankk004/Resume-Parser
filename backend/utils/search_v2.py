"""Phase 2 search logic: normalized skill evidence, deterministic filters, and unknown-field policy."""

from __future__ import annotations

from datetime import date
import os
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from models import Resume
from schemas import ResumeResponse, SearchMatchItem
from utils.config_search import BM25_STOPWORDS, GENERIC_ROLE_WORDS, get_search_mode, get_unknown_field_policy
from utils.normalizer import (
    SKILL_ALIASES,
    _iter_skill_strings,
    compute_phase2_fields,
    decompose_query_v2,
    evaluate_gpa_against_requirement,
    extract_canonical_skills_from_text,
    extract_evidenced_skills,
    normalize_skill_token,
)
from utils.parser_helpers import flatten_to_tokens

_SPECIFIC_SINGLE_ROLE_DISCIPLINES: Set[str] = {
    "backend", "frontend", "fullstack", "full-stack", "devops", "sre",
    "kernel", "mobile", "ios", "android", "embedded", "firmware",
    "security", "platform", "qa", "cloud",
}


def match_role_or_phrase_criterion(req_clean: str, target_pool: Set[str]) -> Tuple[Optional[bool], float]:
    """Match a work_experience/project/certification phrase without false generic-role overlap.

    Returns:
      - (None, 0.0): requirement contains only generic role words (skip so it neither matches nor dilutes score).
      - (True, weight): full or valid specific-discipline match.
      - (False, partial): partial domain overlap (only >= 2 non-generic words) or 0.0 for no match.
    """
    norm_req = normalize_skill_token(req_clean)
    lower_req = req_clean.strip().lower()
    raw_words = [normalize_skill_token(w) for w in re.findall(r"[a-z0-9+#.]{2,}", lower_req)]
    core_words = [
        w for w in raw_words
        if w and w not in GENERIC_ROLE_WORDS and w not in BM25_STOPWORDS
    ]
    if not core_words:
        return None, 0.0

    if lower_req in ("site reliability engineer", "site reliability") and "sre" in target_pool:
        return True, 1.0
    if lower_req == "sre" and (
        "sre" in target_pool
        or "site_reliability_engineer" in target_pool
        or "site reliability engineer" in target_pool
    ):
        return True, 1.0

    underscored = norm_req.replace(" ", "_")
    if norm_req in target_pool or lower_req in target_pool or underscored in target_pool:
        return True, 1.0

    if len(core_words) == 1:
        token = core_words[0]
        if token in _SPECIFIC_SINGLE_ROLE_DISCIPLINES and token in target_pool:
            return True, 0.85
        return False, 0.0

    hits = sum(1 for w in core_words if w in target_pool)
    if hits >= len(core_words):
        return True, 1.0
    if hits >= 2:
        frac = hits / len(core_words)
        return False, 0.5 * frac
    return False, 0.0


def _resume_to_dict(resume: Resume) -> Dict[str, Any]:
    return {
        "skills": resume.skills or {},
        "work_experience": resume.work_experience or [],
        "education": resume.education or [],
        "certifications": resume.certifications or [],
        "projects": resume.projects or [],
        "gpa": resume.gpa,
    }


def _normalized_tokens(value: Any) -> Set[str]:
    """Flatten tokens and expand skill alias variants without conflating generic developer/engineer roles."""
    raw = flatten_to_tokens(value)
    out = set(raw)
    for tok in raw:
        norm = normalize_skill_token(tok)
        if norm:
            out.add(norm)
    return out


def _skills_non_coursework_tokens(skills_field: Any) -> Set[str]:
    cleaned = list(_iter_skill_strings(skills_field, include_coursework=False))
    return _normalized_tokens(cleaned)


def get_resume_phase2_fields(
    resume: Resume,
    as_of_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Return stored Phase 2 fields if present, otherwise compute deterministically from JSON."""
    has_stored_skills = isinstance(getattr(resume, "canonical_skills", None), list) and len(resume.canonical_skills) > 0
    stored_yoe = getattr(resume, "years_of_experience", None)
    stored_gpa = getattr(resume, "gpa_normalized", None)
    stored_scale = getattr(resume, "gpa_scale", None)

    if has_stored_skills and (stored_yoe is not None or not resume.work_experience) and (
        stored_gpa is not None or not resume.gpa or str(resume.gpa).strip() in ("0", "0.0")
    ):
        return {
            "years_of_experience": stored_yoe,
            "gpa_normalized": stored_gpa,
            "gpa_scale": stored_scale,
            "canonical_skills": [normalize_skill_token(str(s)) for s in resume.canonical_skills if str(s).strip()],
        }

    computed = compute_phase2_fields(_resume_to_dict(resume), as_of_date=as_of_date)
    if has_stored_skills:
        computed["canonical_skills"] = [
            normalize_skill_token(str(s)) for s in resume.canonical_skills if str(s).strip()
        ]
    if stored_yoe is not None:
        computed["years_of_experience"] = stored_yoe
    if stored_gpa is not None:
        computed["gpa_normalized"] = stored_gpa
        computed["gpa_scale"] = stored_scale
    return computed


def evaluate_must_have_filters(
    resume: Resume,
    query_classification: Dict[str, Any],
    unknown_policy: str = "include_with_penalty",
    as_of_date: Optional[date] = None,
) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    """Evaluate hard must-have constraints and record unknown fields or exclusion reasons."""
    p2 = get_resume_phase2_fields(resume, as_of_date=as_of_date)
    cand_skills = set(p2["canonical_skills"])
    must = query_classification.get("must_have") or {}

    why_excluded: List[str] = []
    unknown_fields: List[str] = []

    for req_skill in must.get("skills") or []:
        norm_req = normalize_skill_token(req_skill)
        if norm_req and norm_req not in cand_skills:
            why_excluded.append(f"Missing required skill: {norm_req}")

    min_years = must.get("min_years")
    if min_years is not None:
        yoe = p2.get("years_of_experience")
        if yoe is None:
            unknown_fields.append("years_of_experience")
            if unknown_policy == "exclude":
                why_excluded.append(f"Unknown years_of_experience (minimum required: {min_years:g}y)")
        elif yoe < float(min_years):
            why_excluded.append(f"years_of_experience {yoe:.1f}y < minimum {min_years:g}y")

    min_gpa = must.get("min_gpa_normalized")
    min_gpa_by_scale = must.get("min_gpa_by_scale") or {}
    if min_gpa is not None:
        gpa_norm = p2.get("gpa_normalized")
        cand_scale = p2.get("gpa_scale")
        if gpa_norm is None:
            unknown_fields.append("gpa_normalized")
            if unknown_policy == "exclude":
                why_excluded.append(f"Unknown gpa_normalized (minimum required: {min_gpa:.2f}/4.0)")
        else:
            gpa_ok, _, gpa_reason = evaluate_gpa_against_requirement(
                gpa_norm, cand_scale, float(min_gpa), min_gpa_by_scale=min_gpa_by_scale
            )
            if not gpa_ok:
                why_excluded.append(gpa_reason)

    return (len(why_excluded) == 0), why_excluded, unknown_fields, p2


def score_candidate_v2(
    resume: Resume,
    extracted_prompt_info: Dict[str, Any],
    semantic_similarity: float,
    prompt_text: str,
    to_response_fn: Callable[[Resume], ResumeResponse],
    query_classification: Optional[Dict[str, Any]] = None,
    unknown_policy: str = "include_with_penalty",
    as_of_date: Optional[date] = None,
) -> Tuple[Optional[SearchMatchItem], Optional[Dict[str, Any]]]:
    """Evaluate hard filters and score eligible candidate using normalized fields and skill evidence."""
    classification = query_classification or decompose_query_v2(prompt_text, extracted_prompt_info)
    included, why_excluded, unknown_fields, p2 = evaluate_must_have_filters(
        resume,
        classification,
        unknown_policy=unknown_policy,
        as_of_date=as_of_date,
    )
    if not included:
        return None, {
            "id": resume.id,
            "name": resume.name,
            "reasons": why_excluded,
        }

    resume_dict = _resume_to_dict(resume)
    cand_canonical_skills = set(p2["canonical_skills"])
    evidenced_skill_set = extract_evidenced_skills(resume_dict)

    work_tokens = _normalized_tokens(resume.work_experience)
    project_tokens = _normalized_tokens(resume.projects)
    cert_tokens = _normalized_tokens(resume.certifications)
    evidenced_tokens = work_tokens | project_tokens | cert_tokens
    skills_section_tokens = _skills_non_coursework_tokens(resume.skills)

    must = classification.get("must_have") or {}
    nice = classification.get("nice_to_have") or {}

    matched_skills: List[str] = []
    missing_skills: List[str] = []
    matched_criteria: List[str] = []
    evidenced_matched: List[str] = []
    criteria_hits = 0.0
    total_criteria = 0.0
    skills_only_hits = 0

    all_target_skills = classification.get("all_canonical_skills") or []
    for req_skill in all_target_skills:
        norm_req = normalize_skill_token(req_skill)
        if not norm_req:
            continue
        total_criteria += 1.0
        in_evidence = norm_req in evidenced_skill_set or norm_req in evidenced_tokens
        in_skills = norm_req in cand_canonical_skills or norm_req in skills_section_tokens

        if in_evidence:
            criteria_hits += 1.0
            matched_skills.append(norm_req)
            evidenced_matched.append(norm_req)
            matched_criteria.append(f"{norm_req} (evidenced)")
        elif in_skills:
            # Listed in Skills without work/project text repetition counts less than evidenced skills
            criteria_hits += 0.80
            skills_only_hits += 1
            matched_skills.append(norm_req)
            matched_criteria.append(f"{norm_req} (skills-only)")
        else:
            missing_skills.append(norm_req)

    # Secondary criteria: work_experience, projects, certifications (ignore coursework education trap)
    all_searchable_no_coursework = evidenced_tokens | cand_canonical_skills | skills_section_tokens
    project_criteria = [str(x).strip() for x in (nice.get("projects") or []) if str(x).strip()]
    missing_projects_penalty = 0.0
    if project_criteria and not (resume.projects or []):
        missing_projects_penalty = 10.0

    for field_name in ("work_experience", "projects", "certifications"):
        for req in nice.get(field_name) or []:
            req_clean = str(req).strip()
            if not req_clean:
                continue
            target_pool = project_tokens if field_name == "projects" else all_searchable_no_coursework
            if field_name == "projects" and not (resume.projects or []):
                total_criteria += 1.0
                continue
            is_full, weight = match_role_or_phrase_criterion(req_clean, target_pool)
            if is_full is None:
                continue
            total_criteria += 1.0
            criteria_hits += weight
            if is_full:
                norm_req = normalize_skill_token(req_clean)
                if norm_req not in {c.lower() for c in matched_criteria}:
                    matched_criteria.append(req_clean)

    # Normalized YoE scoring & unknown penalty
    target_yoe = must.get("min_years") if must.get("min_years") is not None else nice.get("min_years")
    yoe_penalty = 0.0
    if target_yoe is not None:
        total_criteria += 1.0
        cand_yoe = p2.get("years_of_experience")
        if cand_yoe is None:
            if "years_of_experience" not in unknown_fields:
                unknown_fields.append("years_of_experience")
            yoe_penalty = 12.0
            matched_criteria.append("YoE: unknown (penalized)")
        elif cand_yoe >= float(target_yoe):
            criteria_hits += 1.0
            matched_criteria.append(f"YoE {cand_yoe:.1f}y >= {float(target_yoe):g}y")

    # Normalized GPA scoring & unknown penalty (scale-aware!)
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
    gpa_penalty = 0.0
    gpa_tie_bonus = 0.0
    if target_gpa is not None:
        total_criteria += 1.0
        cand_gpa = p2.get("gpa_normalized")
        cand_scale = p2.get("gpa_scale")
        if cand_gpa is None:
            if "gpa_normalized" not in unknown_fields:
                unknown_fields.append("gpa_normalized")
            gpa_penalty = 15.0
            matched_criteria.append("GPA: unknown/ambiguous scale (penalized)")
        else:
            gpa_ok, excess_4, gpa_lbl = evaluate_gpa_against_requirement(
                cand_gpa, cand_scale, float(target_gpa), min_gpa_by_scale=target_gpa_by_scale
            )
            if gpa_ok:
                criteria_hits += 1.0
                gpa_tie_bonus = min(3.0, max(0.0, excess_4) * 4.0)
                matched_criteria.append(f"GPA {gpa_lbl}")

    # Direct normalized prompt overlap (using aliases so python3<->python, postgres<->postgresql)
    stop_words = {
        "with", "and", "for", "the", "looking", "candidate",
        "years", "year", "minimum", "required", "must", "experience", "using", "above", "equivalent",
    } | set(GENERIC_ROLE_WORDS)
    prompt_words = {
        normalize_skill_token(w)
        for w in re.findall(r"[a-z0-9+#.]{2,}", (prompt_text or "").lower())
        if w not in stop_words
    }
    prompt_words = {w for w in prompt_words if w and w not in stop_words}
    direct_overlap = prompt_words & (evidenced_tokens | cand_canonical_skills)
    # Apply alias-normalized known skill bonus only for non-stuffed evidence
    evidenced_overlap = prompt_words & evidenced_tokens

    semantic_clamped = max(0.0, min(semantic_similarity, 1.0))
    if total_criteria > 0:
        criteria_ratio = min(1.0, criteria_hits / total_criteria)
        base_score = (0.45 * semantic_clamped + 0.55 * criteria_ratio) * 100.0
    else:
        base_score = semantic_clamped * 100.0

    # Penalize globally keyword-stuffed resumes where Skills section has zero backing in Work/Projects
    if isinstance(resume.skills, dict):
        claimed_raw = " ".join(
            " ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            for k, v in resume.skills.items()
            if "coursework" not in str(k).lower()
        )
    elif isinstance(resume.skills, list):
        claimed_raw = " ".join(str(x) for x in resume.skills)
    else:
        claimed_raw = str(resume.skills or "")
    claimed_canonical = extract_canonical_skills_from_text(claimed_raw, allow_short_prose=True)
    is_globally_unstantiated = len(claimed_canonical) >= 5 and len(claimed_canonical & evidenced_skill_set) == 0

    evidence_bonus = min(4.0, len(evidenced_overlap) * 0.6)
    stuffed_penalty = 12.0 if (is_globally_unstantiated and skills_only_hits >= 1) else 0.0
    final_score = round(
        max(
            0.0,
            base_score
            + evidence_bonus
            + gpa_tie_bonus
            - yoe_penalty
            - gpa_penalty
            - stuffed_penalty
            - missing_projects_penalty,
        ),
        1,
    )

    resp = to_response_fn(resume)
    resp.years_of_experience = p2.get("years_of_experience")
    resp.gpa_normalized = p2.get("gpa_normalized")
    resp.gpa_scale = p2.get("gpa_scale")
    resp.canonical_skills = p2.get("canonical_skills") or []

    skills_only_flag = bool(skills_only_hits > 0 and len(evidenced_matched) == 0 and len(evidenced_overlap) == 0)

    return (
        SearchMatchItem(
            resume=resp,
            match_score=final_score,
            semantic_score=round(semantic_clamped * 100.0, 1),
            keyword_score=len(evidenced_matched) * 2 + len(direct_overlap),
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            matched_criteria=matched_criteria[:12],
            evidenced_skills=evidenced_matched,
            skills_list_only_evidence=skills_only_flag,
            unknown_fields=unknown_fields,
        ),
        None,
    )
