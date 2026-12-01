"""Phase 4 per-section resume chunker for fine-grained semantic embeddings."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def _pick(d: Dict[str, Any], *keys: str) -> str:
    for k in keys:
        val = d.get(k)
        if val not in (None, "", [], {}):
            return str(val).strip()
    return ""


def is_thin_summary_data(data: Dict[str, Any]) -> bool:
    """Detect minimal one-line summary/bio resumes lacking projects, education, and certs."""
    has_projects = bool(data.get("projects"))
    has_education = bool(data.get("education"))
    has_certs = bool(data.get("certifications"))
    work = data.get("work_experience") or []
    if has_projects or has_education or has_certs or len(work) > 1:
        return False
    if not work:
        logger.info("Thin summary bio detected (no projects/education/certs/work): filename=%s", data.get("filename"))
        return True
    first = work[0]
    desc = _pick(first, "description", "Description", "details", "Details") if isinstance(first, dict) else str(first)
    is_thin = len(desc.split()) <= 25
    if is_thin:
        logger.info(
            "Thin summary bio detected (single short work entry <=25 words): filename=%s words=%d",
            data.get("filename"),
            len(desc.split()),
        )
    return is_thin


def build_resume_chunks(resume_data: Dict[str, Any]) -> List[Dict[str, str]]:
    """Split structured resume JSON into typed, title-prefixed text chunks.

    Emits chunks for:
      - `project`: one chunk per project ("Project: <name>. <description>")
      - `experience`: one chunk per work entry (unless minimal one-line bio -> `summary`)
      - `skills`: one consolidated chunk for non-coursework skills (+ certifications)
      - `education`: one consolidated chunk for education + coursework
      - `summary`: one chunk for explicit summary/bio or minimal bio profile
    """
    chunks: List[Dict[str, str]] = []
    thin_bio = is_thin_summary_data(resume_data)
    summary_parts: List[str] = []

    raw_summary = _pick(resume_data, "summary", "Summary", "bio", "Bio", "overview", "Overview")
    if raw_summary:
        summary_parts.append(raw_summary)

    # 1. Projects (one chunk per project)
    for proj in resume_data.get("projects") or []:
        if isinstance(proj, dict):
            name = _pick(proj, "name", "Name", "title", "Title")
            desc = _pick(proj, "description", "Description", "details", "Details")
            if name and desc:
                text = f"Project: {name}. {desc}"
            elif name or desc:
                text = f"Project: {name or desc}"
            else:
                continue
        else:
            raw = str(proj or "").strip()
            if not raw:
                continue
            text = f"Project: {raw}"
        chunks.append({"chunk_type": "project", "chunk_text": text})

    # 2. Work Experience (one chunk per entry; thin bios route to `summary` instead)
    for entry in resume_data.get("work_experience") or []:
        if isinstance(entry, dict):
            role = _pick(entry, "position", "Position", "title", "Title", "role", "Role")
            company = _pick(entry, "company", "Company")
            duration = _pick(entry, "duration", "Duration", "dates", "Dates")
            desc = _pick(entry, "description", "Description", "details", "Details")

            header_parts = [p for p in (role, f"at {company}" if company else "") if p]
            header = " ".join(header_parts)
            if duration:
                header = f"{header} ({duration})" if header else duration
            body = ". ".join(p for p in (header, desc) if p)
            if not body:
                continue
            if thin_bio:
                summary_parts.append(body)
            else:
                chunks.append({"chunk_type": "experience", "chunk_text": f"Experience: {body}"})
        else:
            raw = str(entry or "").strip()
            if not raw:
                continue
            if thin_bio:
                summary_parts.append(raw)
            else:
                chunks.append({"chunk_type": "experience", "chunk_text": f"Experience: {raw}"})

    # 3. Skills (one chunk, excluding coursework categories)
    skills_field = resume_data.get("skills")
    skill_segments: List[str] = []
    coursework_segments: List[str] = []

    if isinstance(skills_field, dict):
        for cat, items in skills_field.items():
            cat_str = str(cat).strip()
            if isinstance(items, list):
                joined = ", ".join(str(x).strip() for x in items if str(x).strip())
            else:
                joined = str(items or "").strip()
            if not joined:
                continue
            segment = f"{cat_str}: {joined}" if cat_str else joined
            if "coursework" in cat_str.lower():
                coursework_segments.append(segment)
            else:
                skill_segments.append(segment)
    elif isinstance(skills_field, list):
        joined = ", ".join(str(x).strip() for x in skills_field if str(x).strip())
        if joined:
            skill_segments.append(joined)
    elif skills_field:
        skill_segments.append(str(skills_field).strip())

    cert_items: List[str] = []
    for cert in resume_data.get("certifications") or []:
        if isinstance(cert, dict):
            c = _pick(cert, "name", "Name", "title", "Title")
            if c:
                cert_items.append(c)
        elif cert and str(cert).strip():
            cert_items.append(str(cert).strip())
    if cert_items:
        skill_segments.append(f"Certifications: {', '.join(cert_items)}")

    if skill_segments:
        chunks.append({"chunk_type": "skills", "chunk_text": f"Skills: {'; '.join(skill_segments)}"})

    # 4. Education (one chunk combining degrees and any coursework)
    edu_segments: List[str] = []
    for edu in resume_data.get("education") or []:
        if isinstance(edu, dict):
            deg = _pick(edu, "degree", "Degree")
            inst = _pick(edu, "institution", "Institution")
            year = _pick(edu, "year", "Year")
            parts = [p for p in (deg, inst, f"({year})" if year else "") if p]
            if parts:
                edu_segments.append(" - ".join(parts[:2]) + (f" {parts[2]}" if len(parts) > 2 else ""))
        elif edu and str(edu).strip():
            edu_segments.append(str(edu).strip())
    edu_segments.extend(coursework_segments)

    if edu_segments:
        chunks.append({"chunk_type": "education", "chunk_text": f"Education: {'; '.join(edu_segments)}"})

    # 5. Summary / Bio chunk (if present)
    if summary_parts:
        chunks.append({"chunk_type": "summary", "chunk_text": f"Summary: {' '.join(summary_parts)}"})

    return chunks
