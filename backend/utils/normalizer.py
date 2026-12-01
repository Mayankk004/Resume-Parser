"""Phase 2 deterministic normalization: skill aliases, years of experience, GPA scales, and query classification."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

UTILS_DIR = Path(__file__).resolve().parent
ALIASES_PATH = UTILS_DIR / "skill_aliases.json"

# Very short aliases that should only match explicitly (case-sensitive in free text or in skill lists)
_CASE_SENSITIVE_PROSE_ALIASES = {"go", "c", "r", "ai", "ir", "es", "ml", "dl", "tf", "py", "js", "ts"}

_MUST_HAVE_MARKERS = re.compile(
    r"\b(must|required|require|mandatory|minimum|min\b|at\s+least|need\s+to\s+have)\b|>=|above\s+\d",
    re.IGNORECASE,
)

_MIN_YEARS_RE = re.compile(
    r"(?:minimum|min(?:imum)?|at\s+least|>=)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?|yoe)\b"
    r"|(\d+(?:\.\d+)?)\+\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience\s+)?(?:required|must|minimum)",
    re.IGNORECASE,
)

_GPA_EXPR_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:/\s*(\d+(?:\.\d+)?)|out\s+of\s+(\d+(?:\.\d+)?))?\s*(%)?",
    re.IGNORECASE,
)

_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DATE_TOKEN = (
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*(?:19|20)\d{2}"
    r"|(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}-(?:0?[1-9]|1[0-2])"
    r"|(?:19|20)\d{2})"
)
_END_TOKEN = rf"(?:present|current|now|till\s+date|to\s+date|{_DATE_TOKEN})"
_DURATION_RANGE_RE = re.compile(
    rf"({_DATE_TOKEN})\s*(?:-|–|—|\bto\b)\s*({_END_TOKEN})",
    re.IGNORECASE,
)


def load_skill_aliases(path: Path = ALIASES_PATH) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        raw: Dict[str, str] = json.load(f)
    return {k.strip().lower(): v.strip().lower() for k, v in raw.items() if k.strip() and v.strip()}


SKILL_ALIASES: Dict[str, str] = load_skill_aliases()
_CANONICAL_KNOWN_SKILLS: Set[str] = set(SKILL_ALIASES.values())

# Precompile sorted alias matchers (longest phrases first)
_SORTED_ALIASES = sorted(SKILL_ALIASES.keys(), key=len, reverse=True)
_ALIAS_PATTERNS: List[Tuple[str, str, re.Pattern[str], bool]] = [
    (
        alias,
        SKILL_ALIASES[alias],
        re.compile(rf"(?<![a-z0-9+#.]){re.escape(alias)}(?![a-z0-9+#.])", re.IGNORECASE),
        alias in _CASE_SENSITIVE_PROSE_ALIASES,
    )
    for alias in _SORTED_ALIASES
]


def normalize_skill_token(raw_token: str) -> str:
    """Map a skill string/alias to its canonical lowercase form."""
    cleaned = re.sub(r"\s+", " ", (raw_token or "").strip().lower())
    if not cleaned:
        return ""
    if cleaned in SKILL_ALIASES:
        return SKILL_ALIASES[cleaned]
    stripped = cleaned.rstrip(".,;:")
    return SKILL_ALIASES.get(stripped, stripped)


def extract_canonical_skills_from_text(text: str, allow_short_prose: bool = False) -> Set[str]:
    """Extract canonical skills mentioned inside free-form project/experience/query text."""
    if not text:
        return set()
    found: Set[str] = set()
    for alias, canonical, pattern, needs_case in _ALIAS_PATTERNS:
        if needs_case and not allow_short_prose:
            # Guard ultra-short tokens in free text: require exact uppercase (AI, ML, TF, ES, IR)
            # or title-case 'Go' / 'R' / 'C' so English words like 'go', 'is', 'as' don't trigger.
            for m in pattern.finditer(text):
                matched = m.group(0)
                if alias in ("go", "r", "c") and matched == alias.title():
                    found.add(canonical)
                    break
                elif matched.isupper() and len(matched) >= 2:
                    found.add(canonical)
                    break
            continue
        if pattern.search(text):
            found.add(canonical)
    return found


def _iter_skill_strings(skills_field: Any, include_coursework: bool = False) -> Iterable[str]:
    if isinstance(skills_field, dict):
        for cat, items in skills_field.items():
            if not include_coursework and "coursework" in str(cat).lower():
                continue
            if isinstance(items, list):
                for item in items:
                    yield str(item)
            elif items:
                yield str(items)
    elif isinstance(skills_field, list):
        for item in skills_field:
            yield str(item)
    elif isinstance(skills_field, str) and skills_field.strip():
        for part in re.split(r"[,;|]+", skills_field):
            if part.strip():
                yield part.strip()


def _extract_item_text(items: Any) -> List[str]:
    texts: List[str] = []
    for item in items or []:
        if isinstance(item, dict):
            parts = [str(v) for v in item.values() if v not in (None, "", [], {})]
            if parts:
                texts.append(" ".join(parts))
        elif item:
            texts.append(str(item))
    return texts


def extract_evidenced_skills(resume_data: Dict[str, Any]) -> Set[str]:
    """Return canonical skills directly evidenced inside work_experience or projects."""
    evidenced: Set[str] = set()
    for section_key in ("work_experience", "projects"):
        for text in _extract_item_text(resume_data.get(section_key)):
            evidenced.update(extract_canonical_skills_from_text(text, allow_short_prose=False))
    return evidenced


def extract_canonical_skills(resume_data: Dict[str, Any]) -> List[str]:
    """Extract sorted canonical skill list from Skills, Work Experience, Projects, and Certifications."""
    canonical: Set[str] = set()

    # 1. Explicit Skills section (excluding explicit 'Coursework' categories)
    for raw_skill in _iter_skill_strings(resume_data.get("skills"), include_coursework=False):
        norm = normalize_skill_token(raw_skill)
        if norm:
            canonical.add(norm)
        # Also catch compound strings like "React.js / Next.js" or "Python 3 + FastAPI"
        canonical.update(extract_canonical_skills_from_text(raw_skill, allow_short_prose=True))

    # 2. Evidence from Work Experience, Projects, and Certifications (never Education coursework)
    for section_key in ("work_experience", "projects", "certifications"):
        for text in _extract_item_text(resume_data.get(section_key)):
            canonical.update(extract_canonical_skills_from_text(text, allow_short_prose=False))

    return sorted(canonical)


# ---------------------------------------------------------------------------
# Deterministic Years of Experience Calculation
# ---------------------------------------------------------------------------

def _parse_single_date(token: str, is_end: bool, as_of: date) -> Optional[int]:
    """Parse a date token into an integer month index (year * 12 + month)."""
    cleaned = re.sub(r"\s+", " ", (token or "").strip().lower()).rstrip(".")
    if not cleaned:
        return None
    if cleaned in ("present", "current", "now", "till date", "to date"):
        return as_of.year * 12 + as_of.month

    # YYYY-MM or MM/YYYY
    m_ym = re.fullmatch(r"((?:19|20)\d{2})-(0?[1-9]|1[0-2])", cleaned)
    if m_ym:
        y, mo = int(m_ym.group(1)), int(m_ym.group(2))
        return y * 12 + mo

    m_my = re.fullmatch(r"(0?[1-9]|1[0-2])/((?:19|20)\d{2})", cleaned)
    if m_my:
        mo, y = int(m_my.group(1)), int(m_my.group(2))
        return y * 12 + mo

    # Month YYYY (e.g. "Jan 2021", "Sept, 2022")
    m_text = re.fullmatch(r"([a-z]+)\.?\s*,?\s*((?:19|20)\d{2})", cleaned)
    if m_text:
        mo = _MONTH_MAP.get(m_text.group(1))
        if mo is not None:
            return int(m_text.group(2)) * 12 + mo

    # Year only ("2022")
    m_year = re.fullmatch(r"((?:19|20)\d{2})", cleaned)
    if m_year:
        y = int(m_year.group(1))
        mo = 12 if is_end else 1
        cap = as_of.year * 12 + as_of.month
        return min(y * 12 + mo, cap) if is_end else (y * 12 + mo)

    return None


def compute_years_of_experience(
    work_experience: Any,
    as_of_date: Optional[date] = None,
) -> Optional[float]:
    """Compute non-overlapping total years of experience from parsed work_experience date ranges.

    Handles 'Present'/'Current' and merges overlapping role intervals. Returns None when
    no valid date ranges exist (missing or unparseable).
    """
    if not work_experience:
        return None
    as_of = as_of_date or date.today()
    cap_month = as_of.year * 12 + as_of.month
    intervals: List[Tuple[int, int]] = []

    for entry in work_experience:
        if isinstance(entry, dict):
            candidates = [
                entry.get("duration"),
                entry.get("Duration"),
                entry.get("dates"),
                entry.get("Dates"),
                entry.get("period"),
                entry.get("Period"),
            ]
            raw_text = " | ".join(str(c) for c in candidates if c)
            if not raw_text:
                raw_text = " ".join(str(v) for v in entry.values() if v)
        else:
            raw_text = str(entry or "")

        for match in _DURATION_RANGE_RE.finditer(raw_text):
            start_m = _parse_single_date(match.group(1), is_end=False, as_of=as_of)
            end_m = _parse_single_date(match.group(2), is_end=True, as_of=as_of)
            if start_m is None or end_m is None:
                continue
            end_m = min(end_m, cap_month)
            if start_m > cap_month or end_m < start_m:
                continue
            intervals.append((start_m, end_m))

    if not intervals:
        return None

    intervals.sort()
    merged: List[List[int]] = [[intervals[0][0], intervals[0][1]]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    total_months = sum((e - s + 1) for s, e in merged)
    return round(total_months / 12.0, 2)


# ---------------------------------------------------------------------------
# Deterministic GPA Scale Detection & Normalization (onto 4.0 Scale)
# ---------------------------------------------------------------------------

def normalize_gpa(gpa_raw: Any) -> Tuple[Optional[float], Optional[str]]:
    """Normalize a GPA string onto a 4.0 scale and return (gpa_normalized, detected_scale).

    Returns (None, None) when missing, zero, or ambiguous (e.g. bare '4.2' without '/5' or '/10').
    """
    if gpa_raw is None:
        return None, None
    text = str(gpa_raw).strip()
    if not text or text.lower() in ("0", "0.0", "none", "n/a", "na", "null", "unknown"):
        return None, None

    match = _GPA_EXPR_RE.search(text)
    if not match:
        return None, None

    try:
        val = float(match.group(1))
    except ValueError:
        return None, None
    if val <= 0:
        return None, None

    denom_str = match.group(2) or match.group(3)
    pct_sign = bool(match.group(4))

    if denom_str is not None:
        try:
            scale = float(denom_str)
        except ValueError:
            return None, None
        if scale in (4.0, 10.0, 100.0) and val <= scale:
            norm = round((val / scale) * 4.0, 3)
            scale_label = "4.0" if scale == 4.0 else ("10.0" if scale == 10.0 else "100.0")
            return norm, scale_label
        return None, None

    if pct_sign and val <= 100.0:
        return round((val / 100.0) * 4.0, 3), "100.0"

    # Bare number without explicit denominator:
    # - (0, 4.0]: standard 4.0 scale
    # - (4.0, 5.5]: AMBIGUOUS (could be /4.3, /5.0, German 1-5, or /10.0) -> store None!
    # - (5.5, 10.0]: standard 10.0 CGPA scale
    if val <= 4.0:
        return round(val, 3), "4.0"
    if val <= 5.5:
        return None, None
    if val <= 10.0:
        return round((val / 10.0) * 4.0, 3), "10.0"
    return None, None


# ---------------------------------------------------------------------------
# Phase 2 Resume Normalization Bundle & Query Classifier
# ---------------------------------------------------------------------------

def compute_phase2_fields(
    resume_data: Dict[str, Any],
    as_of_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Compute all Phase 2 normalized fields deterministically from already-stored JSON."""
    yoe = compute_years_of_experience(resume_data.get("work_experience"), as_of_date=as_of_date)
    gpa_norm, gpa_scale = normalize_gpa(resume_data.get("gpa"))
    skills_list = extract_canonical_skills(resume_data)
    return {
        "years_of_experience": yoe,
        "gpa_normalized": gpa_norm,
        "gpa_scale": gpa_scale,
        "canonical_skills": skills_list,
    }


def _extract_gpa_constraint(prompt_text: str, raw_gpa_field: Any) -> Tuple[Optional[float], bool]:
    """Extract normalized min GPA constraint on 4.0 scale and whether phrasing is explicit."""
    lower = (prompt_text or "").lower()
    explicit = False
    candidates: List[float] = []

    if re.search(r"\b(gpa|cgpa)\b", lower):
        clause_match = re.search(
            r"(?:gpa|cgpa)\s*(?:must\s+be|required|of|>=|>|above|at\s+least|min(?:imum)?)?\s*([^\.;\n]+)",
            lower,
        )
        clause = clause_match.group(1) if clause_match else lower
        explicit = bool(re.search(r"\b(above|min(?:imum)?|at\s+least|must|required)\b|>=|>", lower))
        for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*(?:/\s*(4(?:\.0)?|10(?:\.0)?|100(?:\.0)?)|out\s+of\s+(4(?:\.0)?|10(?:\.0)?))?",
            clause,
        ):
            val = float(m.group(1))
            denom = m.group(2) or m.group(3)
            expr = f"{val}/{denom}" if denom else str(val)
            norm, _ = normalize_gpa(expr)
            if norm is not None:
                candidates.append(norm)

    if not candidates and raw_gpa_field not in (None, "", "0", "0.0"):
        norm, _ = normalize_gpa(raw_gpa_field)
        if norm is not None:
            candidates.append(norm)
            explicit = bool(_MUST_HAVE_MARKERS.search(lower))

    if not candidates:
        return None, False
    # If alternatives exist (e.g. "3.7/4.0 or 8.5/10"), taking min honors "or"
    return min(candidates), explicit


def _extract_required_skill_clauses(prompt_text: str) -> List[str]:
    """Identify skills explicitly scoped inside must/required phrases."""
    required: List[str] = []
    patterns = (
        r"\b(?:required|must\s+have|mandatory|must)\s*[:\-]?\s*([^\.;\n]+)",
    )
    for pat in patterns:
        for match in re.finditer(pat, prompt_text or "", re.IGNORECASE):
            clause = match.group(1)
            # Stop clause at experience constraint words so years doesn't eat trailing optional text
            clause = re.split(r"\b(?:minimum|at\s+least)\s+\d+|\bexperience\b|,", clause, maxsplit=1, flags=re.I)[0]
            for s in sorted(extract_canonical_skills_from_text(clause, allow_short_prose=False)):
                if s not in required:
                    required.append(s)
    return required


def decompose_query_v2(
    prompt_text: str,
    extracted_prompt_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Normalize query terms and classify requirements into must_have vs nice_to_have.

    Defaults every criterion to nice_to_have unless explicit language ('must',
    'required', 'minimum N years', explicit GPA threshold) appears in prompt_text.
    """
    prompt_clean = prompt_text or ""

    # 1. Gather & canonicalize all skills from LLM extraction + prompt text
    all_skills_ordered: List[str] = []
    seen_skills: Set[str] = set()

    for raw_skill in extracted_prompt_info.get("skills") or []:
        norm = normalize_skill_token(str(raw_skill))
        if norm and norm not in seen_skills:
            seen_skills.add(norm)
            all_skills_ordered.append(norm)
        for sub in sorted(extract_canonical_skills_from_text(str(raw_skill), allow_short_prose=True)):
            if sub not in seen_skills:
                seen_skills.add(sub)
                all_skills_ordered.append(sub)

    for sub in sorted(extract_canonical_skills_from_text(prompt_clean, allow_short_prose=False)):
        if sub not in seen_skills:
            seen_skills.add(sub)
            all_skills_ordered.append(sub)

    # 2. Explicit must-have skill detection
    must_skills = _extract_required_skill_clauses(prompt_clean)
    for s in must_skills:
        if s not in seen_skills:
            seen_skills.add(s)
            all_skills_ordered.append(s)
    nice_skills = [s for s in all_skills_ordered if s not in set(must_skills)]

    # 3. Minimum years of experience detection ("minimum N years" -> must_have)
    min_years_must: Optional[float] = None
    min_years_nice: Optional[float] = None
    m_yoe = _MIN_YEARS_RE.search(prompt_clean)
    if m_yoe:
        num_str = m_yoe.group(1) or m_yoe.group(2)
        if num_str:
            min_years_must = float(num_str)
    else:
        m_pref = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b", prompt_clean, re.IGNORECASE)
        if m_pref:
            min_years_nice = float(m_pref.group(1))

    # 4. GPA constraint detection
    gpa_val, gpa_explicit = _extract_gpa_constraint(prompt_clean, extracted_prompt_info.get("gpa"))
    min_gpa_must = gpa_val if gpa_explicit else None
    min_gpa_nice = gpa_val if (gpa_val is not None and not gpa_explicit) else None

    return {
        "must_have": {
            "skills": must_skills,
            "min_years": min_years_must,
            "min_gpa_normalized": min_gpa_must,
        },
        "nice_to_have": {
            "skills": nice_skills,
            "min_years": min_years_nice,
            "min_gpa_normalized": min_gpa_nice,
            "work_experience": list(extracted_prompt_info.get("work_experience") or []),
            "education": list(extracted_prompt_info.get("education") or []),
            "certifications": list(extracted_prompt_info.get("certifications") or []),
            "projects": list(extracted_prompt_info.get("projects") or []),
        },
        "all_canonical_skills": all_skills_ordered,
    }
