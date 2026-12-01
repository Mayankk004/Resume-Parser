"""Tech-aware tokenization and Phase 2 alias normalization for BM25 indexing and querying."""

from __future__ import annotations

import re
from typing import Dict, List

from utils.config_search import BM25_STOPWORDS
from utils.normalizer import SKILL_ALIASES, normalize_skill_token

# Preserve punctuated tech tokens intact before splitting on `/` or punctuation.
_COMPOUND_TECH_RE = re.compile(
    r"(?<![a-z0-9+#.])("
    r"c\+\+|c#|asp\.net|\.net|node\.js|next\.js|react\.js|vue\.js|nuxt\.js|ci/cd|scikit-learn|tailwind\s+css"
    r"|[a-z0-9]+(?:[._-][a-z0-9]+)*"
    r")(?![a-z0-9+#])",
    re.IGNORECASE,
)

# Normalize generic seniority/role suffixes & common multi-word aliases at phrase level.
_ROLE_WORD_MAP: Dict[str, str] = {
    "developer": "engineer",
    "developers": "engineer",
    "engineers": "engineer",
    "apis": "api",
    "clusters": "cluster",
    "pipelines": "pipeline",
    "systems": "system",
    "microservices": "microservice",
}

_MULTI_WORD_ALIASES: Dict[str, str] = {
    k: v.replace(" ", "_")
    for k, v in SKILL_ALIASES.items()
    if " " in k
}


def _normalize_single_token(raw_tok: str) -> str:
    lower = re.sub(r"\s+", " ", raw_tok.strip().lower()).rstrip(".,;:")
    if not lower:
        return ""
    if lower in _ROLE_WORD_MAP:
        lower = _ROLE_WORD_MAP[lower]
    canon = normalize_skill_token(lower)
    return canon.replace(" ", "_")


def tokenize_tech_text(
    text: str,
    include_phrases: bool = True,
    is_query: bool = False,
) -> List[str]:
    """Tokenize resume or query text while preserving c++, c#, node.js, .net, ci/cd, and aliases.

    - Applies Phase 2 alias normalization (python3->python, postgres->postgresql, nodejs->node.js, k8s->kubernetes).
    - Removes stopwords such as 'in', 'with', 'experience' (plus query meta-words like 'project'/'resume' when querying).
    - Emits normalized multi-word phrase bigrams when `include_phrases` is True.
    """
    if not text:
        return []

    raw_matches = [m.group(1) for m in _COMPOUND_TECH_RE.finditer(text)]
    unigrams: List[str] = []

    for tok in raw_matches:
        lower = tok.lower()
        if lower in BM25_STOPWORDS:
            continue
        if is_query and lower in ("project", "projects", "bio", "overview"):
            continue
        # Drop pure trailing punctuation noise or single digits like "4", "0" unless meaningful tech ("c", "r")
        if re.fullmatch(r"\d+(?:\.\d+)?", lower):
            continue
        norm = _normalize_single_token(lower)
        if not norm or norm in BM25_STOPWORDS:
            continue
        unigrams.append(norm)

    if not include_phrases or len(unigrams) < 2:
        return unigrams

    tokens: List[str] = list(unigrams)
    # Emit known multi-word skill canonical phrases + adjacent bigrams
    for i in range(len(unigrams) - 1):
        w1, w2 = unigrams[i], unigrams[i + 1]
        pair_space = f"{w1.replace('_', ' ')} {w2.replace('_', ' ')}"
        if pair_space in _MULTI_WORD_ALIASES:
            tokens.append(_MULTI_WORD_ALIASES[pair_space])
        elif w1 != w2:
            tokens.append(f"{w1}_{w2}")

    return tokens
