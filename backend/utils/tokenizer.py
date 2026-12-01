"""Tech-aware tokenization and Phase 2 alias normalization for BM25 indexing and querying."""

from __future__ import annotations

import re
from typing import Dict, List

from utils.config_search import BM25_STOPWORDS, GENERIC_ROLE_WORDS
from utils.normalizer import SKILL_ALIASES, normalize_skill_token

# Preserve punctuated tech tokens intact before splitting on `/` or punctuation.
_COMPOUND_TECH_RE = re.compile(
    r"(?<![a-z0-9+#.])("
    r"c\+\+|c#|asp\.net|\.net|node\.js|next\.js|react\.js|vue\.js|nuxt\.js|ci/cd|scikit-learn|tailwind\s+css"
    r"|[a-z0-9]+(?:[._-][a-z0-9]+)*"
    r")(?![a-z0-9+#])",
    re.IGNORECASE,
)

# Normalize technical plural nouns without conflating unrelated developer/engineer titles.
_ROLE_WORD_MAP: Dict[str, str] = {
    "apis": "api",
    "clusters": "cluster",
    "pipelines": "pipeline",
    "systems": "system",
    "microservices": "microservice",
}

_ROLE_NOUN_SUFFIXES = frozenset({"engineer", "engineers", "developer", "developers", "dev", "devs"})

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
    - Removes stopwords and standalone generic role words (engineer, developer, senior, ...) so titles like
      'Kernel Developer' never match every unrelated engineer.
    - Emits normalized multi-word phrases and specific compound role titles (e.g. 'data_engineer', 'sre')
      when `include_phrases` is True.
    """
    if not text:
        return []

    raw_matches = [m.group(1) for m in _COMPOUND_TECH_RE.finditer(text)]
    # Sequence of (norm_token, is_generic_role) preserves word adjacency for compound role detection
    seq: List[tuple[str, bool]] = []
    unigrams: List[str] = []

    for tok in raw_matches:
        lower = tok.lower()
        if lower in BM25_STOPWORDS:
            continue
        if is_query and lower in ("project", "projects", "bio", "overview"):
            continue
        # Drop pure numeric tokens (e.g. "4", "10") unless meaningful tech ("c", "r")
        if re.fullmatch(r"\d+(?:\.\d+)?", lower):
            continue
        is_generic = lower in GENERIC_ROLE_WORDS
        norm = lower if is_generic else _normalize_single_token(lower)
        if not norm or norm in BM25_STOPWORDS:
            continue
        is_generic = is_generic or (norm in GENERIC_ROLE_WORDS)
        seq.append((norm, is_generic))
        if not is_generic:
            unigrams.append(norm)

    if not include_phrases or len(seq) < 2:
        return unigrams

    tokens: List[str] = list(unigrams)
    # Emit specific compound role phrases + multi-word skill aliases + domain bigrams
    for i in range(len(seq) - 1):
        w1, g1 = seq[i]
        w2, g2 = seq[i + 1]
        pair_space = f"{w1.replace('_', ' ')} {w2.replace('_', ' ')}"
        if pair_space in _MULTI_WORD_ALIASES:
            tokens.append(_MULTI_WORD_ALIASES[pair_space])
        elif not g1 and g2 and w2 in _ROLE_NOUN_SUFFIXES:
            # Preserve specific compound role titles (e.g. "data_engineer", "kernel_engineer", "backend_engineer")
            # while never emitting standalone generic role words like "engineer" or "developer".
            tokens.append(f"{w1}_engineer")
        elif not g1 and not g2 and w1 != w2:
            tokens.append(f"{w1}_{w2}")

    # Canonicalize "site reliability engineer" <-> "sre"
    for i in range(len(seq) - 2):
        w1, w2, w3 = seq[i][0], seq[i + 1][0], seq[i + 2][0]
        if (w1, w2, w3) == ("site", "reliability", "engineer"):
            tokens.append("site_reliability_engineer")
            tokens.append("sre")

    return tokens
