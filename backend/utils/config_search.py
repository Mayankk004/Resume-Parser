"""Central configuration for Resume Parser v2/v3 search weights, policies, and stopwords."""

from __future__ import annotations

import os
from typing import Dict, FrozenSet

DEFAULT_SEARCH_MODE = "legacy"
DEFAULT_UNKNOWN_FIELD_POLICY = "include_with_penalty"

# BM25F-style per-field weights (projects/experience/titles >> skills >> education)
BM25_FIELD_WEIGHTS: Dict[str, float] = {
    "projects": 3.4,
    "titles": 3.2,
    "experience": 3.0,
    "skills": 0.65,
    "education": 0.30,
    "summary": 0.25,
}

# Phase 4 per-section chunked embedding weights & aggregation
CHUNK_TYPE_WEIGHTS: Dict[str, float] = {
    "project": 1.00,
    "experience": 0.95,
    "skills": 0.72,
    "education": 0.60,
    "summary": 0.45,
}
CHUNK_SECOND_BEST_WEIGHT: float = 0.30
CHUNK_MIN_SIMILARITY: float = 0.62
CHUNK_RETRIEVAL_TOP_K: int = 100
CHUNK_BATCH_SIZE: int = 20

# Phase 5 rank fusion (weighted RRF + nice-to-have boost + minimum-evidence cutoff)
FUSED_RRF_K: int = 60
FUSED_BM25_WEIGHT: float = 0.8
FUSED_CHUNK_WEIGHT: float = 1.2
FUSED_BM25_TOP_N: int = 50
FUSED_CHUNK_TOP_N: int = 50
FUSED_NICE_TO_HAVE_BOOST: float = 0.004
FUSED_MIN_EVIDENCE_CUTOFF_ENABLED: bool = True
FUSED_RELATIVE_CUTOFF_ENABLED: bool = True
FUSED_SPREAD_BM25_RATIO: float = 0.25
FUSED_SPREAD_CHUNK_RATIO: float = 0.65
FUSED_UNKNOWN_PENALTY_FACTOR: float = 0.85

# BM25Okapi hyperparameters (moderate b=0.35 avoids short buzzword bios dominating richer resumes)
BM25_OKAPI_K1: float = 1.5
BM25_OKAPI_B: float = 0.35

# Corroboration & skills-only penalties
BM25_CORROBORATED_SKILL_BONUS: float = 1.25  # bonus per term present in BOTH skills AND project/experience
BM25_SKILLS_ONLY_MULTIPLIER: float = 0.30    # applied when matched ONLY in skills/education (zero project/work/title evidence)

# Special compound tech tokens that must be preserved across punctuation splitting
PRESERVED_TECH_TOKENS: FrozenSet[str] = frozenset({
    "c++",
    "c#",
    ".net",
    "asp.net",
    "node.js",
    "next.js",
    "react.js",
    "vue.js",
    "nuxt.js",
    "ci/cd",
    "scikit-learn",
    "tailwind css",
    "spring boot",
    "apache spark",
    "github actions",
    "information retrieval",
    "machine learning",
    "deep learning",
    "computer vision",
    "learning to rank",
    "qa automation",
    "vector search",
})

# Generic standalone role/seniority titles excluded from standalone lexical/phrase matching
GENERIC_ROLE_WORDS: FrozenSet[str] = frozenset({
    "engineer", "engineers", "developer", "developers", "dev", "devs",
    "programmer", "programmers", "coder", "coders",
    "senior", "sr", "junior", "jr", "staff", "lead", "principal",
    "intern", "associate", "guy", "type",
})

# Stopwords stripped at both index and query time
BM25_STOPWORDS: FrozenSet[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "based", "be", "building", "by",
    "candidate", "candidates", "developing", "experience", "experienced", "for",
    "from", "good", "has", "have", "having", "in", "into", "is", "it",
    "looking", "managing", "min", "minimum", "must", "needed", "of", "on",
    "or", "over", "plus", "preferred", "require", "required", "requires",
    "resume", "resumes", "skilled", "skills", "strong", "that", "the", "this",
    "to", "use", "using", "with", "work", "working", "year", "years", "yrs",
})


def get_search_mode() -> str:
    mode = os.getenv("SEARCH_MODE", DEFAULT_SEARCH_MODE).strip().lower()
    return mode if mode in ("legacy", "v2", "bm25", "chunk", "fused") else DEFAULT_SEARCH_MODE


def get_unknown_field_policy() -> str:
    policy = os.getenv("UNKNOWN_FIELD_POLICY", DEFAULT_UNKNOWN_FIELD_POLICY).strip().lower()
    return policy if policy in ("include_with_penalty", "exclude") else DEFAULT_UNKNOWN_FIELD_POLICY
