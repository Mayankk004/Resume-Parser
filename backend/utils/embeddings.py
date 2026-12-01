"""Gemini 768-dim L2-normalized embeddings via the official google-genai SDK."""

import math
import os
import time
from typing import List, Sequence
from google import genai
from google.genai import types

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768


def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=api_key)


def l2_normalize(vector: List[float]) -> List[float]:
    """Manually L2-normalize an embedding vector using pure Python math."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


def generate_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    """Generate a 768-dim L2-normalized embedding using gemini-embedding-001."""
    client = _get_genai_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    values = list(response.embeddings[0].values)
    return l2_normalize(values)


def generate_document_embedding(text: str) -> List[float]:
    """Generate a RETRIEVAL_DOCUMENT embedding for a resume."""
    return generate_embedding(text, task_type="RETRIEVAL_DOCUMENT")


def generate_document_embeddings_batch(
    texts: Sequence[str],
    batch_size: int = 20,
    max_retries: int = 4,
) -> List[List[float]]:
    """Batch-embed document chunks with gemini-embedding-001 (768 dims) using retries."""
    items = [str(t) for t in texts]
    if not items:
        return []

    client = _get_genai_client()
    all_vectors: List[List[float]] = []

    for start in range(0, len(items), max(1, batch_size)):
        batch = items[start : start + max(1, batch_size)]
        delay = 1.5
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=EMBEDDING_DIM,
                    ),
                )
                if len(response.embeddings) != len(batch):
                    raise RuntimeError(
                        f"Batch embedding count mismatch: expected {len(batch)}, got {len(response.embeddings)}"
                    )
                for emb in response.embeddings:
                    all_vectors.append(l2_normalize(list(emb.values)))
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt > max_retries:
                    break
                time.sleep(delay)
                delay = min(delay * 2.0, 20.0)
        if last_exc is not None:
            raise last_exc
        if start + batch_size < len(items):
            time.sleep(0.15)

    return all_vectors


def generate_query_embedding(query: str) -> List[float]:
    """Generate a RETRIEVAL_QUERY embedding for a recruiter search prompt."""
    return generate_embedding(query, task_type="RETRIEVAL_QUERY")
