"""Pydantic schemas for API request validation, batch status, and search responses."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


class ResumeBase(BaseModel):
    name: str
    email: Optional[str] = None
    phone_number: Optional[str] = None
    skills: Union[Dict[str, Any], List[Any], None] = Field(default_factory=dict)
    work_experience: Optional[List[Any]] = Field(default_factory=list)
    education: Optional[List[Any]] = Field(default_factory=list)
    certifications: Optional[List[Any]] = Field(default_factory=list)
    projects: Optional[List[Any]] = Field(default_factory=list)
    gpa: Optional[str] = "0"
    years_of_experience: Optional[float] = None
    gpa_normalized: Optional[float] = None
    gpa_scale: Optional[str] = None
    canonical_skills: Optional[List[str]] = Field(default_factory=list)
    model_type: str = "gemini"
    status: str = "completed"
    error_message: Optional[str] = None
    file_name: Optional[str] = None
    storage_key: Optional[str] = None


class ResumeCreate(ResumeBase):
    pass


class ResumeResponse(ResumeBase):
    id: int
    pdf_url: Optional[str] = None
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class BatchFileStatus(BaseModel):
    file_name: str
    status: str  # queued | processing | completed | failed
    resume_id: Optional[int] = None
    candidate_name: Optional[str] = None
    error: Optional[str] = None


class BatchUploadResponse(BaseModel):
    batch_id: str
    files: List[BatchFileStatus]


class SearchRequest(BaseModel):
    user_prompt: str = Field(..., min_length=1, description="Natural language candidate search query")
    top_k: int = Field(default=5, ge=1, le=20)


class SearchMatchItem(BaseModel):
    resume: ResumeResponse
    match_score: float
    semantic_score: float
    keyword_score: int
    bm25_score: Optional[float] = None
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    matched_criteria: List[str] = Field(default_factory=list)
    evidenced_skills: List[str] = Field(default_factory=list)
    matched_terms_by_field: Dict[str, List[str]] = Field(default_factory=dict)
    skills_list_only_evidence: bool = False
    unknown_fields: List[str] = Field(default_factory=list)
    chunk_score: Optional[float] = None
    best_chunk_id: Optional[Union[int, str]] = None
    best_chunk_type: Optional[str] = None
    best_chunk_snippet: Optional[str] = None
    best_chunk_raw_similarity: Optional[float] = None
    rrf_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    chunk_rank: Optional[int] = None
    nice_to_have_boost: Optional[float] = None
    applied_filters: Dict[str, Any] = Field(default_factory=dict)
    relative_score: Optional[float] = None
    score_band: Optional[str] = None
    score_label: Optional[str] = None
    matched_must_haves: List[str] = Field(default_factory=list)
    matched_nice_to_haves: List[str] = Field(default_factory=list)
    top_matching_terms: List[Dict[str, Any]] = Field(default_factory=list)
    best_chunk: Optional[Dict[str, Any]] = None
    flags: List[str] = Field(default_factory=list)
    why_matched: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    search_mode: str = "legacy"
    extracted_criteria: Dict[str, Any] = Field(default_factory=dict)
    query_classification: Optional[Dict[str, Any]] = None
    excluded_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    total_candidates: int = 0
    requested_top_k: Optional[int] = None
    is_relative_scoring: bool = False
    results_note: Optional[str] = None
    results: List[SearchMatchItem] = Field(default_factory=list)
    message: Optional[str] = None
