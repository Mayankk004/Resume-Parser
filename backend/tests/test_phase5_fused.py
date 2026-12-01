"""Unit tests for Phase 5 fused ranking, RRF math, filters, evidence cutoff, unknown policy, and logging."""

from datetime import date
import logging
from pathlib import Path
import sys
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from models import Resume  # noqa: E402
from schemas import ResumeResponse  # noqa: E402
from utils.bm25_search import FieldWeightedBM25Index, is_thin_summary_bio  # noqa: E402
from utils.chunk_search import CandidateChunkScore  # noqa: E402
from utils.chunker import is_thin_summary_data  # noqa: E402
from utils.fused_search import (  # noqa: E402
    FusedConfig,
    passes_minimum_evidence_cutoff,
    run_fused_search,
)


def _make_resume(
    rid: int,
    name: str,
    skills=None,
    work_experience=None,
    projects=None,
    education=None,
    certifications=None,
    gpa=None,
) -> Resume:
    return Resume(
        id=rid,
        name=name,
        email=f"cand{rid}@example.com",
        phone_number="555-0100",
        skills=skills or {},
        work_experience=work_experience or [],
        projects=projects or [],
        education=education or [],
        certifications=certifications or [],
        gpa=gpa,
        status="completed",
    )


def _to_resp(r: Resume) -> ResumeResponse:
    return ResumeResponse(
        id=r.id,
        name=r.name,
        email=r.email,
        phone_number=r.phone_number,
        skills=r.skills,
        work_experience=r.work_experience,
        education=r.education,
        certifications=r.certifications,
        projects=r.projects,
        gpa=r.gpa,
        status=r.status,
    )


class TestPhase5FusedSearch(unittest.TestCase):
    def test_weighted_rrf_math_and_explanation_fields(self) -> None:
        res_both = _make_resume(
            1,
            "Both Strong",
            skills={"Languages": ["Python"], "AI": ["RAG"]},
            projects=[{"name": "RAG Search", "description": "Built hybrid RAG retrieval with Python and FastAPI."}],
            work_experience=[{"position": "ML Engineer", "duration": "Jan 2023 - Present", "description": "Production RAG service."}],
        )
        res_bm_only = _make_resume(
            2,
            "Lexical Only",
            skills={"Languages": ["Python"]},
            projects=[{"name": "RAG Demo", "description": "Implemented RAG retrieval pipeline."}],
            work_experience=[{"position": "Developer", "duration": "Jan 2024 - Present", "description": "Python API work."}],
        )
        resumes = [res_both, res_bm_only]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.92,
                best_chunk_id=101,
                best_chunk_type="project",
                best_chunk_snippet="Project: RAG Search. Built hybrid RAG retrieval...",
                best_raw_similarity=0.78,
                qualifying_chunk_count=2,
            )
        ]

        cfg = FusedConfig(
            rrf_k=60,
            bm25_weight=1.0,
            chunk_weight=1.0,
            nice_to_have_boost=0.0,
            min_similarity=0.60,
            relative_cutoff_enabled=False,
            as_of_date=date(2026, 11, 30),
        )
        out = run_fused_search(
            resumes=resumes,
            prompt_text="Python RAG engineer",
            extracted_prompt_info={"skills": ["Python", "RAG"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=cfg,
        )
        results = out["results"]
        self.assertEqual(len(results), 2)
        first = results[0]
        self.assertEqual(first.resume.id, 1)
        expected_rrf = round((1.0 / (60 + 1)) + (1.0 / (60 + 1)), 6)
        self.assertAlmostEqual(first.rrf_score, expected_rrf, places=6)
        self.assertEqual(first.bm25_rank, 1)
        self.assertEqual(first.chunk_rank, 1)
        self.assertEqual(first.best_chunk_id, 101)
        self.assertTrue(first.applied_filters["passed_must_have"])
        self.assertIn("projects", first.matched_terms_by_field)

    def test_must_have_filters_applied_before_rrf_ranking(self) -> None:
        res_ineligible = _make_resume(
            1,
            "High Rank No Python",
            skills={"Languages": ["Go"]},
            projects=[{"name": "RAG Engine", "description": "Built RAG vector search engine in Go."}],
            work_experience=[{"position": "Senior Engineer", "duration": "Jan 2019 - Present", "description": "RAG platform."}],
        )
        res_eligible = _make_resume(
            2,
            "Python Qualified",
            skills={"Languages": ["Python"]},
            projects=[{"name": "Doc RAG", "description": "RAG assistant in Python."}],
            work_experience=[{"position": "Backend Engineer", "duration": "Jan 2020 - Present", "description": "Built RAG APIs."}],
        )
        resumes = [res_ineligible, res_eligible]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.95,
                best_chunk_id=10,
                best_chunk_type="project",
                best_chunk_snippet="Project: RAG Engine...",
                best_raw_similarity=0.81,
                qualifying_chunk_count=1,
            ),
            CandidateChunkScore(
                resume_id=2,
                score=0.80,
                best_chunk_id=20,
                best_chunk_type="project",
                best_chunk_snippet="Project: Doc RAG...",
                best_raw_similarity=0.73,
                qualifying_chunk_count=1,
            ),
        ]
        cfg = FusedConfig(min_similarity=0.60, nice_to_have_boost=0.0, as_of_date=date(2026, 11, 30))
        out = run_fused_search(
            resumes=resumes,
            prompt_text="required: Python RAG engineer minimum 3 years",
            extracted_prompt_info={"skills": ["Python", "RAG"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=cfg,
        )
        self.assertEqual([r.resume.id for r in out["results"]], [2])
        # After pre-filtering id=1, id=2 takes rank 1 in both BM25 and Chunk lists!
        self.assertEqual(out["results"][0].bm25_rank, 1)
        self.assertEqual(out["results"][0].chunk_rank, 1)
        excl_ids = [e["id"] for e in out["excluded_candidates"]]
        self.assertIn(1, excl_ids)

    def test_minimum_evidence_cutoff_drops_skills_only_and_returns_fewer_than_top_k(self) -> None:
        res_evidenced = _make_resume(
            1,
            "Evidenced",
            skills={"Tools": ["Kubernetes"]},
            projects=[{"name": "Cluster Ops", "description": "Managed Kubernetes production workloads."}],
        )
        res_stuffed = _make_resume(
            2,
            "Stuffed Skills Only",
            skills={"Cloud": ["Kubernetes", "Docker", "Terraform"]},
            projects=[{"name": "Blog App", "description": "Simple static website with CSS."}],
        )
        resumes = [res_evidenced, res_stuffed]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])

        # With cutoff ON and no chunk above calibrated floor for id=2, only 1 result returns for top_k=5
        out_cut = run_fused_search(
            resumes=resumes,
            prompt_text="Kubernetes engineer",
            extracted_prompt_info={"skills": ["Kubernetes"]},
            bm25_index=bm25,
            chunk_candidates=[],
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(min_evidence_cutoff=True, relative_cutoff_enabled=False, min_similarity=0.60, as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual([r.resume.id for r in out_cut["results"]], [1])
        self.assertLess(len(out_cut["results"]), 5)
        self.assertTrue(
            any(e["id"] == 2 and e["stage"] == "min_evidence_cutoff" for e in out_cut["excluded_candidates"])
        )

        # Disabling flag keeps stuffed skills-only candidate in pool
        out_nocut = run_fused_search(
            resumes=resumes,
            prompt_text="Kubernetes engineer",
            extracted_prompt_info={"skills": ["Kubernetes"]},
            bm25_index=bm25,
            chunk_candidates=[],
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(min_evidence_cutoff=False, relative_cutoff_enabled=False, min_similarity=0.60, as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual([r.resume.id for r in out_nocut["results"]], [1, 2])

    def test_top_k_not_capped_at_5_in_fused_mode(self) -> None:
        resumes = [
            _make_resume(
                i,
                f"Cand {i}",
                skills={"Languages": ["Python"]},
                projects=[{"name": f"Proj {i}", "description": f"Built Python FastAPI microservice #{i}."}],
            )
            for i in range(1, 8)
        ]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])
        out = run_fused_search(
            resumes=resumes,
            prompt_text="Python FastAPI microservice",
            extracted_prompt_info={"skills": ["Python", "FastAPI"]},
            bm25_index=bm25,
            chunk_candidates=[],
            to_response_fn=_to_resp,
            top_k=7,
            config=FusedConfig(as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual(len(out["results"]), 7)

    def test_unknown_field_policy_include_with_penalty_vs_exclude(self) -> None:
        res_known = _make_resume(
            1,
            "Known GPA",
            skills={"Languages": ["Python"]},
            projects=[{"name": "API", "description": "Python FastAPI backend."}],
            gpa="3.8/4.0",
        )
        res_ambiguous = _make_resume(
            2,
            "Ambiguous GPA",
            skills={"Languages": ["Python"]},
            projects=[{"name": "API 2", "description": "Python FastAPI distributed backend service."}],
            gpa="4.2",
        )
        resumes = [res_known, res_ambiguous]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])

        out_pen = run_fused_search(
            resumes=resumes,
            prompt_text="Python backend required GPA minimum 3.5",
            extracted_prompt_info={"skills": ["Python"], "gpa": "3.5"},
            bm25_index=bm25,
            chunk_candidates=[],
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(unknown_policy="include_with_penalty", as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual([r.resume.id for r in out_pen["results"]], [1, 2])
        self.assertEqual(out_pen["results"][1].unknown_fields, ["gpa_normalized"])

        out_excl = run_fused_search(
            resumes=resumes,
            prompt_text="Python backend required GPA minimum 3.5",
            extracted_prompt_info={"skills": ["Python"], "gpa": "3.5"},
            bm25_index=bm25,
            chunk_candidates=[],
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(unknown_policy="exclude", as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual([r.resume.id for r in out_excl["results"]], [1])
        self.assertTrue(any(e["id"] == 2 and e["stage"] == "must_have_filter" for e in out_excl["excluded_candidates"]))

    def test_is_thin_summary_bio_only_fires_when_near_empty_and_logs(self) -> None:
        rich = _make_resume(
            1,
            "Rich Profile",
            projects=[{"name": "Search", "description": "Built hybrid BM25 and vector retrieval."}],
            education=[{"degree": "B.S. CS", "institution": "Tech U"}],
            work_experience=[{"position": "Engineer", "description": "Built systems."}],
        )
        thin = _make_resume(
            2,
            "Buzzword Consultant Bio",
            skills={"Keywords": ["AI", "RAG", "LLM"]},
            work_experience=[{"position": "AI Consultant", "description": "AI RAG strategy advisor."}],
        )
        self.assertFalse(is_thin_summary_bio(rich))
        with self.assertLogs("utils.bm25_search", level=logging.INFO) as cm_bm25:
            self.assertTrue(is_thin_summary_bio(thin))
        self.assertTrue(any("Thin summary bio detected" in m for m in cm_bm25.output))

        with self.assertLogs("utils.chunker", level=logging.INFO) as cm_chunk:
            self.assertTrue(is_thin_summary_data({"filename": "thin.pdf", "work_experience": thin.work_experience}))
        self.assertTrue(any("Thin summary bio detected" in m for m in cm_chunk.output))


if __name__ == "__main__":
    unittest.main()
