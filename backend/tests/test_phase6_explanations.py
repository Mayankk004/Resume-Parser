"""Unit tests for Phase 6 relative score normalization, bands, relative cutoff, explanations, and legacy compat."""

from datetime import date
from pathlib import Path
import sys
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from models import Resume  # noqa: E402
from routes.resume import _score_candidate  # noqa: E402
from schemas import ResumeResponse, SearchResponse  # noqa: E402
from utils.bm25_search import BM25CandidateScore, FieldWeightedBM25Index  # noqa: E402
from utils.chunk_search import CandidateChunkScore  # noqa: E402
from utils.fused_search import (  # noqa: E402
    FusedConfig,
    compute_evidence_score_band,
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
        model_type="gemini",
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


class TestPhase6ExplanationsAndScores(unittest.TestCase):
    def test_evidence_based_score_band_never_strong_for_weak_top_result(self) -> None:
        chunk_strong = CandidateChunkScore(
            resume_id=1,
            score=0.95,
            best_chunk_id=1,
            best_chunk_type="project",
            best_chunk_snippet="Project: RAG Engine",
            best_raw_similarity=0.78,
            qualifying_chunk_count=1,
            best_chunk_title="RAG Engine",
        )
        bm25_strong = BM25CandidateScore(
            doc_id=1,
            resume=_make_resume(1, "Strong"),
            score=20.0,
            raw_field_scores={},
            matched_terms_by_field={"projects": ["python", "rag"]},
            matched_terms=["python", "rag"],
            skills_list_only_evidence=False,
            corroborated_terms=["python", "rag"],
        )

        self.assertEqual(
            compute_evidence_score_band(
                matched_must_haves=["python (evidenced)"],
                must_total=1,
                nice_ratio=0.80,
                nice_total=1.0,
                evidenced_skills=["python", "rag"],
                all_target_skill_count=2,
                chunk_res=chunk_strong,
                bm25_res=bm25_strong,
                skills_only_flag=False,
                unknown_fields=[],
                min_similarity=0.62,
            ),
            "Strong",
        )

        # Even if #1 (relative_score=100), weak evidence (skills-only or no chunk clearing floor) cannot be Strong
        self.assertEqual(
            compute_evidence_score_band(
                matched_must_haves=[],
                must_total=0,
                nice_ratio=0.35,
                nice_total=1.0,
                evidenced_skills=[],
                all_target_skill_count=1,
                chunk_res=chunk_strong,
                bm25_res=bm25_strong,
                skills_only_flag=True,
                unknown_fields=[],
                min_similarity=0.62,
            ),
            "Fair",
        )
        self.assertEqual(
            compute_evidence_score_band(
                matched_must_haves=["python (evidenced)"],
                must_total=1,
                nice_ratio=0.50,
                nice_total=1.0,
                evidenced_skills=["python"],
                all_target_skill_count=2,
                chunk_res=None,  # did not clear similarity floor
                bm25_res=bm25_strong,
                skills_only_flag=False,
                unknown_fields=[],
                min_similarity=0.62,
            ),
            "Good",
        )

        # End-to-end fused check: weak #1 candidate still gets relative_score=100.0 but band != "Strong"
        res_weak_only = _make_resume(
            99,
            "Weak Top Rank",
            skills={"AI": ["RAG", "LangChain"]},
            projects=[{"name": "Portfolio", "description": "Static HTML personal site."}],
        )
        out = run_fused_search(
            resumes=[res_weak_only],
            prompt_text="RAG Python FastAPI engineer",
            extracted_prompt_info={"skills": ["RAG", "Python", "FastAPI"]},
            bm25_index=FieldWeightedBM25Index([(99, res_weak_only)]),
            chunk_candidates=[
                CandidateChunkScore(
                    resume_id=99,
                    score=0.49,
                    best_chunk_id=99,
                    best_chunk_type="skills",
                    best_chunk_snippet="Skills: AI: RAG, LangChain",
                    best_raw_similarity=0.67,
                    qualifying_chunk_count=1,
                    best_chunk_title="Skills & Certifications",
                )
            ],
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual(out["results"][0].relative_score, 100.0)
        self.assertNotEqual(out["results"][0].score_band, "Strong")
        self.assertEqual(out["results"][0].score_band, "Fair")

    def test_relative_normalization_top_is_100_and_no_raw_percentages(self) -> None:
        res_top = _make_resume(
            1,
            "Top Match",
            skills={"Languages": ["Python"], "AI": ["RAG", "FastAPI"]},
            projects=[{"name": "Hybrid RAG", "description": "Built Python RAG service using FastAPI and pgvector."}],
            work_experience=[{"position": "AI Engineer", "duration": "Jan 2022 - Present", "description": "Production RAG APIs."}],
        )
        res_second = _make_resume(
            2,
            "Partial Match",
            skills={"Languages": ["Python"]},
            projects=[{"name": "CLI Tool", "description": "Simple Python script."}],
            work_experience=[{"position": "Intern", "duration": "Jun 2024 - Aug 2024", "description": "Assisted on backend tests."}],
        )
        resumes = [res_top, res_second]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.95,
                best_chunk_id=11,
                best_chunk_type="project",
                best_chunk_snippet="Project: Hybrid RAG. Built Python RAG service using FastAPI and pgvector.",
                best_raw_similarity=0.82,
                qualifying_chunk_count=2,
                best_chunk_title="Hybrid RAG",
            )
        ]

        out = run_fused_search(
            resumes=resumes,
            prompt_text="Python developer with RAG and FastAPI",
            extracted_prompt_info={"skills": ["Python", "RAG", "FastAPI"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(relative_cutoff_enabled=False, as_of_date=date(2026, 11, 30)),
        )
        results = out["results"]
        self.assertEqual(len(results), 2)
        first, second = results[0], results[1]
        self.assertEqual(first.relative_score, 100.0)
        self.assertEqual(first.match_score, 100.0)
        self.assertEqual(first.score_band, "Strong")
        self.assertEqual(first.score_label, "Relative to this search")
        # semantic_score zeroed in fused mode so raw cosine % is never displayed
        self.assertEqual(first.semantic_score, 0.0)
        self.assertLess(second.relative_score, 100.0)
        self.assertIn(second.score_band, ("Good", "Fair"))

    def test_relative_cutoff_drops_low_scoring_tail_and_flag_disables(self) -> None:
        res_top = _make_resume(
            1,
            "Strong Candidate",
            skills={"Languages": ["Python"], "AI": ["RAG"]},
            projects=[{"name": "Enterprise RAG", "description": "Python RAG search platform."}],
            work_experience=[{"position": "Senior ML Engineer", "duration": "Jan 2021 - Present", "description": "RAG retrieval."}],
        )
        res_weak = _make_resume(
            2,
            "Single Ranker Weak",
            skills={"Languages": ["Python"]},
            work_experience=[{"position": "Analyst", "duration": "Jan 2022 - Present", "description": "Occasional python scripting."}],
        )
        resumes = [res_top, res_weak]
        bm25 = FieldWeightedBM25Index([(r.id, r) for r in resumes])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.92,
                best_chunk_id=10,
                best_chunk_type="project",
                best_chunk_snippet="Project: Enterprise RAG. Python RAG search platform.",
                best_raw_similarity=0.80,
                qualifying_chunk_count=1,
                best_chunk_title="Enterprise RAG",
            )
        ]

        # With OR spread cutoff (bm25>=0.35x or chunk>=top-0.12) enabled, weak single-ranker candidate is dropped
        out_cut = run_fused_search(
            resumes=resumes,
            prompt_text="Python RAG engineer",
            extracted_prompt_info={"skills": ["Python", "RAG"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(relative_cutoff_enabled=True, relative_cutoff_ratio=0.35, as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual([r.resume.id for r in out_cut["results"]], [1])
        self.assertTrue(any(e["id"] == 2 and e["stage"] == "relative_cutoff" for e in out_cut["excluded_candidates"]))

        # Disabling relative_cutoff_enabled keeps weak candidate
        out_nocut = run_fused_search(
            resumes=resumes,
            prompt_text="Python RAG engineer",
            extracted_prompt_info={"skills": ["Python", "RAG"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(relative_cutoff_enabled=False, as_of_date=date(2026, 11, 30)),
        )
        self.assertEqual([r.resume.id for r in out_nocut["results"]], [1, 2])

    def test_explanation_fields_and_flags_populated(self) -> None:
        res = _make_resume(
            1,
            "Undated Engineer",
            skills={"Backend": ["Python", "FastAPI"], "Data": ["Docker"]},
            work_experience=[{"position": "Developer", "description": "Built FastAPI service."}],
            education=[{"degree": "B.S. CS", "institution": "State Tech"}],
        )
        bm25 = FieldWeightedBM25Index([(1, res)])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.88,
                best_chunk_id=55,
                best_chunk_type="experience",
                best_chunk_snippet="Experience: Developer. Built FastAPI service.",
                best_raw_similarity=0.74,
                qualifying_chunk_count=1,
                best_chunk_title="Developer",
            )
        ]

        out = run_fused_search(
            resumes=[res],
            prompt_text="required: Python backend minimum 3 years with FastAPI",
            extracted_prompt_info={"skills": ["Python", "FastAPI"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(unknown_policy="include_with_penalty", as_of_date=date(2026, 11, 30)),
        )
        item = out["results"][0]
        self.assertTrue(any("python" in m for m in item.matched_must_haves))
        self.assertTrue(any("fastapi" in m for m in item.matched_nice_to_haves))
        self.assertTrue(any(t["term"] == "fastapi" and "experience" in t["sections"] for t in item.top_matching_terms))
        self.assertEqual(item.best_chunk["type"], "experience")
        self.assertEqual(item.best_chunk["title"], "Developer")
        self.assertIn("Built FastAPI service", item.best_chunk["snippet"])
        self.assertTrue(item.applied_filters["passed_relative_cutoff"])
        self.assertIn("unknown years of experience", item.flags)
        self.assertTrue(bool(item.why_matched))

    def test_skills_list_only_flag_when_evidence_via_chunk_only(self) -> None:
        res_stuffed = _make_resume(
            1,
            "Skills Stuffed",
            skills={"AI": ["RAG", "LangChain"]},
            projects=[{"name": "Blog", "description": "Built static HTML blog."}],
        )
        bm25 = FieldWeightedBM25Index([(1, res_stuffed)])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.52,
                best_chunk_id=99,
                best_chunk_type="skills",
                best_chunk_snippet="Skills: AI: RAG, LangChain",
                best_raw_similarity=0.68,
                qualifying_chunk_count=1,
                best_chunk_title="Skills & Certifications",
            )
        ]
        out = run_fused_search(
            resumes=[res_stuffed],
            prompt_text="RAG engineer",
            extracted_prompt_info={"skills": ["RAG"]},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(as_of_date=date(2026, 11, 30)),
        )
        item = out["results"][0]
        self.assertIn("skills-list-only evidence", item.flags)

    def test_legacy_mode_compatibility_unchanged(self) -> None:
        res = _make_resume(
            1,
            "Legacy Candidate",
            skills={"Languages": ["Python"]},
            projects=[{"name": "Web App", "description": "Python app"}],
        )
        item = _score_candidate(
            resume=res,
            extracted_prompt_info={"skills": ["Python"]},
            semantic_similarity=0.80,
            prompt_text="Python developer",
        )
        # Legacy mode retains percentage match_score & semantic_score and leaves Phase 6 relative fields unset
        self.assertAlmostEqual(item.match_score, 90.0, places=1)
        self.assertAlmostEqual(item.semantic_score, 80.0, places=1)
        self.assertIsNone(item.relative_score)
        self.assertIsNone(item.score_band)
        self.assertEqual(item.flags, [])
        resp = SearchResponse(query="Python developer", total_candidates=1, results=[item])
        self.assertEqual(resp.search_mode, "legacy")
        self.assertFalse(resp.is_relative_scoring)
        self.assertIsNone(resp.results_note)

    def test_checkpoint3_fixes_gpa_scale_yoe_and_no_false_role_match(self) -> None:
        cand_10_scale = _make_resume(
            1,
            "Ten Scale",
            skills={"Backend": ["Python", "FastAPI"]},
            work_experience=[{"position": "Backend Developer", "duration": "2022 - Present", "description": "Built FastAPI services."}],
            gpa="8.7",
        )
        cand_4_low = _make_resume(
            2,
            "Low Four Scale",
            skills={"Backend": ["Python", "FastAPI"]},
            work_experience=[{"position": "Backend Engineer", "duration": "2021 - Present", "description": "Built FastAPI services."}],
            gpa="3.5/4.0",
        )
        bm25 = FieldWeightedBM25Index([(1, cand_10_scale), (2, cand_4_low)])
        chunks = [
            CandidateChunkScore(
                resume_id=1,
                score=0.80,
                best_chunk_id=1,
                best_chunk_type="experience",
                best_chunk_snippet="Built FastAPI services.",
                best_raw_similarity=0.72,
                qualifying_chunk_count=1,
                best_chunk_title="Backend Developer",
            ),
            CandidateChunkScore(
                resume_id=2,
                score=0.80,
                best_chunk_id=2,
                best_chunk_type="experience",
                best_chunk_snippet="Built FastAPI services.",
                best_raw_similarity=0.72,
                qualifying_chunk_count=1,
                best_chunk_title="Backend Engineer",
            ),
        ]

        # 8.7/10 passes 8.5/10 directly on 10.0 scale; 3.5/4.0 fails 3.7/4.0 despite 3.40 linear norm
        gpa_out = run_fused_search(
            resumes=[cand_10_scale, cand_4_low],
            prompt_text="Backend Python engineer with GPA above 3.7/4.0 or 8.5/10",
            extracted_prompt_info={"skills": ["Python"], "work_experience": ["Backend Engineer"], "gpa": "3.7"},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(as_of_date=date(2026, 12, 1)),
        )
        self.assertEqual([r.resume.id for r in gpa_out["results"]], [1])
        self.assertTrue(any("8.7/10.0 >= 8.5/10.0" in m for m in gpa_out["results"][0].matched_must_haves))

        # Generic developer<->engineer + 10 years experience yields 0 results for Kernel Developer
        kernel_out = run_fused_search(
            resumes=[cand_10_scale, cand_4_low],
            prompt_text="rust kernel developer with 10 years experience",
            extracted_prompt_info={"skills": ["Rust"], "work_experience": ["Kernel Developer"], "gpa": "0"},
            bm25_index=bm25,
            chunk_candidates=chunks,
            to_response_fn=_to_resp,
            top_k=5,
            config=FusedConfig(as_of_date=date(2026, 12, 1)),
        )
        self.assertEqual(kernel_out["results"], [])


if __name__ == "__main__":
    unittest.main()
