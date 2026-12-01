"""Unit tests for Phase 4 per-section chunking, aggregation, weights, floor, and pending fallback."""

from pathlib import Path
import sys
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import Base  # noqa: E402
from models import Resume, ResumeChunk  # noqa: E402
from utils.chunk_search import aggregate_chunk_hits, sync_resume_chunks_on_upsert  # noqa: E402
from utils.chunker import build_resume_chunks  # noqa: E402


class TestSectionChunker(unittest.TestCase):
    def test_chunks_by_section_with_prefixes_and_coursework_separation(self) -> None:
        data = {
            "skills": {
                "Backend": ["Python", "FastAPI"],
                "Relevant Coursework": ["RAG", "Kubernetes"],
            },
            "work_experience": [
                {
                    "company": "Acme AI",
                    "position": "Backend Engineer",
                    "duration": "Jan 2022 - Present",
                    "description": "Built FastAPI microservices and pgvector retrieval endpoints across distributed clusters.",
                }
            ],
            "projects": [
                {"name": "ContractIQ", "description": "Production hybrid RAG platform."},
                {"name": "EvalBench", "description": "Automated chunking sweep harness."},
            ],
            "education": [{"degree": "B.S. CS", "institution": "State Tech", "year": "2021"}],
            "certifications": ["AWS Developer"],
            "summary": "Backend and retrieval systems engineer.",
        }
        chunks = build_resume_chunks(data)
        types = [c["chunk_type"] for c in chunks]
        self.assertEqual(types, ["project", "project", "experience", "skills", "education", "summary"])
        self.assertTrue(chunks[0]["chunk_text"].startswith("Project: ContractIQ. Production hybrid RAG"))
        self.assertTrue(chunks[2]["chunk_text"].startswith("Experience: Backend Engineer at Acme AI"))
        self.assertNotIn("Kubernetes", chunks[3]["chunk_text"])  # Coursework routed to education
        self.assertIn("Kubernetes", chunks[4]["chunk_text"])
        self.assertTrue(chunks[5]["chunk_text"].startswith("Summary: Backend and retrieval"))

    def test_thin_bio_routes_to_summary_not_experience(self) -> None:
        bio_data = {
            "skills": {"Strategy": ["RAG", "LLMs"]},
            "work_experience": [
                {
                    "company": "Synergy Advisors",
                    "position": "AI Transformation Consultant",
                    "duration": "2023 - Present",
                    "description": "Advising executives on RAG adoption.",
                }
            ],
            "education": [],
            "certifications": [],
            "projects": [],
        }
        chunks = build_resume_chunks(bio_data)
        types = [c["chunk_type"] for c in chunks]
        self.assertNotIn("experience", types)
        self.assertNotIn("project", types)
        self.assertEqual(types, ["skills", "summary"])


class TestChunkAggregationAndWeights(unittest.TestCase):
    def test_max_plus_0_3_second_best_and_type_weights(self) -> None:
        # Multi-project candidate (two 0.80 project chunks) vs single-project candidate (one 0.80 project chunk)
        hits = [
            ("c1", "multi_proj", "project", "Project: RAG 1", 0.80),
            ("c2", "multi_proj", "project", "Project: RAG 2", 0.80),
            ("c3", "single_proj", "project", "Project: RAG 1", 0.80),
            ("c4", "skills_only", "skills", "Skills: RAG", 0.80),
            ("c5", "summary_only", "summary", "Summary: RAG", 0.80),
        ]
        agg = aggregate_chunk_hits(hits, min_similarity=0.45)
        by_id = {c.resume_id: c for c in agg}

        self.assertAlmostEqual(by_id["multi_proj"].score, 0.80 * 1.0 + 0.3 * 0.80 * 1.0, places=4)
        self.assertAlmostEqual(by_id["single_proj"].score, 0.80 * 1.0, places=4)
        self.assertGreater(by_id["multi_proj"].score, by_id["single_proj"].score)
        self.assertGreater(by_id["single_proj"].score, by_id["skills_only"].score)
        self.assertGreater(by_id["skills_only"].score, by_id["summary_only"].score)

    def test_similarity_floor_filters_weak_chunks(self) -> None:
        hits = [
            ("c1", "weak_cand", "project", "Project: Unrelated CSS site", 0.44),
            ("c2", "strong_cand", "experience", "Experience: Built RAG pipeline", 0.72),
        ]
        agg = aggregate_chunk_hits(hits, min_similarity=0.45)
        ids = [c.resume_id for c in agg]
        self.assertEqual(ids, ["strong_cand"])
        self.assertEqual(agg[0].best_chunk_id, "c2")
        self.assertEqual(agg[0].best_chunk_type, "experience")


class TestUploadPendingFallbackAndDeleteCascade(unittest.TestCase):
    def test_embedding_failure_marks_chunks_pending_without_failing_upload(self) -> None:
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(bind=engine)
        db = Session()
        try:
            resume = Resume(
                name="Test Candidate",
                email="test.cand@synthetic.example.com",
                skills={"Backend": ["Python", "FastAPI"]},
                work_experience=[],
                education=[],
                certifications=[],
                projects=[{"name": "FastAPI API", "description": "Backend service"}],
                gpa="3.8",
                model_type="gemini",
                status="completed",
                embedding=[0.1] * 768,
            )
            db.add(resume)
            db.commit()
            db.refresh(resume)

            def failing_embedder(texts, batch_size=20):
                raise RuntimeError("Simulated 429 quota exceeded")

            status = sync_resume_chunks_on_upsert(
                db,
                resume.id,
                {
                    "skills": resume.skills,
                    "work_experience": resume.work_experience,
                    "education": resume.education,
                    "certifications": resume.certifications,
                    "projects": resume.projects,
                },
                embed_batch_fn=failing_embedder,
            )
            self.assertEqual(status, "pending")
            stored_chunks = db.query(ResumeChunk).filter(ResumeChunk.resume_id == resume.id).all()
            self.assertEqual(len(stored_chunks), 2)
            self.assertTrue(all(c.status == "pending" and c.embedding is None for c in stored_chunks))
            # Legacy resume row and embedding remain untouched
            self.assertEqual(resume.status, "completed")
            self.assertIsNotNone(resume.embedding)

            # Deleting candidate chunks cleans up cleanly
            db.query(ResumeChunk).filter(ResumeChunk.resume_id == resume.id).delete()
            db.delete(resume)
            db.commit()
            self.assertEqual(db.query(ResumeChunk).count(), 0)
        finally:
            db.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
