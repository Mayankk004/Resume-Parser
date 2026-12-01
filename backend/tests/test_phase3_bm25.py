"""Unit tests for Phase 3 tech tokenization, field-weighted BM25, and cache invalidation."""

from pathlib import Path
import sys
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import Base  # noqa: E402
from models import Resume  # noqa: E402
from utils.bm25_search import BM25IndexRegistry, FieldWeightedBM25Index  # noqa: E402
from utils.tokenizer import tokenize_tech_text  # noqa: E402


def _make_resume(
    rid: int,
    name: str,
    skills: dict,
    work_experience: list,
    projects: list,
    education: list | None = None,
) -> Resume:
    return Resume(
        id=rid,
        name=name,
        email=f"{name.lower().replace(' ', '.')}@synthetic.example.com",
        skills=skills,
        work_experience=work_experience,
        projects=projects,
        education=education or [],
        certifications=[],
        gpa="3.8",
        model_type="gemini",
        status="completed",
    )


class TestTechTokenizer(unittest.TestCase):
    def test_preserves_tech_tokens_and_strips_stopwords(self) -> None:
        toks = tokenize_tech_text("Experience with C++, C#, .NET, Node.js, CI/CD in production")
        self.assertIn("c++", toks)
        self.assertIn("c#", toks)
        self.assertIn(".net", toks)
        self.assertIn("node.js", toks)
        self.assertIn("ci/cd", toks)
        for sw in ("with", "in", "experience"):
            self.assertNotIn(sw, toks)

    def test_normalizes_aliases_and_phrases(self) -> None:
        toks = tokenize_tech_text("python3 postgres k8s nodejs apache spark", is_query=True)
        self.assertIn("python", toks)
        self.assertIn("postgresql", toks)
        self.assertIn("kubernetes", toks)
        self.assertIn("node.js", toks)
        self.assertIn("apache_spark", toks)

    def test_generic_role_words_excluded_while_specific_titles_preserved(self) -> None:
        kernel_toks = tokenize_tech_text("Rust Kernel Developer", include_phrases=True, is_query=True)
        self.assertIn("rust", kernel_toks)
        self.assertIn("kernel", kernel_toks)
        self.assertIn("kernel_engineer", kernel_toks)
        self.assertNotIn("developer", kernel_toks)
        self.assertNotIn("engineer", kernel_toks)

        backend_cand = _make_resume(
            10,
            "Backend Dev",
            skills={"Backend": ["Python", "FastAPI", "PostgreSQL"]},
            work_experience=[{"position": "Senior Backend Engineer", "description": "Built APIs in Python."}],
            projects=[],
        )
        sre_cand = _make_resume(
            11,
            "SRE Dev",
            skills={"Infra": ["Kubernetes", "Terraform"]},
            work_experience=[{"position": "Site Reliability Engineer", "description": "Managed Kubernetes clusters."}],
            projects=[],
        )
        data_cand = _make_resume(
            12,
            "Data Eng",
            skills={"Data": ["Spark", "Kafka", "Airflow"]},
            work_experience=[{"position": "Data Engineer", "description": "Built Spark ETL pipelines."}],
            projects=[],
        )

        idx = FieldWeightedBM25Index([(10, backend_cand), (11, sre_cand), (12, data_cand)])
        kernel_hits = idx.search("rust kernel developer")
        self.assertTrue(all(h.score == 0.0 and not h.matched_terms for h in kernel_hits))

        sre_hits = idx.search("kubernetes terraform SRE type")
        self.assertEqual([h.doc_id for h in sre_hits if h.score > 0], [11])
        self.assertIn("sre", sre_hits[0].matched_terms)

        data_hits = idx.search("data engineer spark kafka")
        self.assertEqual(data_hits[0].doc_id, 12)
        self.assertIn("data engineer", data_hits[0].matched_terms)


class TestFieldWeightedBM25(unittest.TestCase):
    def test_project_and_experience_evidence_outranks_skills_only_and_coursework(self) -> None:
        proj_cand = _make_resume(
            1,
            "Project Builder",
            skills={"Backend": ["Python", "RAG", "FastAPI"]},
            work_experience=[{"position": "AI Engineer", "description": "Built RAG pipelines in Python."}],
            projects=[{"name": "RAG Search", "description": "Hybrid RAG chunking and FastAPI retrieval."}],
        )
        skills_only_cand = _make_resume(
            2,
            "Skills Stuffer",
            skills={"Buzzwords": ["RAG", "FastAPI", "Kubernetes", "Spark"]},
            work_experience=[{"position": "Web Designer", "description": "WordPress templates and branding."}],
            projects=[{"name": "Bakery Site", "description": "HTML CSS layout."}],
        )
        coursework_cand = _make_resume(
            3,
            "Coursework Student",
            skills={"Relevant Coursework": ["RAG", "Information Retrieval"], "Languages": ["Java"]},
            work_experience=[{"position": "Helpdesk", "description": "Reset passwords."}],
            projects=[{"name": "CLI Todo", "description": "Console app in Java."}],
            education=[{"degree": "B.S. CS (Coursework: RAG)", "institution": "State U"}],
        )
        neutral_cand = _make_resume(
            4,
            "Mobile Eng",
            skills={"Mobile": ["Swift", "UIKit"]},
            work_experience=[{"position": "iOS Dev", "description": "Built iOS offline maps."}],
            projects=[{"name": "TrailApp", "description": "SwiftUI tracker."}],
        )

        idx = FieldWeightedBM25Index([
            ("proj", proj_cand),
            ("stuffed", skills_only_cand),
            ("course", coursework_cand),
            ("neutral", neutral_cand),
        ])
        results = idx.search("rag pipeline in python")
        by_id = {r.doc_id: r for r in results}

        self.assertEqual(results[0].doc_id, "proj")
        self.assertFalse(by_id["proj"].skills_list_only_evidence)
        self.assertIn("projects", by_id["proj"].matched_terms_by_field)
        self.assertIn("rag", by_id["proj"].matched_terms_by_field["projects"])
        self.assertIn("rag", by_id["proj"].corroborated_terms)

        # Skills-only and coursework-only must be flagged and scored clearly lower
        self.assertTrue(by_id["stuffed"].skills_list_only_evidence)
        self.assertTrue(by_id["course"].skills_list_only_evidence)
        self.assertGreater(by_id["proj"].score, by_id["stuffed"].score * 3)
        self.assertGreater(by_id["proj"].score, by_id["course"].score * 3)

    def test_alias_matching_across_skills_and_experience(self) -> None:
        alias_cand = _make_resume(
            1,
            "Alias Dev",
            skills={"Stack": ["python3", "postgres", "k8s"]},
            work_experience=[{"position": "Backend Developer", "description": "Built postgres APIs in python3."}],
            projects=[{"name": "API Gateway", "description": "Deployed on k8s clusters."}],
        )
        other_cand = _make_resume(
            2,
            "Sales Lead",
            skills={"CRM": ["Salesforce"]},
            work_experience=[{"position": "Account Executive", "description": "Closed B2B enterprise SaaS deals."}],
            projects=[],
        )
        idx = FieldWeightedBM25Index([("alias", alias_cand), ("sales", other_cand)])
        res = idx.search("Python engineer with PostgreSQL and Kubernetes")
        self.assertEqual(res[0].doc_id, "alias")
        self.assertGreater(res[0].score, 0.0)
        self.assertIn("python", res[0].matched_terms)
        self.assertIn("postgresql", res[0].matched_terms)
        self.assertIn("kubernetes", res[0].matched_terms)

    def test_index_registry_refreshes_on_upload_and_delete(self) -> None:
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        Session = sessionmaker(bind=engine)

        db = Session()
        try:
            r1 = _make_resume(
                1,
                "Alice",
                skills={"Tech": ["Rust", "Tokio"]},
                work_experience=[{"position": "Systems Eng", "description": "Rust Tokio services."}],
                projects=[],
            )
            db.add(r1)
            db.commit()

            registry = BM25IndexRegistry()
            idx1 = registry.get_index(db, lambda s: s.query(Resume))
            self.assertEqual(len(idx1.docs), 1)

            # Simulate upload without manual invalidate -> DB signature triggers rebuild automatically
            r2 = _make_resume(
                2,
                "Bob",
                skills={"Tech": ["Playwright", "Pytest"]},
                work_experience=[{"position": "SDET", "description": "E2E Playwright tests."}],
                projects=[],
            )
            db.add(r2)
            db.commit()
            idx2 = registry.get_index(db, lambda s: s.query(Resume))
            self.assertEqual(len(idx2.docs), 2)

            # Simulate deletion + explicit invalidate
            db.delete(r1)
            db.commit()
            registry.invalidate()
            idx3 = registry.get_index(db, lambda s: s.query(Resume))
            self.assertEqual(len(idx3.docs), 1)
            self.assertEqual(idx3.docs[0].resume.name, "Bob")
        finally:
            db.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
