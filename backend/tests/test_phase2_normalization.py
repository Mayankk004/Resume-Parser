"""Unit tests for Phase 2 skill/YoE/GPA normalization, query decomposition, and unknown policies."""

from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from models import Resume  # noqa: E402
from schemas import ResumeResponse  # noqa: E402
from utils.normalizer import (  # noqa: E402
    compute_phase2_fields,
    compute_years_of_experience,
    decompose_query_v2,
    extract_canonical_skills,
    extract_evidenced_skills,
    normalize_gpa,
    normalize_skill_token,
)
from utils.search_v2 import (  # noqa: E402
    evaluate_must_have_filters,
    get_search_mode,
    score_candidate_v2,
)

AS_OF = date(2026, 11, 30)
FIXTURES_PATH = BACKEND_DIR / "eval" / "fixtures" / "synthetic_resumes.json"


class TestSkillAndMetadataNormalization(unittest.TestCase):
    def setUp(self) -> None:
        with FIXTURES_PATH.open("r", encoding="utf-8") as f:
            self.fixtures = {x["fixture_id"]: x for x in json.load(f)}

    def test_skill_aliases_canonicalize_both_ways(self) -> None:
        self.assertEqual(normalize_skill_token("python3"), "python")
        self.assertEqual(normalize_skill_token("postgres"), "postgresql")
        self.assertEqual(normalize_skill_token("nodejs"), "node.js")
        self.assertEqual(normalize_skill_token("k8s"), "kubernetes")
        self.assertEqual(normalize_skill_token("tf"), "terraform")
        self.assertEqual(normalize_skill_token("react.js"), "react")

        syn15_skills = extract_canonical_skills(self.fixtures["syn_15"])
        self.assertIn("python", syn15_skills)
        self.assertIn("postgresql", syn15_skills)

    def test_coursework_and_keyword_stuffed_separation(self) -> None:
        # syn_04 puts RAG/K8s/Spark only under "Relevant Coursework"
        syn04_canonical = extract_canonical_skills(self.fixtures["syn_04"])
        self.assertNotIn("rag", syn04_canonical)
        self.assertNotIn("kubernetes", syn04_canonical)
        self.assertNotIn("apache spark", syn04_canonical)

        # syn_05 stuffs buzzwords in Skills, zero evidence in projects/work
        syn05_evidenced = extract_evidenced_skills(self.fixtures["syn_05"])
        self.assertNotIn("rag", syn05_evidenced)
        self.assertNotIn("kafka", syn05_evidenced)
        self.assertNotIn("kubernetes", syn05_evidenced)

    def test_years_of_experience_overlapping_and_missing(self) -> None:
        # syn_08 has Jan 2021 - Present AND Jun 2021 - Jun 2024 -> merged union ~5.92y, NOT ~9y
        yoe_syn08 = compute_years_of_experience(self.fixtures["syn_08"]["work_experience"], as_of_date=AS_OF)
        self.assertIsNotNone(yoe_syn08)
        self.assertAlmostEqual(yoe_syn08, 5.92, delta=0.1)

        # syn_06 has "Current" / "Several years" -> None
        self.assertIsNone(compute_years_of_experience(self.fixtures["syn_06"]["work_experience"], as_of_date=AS_OF))
        # syn_07 has "" -> None
        self.assertIsNone(compute_years_of_experience(self.fixtures["syn_07"]["work_experience"], as_of_date=AS_OF))
        # syn_20 is 4-month intern
        self.assertAlmostEqual(
            compute_years_of_experience(self.fixtures["syn_20"]["work_experience"], as_of_date=AS_OF),
            0.33,
            places=2,
        )

    def test_gpa_normalization_and_ambiguous_null(self) -> None:
        self.assertEqual(normalize_gpa("3.92/4.0"), (3.92, "4.0"))
        self.assertEqual(normalize_gpa("9.1"), (3.64, "10.0"))
        self.assertEqual(normalize_gpa("8.8 / 10.0"), (3.52, "10.0"))
        self.assertEqual(normalize_gpa("4.2"), (None, None))  # Ambiguous scale -> null
        self.assertEqual(normalize_gpa("0"), (None, None))
        self.assertEqual(normalize_gpa(None), (None, None))


class TestQueryClassificationAndPolicies(unittest.TestCase):
    def setUp(self) -> None:
        with FIXTURES_PATH.open("r", encoding="utf-8") as f:
            self.fixtures = {x["fixture_id"]: x for x in json.load(f)}

    def _to_orm(self, fid: str) -> Resume:
        item = self.fixtures[fid]
        p2 = compute_phase2_fields(item, as_of_date=AS_OF)
        return Resume(
            id=-1,
            name=item["name"],
            email=item["email"],
            phone_number=item["phone_number"],
            skills=item["skills"],
            work_experience=item["work_experience"],
            education=item["education"],
            certifications=item["certifications"],
            projects=item["projects"],
            gpa=item["gpa"],
            model_type="gemini",
            status="completed",
            **p2,
        )

    def test_search_mode_defaults_to_legacy(self) -> None:
        self.assertEqual(get_search_mode(), "legacy")

    def test_defaults_to_nice_to_have_unless_explicit(self) -> None:
        soft = decompose_query_v2(
            "Backend Python engineer with FastAPI and PostgreSQL",
            {"skills": ["Python", "FastAPI", "PostgreSQL"], "gpa": "0"},
        )
        self.assertEqual(soft["must_have"]["skills"], [])
        self.assertIsNone(soft["must_have"]["min_years"])
        self.assertIn("python", soft["nice_to_have"]["skills"])

        strict = decompose_query_v2(
            "Senior Backend Engineer: required Python and PostgreSQL, minimum 5 years experience",
            {"skills": ["Python", "PostgreSQL"], "gpa": "0"},
        )
        self.assertEqual(sorted(strict["must_have"]["skills"]), ["postgresql", "python"])
        self.assertEqual(strict["must_have"]["min_years"], 5.0)

    def test_unknown_field_policy_and_exclusion_reasons(self) -> None:
        syn06 = self._to_orm("syn_06")  # YoE is None ("Current" / "Several years")
        q_class = decompose_query_v2(
            "Backend engineer with minimum 3 years experience in Python and PostgreSQL",
            {"skills": ["Python", "PostgreSQL"], "gpa": "0"},
        )
        incl, reasons_incl, unk_incl, _ = evaluate_must_have_filters(
            syn06, q_class, unknown_policy="include_with_penalty", as_of_date=AS_OF
        )
        self.assertTrue(incl)
        self.assertEqual(reasons_incl, [])
        self.assertIn("years_of_experience", unk_incl)

        incl2, reasons2, _, _ = evaluate_must_have_filters(
            syn06, q_class, unknown_policy="exclude", as_of_date=AS_OF
        )
        self.assertFalse(incl2)
        self.assertTrue(any("Unknown years_of_experience" in r for r in reasons2))

        # Low GPA syn_11 excluded on explicit GPA floor, while ambiguous syn_35 penalized
        syn11 = self._to_orm("syn_11")
        syn35 = self._to_orm("syn_35")
        q_gpa = decompose_query_v2(
            "Backend Python engineer with strong GPA above 3.7/4.0 or 8.5/10 equivalent",
            {"skills": ["Python"], "gpa": "3.7"},
        )
        ok11, why11, _, _ = evaluate_must_have_filters(syn11, q_gpa, as_of_date=AS_OF)
        self.assertFalse(ok11)
        self.assertTrue(any("gpa_normalized" in r for r in why11))

        item35, excl35 = score_candidate_v2(
            syn35,
            {"skills": ["Python"], "gpa": "3.7"},
            0.70,
            "Backend Python engineer with strong GPA above 3.7/4.0 or 8.5/10 equivalent",
            to_response_fn=ResumeResponse.model_validate,
            query_classification=q_gpa,
            unknown_policy="include_with_penalty",
            as_of_date=AS_OF,
        )
        self.assertIsNone(excl35)
        self.assertIn("gpa_normalized", item35.unknown_fields)

    def test_per_scale_gpa_comparison_avoids_linear_conversion_penalty(self) -> None:
        q_gpa = decompose_query_v2(
            "Backend Python engineer with strong GPA above 3.7/4.0 or 8.5/10 equivalent",
            {"skills": ["Python"], "gpa": "3.7"},
        )
        self.assertEqual(q_gpa["must_have"]["min_gpa_by_scale"], {"4.0": 3.7, "10.0": 8.5})

        cand_87_10 = Resume(
            id=901,
            name="Ten Scale",
            email="ten@example.com",
            skills={"Languages": ["Python"]},
            work_experience=[],
            education=[],
            certifications=[],
            projects=[],
            gpa="8.7",
            model_type="gemini",
            status="completed",
            gpa_normalized=3.48,
            gpa_scale="10.0",
            canonical_skills=["python"],
        )
        ok_10, why_10, _, _ = evaluate_must_have_filters(cand_87_10, q_gpa, as_of_date=AS_OF)
        self.assertTrue(ok_10, why_10)

        cand_35_4 = Resume(
            id=902,
            name="Low Four",
            email="four@example.com",
            skills={"Languages": ["Python"]},
            work_experience=[],
            education=[],
            certifications=[],
            projects=[],
            gpa="3.5",
            model_type="gemini",
            status="completed",
            gpa_normalized=3.5,
            gpa_scale="4.0",
            canonical_skills=["python"],
        )
        ok_4, why_4, _, _ = evaluate_must_have_filters(cand_35_4, q_gpa, as_of_date=AS_OF)
        self.assertFalse(ok_4)
        self.assertTrue(any("3.5/4.0" in r for r in why_4))

    def test_yoe_phrasings_become_must_have(self) -> None:
        for prompt_text, expected in (
            ("need a backend guy who knows fastapi and postgres, 3+ yrs", 3.0),
            ("Python developer 4 yrs", 4.0),
            ("rust kernel developer with 10 years experience", 10.0),
            ("Backend engineer with 6 years of experience", 6.0),
        ):
            parsed = decompose_query_v2(prompt_text, {"skills": [], "gpa": "0"})
            self.assertEqual(parsed["must_have"]["min_years"], expected, prompt_text)

    def test_coursework_items_and_bare_prose_express_excluded(self) -> None:
        sales_mgr = {
            "skills": {"Languages": ["Python", "Java (coursework)"], "Tools": ["Salesforce", "Authentication (JWT, 2FA)"]},
            "work_experience": [
                {"position": "Sales Manager", "description": "Managed client accounts with express delivery commitments."}
            ],
            "projects": [],
            "certifications": [],
        }
        skills_sales = extract_canonical_skills(sales_mgr)
        self.assertIn("python", skills_sales)
        self.assertIn("authentication (jwt, 2fa)", skills_sales)
        self.assertNotIn("2fa)", skills_sales)
        self.assertNotIn("java", skills_sales)
        self.assertNotIn("express", skills_sales)

        js_eng = {
            "skills": {"Web": ["Node.js", "TypeScript"]},
            "work_experience": [{"position": "Backend Engineer", "description": "Built REST APIs using Express and Node.js"}],
            "projects": [],
            "certifications": [],
        }
        self.assertIn("express", extract_canonical_skills(js_eng))

    def test_year_only_dates_use_conservative_midyear_estimate(self) -> None:
        self.assertEqual(
            compute_years_of_experience([{"dates": "2022 - Present"}], as_of_date=date(2026, 12, 1)),
            4.5,
        )
        self.assertEqual(
            compute_years_of_experience([{"dates": "2022 - 2023"}], as_of_date=date(2026, 12, 1)),
            1.0,
        )

    def test_gemini_query_decomposition_temperature_zero_and_cached(self) -> None:
        from utils.gemini_finder import clear_query_decomposition_cache, extract_prompt_info

        clear_query_decomposition_cache()
        calls = []

        class _FakeModels:
            def generate_content(self, model, contents, config):
                calls.append({"model": model, "temperature": config.temperature})
                payload = json.dumps({
                    "skills": ["Python", "FastAPI"],
                    "work_experience": ["Backend"],
                    "education": [],
                    "certifications": [],
                    "projects": [],
                    "min_gpa": "0",
                })
                return SimpleNamespace(parsed=None, text=payload)

        fake_client = SimpleNamespace(models=_FakeModels())
        with patch("utils.gemini_finder._get_genai_client", return_value=fake_client):
            first = extract_prompt_info("  Need a Backend Python dev  ")
            second = extract_prompt_info("need a backend python dev")

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["temperature"], 0)
        self.assertEqual(first, second)
        self.assertEqual(first["skills"], ["Python", "FastAPI"])


if __name__ == "__main__":
    unittest.main()
