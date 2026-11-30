"""Unit tests for Phase 1 evaluation metrics, trap assertions, and fixture sanity."""

from datetime import date
import json
from pathlib import Path
import sys
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from eval.run_eval import (  # noqa: E402
    DEFAULT_FIXTURES_PATH,
    DEFAULT_QUERIES_PATH,
    EVAL_AS_OF_DATE,
    evaluate_trap_assertions,
    grade0_count_in_top_k,
    known_good_in_top_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    precision_at_min_k_relevant,
    recall_at_k,
)


class TestEvalMetrics(unittest.TestCase):
    def test_ndcg_at_k_perfect_and_inverted_order(self) -> None:
        grades = {"a": 2, "b": 1, "c": 0, "d": 0, "e": 0}
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c", "d", "e"], grades, k=5), 1.0, places=4)
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c", "d", "e"], grades, k=10), 1.0, places=4)
        inverted = ndcg_at_k(["c", "b", "a", "d", "e"], grades, k=5)
        self.assertLess(inverted, 1.0)
        self.assertGreater(inverted, 0.0)

    def test_ndcg_at_k_zero_relevant_returns_one(self) -> None:
        self.assertEqual(ndcg_at_k(["a", "b"], {}, k=5), 1.0)

    def test_mrr(self) -> None:
        grades = {"a": 2, "b": 1}
        self.assertAlmostEqual(mrr(["a", "x"], grades), 1.0)
        self.assertAlmostEqual(mrr(["x", "b", "a"], grades), 0.5)
        self.assertEqual(mrr(["x", "y"], grades), 0.0)

    def test_recall_at_k(self) -> None:
        grades = {"a": 2, "b": 1, "c": 2}
        self.assertAlmostEqual(recall_at_k(["a", "x", "b"], grades, k=3), 2 / 3, places=4)
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], grades, k=10), 1.0, places=4)

    def test_precision_at_k_and_min_k_relevant(self) -> None:
        # Sparse query with 1 relevant doc ranked #1 avoids P@5 = 0.20 ceiling.
        sparse_grades = {"a": 2}
        self.assertAlmostEqual(precision_at_k(["a", "x", "y", "z", "w"], sparse_grades, k=5), 0.2, places=4)
        self.assertAlmostEqual(
            precision_at_min_k_relevant(["a", "x", "y", "z", "w"], sparse_grades, k=5), 1.0, places=4
        )
        # 2 relevant docs, only 1 in top-2 -> 0.5
        two_rel = {"a": 2, "b": 1}
        self.assertAlmostEqual(
            precision_at_min_k_relevant(["a", "x", "b", "y", "z"], two_rel, k=5), 0.5, places=4
        )

    def test_grade0_count_in_top_k(self) -> None:
        grades = {"a": 2, "b": 1}
        self.assertEqual(grade0_count_in_top_k(["a", "x", "b", "y", "z"], grades, k=5), 3)
        self.assertEqual(grade0_count_in_top_k(["a", "b", "x", "y", "z"], grades, k=2), 0)

    def test_known_good_in_top_k(self) -> None:
        grades = {"a": 2, "b": 1}
        self.assertEqual(known_good_in_top_k(["x", "b", "y", "z", "w"], grades, k=5), 0.0)
        self.assertEqual(known_good_in_top_k(["x", "b", "y", "z", "a"], grades, k=5), 1.0)

    def test_trap_assertions_rules(self) -> None:
        specs = [
            {
                "assertion_id": "t1",
                "query_id": "q_01",
                "split": "dev",
                "trap_type": "stuffed",
                "rule": "not_in_top_k",
                "eval_id": "syn_05",
                "k": 5,
                "description": "syn_05 not top 5",
            },
            {
                "assertion_id": "t2",
                "query_id": "q_01",
                "split": "dev",
                "trap_type": "recall",
                "rule": "in_top_k",
                "eval_id": "syn_31",
                "k": 10,
                "description": "syn_31 in top 10",
            },
            {
                "assertion_id": "t3",
                "query_id": "q_01",
                "split": "dev",
                "trap_type": "ordering",
                "rule": "ranked_below",
                "lower_id": "syn_03",
                "higher_id": "syn_01",
                "description": "syn_03 below syn_01",
            },
        ]
        results = {"q_01": ["syn_01", "syn_02", "syn_03", "syn_07", "syn_05", "syn_13"]}
        out = evaluate_trap_assertions(specs, results)
        self.assertFalse(out[0]["passed"])  # syn_05 is #5
        self.assertFalse(out[1]["passed"])  # syn_31 missing
        self.assertTrue(out[2]["passed"])   # syn_01 (#1) ahead of syn_03 (#3)


class TestEvalFixturesAndPrivacy(unittest.TestCase):
    def test_synthetic_fixtures_cover_all_required_traps_without_pii(self) -> None:
        with DEFAULT_FIXTURES_PATH.open("r", encoding="utf-8") as f:
            fixtures = json.load(f)

        self.assertGreaterEqual(len(fixtures), 30)
        self.assertLessEqual(len(fixtures), 45)

        seen_ids = set()
        all_tags = set()
        for item in fixtures:
            fid = item["fixture_id"]
            self.assertNotIn(fid, seen_ids)
            seen_ids.add(fid)
            self.assertTrue(item["email"].endswith("@synthetic.example.com"), fid)
            self.assertTrue(item["phone_number"].startswith("+1-555-"), fid)
            all_tags.update(item.get("trap_tags", []))

        required_trap_substrings = [
            "alias_python3_postgres",
            "alias_nodejs_postgres",
            "alias_k8s",
            "deep_multi_project_rag",
            "one_line_rag_mention",
            "coursework_only_keyword",
            "keyword_stuffed_skills_no_evidence",
            "missing_unparseable_yoe",
            "gpa_scale_4",
            "gpa_scale_10",
            "gpa_scale_ambiguous_python_backend",
            "short_high_cosine_irrelevant",
        ]
        for expected in required_trap_substrings:
            self.assertTrue(any(expected in t for t in all_tags), f"Missing trap tag: {expected}")

    def test_queries_split_labels_and_trap_assertions_valid(self) -> None:
        with DEFAULT_FIXTURES_PATH.open("r", encoding="utf-8") as f:
            fixture_ids = {item["fixture_id"] for item in json.load(f)}
        with DEFAULT_QUERIES_PATH.open("r", encoding="utf-8") as f:
            qdata = json.load(f)

        self.assertEqual(EVAL_AS_OF_DATE, date(2026, 11, 30))
        self.assertEqual(qdata["label_status"], "approved")
        self.assertEqual(qdata["eval_version"], "eval-v1")
        self.assertEqual(qdata["eval_as_of_date"], "2026-11-30")
        self.assertGreaterEqual(len(qdata["queries"]), 24)

        splits = [q["split"] for q in qdata["queries"]]
        self.assertEqual(splits.count("dev"), splits.count("test"))

        split_by_qid = {}
        qids = set()
        for q in qdata["queries"]:
            qid = q["query_id"]
            qids.add(qid)
            split_by_qid[qid] = q["split"]
            self.assertEqual(q["label_status"], "approved")
            self.assertIn(q["split"], ("dev", "test"))
            for syn_id, grade in q["synthetic_labels"].items():
                self.assertIn(syn_id, fixture_ids)
                self.assertIn(grade, (0, 1, 2))
            for db_id, grade in q["combined_db_labels"].items():
                self.assertRegex(db_id, r"^db:\d+$")
                self.assertIn(grade, (0, 1, 2))

        for group in (
            ("q_03", "q_15"),
            ("q_06", "q_17"),
            ("q_07", "q_16", "q_19"),
            ("q_14", "q_20"),
        ):
            group_splits = {split_by_qid[qid] for qid in group}
            self.assertEqual(len(group_splits), 1, f"Related queries split mismatch: {group}")

        for t in qdata.get("trap_assertions", []):
            self.assertIn(t["query_id"], qids)
            self.assertEqual(t["split"], split_by_qid[t["query_id"]])
            if "eval_id" in t:
                self.assertIn(t["eval_id"], fixture_ids)
            if "lower_id" in t:
                self.assertIn(t["lower_id"], fixture_ids)
                self.assertIn(t["higher_id"], fixture_ids)


if __name__ == "__main__":
    unittest.main()
