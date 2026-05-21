import json
import os
import tempfile
import unittest

from eval.eval_runner import filter_questions_by_ids, load_failed_question_ids


class EvalRetryFailedTests(unittest.TestCase):
    def test_load_failed_question_ids_from_results_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.jsonl")
            rows = [
                {"id": "ok", "answer": "answer", "image_ids": []},
                {"id": "bad", "answer": "回答生成失败: timeout", "image_ids": []},
                {"id": "also_bad", "status": "failed", "errors": ["boom"]},
            ]
            with open(path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            failed_ids = load_failed_question_ids(path)

        self.assertEqual(failed_ids, {"bad", "also_bad"})

    def test_load_failed_question_ids_from_trace_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "traces.jsonl")
            rows = [
                {"id": "ok", "trace": {"status": "completed", "errors": []}},
                {"id": "bad", "trace": {"status": "failed", "errors": ["boom"]}},
                {"id": "needs_human", "trace": {"status": "needs_human"}},
            ]
            with open(path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            failed_ids = load_failed_question_ids(path)

        self.assertEqual(failed_ids, {"bad"})

    def test_filter_questions_by_ids_preserves_question_order(self):
        questions = [
            {"id": "1", "question": "first"},
            {"id": "2", "question": "second"},
            {"id": 3, "question": "third"},
        ]

        filtered = filter_questions_by_ids(questions, {"3", "1"})

        self.assertEqual([row["question"] for row in filtered], ["first", "third"])
