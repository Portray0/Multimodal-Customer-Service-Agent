import json
import os
import tempfile
import unittest

from eval.eval_runner import run_evaluation


class FakeTraceAgent:
    def answer_with_trace(
        self,
        question,
        image_path=None,
        enable_cot=False,
        enable_hallucination_check=False,
    ):
        return "answer", ["img1"], {
            "request_id": "req-1",
            "question": question,
            "route_decision": {
                "route": "manual_rag",
                "reason": "manual_or_retrieval",
            },
            "final_answer": "answer",
            "image_ids": ["img1"],
            "status": "completed",
        }


class EvalTracingTests(unittest.TestCase):
    def test_run_evaluation_writes_trace_jsonl_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = os.path.join(tmp, "results.jsonl")
            trace_path = os.path.join(tmp, "traces.jsonl")

            run_evaluation(
                FakeTraceAgent(),
                [{"id": "1", "question": "How to use it?"}],
                output_path,
                trace_output_path=trace_path,
                max_retries=0,
            )

            with open(trace_path, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "1")
        self.assertEqual(rows[0]["trace"]["route_decision"]["route"], "manual_rag")
