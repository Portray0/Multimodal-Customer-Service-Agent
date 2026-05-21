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
            "retrieval_queries": ["How to use it?"],
            "context_bundle": {
                "documents": [{"source": "manual.txt", "chunk_id": 1}],
                "selected_doc_ids": ["manual.txt:1"],
                "image_ids": ["img1"],
            },
            "llm_calls": [
                {
                    "name": "rag_generation",
                    "ok": True,
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "total_tokens": 13,
                    },
                }
            ],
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
            with open(
                os.path.join(tmp, "traces_summary.json"),
                "r",
                encoding="utf-8",
            ) as f:
                summary = json.load(f)
            with open(
                os.path.join(tmp, "traces_state_snapshots.jsonl"),
                "r",
                encoding="utf-8",
            ) as f:
                snapshots = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "1")
        self.assertEqual(rows[0]["trace"]["route_decision"]["route"], "manual_rag")
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["id"], "1")
        self.assertEqual(snapshots[0]["state"]["request_id"], "req-1")
        self.assertEqual(summary["total_questions"], 1)
        self.assertEqual(summary["route_counts"], {"manual_rag": 1})
        self.assertEqual(summary["status_counts"], {"completed": 1})
        self.assertEqual(summary["answers_with_images"], 1)
        self.assertEqual(summary["failed_questions"], 0)
        self.assertEqual(summary["human_review_questions"], 0)
        self.assertEqual(summary["average_selected_docs"], 1.0)
        self.assertEqual(summary["average_retrieval_queries"], 1.0)
        self.assertEqual(summary["total_prompt_tokens"], 10)
        self.assertEqual(summary["total_completion_tokens"], 3)
        self.assertEqual(summary["total_tokens"], 13)
        self.assertIn("estimated_cost_usd", summary)
        self.assertIn("average_elapsed_seconds", summary)
        self.assertTrue(summary["state_snapshot_path"].endswith("traces_state_snapshots.jsonl"))
