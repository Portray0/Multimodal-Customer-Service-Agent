import unittest

from langchain_core.documents import Document

from src.agent.agent import CustomerServiceAgent
from src.agent.routing import AgentRoute, RouteDecision
from src.agent.state import (
    AgentInput,
    AgentOutput,
    AgentState,
    AgentStatus,
    AgentTrace,
    ContextBundle,
    ToolResult,
    document_to_trace_dict,
)


class AgentStateTraceTests(unittest.TestCase):
    def test_document_to_trace_dict_keeps_core_metadata(self):
        doc = Document(
            page_content="hello [IMG:abc]",
            metadata={
                "source": "manual.txt",
                "chunk_id": 7,
                "related_images": ["abc"],
                "relevance_score": 0.91,
                "ignored": {"nested": "value"},
            },
        )

        payload = document_to_trace_dict(doc)

        self.assertEqual(payload["source"], "manual.txt")
        self.assertEqual(payload["chunk_id"], 7)
        self.assertEqual(payload["related_images"], ["abc"])
        self.assertEqual(payload["relevance_score"], 0.91)
        self.assertIn("hello", payload["content_preview"])
        self.assertNotIn("ignored", payload)

    def test_agent_state_to_trace_contains_route_and_answer(self):
        state = AgentState(
            request_id="req-1",
            original_question="怎么退款？",
            agent_input=AgentInput(
                request_id="req-1",
                question="怎么退款？",
                original_question="怎么退款？",
                language="zh",
                detected_sources=[],
            ),
            context_bundle=ContextBundle(
                documents=[],
                selected_doc_ids=[],
                dropped_doc_ids=[],
                image_ids=[],
                selection_reasons=["customer_service_route"],
                context_text="",
            ),
            route_decision=RouteDecision(
                AgentRoute.CUSTOMER_SERVICE,
                "generic_customer_service",
                0.95,
            ),
            final_answer="可以为您处理退款申请。",
            image_ids=[],
            status=AgentStatus.COMPLETED,
            elapsed_seconds=1.2,
        )

        trace = AgentTrace.from_state(state).to_dict()

        self.assertEqual(trace["request_id"], "req-1")
        self.assertEqual(trace["route_decision"]["route"], "customer_service")
        self.assertEqual(trace["final_answer"], "可以为您处理退款申请。")
        self.assertEqual(trace["status"], "completed")
        self.assertEqual(trace["agent_input"]["language"], "zh")
        self.assertEqual(
            trace["context_bundle"]["selection_reasons"],
            ["customer_service_route"],
        )

    def test_framework_objects_are_serializable(self):
        doc = Document(
            page_content="manual text [IMG:abc]",
            metadata={"source": "manual.txt", "chunk_id": 3, "related_images": ["abc"]},
        )
        agent_input = AgentInput(
            request_id="req-2",
            question="question with image",
            original_question="question",
            image_path="image.png",
            image_description="image desc",
            language="en",
            detected_sources=["manual.txt"],
        )
        bundle = ContextBundle(
            documents=[doc],
            selected_doc_ids=["manual.txt:3"],
            dropped_doc_ids=["manual.txt:4"],
            image_ids=["abc"],
            selection_reasons=["score_above_threshold"],
            context_text="manual text [IMG:abc]",
        )
        result = ToolResult(
            ok=False,
            output=None,
            error="timeout",
            metadata={"tool": "retriever"},
            retryable=True,
        )

        self.assertEqual(agent_input.to_dict()["image_description"], "image desc")
        self.assertEqual(bundle.to_dict()["documents"][0]["chunk_id"], 3)
        self.assertEqual(bundle.to_dict()["image_ids"], ["abc"])
        self.assertEqual(result.to_dict()["error"], "timeout")
        self.assertTrue(result.to_dict()["retryable"])

    def test_trace_contains_output_and_observability_records(self):
        output = AgentOutput(
            answer_text="manual text [IMG:abc]",
            text_with_pic="manual text <PIC>",
            image_ids=["abc"],
            route="manual_rag",
            confidence=0.7,
            trace_id="req-3",
        )
        state = AgentState(
            request_id="req-3",
            original_question="question",
            agent_output=output,
            tool_results=[
                ToolResult(
                    ok=True,
                    output={"documents": 2},
                    metadata={"tool": "retrieval"},
                    retryable=True,
                )
            ],
            llm_calls=[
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
            status=AgentStatus.COMPLETED,
        )

        trace = AgentTrace.from_state(state).to_dict()

        self.assertEqual(trace["agent_output"]["trace_id"], "req-3")
        self.assertEqual(trace["agent_output"]["route"], "manual_rag")
        self.assertEqual(trace["tool_results"][0]["metadata"]["tool"], "retrieval")
        self.assertEqual(trace["tool_results"][0]["output"]["documents"], 2)
        self.assertEqual(trace["llm_calls"][0]["usage"]["total_tokens"], 13)


class LightweightTraceAgent(CustomerServiceAgent):
    def __init__(self):
        pass

    def _answer_internal(
        self,
        question,
        image_path,
        enable_cot,
        enable_hallucination_check,
        state,
    ):
        state.route_decision = RouteDecision(
            AgentRoute.CUSTOMER_SERVICE,
            "generic_customer_service",
            0.95,
        )
        state.final_answer = "ok"
        state.text_with_pic = "ok"
        state.image_ids = []
        return "ok", []


class MinimalHumanReviewAgent(CustomerServiceAgent):
    def __init__(self):
        self.multimodal_llm = None
        self.english_rag_only_no_customer_service_llm = True

    def _collect_sub_answers(self, *args, **kwargs):
        raise AssertionError("human review should not call retrieval")


class AgentAnswerTraceApiTests(unittest.TestCase):
    def test_answer_with_trace_returns_existing_answer_shape_and_trace(self):
        agent = LightweightTraceAgent()

        answer, image_ids, trace = agent.answer_with_trace("hello")

        self.assertEqual(answer, "ok")
        self.assertEqual(image_ids, [])
        self.assertEqual(trace["question"], "hello")
        self.assertEqual(trace["route_decision"]["route"], "customer_service")
        self.assertEqual(trace["status"], "completed")
        self.assertEqual(trace["agent_input"]["question"], "hello")
        self.assertEqual(trace["agent_input"]["language"], "en")
        self.assertIsNotNone(trace["context_bundle"])
        self.assertEqual(trace["agent_output"]["text_with_pic"], "ok")
        self.assertEqual(trace["agent_output"]["route"], "customer_service")
        self.assertEqual(trace["agent_output"]["trace_id"], trace["request_id"])

    def test_answer_with_trace_preserves_human_review_status(self):
        agent = MinimalHumanReviewAgent()

        answer, image_ids, trace = agent.answer_with_trace(
            "My product caught fire and I need compensation for medical bills."
        )

        self.assertEqual(image_ids, [])
        self.assertIn("manual review", answer.lower())
        self.assertEqual(trace["route_decision"]["route"], "human_review")
        self.assertEqual(trace["route_decision"]["risk_level"], "high")
        self.assertEqual(trace["status"], "needs_human")
        self.assertEqual(
            trace["context_bundle"]["selection_reasons"],
            ["human_review_required"],
        )
