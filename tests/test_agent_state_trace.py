import unittest

from langchain_core.documents import Document

from src.agent.agent import CustomerServiceAgent
from src.agent.routing import AgentRoute, RouteDecision
from src.agent.state import AgentState, AgentStatus, AgentTrace, document_to_trace_dict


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


class AgentAnswerTraceApiTests(unittest.TestCase):
    def test_answer_with_trace_returns_existing_answer_shape_and_trace(self):
        agent = LightweightTraceAgent()

        answer, image_ids, trace = agent.answer_with_trace("hello")

        self.assertEqual(answer, "ok")
        self.assertEqual(image_ids, [])
        self.assertEqual(trace["question"], "hello")
        self.assertEqual(trace["route_decision"]["route"], "customer_service")
        self.assertEqual(trace["status"], "completed")
