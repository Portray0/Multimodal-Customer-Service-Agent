import unittest

from src.agent.routing import AgentRoute, decide_route


class AgentRoutingFrameworkTests(unittest.TestCase):
    def test_routes_generic_customer_service_to_workflow(self):
        decision = decide_route("我想退款，物流也一直没更新")
        self.assertEqual(decision.route, AgentRoute.CUSTOMER_SERVICE)
        self.assertIn("generic_customer_service", decision.reason)

    def test_routes_english_manual_query_to_manual_rag(self):
        decision = decide_route("How do I erase a single image from my Canon camera?")
        self.assertEqual(decision.route, AgentRoute.MANUAL_RAG)
        self.assertIn("manual_or_retrieval", decision.reason)

    def test_routes_multi_question_to_decomposed_rag_when_cot_enabled(self):
        decision = decide_route("电钻怎么充电？滤网怎么更换？", enable_cot=True)
        self.assertEqual(decision.route, AgentRoute.DECOMPOSED_RAG)
        self.assertIn("multi_question", decision.reason)

    def test_routes_high_risk_support_request_to_human_review(self):
        decision = decide_route(
            "My product caught fire and I need compensation for medical bills."
        )

        self.assertEqual(decision.route, AgentRoute.HUMAN_REVIEW)
        self.assertEqual(decision.risk_level, "high")
        self.assertIn("human_review", decision.reason)
