import unittest

from src.agent.agent import CustomerServiceAgent


class CustomerServiceRoutingTests(unittest.TestCase):
    def test_generic_quality_complaints_use_customer_service_route(self):
        question = "你们的商品存在质量问题，我使用了一次就坏了，联系客服没人管！"

        self.assertTrue(
            CustomerServiceAgent._should_use_customer_service_directly(question)
        )

    def test_generic_installation_and_trial_service_use_customer_service_route(self):
        questions = [
            "请问你们的商品能提供上门安装服务吗？",
            "我想试用商品，但是试用期间商品出现故障，而且不是人为操作导致的，可以延长试用吗？",
            "请问你们家支持以旧换新服务吗？",
            "请问你们的商品有售后保障卡吗？卡丢了还能享受售后服务吗？",
            "请问你们的智能客服能解答哪些问题？智能客服解答不了的问题怎么办？",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertTrue(
                    CustomerServiceAgent._should_use_customer_service_directly(question)
                )


if __name__ == "__main__":
    unittest.main()
