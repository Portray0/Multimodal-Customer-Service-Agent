import unittest

from langchain_core.documents import Document

from src.agent.agent import CustomerServiceAgent


class AgentPrioritizationTests(unittest.TestCase):
    def test_step_question_prioritizes_numbered_procedure_chunks(self):
        agent = object.__new__(CustomerServiceAgent)

        question = (
            "\u6839\u636e\u624b\u518c\u8bf4\u660e\uff0c"
            "\u542f\u52a8\u53d1\u7535\u673a\u53d1\u52a8\u673a"
            "\u7684\u6700\u540e\u4e09\u4e2a\u6b65\u9aa4\u662f\u4ec0\u4e48\uff1f"
        )
        header = Document(
            page_content="# \u542f\u52a8\u53d1\u52a8\u673a\n[IMG:Manual18_24]",
            metadata={"source": "\u53d1\u7535\u673a\u624b\u518c.txt", "chunk_id": 41},
        )
        unrelated_engine = Document(
            page_content=(
                "# AE00621\n# \u53d1\u52a8\u673a\n"
                "1. \u62c6\u4e0b\u706b\u82b1\u585e\u3002\n"
                "2. \u62c9\u52a8\u53cd\u51b2\u542f\u52a8\u5668\u3002"
            ),
            metadata={"source": "\u53d1\u7535\u673a\u624b\u518c.txt", "chunk_id": 75},
        )
        startup_steps = Document(
            page_content=(
                "# \u6ce8\uff1a\n"
                "\u542f\u52a8\u53d1\u52a8\u673a\u524d\uff0c\u8bf7\u52ff\u8fde\u63a5\u4efb\u4f55\u7535\u6c14\u8bbe\u5907\u3002\n"
                "1. \u6253\u5f00\u6cb9\u7bb1\u901a\u6c14\u53e3\u3002\n"
                "2. \u5c06\u71c3\u6cb9\u5f00\u5173\u7f6e\u4e8e\u5f00\u542f\u3002\n"
                "3. \u5c06\u53d1\u52a8\u673a\u5f00\u5173\u7f6e\u4e8e\u5f00\u542f\u3002\n"
                "4. \u5c06\u963b\u98ce\u95e8\u65cb\u94ae\u5b8c\u5168\u62c9\u51fa\u3002\n"
                "5. \u62c9\u52a8\u53cd\u51b2\u542f\u52a8\u5668\u3002\n"
                "6. \u53d1\u52a8\u673a\u542f\u52a8\u540e\u8fdb\u884c\u6696\u673a\u3002\n"
                "7. \u5c06\u963b\u98ce\u95e8\u65cb\u94ae\u63a8\u56de\u539f\u4f4d\u3002"
            ),
            metadata={"source": "\u53d1\u7535\u673a\u624b\u518c.txt", "chunk_id": 42},
        )

        ordered = agent._prioritize_docs_by_section_intent(
            question,
            [header, unrelated_engine, startup_steps],
        )

        self.assertIs(ordered[0], startup_steps)


if __name__ == "__main__":
    unittest.main()
