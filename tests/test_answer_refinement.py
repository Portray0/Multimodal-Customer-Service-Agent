import unittest

from src.answer_refinement import should_refine_answer


class AnswerRefinementTests(unittest.TestCase):
    def test_keeps_long_manual_excerpt_to_preserve_detail(self):
        answer = " ".join(["Battery switches"] * 120)

        self.assertFalse(should_refine_answer(answer))

    def test_refines_caption_like_title_only_answer(self):
        answer = "# 使用前准备 # 部件介绍 室内机 <PIC> * 功能会根据机型有所调整。"

        self.assertTrue(should_refine_answer(answer))

    def test_keeps_concise_warning_answer(self):
        answer = (
            "# 警告 发动机运行后，发动机及消音器温度极高。"
            "检修或维修时，在其冷却前切勿用身体或衣物触碰。<PIC>"
        )

        self.assertFalse(should_refine_answer(answer))

    def test_keeps_concise_procedure_answer(self):
        answer = "通过停机开关切断点火电源关闭发动机。<PIC>"

        self.assertFalse(should_refine_answer(answer))


if __name__ == "__main__":
    unittest.main()
