import unittest

from eval.eval_runner import normalize_submission_text


class SubmissionNormalizationTests(unittest.TestCase):
    def test_removes_internal_image_caption_heading(self):
        answer = (
            "# \u56fe\u7247\u8bf4\u660e Manual18_20\n"
            "# \u71c3\u6cb9\u5f00\u5173\u65cb\u94ae\n"
            "\u71c3\u6cb9\u5f00\u5173\u65cb\u94ae\u7528\u4e8e\u5c06\u71c3\u6cb9\u4ece\u6cb9\u7bb1\u8f93\u9001\u81f3\u5316\u6cb9\u5668\u3002"
        )

        normalized = normalize_submission_text(answer)

        self.assertNotIn("\u56fe\u7247\u8bf4\u660e", normalized)
        self.assertNotIn("Manual18_20", normalized)
        self.assertTrue(normalized.startswith("# \u71c3\u6cb9\u5f00\u5173\u65cb\u94ae"))


if __name__ == "__main__":
    unittest.main()
