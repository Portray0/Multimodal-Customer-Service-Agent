import unittest

from src.agent.agent import CustomerServiceAgent


class ImageCaptionCleaningTests(unittest.TestCase):
    def test_caption_header_is_removed_before_answer_rendering(self):
        raw = "# 图片说明 Manual18_20\n燃油开关旋钮用于将燃油从油箱输送至化油器。\n[IMG:Manual18_20]"

        answer, image_ids = CustomerServiceAgent._normalize_image_caption_doc_text(raw)

        self.assertEqual(image_ids, ["Manual18_20"])
        self.assertNotIn("图片说明", answer)
        self.assertIn("[IMG:Manual18_20]", answer)


if __name__ == "__main__":
    unittest.main()
