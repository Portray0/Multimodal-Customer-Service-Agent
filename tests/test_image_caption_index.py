import json
import tempfile
import unittest
from pathlib import Path

from src.indexing.build_image_index import load_captions_as_documents


class ImageCaptionIndexTests(unittest.TestCase):
    def test_caption_documents_expose_image_id_and_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            captions_path = Path(tmp) / "captions.json"
            captions_path.write_text(
                json.dumps(
                    [
                        {
                            "image_filename": "Manual04_38.png",
                            "image_path": "data/images/Manual04_38.png",
                            "caption": "图中展示吹风机肩带佩戴方式。",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            docs = load_captions_as_documents(str(captions_path))

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["image_id"], "Manual04_38")
        self.assertEqual(docs[0].metadata["related_images"], ["Manual04_38"])
        self.assertEqual(docs[0].metadata["doc_type"], "image_caption")
        self.assertIn("[IMG:Manual04_38]", docs[0].page_content)
        self.assertIn("图中展示吹风机肩带佩戴方式。", docs[0].page_content)


if __name__ == "__main__":
    unittest.main()
