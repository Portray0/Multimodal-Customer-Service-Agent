import json
import tempfile
import unittest
from pathlib import Path

from src.preprocess.image_context_captions import build_image_context_captions


class ImageContextCaptionTests(unittest.TestCase):
    def test_builds_caption_records_from_chunk_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            (image_dir / "Manual18_26.png").write_bytes(b"fake")
            chunks_path = root / "chunks.jsonl"
            output_path = root / "captions.json"
            chunks_path.write_text(
                json.dumps(
                    {
                        "source": "\u53d1\u7535\u673a\u624b\u518c.txt",
                        "content": (
                            "# \u542f\u52a8\u53d1\u52a8\u673a\n"
                            "1. \u6253\u5f00\u6cb9\u7bb1\u901a\u6c14\u53e3\u3002\n"
                            "[IMG:Manual18_26]"
                        ),
                        "related_images": ["Manual18_26"],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            records = build_image_context_captions(
                chunks_path=str(chunks_path),
                image_dir=str(image_dir),
                output_path=str(output_path),
            )

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["image_id"], "Manual18_26")
            self.assertEqual(records[0]["manual_source"], "\u53d1\u7535\u673a\u624b\u518c.txt")
            self.assertIn("\u542f\u52a8\u53d1\u52a8\u673a", records[0]["caption"])
            self.assertIn("\u6253\u5f00\u6cb9\u7bb1\u901a\u6c14\u53e3", records[0]["caption"])
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
