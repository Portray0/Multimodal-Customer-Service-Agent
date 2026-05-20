import os
import unittest

from src.embeddings import resolve_huggingface_embedding_kwargs


class EmbeddingsConfigTests(unittest.TestCase):
    def test_resolves_cache_and_encode_kwargs(self):
        cfg = {
            "model_name": "BAAI/bge-m3",
            "cache_folder": "./models/huggingface",
            "encode_kwargs": {"normalize_embeddings": True},
            "model_kwargs": {"device": "cpu"},
        }

        kwargs = resolve_huggingface_embedding_kwargs(cfg)

        self.assertEqual(kwargs["model_name"], "BAAI/bge-m3")
        self.assertEqual(
            kwargs["cache_folder"],
            os.path.expandvars("./models/huggingface"),
        )
        self.assertEqual(kwargs["encode_kwargs"], {"normalize_embeddings": True})
        self.assertEqual(kwargs["model_kwargs"], {"device": "cpu"})


if __name__ == "__main__":
    unittest.main()
