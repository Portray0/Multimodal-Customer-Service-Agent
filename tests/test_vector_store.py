import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.vector_store import build_vector_store


class RecordingEmbeddings(Embeddings):
    def __init__(self):
        self.document_batch_sizes = []

    def embed_documents(self, texts):
        self.document_batch_sizes.append(len(texts))
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class VectorStoreTests(unittest.TestCase):
    def test_faiss_builds_in_configured_batches(self):
        docs = [
            Document(page_content="alpha", metadata={"id": "a"}),
            Document(page_content="beta", metadata={"id": "b"}),
            Document(page_content="gamma", metadata={"id": "c"}),
        ]
        embeddings = RecordingEmbeddings()

        with tempfile.TemporaryDirectory() as tmp:
            index_path = str(Path(tmp) / "faiss")
            store = build_vector_store(
                docs,
                embeddings,
                {
                    "type": "faiss",
                    "index_path": index_path,
                    "build_batch_size": 2,
                },
            )

            self.assertEqual(store.index.ntotal, 3)
            self.assertEqual(embeddings.document_batch_sizes, [2, 1])
            self.assertTrue((Path(index_path) / "index.faiss").exists())


if __name__ == "__main__":
    unittest.main()
