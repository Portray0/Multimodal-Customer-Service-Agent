"""
构建图片向量库：将图片 caption 索引到向量库中，支持以文搜图。
"""
import os
import json
from pathlib import Path
from typing import List

from langchain_core.documents import Document


def load_image_source_lookup(chunks_path: str | None) -> dict[str, str]:
    """从 chunks.jsonl 建立 image_id -> manual source 映射。"""
    if not chunks_path or not os.path.isfile(chunks_path):
        return {}

    lookup: dict[str, str] = {}
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            source = item.get("source") or item.get("metadata", {}).get("source")
            image_ids = item.get("related_images") or item.get("metadata", {}).get("related_images") or []
            if isinstance(image_ids, str):
                try:
                    image_ids = json.loads(image_ids)
                except json.JSONDecodeError:
                    image_ids = []
            for image_id in image_ids:
                lookup.setdefault(str(image_id), source or "")
    return lookup


def load_captions_as_documents(
    captions_path: str,
    chunks_path: str | None = None,
) -> List[Document]:
    """将 caption JSON 加载为 Document 列表，每个 caption 作为一个文档"""
    with open(captions_path, "r", encoding="utf-8") as f:
        captions = json.load(f)

    image_source_lookup = load_image_source_lookup(chunks_path)
    documents = []
    for cap in captions:
        caption_text = cap.get("caption", "").strip()
        if not caption_text:
            continue
        image_filename = cap.get("image_filename", "")
        image_id = cap.get("image_id") or Path(image_filename).stem
        source = (
            cap.get("manual_source")
            or image_source_lookup.get(image_id)
            or image_filename
        )
        page_content = f"{caption_text}\n[IMG:{image_id}]"
        doc = Document(
            page_content=page_content,
            metadata={
                "source": source,
                "image_id": image_id,
                "image_filename": image_filename,
                "image_path": cap.get("image_path", ""),
                "doc_type": "image_caption",
                "related_images": [image_id],
            },
        )
        documents.append(doc)

    print(f"从 caption 文件加载了 {len(documents)} 个图片描述文档")
    return documents


def build_image_vector_store(
    captions_path: str,
    embeddings,
    vector_store_class=None,
    index_path: str | None = None,
    chunks_path: str | None = None,
    build_batch_size: int = 64,
    **vector_store_kwargs,
):
    """
    构建图片 caption 向量库。
    将图片描述文本向量化并索引，用于"以文搜图"检索。
    """
    docs = load_captions_as_documents(captions_path, chunks_path=chunks_path)
    if not docs:
        print("没有可用的图片 caption，跳过图片索引构建。")
        return None

    if vector_store_class is None:
        from src.vector_store import _build_faiss_vector_store

        if not index_path:
            raise ValueError("使用默认 FAISS 图片索引时必须提供 index_path。")
        vector_store = _build_faiss_vector_store(
            docs,
            embeddings,
            index_path,
            build_batch_size,
        )
        print(f"图片 caption FAISS 索引构建完成，共 {len(docs)} 条，保存到 {index_path}")
        return vector_store

    vector_store = vector_store_class.from_documents(
        docs, embeddings, **vector_store_kwargs
    )
    print(f"图片 caption 向量库构建完成，共 {len(docs)} 条")
    return vector_store


def load_image_vector_store(embeddings, index_path: str):
    """加载图片 caption FAISS 索引。"""
    from langchain_community.vectorstores import FAISS

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"图片 caption FAISS 索引不存在: {index_path}")
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
