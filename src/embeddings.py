"""Embedding 初始化工具。"""
import os
from typing import Any, Dict

from langchain_huggingface import HuggingFaceEmbeddings


def resolve_huggingface_embedding_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """将配置文件中的 embeddings 节转换为 HuggingFaceEmbeddings 参数。"""
    kwargs: Dict[str, Any] = {
        "model_name": config["model_name"],
    }
    cache_folder = config.get("cache_folder")
    if cache_folder:
        kwargs["cache_folder"] = os.path.expandvars(str(cache_folder))

    for key in ("model_kwargs", "encode_kwargs", "query_encode_kwargs"):
        value = config.get(key)
        if value:
            kwargs[key] = dict(value)

    return kwargs


def build_huggingface_embeddings(config: Dict[str, Any]) -> HuggingFaceEmbeddings:
    """按项目配置创建 HuggingFace embeddings。"""
    return HuggingFaceEmbeddings(**resolve_huggingface_embedding_kwargs(config))
