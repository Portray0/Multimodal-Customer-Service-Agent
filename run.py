"""
项目统一入口脚本。
支持多种运行模式：预处理、交互对话、批量评测。
"""
import argparse
import logging
import os
import subprocess
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1") #加了 HF_HUB_OFFLINE=1 后，启动时直接读本地缓存，不再联网检查 HuggingFace。启动速度也会快一些
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)


def cmd_preprocess(args):
    """数据预处理：解析说明书（<PIC>占位符格式）、切分、构建向量索引"""
    from src.preprocess.parse_manual import (
        load_pic_documents_from_dir, build_documents_with_images,
    )
    from src.preprocess.chunk_text import chunk_marked_text, save_chunks_to_jsonl
    from src.vector_store import build_vector_store
    from src.embeddings import build_huggingface_embeddings
    import yaml

    with open(args.config, "r", encoding="utf-8") as f:
        raw = f.read()
    raw = os.path.expandvars(raw)
    config = yaml.safe_load(raw)

    data_cfg = config["data"]

    # --- 步骤 1: 加载文档（[text, [image_ids]] 格式）---
    print("=== 步骤 1: 加载说明书 ===")
    raw_docs = load_pic_documents_from_dir(data_cfg["manuals_path"])
    if not raw_docs:
        print("未找到文档，请检查 manuals_path 目录。")
        return

    # --- 步骤 2: 解析 <PIC> 占位符，替换为 [IMG:图片ID] ---
    print("\n=== 步骤 2: 解析图文映射 ===")
    all_chunks = []
    for doc_info in raw_docs:
        marked_text, mapping = build_documents_with_images(
            text=doc_info["text"],
            image_ids=doc_info["image_ids"],
            source=doc_info["filename"],
        )
        pic_count = len(mapping)
        print(f"  {doc_info['filename']}: {pic_count} 个 <PIC> 已映射为 [IMG:id]")

        # --- 步骤 3: 切分（保留 [IMG:id] 标记）---
        chunk_cfg = config.get("chunking") or {}
        chunks = chunk_marked_text(
            marked_text=marked_text,
            source=doc_info["filename"],
            chunk_size=chunk_cfg["chunk_size"],
            chunk_overlap=chunk_cfg["chunk_overlap"],
            strip_dot_leader_lines=bool(chunk_cfg.get("strip_dot_leader_lines", True)),
            dot_run_max_allowed=int(chunk_cfg.get("dot_run_max_allowed", 10)),
        )
        all_chunks.extend(chunks)

    print(f"\n总计: {len(all_chunks)} 个片段")
    save_chunks_to_jsonl(all_chunks, data_cfg["chunks_output"])

    # --- 步骤 4: 构建向量索引 ---
    print("\n=== 步骤 3: 构建向量索引 ===")
    embeddings = build_huggingface_embeddings(config["embeddings"])
    vector_store_cfg = config["vector_store"]
    build_vector_store(all_chunks, embeddings, vector_store_cfg)
    store_type = vector_store_cfg.get("type", "faiss").lower()
    if store_type == "faiss":
        print(f"已将 {len(all_chunks)} 个片段写入 FAISS 索引 '{vector_store_cfg['index_path']}'")
    else:
        print(f"已将 {len(all_chunks)} 个片段索引到 Milvus 集合 '{vector_store_cfg['collection_name']}'")

    print("\n预处理完成！")


def cmd_chat(args):
    """交互式对话模式"""
    import json
    from src.agent.agent import CustomerServiceAgent, load_config, load_prompts

    config = load_config(args.config)
    prompts = load_prompts(args.prompts)
    agent = CustomerServiceAgent(config, prompts)

    print("Multimodal Customer Service Agent 已启动，输入 'exit' 退出。\n")
    while True:
        user_input = input("用户: ")
        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        text, image_ids = agent.answer(
            question=user_input,
            enable_cot=args.cot,
            enable_hallucination_check=args.hallucination_check,
        )
        print(f"\n客服: {text}")
        if image_ids:
            print(f"配图: {json.dumps(image_ids, ensure_ascii=False)}")
        print()


def _load_config(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        raw = os.path.expandvars(f.read())
    return yaml.safe_load(raw)


def _init_chat_model_from_config(llm_config: dict):
    from langchain.chat_models import init_chat_model

    provider = (llm_config.get("provider") or "openai").strip().lower()
    kwargs = {
        "model": llm_config["model"],
        "model_provider": llm_config["provider"],
        "temperature": llm_config.get("temperature", 0.2),
        "timeout": llm_config.get("timeout", 120),
        "max_tokens": llm_config.get("max_tokens", 3000),
    }
    if provider == "google_genai":
        api_key = (
            llm_config.get("api_key")
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        if api_key:
            kwargs["api_key"] = api_key
    else:
        api_key = llm_config.get("api_key") or os.getenv("OPENAI_API_KEY")
        if api_key:
            kwargs["api_key"] = api_key
        base_url = llm_config.get("base_url") or os.getenv("OPENAI_API_BASE", "").strip()
        if base_url:
            kwargs["base_url"] = base_url
    return init_chat_model(**kwargs)


def cmd_caption_images(args):
    """为 data/images 下的图片生成 caption。"""
    from src.preprocess.caption_images import batch_generate_captions

    config = _load_config(args.config)
    image_cfg = config.get("image_captions") or {}
    data_cfg = config["data"]
    captions_path = os.path.expandvars(
        args.output or image_cfg.get("captions_path") or "./data_processed/image_captions/captions.json"
    )
    image_dir = os.path.expandvars(args.image_dir or data_cfg["images_path"])
    output_dir = os.path.dirname(captions_path)
    multimodal_llm = _init_chat_model_from_config(
        config.get("multimodal_llm", config["llm"])
    )
    batch_generate_captions(
        image_dir=image_dir,
        output_dir=output_dir,
        multimodal_llm=multimodal_llm,
        max_images=args.limit,
        resume=not args.no_resume,
        output_filename=os.path.basename(captions_path),
    )


def cmd_build_image_index(args):
    """构建图片 caption FAISS 索引。"""
    from src.embeddings import build_huggingface_embeddings
    from src.indexing.build_image_index import build_image_vector_store

    config = _load_config(args.config)
    image_cfg = config.get("image_captions") or {}
    captions_path = os.path.expandvars(
        args.captions or image_cfg.get("captions_path") or "./data_processed/image_captions/captions.json"
    )
    index_path = os.path.expandvars(
        args.index or image_cfg.get("index_path") or "./index/image_caption_index/faiss"
    )
    chunks_path = os.path.expandvars(config["data"].get("chunks_output", ""))
    embeddings = build_huggingface_embeddings(config["embeddings"])
    build_image_vector_store(
        captions_path=captions_path,
        embeddings=embeddings,
        index_path=index_path,
        chunks_path=chunks_path,
        build_batch_size=int(
            image_cfg.get(
                "build_batch_size",
                config["vector_store"].get("build_batch_size", 64),
            )
        ),
    )


def cmd_context_captions(args):
    """从说明书上下文生成低成本图片 caption。"""
    from src.preprocess.image_context_captions import build_image_context_captions

    config = _load_config(args.config)
    image_cfg = config.get("image_captions") or {}
    data_cfg = config["data"]
    output_path = os.path.expandvars(
        args.output or image_cfg.get("captions_path") or "./data_processed/image_captions/captions.json"
    )
    build_image_context_captions(
        chunks_path=os.path.expandvars(data_cfg["chunks_output"]),
        image_dir=os.path.expandvars(data_cfg["images_path"]),
        output_path=output_path,
    )


def cmd_eval(args):
    """批量评测模式"""
    cmd = [
        sys.executable,
        "eval/eval_runner.py",
        "--config", args.config,
        "--prompts", args.prompts,
        "--questions", args.questions,
        "--output", args.output,
        "--submission", args.submission,
    ]
    if args.trace_output:
        cmd.extend(["--trace-output", args.trace_output])
    if args.retry_failed_from:
        cmd.extend(["--retry-failed-from", args.retry_failed_from])
    if args.cot:
        cmd.append("--cot")
    if args.hallucination_check:
        cmd.append("--hallucination-check")
    cmd.extend(["--max-retries", str(args.max_retries)])
    cmd.extend(["--retry-delay", str(args.retry_delay)])
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Multimodal Customer Service Agent")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--prompts", default="configs/prompts.yaml")

    subparsers = parser.add_subparsers(dest="command")

    # 预处理
    sub_pre = subparsers.add_parser("preprocess", help="数据预处理")

    # 交互对话
    sub_chat = subparsers.add_parser("chat", help="交互式对话")
    sub_chat.add_argument("--cot", action="store_true", help="启用思维链拆解")
    sub_chat.add_argument("--hallucination-check", action="store_true", help="启用幻觉检查")

    # 批量评测
    sub_eval = subparsers.add_parser("eval", help="批量评测")
    sub_eval.add_argument("--questions", default="eval/questions/questions_A.jsonl")
    sub_eval.add_argument("--output", default="eval/results/results_A.jsonl")
    sub_eval.add_argument("--submission", default="submissions/answer_A.json")
    sub_eval.add_argument("--trace-output", default=None)
    sub_eval.add_argument("--retry-failed-from", default=None)
    sub_eval.add_argument("--cot", action="store_true", help="启用思维链拆解")
    sub_eval.add_argument("--hallucination-check", action="store_true", help="启用幻觉检查")

    sub_eval.add_argument("--max-retries", type=int, default=3)
    sub_eval.add_argument("--retry-delay", type=float, default=5.0)

    sub_caption = subparsers.add_parser("caption-images", help="生成图片 caption")
    sub_caption.add_argument("--image-dir", default=None)
    sub_caption.add_argument("--output", default=None)
    sub_caption.add_argument("--limit", type=int, default=None)
    sub_caption.add_argument("--no-resume", action="store_true")

    sub_img_index = subparsers.add_parser("build-image-index", help="构建图片 caption 索引")
    sub_img_index.add_argument("--captions", default=None)
    sub_img_index.add_argument("--index", default=None)

    sub_context_caps = subparsers.add_parser("context-captions", help="从说明书上下文生成图片 caption")
    sub_context_caps.add_argument("--output", default=None)

    args = parser.parse_args()

    if args.command == "preprocess":
        cmd_preprocess(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "eval":
        cmd_eval(args)
    elif args.command == "caption-images":
        cmd_caption_images(args)
    elif args.command == "build-image-index":
        cmd_build_image_index(args)
    elif args.command == "context-captions":
        cmd_context_captions(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
