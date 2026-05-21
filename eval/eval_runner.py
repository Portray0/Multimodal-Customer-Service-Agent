"""
批量答题脚本：读入赛题，调用 Agent 逐题生成回答，保存结果。
"""
import os
import json
import argparse
import time
import csv
import re
import warnings
from pathlib import Path
from typing import List, Dict, Set

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent.agent import CustomerServiceAgent, load_config, load_prompts

warnings.filterwarnings(
    "ignore",
    message="Relevance scores must be between 0 and 1.*",
)


DEFAULT_QUESTIONS_PATH = "eval/questions/questions_A.jsonl"
DEFAULT_OUTPUT_PATH = "eval/results/results_A.jsonl"
DEFAULT_SUBMISSION_PATH = "submissions/answer_A.json"
IMAGE_CAPTION_HEADING_RE = re.compile(
    "^\\s*#\\s*(?:\\u56fe\\u7247\\u8bf4\\u660e|\\u56fe\\u7247)\\s+[^\\n]+\\n?",
    flags=re.IGNORECASE | re.MULTILINE,
)


def normalize_question_text(question: str) -> str:
    """清洗 CSV 中多行/多重引号包裹的问题文本。"""
    normalized = (question or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned_lines = []
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r'^[\"“”]+', "", line)
        line = re.sub(r'[\"“”]+[,，]?$', "", line)
        line = re.sub(r'[,，]$', "", line)
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def normalize_submission_text(answer: str) -> str:
    """将提交答案压成单段文本，避免换行分段直接写入 CSV。"""
    text = (answer or "").replace("\r\n", "\n").replace("\r", "\n")
    text = IMAGE_CAPTION_HEADING_RE.sub("", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def format_submission_ret(answer: str, image_ids: List[str]) -> str:
    """
    按提交要求组织 ret 字段：
    - 有图: "回答文本",["img1","img2"]
    - 无图: "回答文本"
    """
    normalized_answer = normalize_submission_text(answer)
    answer_part = json.dumps(normalized_answer, ensure_ascii=False)
    if not image_ids:
        return answer_part
    image_ids_part = json.dumps(image_ids, ensure_ascii=False)
    return f"{answer_part},{image_ids_part}"


def load_questions_from_jsonl(questions_path: str) -> List[Dict]:
    """加载 JSONL 题目文件。"""
    questions = []
    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            questions.append(obj)
    return questions


def load_questions_from_csv(questions_path: str) -> List[Dict]:
    """加载 CSV 题目文件。至少需要 id/question 两列。"""
    questions = []
    with open(questions_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            normalized_row = {(key or "").strip(): value for key, value in row.items()}
            qid = normalized_row.get("id") or idx
            question_text = normalize_question_text(normalized_row.get("question", ""))
            image_path = (normalized_row.get("image_path") or "").strip() or None
            questions.append(
                {
                    "id": qid,
                    "question": question_text,
                    "image_path": image_path,
                }
            )
    return questions


def load_questions(questions_path: str) -> List[Dict]:
    """
    加载赛题文件。支持 JSONL / CSV。
    必须包含 'id' 和 'question' 字段，可选 'image_path' 字段。
    """
    suffix = Path(questions_path).suffix.lower()
    if suffix == ".csv":
        questions = load_questions_from_csv(questions_path)
    else:
        questions = load_questions_from_jsonl(questions_path)
    print(f"加载了 {len(questions)} 道赛题")
    return questions


def load_failed_question_ids(previous_output_path: str) -> Set[str]:
    failed_ids: Set[str] = set()
    with open(previous_output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if _is_failed_row(row) and row.get("id") is not None:
                failed_ids.add(str(row["id"]))
    return failed_ids


def filter_questions_by_ids(questions: List[Dict], question_ids: Set[str]) -> List[Dict]:
    normalized_ids = {str(qid) for qid in question_ids}
    return [
        question
        for question in questions
        if str(question.get("id")) in normalized_ids
    ]


def _is_failed_row(row: Dict) -> bool:
    trace = row.get("trace")
    if isinstance(trace, dict):
        return trace.get("status") == "failed" or bool(trace.get("errors"))

    answer = str(row.get("answer") or "")
    return (
        row.get("status") == "failed"
        or bool(row.get("errors"))
        or answer.startswith("回答生成失败")
    )


def resolve_output_paths(
    questions_path: str,
    output_path: str,
    submission_path: str,
) -> tuple[str, str]:
    """
    如果用户没有显式指定输出文件，则根据题库文件名自动推导默认路径。
    例如 question_public.csv -> eval/results/question_public_results.jsonl
    """
    stem = Path(questions_path).stem
    questions_suffix = Path(questions_path).suffix.lower()
    if output_path == DEFAULT_OUTPUT_PATH:
        output_path = str(Path("eval/results") / f"{stem}_results.jsonl")
    if submission_path == DEFAULT_SUBMISSION_PATH:
        if questions_suffix == ".csv":
            submission_path = str(Path("submissions") / f"{stem}_submission.csv")
        else:
            submission_path = str(Path("submissions") / f"{stem}_submission.json")
    return output_path, submission_path


def _trace_summary_path(trace_output_path: str) -> str:
    path = Path(trace_output_path)
    return str(path.with_name(f"{path.stem}_summary.json"))


def _trace_state_snapshot_path(trace_output_path: str) -> str:
    path = Path(trace_output_path)
    return str(path.with_name(f"{path.stem}_state_snapshots.jsonl"))


def _build_trace_summary(trace_rows: List[Dict], results: List[Dict]) -> Dict:
    route_counts: Dict[str, int] = {}
    status_counts: Dict[str, int] = {}
    failed_questions = 0
    answers_with_images = 0
    human_review_questions = 0
    total_selected_docs = 0
    total_retrieval_queries = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_elapsed = 0.0

    for trace_row, result in zip(trace_rows, results):
        trace = trace_row.get("trace") or {}
        route_decision = trace.get("route_decision") or {}
        route = route_decision.get("route") or "unknown"
        status = trace.get("status") or "unknown"

        route_counts[route] = route_counts.get(route, 0) + 1
        status_counts[status] = status_counts.get(status, 0) + 1

        if status == "failed" or trace.get("errors"):
            failed_questions += 1
        if status == "needs_human" or route == "human_review":
            human_review_questions += 1
        if result.get("image_ids"):
            answers_with_images += 1
        total_retrieval_queries += len(trace.get("retrieval_queries") or [])
        context_bundle = trace.get("context_bundle") or {}
        selected_doc_ids = context_bundle.get("selected_doc_ids")
        if selected_doc_ids is not None:
            total_selected_docs += len(selected_doc_ids)
        else:
            total_selected_docs += len(context_bundle.get("documents") or [])
        for llm_call in trace.get("llm_calls") or []:
            usage = llm_call.get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
            total_completion_tokens += int(usage.get("completion_tokens") or 0)
            total_tokens += int(usage.get("total_tokens") or 0)
        total_elapsed += float(result.get("elapsed_seconds") or 0.0)

    total_questions = len(results)
    average_elapsed = round(total_elapsed / total_questions, 3) if total_questions else 0.0
    average_selected_docs = (
        round(total_selected_docs / total_questions, 3) if total_questions else 0.0
    )
    average_retrieval_queries = (
        round(total_retrieval_queries / total_questions, 3) if total_questions else 0.0
    )
    return {
        "total_questions": total_questions,
        "route_counts": route_counts,
        "status_counts": status_counts,
        "answers_with_images": answers_with_images,
        "failed_questions": failed_questions,
        "human_review_questions": human_review_questions,
        "average_selected_docs": average_selected_docs,
        "average_retrieval_queries": average_retrieval_queries,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": None,
        "average_elapsed_seconds": average_elapsed,
    }


def run_evaluation(
    agent: CustomerServiceAgent,
    questions: List[Dict],
    output_path: str,
    enable_cot: bool = False,
    enable_hallucination_check: bool = False,
    max_retries: int = 3,
    retry_delay: float = 5.0,
    trace_output_path: str = None,
):
    """批量运行 Agent 回答，逐条保存结果"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results = []
    trace_rows = []
    trace_file = None
    state_file = None

    try:
        if trace_output_path:
            trace_dir = os.path.dirname(trace_output_path)
            if trace_dir:
                os.makedirs(trace_dir, exist_ok=True)
            trace_file = open(trace_output_path, "w", encoding="utf-8")
            state_file = open(
                _trace_state_snapshot_path(trace_output_path),
                "w",
                encoding="utf-8",
            )

        with open(output_path, "w", encoding="utf-8") as f:
            for i, q in enumerate(questions):
                qid = q.get("id", i + 1)
                question_text = q.get("question", "")
                image_path = q.get("image_path")

                print(f"\n[{i+1}/{len(questions)}] 题目 {qid}: {question_text[:60]}...", flush=True)
                start_time = time.time()

                answer_text = ""
                image_ids = []
                trace = None
                for attempt in range(max_retries + 1):
                    try:
                        if hasattr(agent, "answer_with_trace"):
                            answer_text, image_ids, trace = agent.answer_with_trace(
                                question=question_text,
                                image_path=image_path,
                                enable_cot=enable_cot,
                                enable_hallucination_check=enable_hallucination_check,
                            )
                        else:
                            answer_text, image_ids = agent.answer(
                                question=question_text,
                                image_path=image_path,
                                enable_cot=enable_cot,
                                enable_hallucination_check=enable_hallucination_check,
                            )
                        break
                    except Exception as e:
                        if attempt < max_retries:
                            wait_seconds = retry_delay * (attempt + 1)
                            print(
                                f"  错误: {e}，{wait_seconds:.0f}s 后重试 "
                                f"{attempt + 1}/{max_retries}",
                                flush=True,
                            )
                            time.sleep(wait_seconds)
                        else:
                            answer_text = f"回答生成失败: {e}"
                            image_ids = []
                            trace = {
                                "question": question_text,
                                "errors": [str(e)],
                                "status": "failed",
                            }
                            print(f"  错误: {e}", flush=True)

                elapsed = time.time() - start_time
                result = {
                    "id": qid,
                    "question": question_text,
                    "answer": answer_text,
                    "image_ids": image_ids,
                    "elapsed_seconds": round(elapsed, 2),
                }
                results.append(result)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                if trace_file is not None:
                    trace_row = {"id": qid, "trace": trace}
                    trace_rows.append(trace_row)
                    trace_file.write(
                        json.dumps(trace_row, ensure_ascii=False) + "\n"
                    )
                    trace_file.flush()
                    state_file.write(
                        json.dumps(
                            {"id": qid, "state": trace},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    state_file.flush()

                print(
                    f"  耗时 {elapsed:.1f}s，回答长度 {len(answer_text)} 字，配图 {len(image_ids)} 张",
                    flush=True,
                )
    finally:
        if trace_file is not None:
            trace_file.close()
        if state_file is not None:
            state_file.close()

    if trace_output_path:
        summary = _build_trace_summary(trace_rows, results)
        summary["state_snapshot_path"] = _trace_state_snapshot_path(
            trace_output_path
        )
        with open(_trace_summary_path(trace_output_path), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n全部完成！结果保存到 {output_path}")
    return results


def export_submission(results: List[Dict], submission_path: str):
    """将结果导出为赛题提交格式，支持 JSON / JSONL / CSV。"""
    os.makedirs(os.path.dirname(submission_path), exist_ok=True)
    submission = []
    for r in results:
        submission.append({
            "id": r["id"],
            "answer": normalize_submission_text(r["answer"]),
            "image_ids": r.get("image_ids", []),
        })

    suffix = Path(submission_path).suffix.lower()
    if suffix == ".jsonl":
        with open(submission_path, "w", encoding="utf-8") as f:
            for row in submission:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif suffix == ".csv":
        with open(submission_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "ret"])
            writer.writeheader()
            for row in submission:
                writer.writerow({
                    "id": row["id"],
                    "ret": format_submission_ret(row["answer"], row["image_ids"]),
                })
    else:
        with open(submission_path, "w", encoding="utf-8") as f:
            json.dump(submission, f, ensure_ascii=False, indent=2)
    print(f"提交文件已导出到 {submission_path}")


def main():
    parser = argparse.ArgumentParser(description="批量答题评测")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--prompts", default="configs/prompts.yaml")
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--submission", default=DEFAULT_SUBMISSION_PATH)
    parser.add_argument("--trace-output", default=None)
    parser.add_argument("--retry-failed-from", default=None)
    parser.add_argument("--cot", action="store_true", help="启用思维链拆解")
    parser.add_argument("--hallucination-check", action="store_true", help="启用幻觉检查")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=5.0)
    args = parser.parse_args()

    args.output, args.submission = resolve_output_paths(
        questions_path=args.questions,
        output_path=args.output,
        submission_path=args.submission,
    )

    config = load_config(args.config)
    prompts = load_prompts(args.prompts)
    agent = CustomerServiceAgent(config, prompts)

    questions = load_questions(args.questions)
    if args.retry_failed_from:
        failed_ids = load_failed_question_ids(args.retry_failed_from)
        original_count = len(questions)
        questions = filter_questions_by_ids(questions, failed_ids)
        print(
            f"从 {args.retry_failed_from} 加载 {len(failed_ids)} 个失败题目 ID，"
            f"本次重跑 {len(questions)}/{original_count} 道"
        )
    results = run_evaluation(
        agent=agent,
        questions=questions,
        output_path=args.output,
        enable_cot=args.cot,
        enable_hallucination_check=args.hallucination_check,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        trace_output_path=args.trace_output,
    )
    export_submission(results, args.submission)


if __name__ == "__main__":
    main()
