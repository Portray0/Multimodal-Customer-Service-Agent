# Multimodal RAG Customer-Service Agent Framework Design

## Purpose

This design turns the current multimodal RAG project into a clearer Agent framework for product-manual question answering, ecommerce after-sales support, image-assisted retrieval, batch evaluation, and competition submission generation.

The project should be described as a workflow-driven customer-service Agent rather than a plain RAG demo. It uses deterministic routing and retrieval workflows where the business path is clear, and uses LLM calls where semantic understanding, image description, answer generation, query rewriting, or grounding checks are needed.

## Current Project Context

The existing system already contains the main parts of the framework:

- `src/agent/agent.py`: main customer-service Agent, routing rules, RAG orchestration, image caption retrieval, query rewriting, answer refinement, and grounding flow.
- `src/agent/multimodal_input.py`: user image to text description for retrieval.
- `src/agent/chain_of_thought.py`: optional multi-question decomposition and answer merging.
- `src/agent/hallucination.py`: LLM-based grounding check.
- `src/retrieval/`: text retrieval, BM25 hybrid retrieval, source filtering, image ID extraction, and multimodal retriever wrapper.
- `src/preprocess/`: manual parsing, chunking, and image caption generation from image files or manual context.
- `eval/eval_runner.py`: batch answer generation and submission export.
- `eval/eval_metrics.py`: LLM-judge style local evaluation.
- `configs/config.yaml` and `configs/prompts.yaml`: model, retrieval, prompt, and threshold configuration.

The main missing pieces are not core capability, but clearer Agent boundaries: structured state, explicit tool contracts, trace records, evaluation dimensions, and production-style recovery points.

## Recommended Architecture

The framework should be organized into seven layers.

### 1. Input Understanding Layer

This layer normalizes everything the user provides before routing.

Responsibilities:

- Clean and normalize the text question.
- Detect language and product/manual hints.
- Convert uploaded images into concise text descriptions.
- Preserve the original question separately from retrieval-expanded queries.
- Produce a structured `AgentInput` object.

Current code mapping:

- `build_multimodal_query()` in `src/agent/multimodal_input.py`
- `is_mainly_english_query()` and `required_source_substrings()` in `src/retrieval/manual_source_rules.py`
- CSV/JSONL question loading and normalization in `eval/eval_runner.py`

Future target:

```text
AgentInput {
  question,
  original_question,
  image_path,
  image_description,
  language,
  detected_sources,
  request_id
}
```

### 2. Task Routing Layer

This layer decides whether the request should use a normal LLM response, a deterministic workflow, a RAG Agent path, or human escalation.

Routing policy:

- Generic ecommerce service questions use a customer-service workflow.
- Product manual questions use the RAG Agent path.
- Multi-intent questions use decomposition, then call the RAG path per sub-question.
- English product-manual questions should avoid generic customer-service fallback unless configured otherwise.
- High-risk or low-confidence requests should return a safe answer or escalate.

Current code mapping:

- `CustomerServiceAgent._should_use_customer_service_directly()`
- `CustomerServiceAgent._may_use_customer_service_llm()`
- `CustomerServiceAgent._looks_like_manual_product_query()`
- `decompose_question()`

Future target:

```text
RouteDecision {
  route: customer_service | manual_rag | decomposed_rag | no_answer | human_review,
  reason,
  confidence,
  risk_level
}
```

### 3. Tool And Retrieval Layer

This layer provides the Agent's tools. Tools should stay small, typed, and recoverable.

Existing tools:

- Text vector retrieval through FAISS or Milvus.
- BM25 keyword retrieval.
- Optional FlashRank rerank.
- Image caption retrieval.
- Manual source filtering.
- Query expansion and English retrieval query rewriting.
- Adjacent chunk expansion.
- Grounding check.
- Answer refinement.
- Submission formatting.

Recommended tool contract:

```text
ToolResult {
  ok,
  output,
  error,
  metadata,
  retryable
}
```

Important rules:

- Retrieval tools should return documents with source, chunk ID, related image IDs, and scores.
- Generation tools should not hide prompt failures; they should return error metadata.
- Any tool that can fail due to model, network, or index problems should be retryable or skippable.
- Tools that change files, build indexes, or export submissions should write explicit output paths.

### 4. Context Engineering Layer

This layer decides what evidence is allowed into the final prompt.

Responsibilities:

- Keep only relevant, source-matched documents.
- Apply primary and fallback relevance thresholds.
- Remove low-information chunks.
- Expand adjacent chunks when the question asks for procedures, steps, installation, cleaning, deletion, setup, or replacement.
- Merge text retrieval and image caption retrieval without duplicate context.
- Preserve `[IMG:id]` markers throughout the prompt.
- Enforce a maximum number of context documents.

Current code mapping:

- `_select_docs_for_rag()`
- `_filter_docs_above_rag_threshold()`
- `_filter_docs_above_fallback_threshold()`
- `_prioritize_docs_by_section_intent()`
- `_expand_with_adjacent_chunks()`
- `_retrieve_image_caption_docs()`
- `format_docs()`

Future target:

```text
ContextBundle {
  documents,
  selected_doc_ids,
  dropped_doc_ids,
  image_ids,
  selection_reasons,
  context_text
}
```

### 5. Generation And Verification Layer

This layer produces the final answer and checks whether it is acceptable.

Generation modes:

- RAG answer: answer from retrieved manual context and preserve image markers.
- Customer-service answer: use safe ecommerce support language when manual evidence is not needed or unavailable.
- Merge answer: combine sub-question answers.
- Refined answer: clean overly title-like or submission-hostile output.

Verification modes:

- No retrieved evidence means either fallback or no-answer.
- RAG miss messages are detected and handled explicitly.
- Grounding check can label the answer as `GROUNDED`, `PARTIAL`, or `HALLUCINATION`.
- Hallucinated answers should be replaced with safe fallback or no-answer.

Current code mapping:

- `rag_prompt`
- `fallback_customer_service_prompt`
- `merge_prompt`
- `answer_refine_prompt`
- `grounding_check_prompt`
- `_needs_customer_service_fallback()`
- `_hallucination_fallback_answer()`
- `_refine_answer_if_needed()`

### 6. Output Protocol Layer

This layer converts internal Agent output into user-facing or competition-facing formats.

Responsibilities:

- Convert `[IMG:id]` markers into `<PIC>` placeholders.
- Extract `image_ids` in order and remove duplicates.
- Normalize answer text for CSV and JSON submissions.
- Preserve answer text and image references separately.
- Export batch results to JSONL and submissions to CSV/JSON/JSONL.

Current code mapping:

- `postprocess_answer()`
- `normalize_submission_text()`
- `format_submission_ret()`
- `export_submission()`

Target output:

```text
AgentOutput {
  answer_text,
  text_with_pic,
  image_ids,
  route,
  confidence,
  trace_id
}
```

### 7. Evaluation And Observability Layer

This layer moves the system from "can run" to "can be measured".

Existing evaluation:

- Batch question runner.
- Per-question result JSONL.
- Submission exporter.
- LLM-judge scoring.
- Retrieval debug logs through `RAG_VERBOSE_RETRIEVAL`.

Recommended evaluation dimensions:

- Answer correctness.
- Image ID correctness and coverage.
- Customer-service route accuracy.
- RAG no-answer precision.
- Retrieval hit rate.
- Source filter accuracy.
- Hallucination rate.
- Average latency.
- Retry count and failure rate.
- Cost per answer when API usage data is available.

Recommended trace record:

```text
AgentTrace {
  request_id,
  question,
  route_decision,
  sub_questions,
  retrieval_queries,
  retrieved_docs_before_filter,
  selected_docs,
  image_caption_docs,
  llm_calls,
  grounding_result,
  final_answer,
  image_ids,
  errors,
  elapsed_seconds
}
```

Trace records should be written as JSONL under `eval/traces/` or `logs/traces/` for batch runs. Interactive chat can keep tracing optional through configuration or an environment variable.

## Agent State Model

The current implementation mostly passes local variables through the call stack. A clearer framework should introduce a serializable `AgentState` for debugging, pause/resume, and evaluation.

Recommended state:

```text
AgentState {
  request_id,
  original_question,
  current_query,
  image_path,
  image_description,
  language,
  route,
  sub_questions,
  retrieval_queries,
  raw_docs,
  selected_docs,
  context,
  draft_answers,
  merged_answer,
  grounding_result,
  final_answer,
  image_ids,
  errors,
  status
}
```

Allowed status values:

```text
initialized
input_understood
routed
retrieving
generating
verifying
formatting
completed
failed
needs_human
```

This does not require adopting a heavyweight multi-agent framework. It can be implemented as a small dataclass or Pydantic model and gradually threaded through the existing `CustomerServiceAgent.answer()` flow.

## Workflow Selection Policy

The project should use the simplest reliable orchestration shape for each request.

Use a normal LLM call when:

- The task is only image description, query rewriting, answer refinement, answer merging, or judging.

Use a deterministic workflow when:

- The path is known: preprocess, build index, batch eval, export submission, customer-service fallback.

Use the RAG Agent path when:

- The user asks product-specific manual questions requiring retrieval evidence.

Use decomposition plus repeated RAG when:

- One question contains multiple independent questions.

Avoid multi-agent orchestration for now because the current system's bottleneck is retrieval quality, state visibility, and evaluation, not parallel role collaboration.

## Reliability And Human Collaboration

Production-style reliability should be added around the existing flow.

Failure handling:

- Retry model and retrieval calls with bounded attempts.
- Record failed questions and exception messages.
- Continue batch evaluation after single-question failure.
- Preserve partial results in JSONL, which the current `eval_runner.py` already does.

Recoverability:

- Use trace IDs for every batch question.
- Store `AgentState` snapshots when batch mode is enabled.
- Support retrying only failed question IDs.
- Keep generated result files versioned by question set and run name.

Human collaboration:

- Add `needs_human` for high-risk service requests, safety-sensitive repair guidance, compensation disputes, and low-confidence outputs.
- Return a safe user-facing answer while preserving a trace for manual review.

Safety guardrails:

- Do not invent refund timelines, compensation values, installation guarantees, or repair procedures.
- Do not use generic customer-service fallback for English product-manual questions unless configured.
- Do not drop `[IMG:id]` markers from evidence-backed answers.
- Do not expose retrieval scores or internal source labels in final answers.

## Implementation Scope

The first implementation should stay conservative:

1. Add a small `AgentState` and trace schema.
2. Extract routing into a dedicated module.
3. Add trace JSONL writing to batch eval.
4. Add a few focused tests for route decisions and trace contents.
5. Keep retrieval and answer behavior unchanged unless tests show a clear issue.

This keeps the current competition performance path intact while making the Agent framework easier to explain, debug, evaluate, and extend.

## Acceptance Criteria

The framework design is considered implemented when:

- The project has a documented Agent architecture with layers, state, routing, tools, context, verification, output, and evaluation.
- The code can produce a structured trace for each batch question.
- Route decisions are visible in trace records.
- Existing tests still pass.
- Existing batch evaluation and submission export commands still work.
- The system can be described accurately as a workflow-driven multimodal RAG customer-service Agent.
