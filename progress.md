# Progress

## 2026-05-20

- Continued from commit `29bf44e feat: complete agent framework objects`.
- Reviewed the Agent framework design and identified Phase 3 reliability and human-collaboration work.
- Added failing tests for human-review routing, `needs_human` trace preservation, and retry-failed ID helpers.
- Verified RED:
  - `tests.test_agent_routing_framework` failed because high-risk request still routed to `manual_rag`.
  - `tests.test_agent_state_trace.AgentAnswerTraceApiTests` failed because human-review request still entered retrieval.
  - `tests.test_eval_retry_failed` failed because failed-ID helper functions did not exist.
- Implemented high-risk human-review routing and safe `needs_human` answer path.
- Implemented failed-ID extraction and question filtering, plus `--retry-failed-from` passthrough in `eval/eval_runner.py` and `run.py`.
- Verified GREEN for:
  - `.venv\Scripts\python.exe -m unittest tests.test_agent_routing_framework -v`
  - `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`
  - `.venv\Scripts\python.exe -m unittest tests.test_eval_retry_failed -v`
- Ran Phase 3 focused suite:
  - `.venv\Scripts\python.exe -m unittest tests.test_agent_routing_framework tests.test_agent_state_trace tests.test_eval_retry_failed tests.test_eval_tracing -v`
  - Result: 13 tests passed.
- Ran full suite:
  - `.venv\Scripts\python.exe -m unittest discover tests -v`
  - Result: 26 tests passed, with existing FAISS/SWIG deprecation warnings.
- Ran `git diff --check`; no whitespace errors, only Windows line-ending warnings.

## 2026-05-21

- User requested all subsequent phases be completed.
- Reviewed design gaps after Phase 3: `AgentOutput`, `llm_calls`, tool trace records, state snapshots, and richer summary metrics remain.
- Added failing final-phase tests for `AgentOutput`, `tool_results`, `llm_calls`, state snapshots, and expanded summary metrics.
- Verified RED:
  - `tests.test_agent_state_trace` failed because `AgentOutput` did not exist.
  - `tests.test_eval_tracing` failed because `traces_state_snapshots.jsonl` was not written.
- Implemented final-phase trace output fields:
  - Added `AgentOutput` serialization to traces.
  - Populated high-level `tool_results` and `llm_calls` records in routing, human review, customer-service fallback, retrieval, generation, merge, and grounding paths.
  - Added eval state snapshot JSONL output and expanded trace summary metrics.
- Verified GREEN:
  - `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace -v`
  - `.venv\Scripts\python.exe -m unittest tests.test_eval_tracing -v`
- Ran final-phase focused regression:
  - `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace tests.test_eval_tracing tests.test_eval_retry_failed tests.test_agent_routing_framework -v`
  - Result: 14 tests passed.
- Ran full verification:
  - `.venv\Scripts\python.exe -m unittest discover tests -v`
  - Result: 27 tests passed, with existing FAISS/SWIG deprecation warnings.
- Ran `git diff --check`.
  - Result: exit code 0; no whitespace errors, only Windows line-ending warnings.
- Staged only final-phase code, tests, and planning docs; left unrelated config and `data/images` changes unstaged.
- Created final-phase commit `feat: complete agent framework observability`.

## 2026-05-21 Project Documentation

- User requested a detailed and educational project document.
- Added a new documentation phase to `task_plan.md`.
- Reviewed existing README, command entrypoint, config shape, Agent routing/state code, retrieval modules, preprocessing modules, eval tracing, and tests.
- Created `docs/PROJECT_GUIDE.zh-CN.md` as an educational project guide covering:
  - project purpose and architecture;
  - ordinary LLM vs workflow vs multi-agent choice;
  - data preprocessing, indexing, retrieval, routing, answer generation, trace, eval, reliability, and extension guidance;
  - learning path and troubleshooting checklist.
- Verified the document:
  - `Test-Path docs\PROJECT_GUIDE.zh-CN.md` returned `True`.
  - Markdown heading count: 28.
  - Fenced code block count: 36, an even number.
  - `Select-String` found no `TODO` or `TBD`.
  - `git diff --check` exited 0, with only Windows line-ending warnings for existing modified files.

## 2026-05-21 Resume-Aligned Documentation Enhancement

- User requested `PROJECT_GUIDE.zh-CN.md` be enhanced so the resume version's RAG and four Agent engineering capabilities are all described in detail.
- Added a resume-aligned documentation enhancement phase to `task_plan.md`.
- Added section `18. 简历亮点到项目实现的详细映射` to `docs/PROJECT_GUIDE.zh-CN.md`.
- Expanded the guide with detailed evidence for:
  - `<PIC>` to `[IMG:id]` multimodal RAG data flow;
  - FAISS + BM25 + dedupe + source filtering + threshold filtering + adjacent chunk completion + optional rerank;
  - image caption retrieval as supplementary multimodal evidence;
  - Workflow Agent architecture and task decomposition;
  - `manual_rag`, `customer_service`, `decomposed_rag`, and `human_review` routing;
  - `ToolResult`, `ContextBundle`, `AgentState`, `AgentTrace`, and `AgentOutput`;
  - eval outputs, state snapshots, summary metrics, failed-question retry, and human-in-the-loop reliability.
- Verified the enhanced document:
  - Markdown heading count: 41.
  - Fenced code block count: 52, an even number.
  - `Select-String` found no `TODO` or `TBD`.
  - Keyword checks found resume-relevant terms such as `ToolResult`, `ContextBundle`, `traces_state_snapshots`, `retry-failed-from`, `human_review`, and `needs_human`.
  - `git diff --check` exited 0, with only Windows line-ending warnings for existing modified files.
