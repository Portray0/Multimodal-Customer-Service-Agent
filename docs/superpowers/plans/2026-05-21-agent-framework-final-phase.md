# Agent Framework Final Phase Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the remaining Agent framework design targets: structured output, richer trace observability, batch state snapshots, and expanded trace summary metrics.

**Architecture:** Add focused serializable fields around the existing workflow without changing answer generation or retrieval order. `AgentOutput` formalizes the existing answer tuple in trace records; `tool_results` and `llm_calls` expose high-level workflow telemetry; eval tracing writes state snapshots and summary aggregates beside trace JSONL.

**Tech Stack:** Python dataclasses, unittest, JSON/JSONL helpers, existing Agent and eval runner.

---

## File Structure

- Modify `src/agent/state.py`: add `AgentOutput`, `tool_results`, `llm_calls`, and trace serialization.
- Modify `src/agent/agent.py`: populate output and high-level observability records.
- Modify `eval/eval_runner.py`: write state snapshot JSONL and expand summary metrics.
- Modify `tests/test_agent_state_trace.py`: cover output and observability serialization.
- Modify `tests/test_eval_tracing.py`: cover snapshot output and summary metrics.

## Task 1: Structured Output And Observability Fields

**Files:**
- Modify: `src/agent/state.py`
- Modify: `src/agent/agent.py`
- Test: `tests/test_agent_state_trace.py`

- [x] **Step 1: Write failing state/trace tests**

Add tests that import `AgentOutput`, assert `AgentTrace` includes `agent_output`, `tool_results`, and `llm_calls`, and assert `answer_with_trace()` populates `agent_output`.

- [x] **Step 2: Run tests to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace -v`

Expected: FAIL because `AgentOutput` and trace fields do not exist.

- [x] **Step 3: Implement dataclass and fields**

Add `AgentOutput` to `src/agent/state.py`; add `agent_output`, `tool_results`, and `llm_calls` fields to `AgentState`; serialize them in `AgentTrace.to_dict()`.

- [x] **Step 4: Populate AgentOutput and telemetry**

In `CustomerServiceAgent.answer_with_trace()`, build `AgentOutput` from existing final answer, `<PIC>` text, image IDs, route, confidence, and request ID. Add high-level `ToolResult` and `llm_calls` records in routing, fallback, human-review, retrieval, and RAG generation paths.

- [x] **Step 5: Run tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace -v`

Expected: PASS.

## Task 2: Batch State Snapshots And Summary Metrics

**Files:**
- Modify: `eval/eval_runner.py`
- Test: `tests/test_eval_tracing.py`

- [x] **Step 1: Write failing eval tracing test**

Extend the trace-output test to assert a sibling `*_state_snapshots.jsonl` exists and summary includes selected-doc, retrieval-query, human-review, and token totals.

- [x] **Step 2: Run test to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_eval_tracing -v`

Expected: FAIL because snapshots and expanded metrics are not written.

- [x] **Step 3: Implement snapshot writing**

When `trace_output_path` is supplied, write a sibling JSONL file where each row is `{"id": qid, "state": trace}`.

- [x] **Step 4: Expand summary aggregation**

Compute `average_selected_docs`, `average_retrieval_queries`, `human_review_questions`, `total_prompt_tokens`, `total_completion_tokens`, `total_tokens`, and nullable `estimated_cost_usd`.

- [x] **Step 5: Run test to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_eval_tracing -v`

Expected: PASS.

## Task 3: Final Verification And Commit

- [x] **Step 1: Run focused tests**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace tests.test_eval_tracing tests.test_eval_retry_failed tests.test_agent_routing_framework -v`

Expected: PASS.

- [x] **Step 2: Run full tests**

Run: `.venv\Scripts\python.exe -m unittest discover tests -v`

Expected: PASS.

- [x] **Step 3: Check diff**

Run: `git diff --check`

Expected: no whitespace errors.

- [ ] **Step 4: Commit final phase files**

Stage only final-phase code, tests, and planning/progress docs. Do not stage configs or data/images.

## Self-Review

This completes all concrete design targets without changing retrieval ranking, prompts, or public answer behavior. Cost accounting remains nullable and data-driven because the model wrappers do not reliably expose provider-specific price metadata.
