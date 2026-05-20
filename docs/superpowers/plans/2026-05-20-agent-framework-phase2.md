# Agent Framework Phase 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the next framework objects from the Agent design: structured input, tool result, context bundle, and batch trace summary metrics.

**Architecture:** Add focused dataclasses that wrap existing behavior without changing retrieval or answer generation. Populate trace with input/context summaries and write a small summary JSON beside optional trace JSONL in batch evaluation.

**Tech Stack:** Python dataclasses, unittest, LangChain Document, existing eval runner.

---

## File Structure

- Modify `src/agent/state.py`: add `AgentInput`, `ToolResult`, `ContextBundle`, and trace fields.
- Modify `src/agent/agent.py`: populate `AgentInput` and `ContextBundle` while preserving answer behavior.
- Modify `eval/eval_runner.py`: when `trace_output_path` is supplied, write a summary JSON with route counts, status counts, average latency, failures, and image coverage.
- Modify `tests/test_agent_state_trace.py`: cover serialization of new framework objects.
- Modify `tests/test_eval_tracing.py`: cover trace summary output.

## Task 1: Framework Objects

**Files:**
- Modify: `src/agent/state.py`
- Test: `tests/test_agent_state_trace.py`

- [x] **Step 1: Write failing tests**

Add tests that import `AgentInput`, `ContextBundle`, and `ToolResult`, assert `to_dict()` output, and assert `AgentTrace` includes `agent_input` and `context_bundle`.

- [x] **Step 2: Run tests to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace -v`

Expected: FAIL because the new classes and trace fields do not exist.

- [x] **Step 3: Implement dataclasses**

Add focused dataclasses to `src/agent/state.py`. Keep them pure and serializable.

- [x] **Step 4: Run tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace -v`

Expected: PASS.

## Task 2: Agent Trace Population

**Files:**
- Modify: `src/agent/agent.py`
- Test: `tests/test_agent_state_trace.py`

- [x] **Step 1: Write failing trace population test**

Extend `LightweightTraceAgent` test to assert trace includes `agent_input.question`, `agent_input.language`, and `context_bundle`.

- [x] **Step 2: Run test to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`

Expected: FAIL because `answer_with_trace()` does not populate these fields.

- [x] **Step 3: Populate state fields**

In `CustomerServiceAgent._answer_internal()`, set `state.agent_input` after input understanding and set `state.context_bundle` after documents are selected.

- [x] **Step 4: Run test to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`

Expected: PASS.

## Task 3: Trace Summary Metrics

**Files:**
- Modify: `eval/eval_runner.py`
- Test: `tests/test_eval_tracing.py`

- [x] **Step 1: Write failing summary test**

Add a test that calls `run_evaluation()` with `trace_output_path` and asserts a sibling `*_summary.json` is written with `route_counts`, `status_counts`, `total_questions`, `failed_questions`, `answers_with_images`, and `average_elapsed_seconds`.

- [x] **Step 2: Run test to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_eval_tracing -v`

Expected: FAIL because no summary file is written.

- [x] **Step 3: Implement summary writing**

Collect trace rows during `run_evaluation()` and write a summary JSON after the loop when trace output is enabled.

- [x] **Step 4: Run test to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_eval_tracing -v`

Expected: PASS.

## Task 4: Verification And Commit

- [x] **Step 1: Run focused tests**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace tests.test_eval_tracing -v`

Expected: PASS.

- [x] **Step 2: Run full tests**

Run: `.venv\Scripts\python.exe -m unittest discover tests -v`

Expected: PASS.

- [x] **Step 3: Commit only phase 2 files**

Stage the modified code, tests, and this plan file. Do not stage local config or data image changes.

## Self-Review

This phase covers the remaining lightweight framework objects from the original design. It does not implement human review orchestration, retry-only-failed IDs, or cost tracking because those need separate business and runtime decisions.
