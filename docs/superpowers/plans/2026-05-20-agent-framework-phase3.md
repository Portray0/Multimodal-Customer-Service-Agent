# Agent Framework Phase 3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the remaining practical reliability and human-collaboration framework loops: high-risk human review and retry-only-failed batch evaluation.

**Architecture:** Keep the existing workflow-driven Agent intact. Add pure routing helpers for human-review decisions, preserve `needs_human` status in traces, and add small eval-runner helpers that filter question sets from previous failed result or trace files.

**Tech Stack:** Python dataclasses, unittest, argparse, JSON/JSONL helpers, existing Agent/eval runner.

---

## File Structure

- Modify `src/agent/routing.py`: add high-risk route policy.
- Modify `src/agent/agent.py`: return safe human-review output and preserve `needs_human` status.
- Modify `eval/eval_runner.py`: load failed IDs and filter questions before batch evaluation.
- Modify `run.py`: pass retry-failed CLI option through to `eval/eval_runner.py`.
- Modify `tests/test_agent_routing_framework.py`: cover human-review route.
- Modify `tests/test_agent_state_trace.py`: cover `answer_with_trace()` preserving `needs_human`.
- Create `tests/test_eval_retry_failed.py`: cover failed-ID loading and filtering.

## Task 1: Human-Review Routing

**Files:**
- Modify: `src/agent/routing.py`
- Test: `tests/test_agent_routing_framework.py`

- [x] **Step 1: Write failing route test**

Add a test asserting a high-risk support question routes to `AgentRoute.HUMAN_REVIEW`, with `risk_level == "high"`.

- [x] **Step 2: Run test to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_routing_framework -v`

Expected: FAIL because the route still resolves to another route.

- [x] **Step 3: Implement high-risk route policy**

Add compact English and Chinese high-risk patterns, check them before customer-service and RAG routing, and return `RouteDecision(AgentRoute.HUMAN_REVIEW, "human_review_required", 0.98, "high")`.

- [x] **Step 4: Run test to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_routing_framework -v`

Expected: PASS.

## Task 2: Human-Review Trace Preservation

**Files:**
- Modify: `src/agent/agent.py`
- Test: `tests/test_agent_state_trace.py`

- [x] **Step 1: Write failing trace test**

Add a lightweight Agent test for a high-risk request. Assert the answer is safe, the trace route is `human_review`, and trace status is `needs_human`.

- [x] **Step 2: Run test to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`

Expected: FAIL because `answer_with_trace()` currently marks returned answers as completed and no safe human-review output exists.

- [x] **Step 3: Implement safe human-review response**

In `CustomerServiceAgent._answer_internal()`, handle `AgentRoute.HUMAN_REVIEW` after routing and before other workflows. Set `AgentStatus.NEEDS_HUMAN`, fill a `ContextBundle` with `human_review_required`, and return a safe answer without invoking the fallback LLM.

- [x] **Step 4: Preserve status in wrapper**

Change `answer_with_trace()` so it does not overwrite `AgentStatus.NEEDS_HUMAN` with `COMPLETED`.

- [x] **Step 5: Run test to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`

Expected: PASS.

## Task 3: Retry Only Failed Question IDs

**Files:**
- Modify: `eval/eval_runner.py`
- Modify: `run.py`
- Test: `tests/test_eval_retry_failed.py`

- [x] **Step 1: Write failing failed-ID helper tests**

Add tests for `load_failed_question_ids()` and `filter_questions_by_ids()` using previous result JSONL and trace JSONL rows.

- [x] **Step 2: Run tests to verify RED**

Run: `.venv\Scripts\python.exe -m unittest tests.test_eval_retry_failed -v`

Expected: FAIL because the helper module functions do not exist.

- [x] **Step 3: Implement helper functions**

Add functions that load failed IDs from result JSONL or trace JSONL. Treat `status == "failed"`, non-empty `errors`, or failure-prefixed answers as failed. Preserve original question ordering when filtering.

- [x] **Step 4: Add CLI passthrough**

Add `--retry-failed-from` to `eval/eval_runner.py` and `run.py`. In `eval_runner.main()`, filter loaded questions before `run_evaluation()`.

- [x] **Step 5: Run tests to verify GREEN**

Run: `.venv\Scripts\python.exe -m unittest tests.test_eval_retry_failed -v`

Expected: PASS.

## Task 4: Verification And Commit

- [x] **Step 1: Run focused tests**

Run: `.venv\Scripts\python.exe -m unittest tests.test_agent_routing_framework tests.test_agent_state_trace tests.test_eval_retry_failed tests.test_eval_tracing -v`

Expected: PASS.

- [x] **Step 2: Run full tests**

Run: `.venv\Scripts\python.exe -m unittest discover tests -v`

Expected: PASS.

- [x] **Step 3: Check diff**

Run: `git diff --check`

Expected: no whitespace errors.

- [x] **Step 4: Commit Phase 3 files**

Stage only Phase 3 code, tests, and planning/progress docs. Do not stage configs or data/images.

## Self-Review

This phase intentionally does not add cost accounting because API usage metadata is not consistently exposed by the current model wrappers. It completes the concrete recoverability and human-collaboration items that can be implemented without changing retrieval behavior.
