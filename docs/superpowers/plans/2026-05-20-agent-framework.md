# Agent Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the first production-shaped Agent framework pieces: explicit routing, serializable Agent state/trace models, and optional batch trace JSONL output.

**Architecture:** Keep answer behavior unchanged while extracting route decisions and trace data around the existing `CustomerServiceAgent` flow. Add small dataclasses in focused modules, use them from the Agent and eval runner, and verify with unit tests before implementation.

**Tech Stack:** Python, dataclasses, unittest, LangChain Document objects, existing CLI/eval scripts.

---

## File Structure

- Create `src/agent/routing.py`: route enums, route decision dataclass, and pure routing helper functions.
- Create `src/agent/state.py`: serializable `AgentState`, `AgentTrace`, and document serialization helpers.
- Modify `src/agent/agent.py`: use `decide_route()` for route decisions, add `answer_with_trace()`, preserve `answer()` public behavior.
- Modify `eval/eval_runner.py`: optional trace output path and trace writing during batch runs.
- Modify `run.py`: expose `--trace-output` for `python run.py eval`.
- Create `tests/test_agent_routing_framework.py`: route behavior tests.
- Create `tests/test_agent_state_trace.py`: serialization tests.
- Create `tests/test_eval_tracing.py`: batch trace writing test using a fake Agent.

## Task 1: Routing Module

**Files:**
- Create: `src/agent/routing.py`
- Test: `tests/test_agent_routing_framework.py`
- Modify: `src/agent/agent.py`

- [ ] **Step 1: Write failing route tests**

Add `tests/test_agent_routing_framework.py`:

```python
import unittest

from src.agent.routing import AgentRoute, decide_route


class AgentRoutingFrameworkTests(unittest.TestCase):
    def test_routes_generic_customer_service_to_workflow(self):
        decision = decide_route("我想退款，物流也一直没更新")
        self.assertEqual(decision.route, AgentRoute.CUSTOMER_SERVICE)
        self.assertIn("generic_customer_service", decision.reason)

    def test_routes_english_manual_query_to_manual_rag(self):
        decision = decide_route("How do I erase a single image from my Canon camera?")
        self.assertEqual(decision.route, AgentRoute.MANUAL_RAG)
        self.assertIn("manual_or_retrieval", decision.reason)

    def test_routes_multi_question_to_decomposed_rag_when_cot_enabled(self):
        decision = decide_route("电钻怎么充电？滤网怎么更换？", enable_cot=True)
        self.assertEqual(decision.route, AgentRoute.DECOMPOSED_RAG)
        self.assertIn("multi_question", decision.reason)
```

- [ ] **Step 2: Run route tests to verify RED**

Run: `python -m unittest tests.test_agent_routing_framework -v`

Expected: FAIL because `src.agent.routing` does not exist.

- [ ] **Step 3: Implement minimal routing module**

Create `src/agent/routing.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from src.retrieval.manual_source_rules import (
    is_mainly_english_query,
    required_source_substrings,
)


class AgentRoute(str, Enum):
    CUSTOMER_SERVICE = "customer_service"
    MANUAL_RAG = "manual_rag"
    DECOMPOSED_RAG = "decomposed_rag"
    NO_ANSWER = "no_answer"
    HUMAN_REVIEW = "human_review"


@dataclass
class RouteDecision:
    route: AgentRoute
    reason: str
    confidence: float = 1.0
    risk_level: str = "normal"

    def to_dict(self) -> dict:
        return {
            "route": self.route.value,
            "reason": self.reason,
            "confidence": self.confidence,
            "risk_level": self.risk_level,
        }


GENERIC_CUSTOMER_SERVICE_PATTERNS = (
    r"质量问题",
    r"客服.*没人管",
    r"联系客服",
    r"纸质版说明书",
    r"电子版.*说明书",
    r"智能客服",
    r"解答不了",
    r"售后保障卡",
    r"以旧换新",
    r"上门安装",
    r"终身维修",
    r"试用",
    r"试用期间",
    r"延长试用",
    r"质保期",
    r"保修期内",
    r"更换配件",
    r"配件费",
    r"维修人员",
    r"退款",
    r"退货",
    r"换货",
    r"取消订单",
    r"订单.*取消",
    r"发票",
    r"物流",
    r"快递",
    r"揽收",
    r"签收",
    r"投诉",
    r"补发",
    r"补寄",
    r"少发",
    r"漏发",
    r"运费",
    r"赔偿",
    r"售后",
    r"到货",
    r"到账",
)


def decide_route(
    question: str,
    *,
    enable_cot: bool = False,
    english_rag_only_no_customer_service_llm: bool = True,
) -> RouteDecision:
    normalized = re.sub(r"\s+", "", question or "")
    if (
        _should_use_customer_service_directly(normalized)
        and _may_use_customer_service_llm(
            question,
            english_rag_only_no_customer_service_llm=english_rag_only_no_customer_service_llm,
        )
    ):
        return RouteDecision(
            route=AgentRoute.CUSTOMER_SERVICE,
            reason="generic_customer_service",
            confidence=0.95,
        )
    if enable_cot and _looks_like_multi_question(question):
        return RouteDecision(
            route=AgentRoute.DECOMPOSED_RAG,
            reason="multi_question_with_cot",
            confidence=0.80,
        )
    return RouteDecision(
        route=AgentRoute.MANUAL_RAG,
        reason="manual_or_retrieval",
        confidence=0.70,
    )


def _should_use_customer_service_directly(normalized_question: str) -> bool:
    return any(
        re.search(pattern, normalized_question, re.IGNORECASE)
        for pattern in GENERIC_CUSTOMER_SERVICE_PATTERNS
    )


def _may_use_customer_service_llm(
    question: str,
    *,
    english_rag_only_no_customer_service_llm: bool,
) -> bool:
    if not english_rag_only_no_customer_service_llm:
        return True
    if is_mainly_english_query(question or ""):
        return False
    return not bool(required_source_substrings(question or ""))


def _looks_like_multi_question(question: str) -> bool:
    text = question or ""
    return text.count("?") + text.count("？") >= 2
```

- [ ] **Step 4: Run route tests to verify GREEN**

Run: `python -m unittest tests.test_agent_routing_framework -v`

Expected: PASS.

- [ ] **Step 5: Wire Agent class constants to routing module**

Modify `src/agent/agent.py` imports and class constants:

```python
from src.agent.routing import (
    AgentRoute,
    GENERIC_CUSTOMER_SERVICE_PATTERNS,
    decide_route,
)
```

Replace the class-level `GENERIC_CUSTOMER_SERVICE_PATTERNS = (...)` tuple with:

```python
    GENERIC_CUSTOMER_SERVICE_PATTERNS = GENERIC_CUSTOMER_SERVICE_PATTERNS
```

This keeps existing tests that call `CustomerServiceAgent._should_use_customer_service_directly()` working while making the source of truth `src/agent/routing.py`.

- [ ] **Step 6: Run existing route-related tests**

Run: `python -m unittest tests.test_customer_service_routing -v`

Expected: PASS.

## Task 2: Agent State And Trace Models

**Files:**
- Create: `src/agent/state.py`
- Test: `tests/test_agent_state_trace.py`

- [ ] **Step 1: Write failing serialization tests**

Add `tests/test_agent_state_trace.py`:

```python
import unittest

from langchain_core.documents import Document

from src.agent.routing import AgentRoute, RouteDecision
from src.agent.state import AgentState, AgentStatus, AgentTrace, document_to_trace_dict


class AgentStateTraceTests(unittest.TestCase):
    def test_document_to_trace_dict_keeps_core_metadata(self):
        doc = Document(
            page_content="hello [IMG:abc]",
            metadata={
                "source": "manual.txt",
                "chunk_id": 7,
                "related_images": ["abc"],
                "relevance_score": 0.91,
                "ignored": {"nested": "value"},
            },
        )

        payload = document_to_trace_dict(doc)

        self.assertEqual(payload["source"], "manual.txt")
        self.assertEqual(payload["chunk_id"], 7)
        self.assertEqual(payload["related_images"], ["abc"])
        self.assertEqual(payload["relevance_score"], 0.91)
        self.assertIn("hello", payload["content_preview"])
        self.assertNotIn("ignored", payload)

    def test_agent_state_to_trace_contains_route_and_answer(self):
        state = AgentState(
            request_id="req-1",
            original_question="怎么退款？",
            route_decision=RouteDecision(AgentRoute.CUSTOMER_SERVICE, "generic_customer_service", 0.95),
            final_answer="可以为您处理退款申请。",
            image_ids=[],
            status=AgentStatus.COMPLETED,
            elapsed_seconds=1.2,
        )

        trace = AgentTrace.from_state(state).to_dict()

        self.assertEqual(trace["request_id"], "req-1")
        self.assertEqual(trace["route_decision"]["route"], "customer_service")
        self.assertEqual(trace["final_answer"], "可以为您处理退款申请。")
        self.assertEqual(trace["status"], "completed")
```

- [ ] **Step 2: Run state tests to verify RED**

Run: `python -m unittest tests.test_agent_state_trace -v`

Expected: FAIL because `src.agent.state` does not exist.

- [ ] **Step 3: Implement state module**

Create `src/agent/state.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, List, Optional

from langchain_core.documents import Document

from src.agent.routing import RouteDecision


class AgentStatus(str, Enum):
    INITIALIZED = "initialized"
    INPUT_UNDERSTOOD = "input_understood"
    ROUTED = "routed"
    RETRIEVING = "retrieving"
    GENERATING = "generating"
    VERIFYING = "verifying"
    FORMATTING = "formatting"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_HUMAN = "needs_human"


@dataclass
class AgentState:
    request_id: str
    original_question: str
    current_query: str = ""
    image_path: Optional[str] = None
    image_description: str = ""
    language: str = ""
    route_decision: Optional[RouteDecision] = None
    sub_questions: List[str] = field(default_factory=list)
    retrieval_queries: List[str] = field(default_factory=list)
    raw_docs: List[Document] = field(default_factory=list)
    selected_docs: List[Document] = field(default_factory=list)
    image_caption_docs: List[Document] = field(default_factory=list)
    context: str = ""
    draft_answers: List[str] = field(default_factory=list)
    merged_answer: str = ""
    grounding_result: str = ""
    final_answer: str = ""
    text_with_pic: str = ""
    image_ids: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    status: AgentStatus = AgentStatus.INITIALIZED
    started_at: float = field(default_factory=time.time)
    elapsed_seconds: float = 0.0


@dataclass
class AgentTrace:
    state: AgentState

    @classmethod
    def from_state(cls, state: AgentState) -> "AgentTrace":
        return cls(state=state)

    def to_dict(self) -> dict:
        state = self.state
        return {
            "request_id": state.request_id,
            "question": state.original_question,
            "current_query": state.current_query,
            "image_path": state.image_path,
            "image_description": state.image_description,
            "language": state.language,
            "route_decision": (
                state.route_decision.to_dict()
                if state.route_decision is not None
                else None
            ),
            "sub_questions": state.sub_questions,
            "retrieval_queries": state.retrieval_queries,
            "raw_docs": [document_to_trace_dict(doc) for doc in state.raw_docs],
            "selected_docs": [document_to_trace_dict(doc) for doc in state.selected_docs],
            "image_caption_docs": [
                document_to_trace_dict(doc) for doc in state.image_caption_docs
            ],
            "grounding_result": state.grounding_result,
            "final_answer": state.final_answer,
            "text_with_pic": state.text_with_pic,
            "image_ids": state.image_ids,
            "errors": state.errors,
            "status": state.status.value,
            "elapsed_seconds": state.elapsed_seconds,
        }


def document_to_trace_dict(doc: Document) -> dict:
    metadata = doc.metadata or {}
    payload = {
        "source": metadata.get("source", ""),
        "chunk_id": metadata.get("chunk_id"),
        "related_images": metadata.get("related_images", []),
        "relevance_score": metadata.get("relevance_score"),
        "retrieval_score": metadata.get("retrieval_score"),
        "rerank_score": metadata.get("rerank_score"),
        "doc_type": metadata.get("doc_type"),
        "content_preview": _preview(doc.page_content),
    }
    return {key: value for key, value in payload.items() if value is not None}


def _preview(text: str, limit: int = 300) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit] + "..."
```

- [ ] **Step 4: Run state tests to verify GREEN**

Run: `python -m unittest tests.test_agent_state_trace -v`

Expected: PASS.

## Task 3: Agent Trace API

**Files:**
- Modify: `src/agent/agent.py`
- Test: `tests/test_agent_state_trace.py`

- [ ] **Step 1: Add failing test for answer_with_trace using a lightweight fake**

Append to `tests/test_agent_state_trace.py`:

```python
from src.agent.agent import CustomerServiceAgent


class LightweightTraceAgent(CustomerServiceAgent):
    def __init__(self):
        pass

    def _answer_internal(self, question, image_path, enable_cot, enable_hallucination_check, state):
        state.route_decision = RouteDecision(AgentRoute.CUSTOMER_SERVICE, "generic_customer_service", 0.95)
        state.final_answer = "ok"
        state.text_with_pic = "ok"
        state.image_ids = []
        return "ok", []


class AgentAnswerTraceApiTests(unittest.TestCase):
    def test_answer_with_trace_returns_existing_answer_shape_and_trace(self):
        agent = LightweightTraceAgent()

        answer, image_ids, trace = agent.answer_with_trace("hello")

        self.assertEqual(answer, "ok")
        self.assertEqual(image_ids, [])
        self.assertEqual(trace["question"], "hello")
        self.assertEqual(trace["route_decision"]["route"], "customer_service")
        self.assertEqual(trace["status"], "completed")
```

- [ ] **Step 2: Run test to verify RED**

Run: `python -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`

Expected: FAIL because `answer_with_trace()` and `_answer_internal()` do not exist.

- [ ] **Step 3: Implement answer_with_trace wrapper**

Modify `src/agent/agent.py`:

```python
import time
import uuid
```

Add imports:

```python
from src.agent.state import AgentState, AgentStatus, AgentTrace
from src.agent.routing import AgentRoute, decide_route
```

Change `answer()` to:

```python
    def answer(...):
        text_with_pic, image_ids, _trace = self.answer_with_trace(
            question=question,
            image_path=image_path,
            enable_cot=enable_cot,
            enable_hallucination_check=enable_hallucination_check,
        )
        return text_with_pic, image_ids
```

Add:

```python
    def answer_with_trace(...):
        state = AgentState(
            request_id=str(uuid.uuid4()),
            original_question=question,
            image_path=image_path,
        )
        try:
            text_with_pic, image_ids = self._answer_internal(
                question,
                image_path,
                enable_cot,
                enable_hallucination_check,
                state,
            )
            state.status = AgentStatus.COMPLETED
            state.text_with_pic = text_with_pic
            state.image_ids = image_ids
            state.final_answer = state.final_answer or text_with_pic
            return text_with_pic, image_ids, AgentTrace.from_state(state).to_dict()
        except Exception as exc:
            state.status = AgentStatus.FAILED
            state.errors.append(str(exc))
            raise
        finally:
            state.elapsed_seconds = round(time.time() - state.started_at, 3)
```

Move the current body of `answer()` into `_answer_internal(..., state: AgentState)` and update local trace state as conservatively as possible.

- [ ] **Step 4: Run trace API test**

Run: `python -m unittest tests.test_agent_state_trace.AgentAnswerTraceApiTests -v`

Expected: PASS.

- [ ] **Step 5: Run existing Agent unit tests**

Run: `python -m unittest tests.test_customer_service_routing tests.test_agent_prioritization tests.test_image_caption_cleaning -v`

Expected: PASS.

## Task 4: Batch Trace Writer

**Files:**
- Modify: `eval/eval_runner.py`
- Modify: `run.py`
- Test: `tests/test_eval_tracing.py`

- [ ] **Step 1: Write failing eval trace test**

Add `tests/test_eval_tracing.py`:

```python
import json
import os
import tempfile
import unittest

from eval.eval_runner import run_evaluation


class FakeTraceAgent:
    def answer_with_trace(self, question, image_path=None, enable_cot=False, enable_hallucination_check=False):
        return "answer", ["img1"], {
            "request_id": "req-1",
            "question": question,
            "route_decision": {"route": "manual_rag", "reason": "manual_or_retrieval"},
            "final_answer": "answer",
            "image_ids": ["img1"],
            "status": "completed",
        }


class EvalTracingTests(unittest.TestCase):
    def test_run_evaluation_writes_trace_jsonl_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = os.path.join(tmp, "results.jsonl")
            trace_path = os.path.join(tmp, "traces.jsonl")

            run_evaluation(
                FakeTraceAgent(),
                [{"id": "1", "question": "How to use it?"}],
                output_path,
                trace_output_path=trace_path,
                max_retries=0,
            )

            with open(trace_path, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "1")
        self.assertEqual(rows[0]["trace"]["route_decision"]["route"], "manual_rag")
```

- [ ] **Step 2: Run eval trace test to verify RED**

Run: `python -m unittest tests.test_eval_tracing -v`

Expected: FAIL because `run_evaluation()` has no `trace_output_path` argument.

- [ ] **Step 3: Implement trace output in eval runner**

Modify `run_evaluation()` signature:

```python
def run_evaluation(..., retry_delay: float = 5.0, trace_output_path: str = None):
```

Open the trace file when provided:

```python
    trace_file = None
    if trace_output_path:
        os.makedirs(os.path.dirname(trace_output_path), exist_ok=True)
        trace_file = open(trace_output_path, "w", encoding="utf-8")
```

Use `answer_with_trace()` when available:

```python
                    if hasattr(agent, "answer_with_trace"):
                        answer_text, image_ids, trace = agent.answer_with_trace(...)
                    else:
                        answer_text, image_ids = agent.answer(...)
                        trace = None
```

After each result write:

```python
            if trace_file is not None:
                trace_file.write(json.dumps({"id": qid, "trace": trace}, ensure_ascii=False) + "\n")
                trace_file.flush()
```

Close `trace_file` in a `finally` block.

- [ ] **Step 4: Add CLI argument passthrough**

In `eval/eval_runner.py`, add:

```python
parser.add_argument("--trace-output", default=None)
```

Pass `trace_output_path=args.trace_output` into `run_evaluation()`.

In `run.py`, add `sub_eval.add_argument("--trace-output", default=None)` and pass `--trace-output` into the subprocess command only when set.

- [ ] **Step 5: Run eval trace test to verify GREEN**

Run: `python -m unittest tests.test_eval_tracing -v`

Expected: PASS.

## Task 5: Verification

**Files:**
- No new files.

- [ ] **Step 1: Run focused tests**

Run:

```bash
python -m unittest tests.test_agent_routing_framework tests.test_agent_state_trace tests.test_eval_tracing -v
```

Expected: PASS.

- [ ] **Step 2: Run full unit test suite**

Run:

```bash
python -m unittest discover tests -v
```

Expected: PASS.

- [ ] **Step 3: Inspect changed files**

Run:

```bash
git diff -- src/agent/routing.py src/agent/state.py src/agent/agent.py eval/eval_runner.py run.py tests/test_agent_routing_framework.py tests/test_agent_state_trace.py tests/test_eval_tracing.py
```

Expected: Only intended framework, trace, and tests changed.

## Self-Review

Spec coverage:

- Routing: Task 1.
- State and trace schema: Task 2.
- Agent trace API: Task 3.
- Batch trace JSONL: Task 4.
- Tests and verification: Task 5.

No implementation task intentionally changes retrieval ranking, prompt behavior, image caption logic, or answer formatting beyond adding trace metadata around the existing flow.
