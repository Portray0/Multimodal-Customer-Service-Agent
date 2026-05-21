"""Serializable Agent state and trace helpers."""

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
class AgentInput:
    request_id: str
    question: str
    original_question: str
    image_path: Optional[str] = None
    image_description: str = ""
    language: str = ""
    detected_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "original_question": self.original_question,
            "image_path": self.image_path,
            "image_description": self.image_description,
            "language": self.language,
            "detected_sources": self.detected_sources,
        }


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: str = ""
    metadata: dict = field(default_factory=dict)
    retryable: bool = False

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "metadata": self.metadata,
            "retryable": self.retryable,
        }


@dataclass
class ContextBundle:
    documents: List[Document] = field(default_factory=list)
    selected_doc_ids: List[str] = field(default_factory=list)
    dropped_doc_ids: List[str] = field(default_factory=list)
    image_ids: List[str] = field(default_factory=list)
    selection_reasons: List[str] = field(default_factory=list)
    context_text: str = ""

    def to_dict(self) -> dict:
        return {
            "documents": [document_to_trace_dict(doc) for doc in self.documents],
            "selected_doc_ids": self.selected_doc_ids,
            "dropped_doc_ids": self.dropped_doc_ids,
            "image_ids": self.image_ids,
            "selection_reasons": self.selection_reasons,
            "context_text_preview": _preview(self.context_text, limit=500),
        }


@dataclass
class AgentOutput:
    answer_text: str
    text_with_pic: str
    image_ids: List[str] = field(default_factory=list)
    route: str = ""
    confidence: float = 0.0
    trace_id: str = ""

    def to_dict(self) -> dict:
        return {
            "answer_text": self.answer_text,
            "text_with_pic": self.text_with_pic,
            "image_ids": self.image_ids,
            "route": self.route,
            "confidence": self.confidence,
            "trace_id": self.trace_id,
        }


@dataclass
class AgentState:
    request_id: str
    original_question: str
    agent_input: Optional[AgentInput] = None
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
    context_bundle: Optional[ContextBundle] = None
    agent_output: Optional[AgentOutput] = None
    tool_results: List[ToolResult] = field(default_factory=list)
    llm_calls: List[dict] = field(default_factory=list)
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
            "agent_input": (
                state.agent_input.to_dict()
                if state.agent_input is not None
                else None
            ),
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
            "selected_docs": [
                document_to_trace_dict(doc) for doc in state.selected_docs
            ],
            "image_caption_docs": [
                document_to_trace_dict(doc) for doc in state.image_caption_docs
            ],
            "context_bundle": (
                state.context_bundle.to_dict()
                if state.context_bundle is not None
                else None
            ),
            "agent_output": (
                state.agent_output.to_dict()
                if state.agent_output is not None
                else None
            ),
            "tool_results": [
                result.to_dict() for result in state.tool_results
            ],
            "llm_calls": state.llm_calls,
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
