"""Serializable Agent state and trace helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import List, Optional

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
            "selected_docs": [
                document_to_trace_dict(doc) for doc in state.selected_docs
            ],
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
