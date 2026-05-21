"""Routing primitives for the customer-service Agent."""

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


HUMAN_REVIEW_PATTERNS = (
    r"\b(caught fire|fire|smoke|explosion|electric shock|injur(?:y|ed)|"
    r"compensation|medical bills?|lawsuit|legal action|lawyer)\b",
    (
        "\u8d54\u507f|\u533b\u7597\u8d39|\u8d77\u8bc9|\u5f8b\u5e08|"
        "\u6cd5\u5f8b|\u53d7\u4f24|\u8d77\u706b|\u7740\u706b|"
        "\u5192\u70df|\u7206\u70b8|\u89e6\u7535"
    ),
)


def decide_route(
    question: str,
    *,
    enable_cot: bool = False,
    english_rag_only_no_customer_service_llm: bool = True,
) -> RouteDecision:
    normalized = re.sub(r"\s+", "", question or "")
    if needs_human_review(question):
        return RouteDecision(
            route=AgentRoute.HUMAN_REVIEW,
            reason="human_review_required",
            confidence=0.98,
            risk_level="high",
        )
    if (
        should_use_customer_service_directly(normalized)
        and may_use_customer_service_llm(
            question,
            english_rag_only_no_customer_service_llm=english_rag_only_no_customer_service_llm,
        )
    ):
        return RouteDecision(
            route=AgentRoute.CUSTOMER_SERVICE,
            reason="generic_customer_service",
            confidence=0.95,
        )
    if enable_cot and looks_like_multi_question(question):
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


def needs_human_review(question: str) -> bool:
    text = question or ""
    normalized = re.sub(r"\s+", "", text)
    return any(
        re.search(pattern, text, re.IGNORECASE)
        or re.search(pattern, normalized, re.IGNORECASE)
        for pattern in HUMAN_REVIEW_PATTERNS
    )


def should_use_customer_service_directly(normalized_question: str) -> bool:
    return any(
        re.search(pattern, normalized_question, re.IGNORECASE)
        for pattern in GENERIC_CUSTOMER_SERVICE_PATTERNS
    )


def may_use_customer_service_llm(
    question: str,
    *,
    english_rag_only_no_customer_service_llm: bool,
) -> bool:
    if not english_rag_only_no_customer_service_llm:
        return True
    if is_mainly_english_query(question or ""):
        return False
    return not bool(required_source_substrings(question or ""))


def looks_like_multi_question(question: str) -> bool:
    text = question or ""
    return text.count("?") + text.count("？") >= 2
