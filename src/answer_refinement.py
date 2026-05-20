"""Helpers for deciding when a generated answer needs a second editing pass."""

from __future__ import annotations

import re


SHORT_TITLE_CHAR_THRESHOLD = 90


def should_refine_answer(answer: str) -> bool:
    """Return True for short answers that are likely too title-like."""
    text = _visible_answer_text(answer)
    if not text:
        return False

    if len(text) <= SHORT_TITLE_CHAR_THRESHOLD:
        heading_count = text.count("#")
        if heading_count >= 2:
            return True
        if _is_uppercase_label_answer(text):
            return True

    return False


def _visible_answer_text(answer: str) -> str:
    text = answer or ""
    text = re.sub(r"\[IMG:[^\]]+\]|<PIC>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_uppercase_label_answer(text: str) -> bool:
    if re.search(r"[.!?。！？]", text):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 6:
        return False
    ascii_letters = [ch for ch in letters if ch.isascii()]
    if not ascii_letters:
        return False
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    if len(cjk_chars) > len(ascii_letters):
        return False
    uppercase = sum(1 for ch in ascii_letters if ch.isupper())
    return uppercase / len(ascii_letters) >= 0.85
