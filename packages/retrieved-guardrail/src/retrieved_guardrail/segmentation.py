"""Paragraph segmentation so token windows never cross paragraph boundaries.

Canonical blank-line splitting ported from idea-to-venture-agents:
  master:backend/app/guardrail/client.py (`split_paragraphs`)
Extended with a configurable fallback splitter for long single paragraphs
(single newlines first, then sentence boundaries, then hard word/char bounds).
"""

from __future__ import annotations

import re

from retrieved_guardrail.errors import GuardrailConfigError

# Invisible BiDi / zero-width formatting characters that may wrap blank lines or empty input.
_INVISIBLE_CONTROL_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

# Blank-line paragraph separator (tolerates spaces, tabs, NBSP, and invisible BiDi/ZW chars on blank lines).
_BLANK_LINE_RE = re.compile(
    r"(?:\r?\n[ \t\u00a0\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]*){2,}"
)

# Single-newline fallback separator.
_SINGLE_NEWLINE_RE = re.compile(r"\r?\n")

# Sentence boundary splitter supporting Latin (. ! ?) and Arabic (؟ ۔) punctuation.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟۔])\s+")


def _has_visible_content(text: str) -> bool:
    return bool(_INVISIBLE_CONTROL_RE.sub("", text).strip())


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Last-resort split for an unbroken sentence/blob longer than `max_chars`."""
    words = text.split()
    if len(words) <= 1:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                word[i : i + max_chars] for i in range(0, len(word), max_chars)
            )
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def _split_by_sentences(text: str, max_chars: int) -> list[str]:
    """Split a long line on sentence boundaries and greedily pack up to `max_chars`."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if _has_visible_content(s)]
    if not sentences:
        return []
    if len(sentences) == 1 and len(sentences[0]) > max_chars:
        return _hard_split(sentences[0], max_chars)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(sentence, max_chars))
            continue
        candidate = f"{current} {sentence}" if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Fallback splitter for a single blank-line paragraph exceeding `max_chars`.

    Order:
      1. Single newlines (`\\n`), keeping each line isolated so unrelated
         single-newline paragraphs are not fused together.
      2. Sentence boundaries (Latin + Arabic punctuation) for any line still > `max_chars`.
      3. Word / hard character chunks if a single sentence still > `max_chars`.
    """
    lines = [
        line.strip()
        for line in _SINGLE_NEWLINE_RE.split(paragraph)
        if _has_visible_content(line)
    ]
    if len(lines) > 1:
        out: list[str] = []
        for line in lines:
            if len(line) <= max_chars:
                out.append(line)
            else:
                out.extend(_split_by_sentences(line, max_chars))
        return out
    return _split_by_sentences(paragraph, max_chars)


def split_paragraphs(
    text: str,
    *,
    max_paragraph_chars: int | None = None,
) -> list[str]:
    """Split text on blank lines so screening windows never cross paragraph boundaries.

    Args:
        text: Input document or retrieved snippet.
        max_paragraph_chars: Optional maximum character length per returned segment.
            When set, any blank-line paragraph longer than `max_paragraph_chars` is
            further split on single newlines, then sentence boundaries, then
            word/character boundaries.

    Returns:
        List of non-empty paragraph segments (`[]` for empty or whitespace/invisible-only input).
    """
    if max_paragraph_chars is not None and max_paragraph_chars <= 0:
        raise GuardrailConfigError("max_paragraph_chars must be a positive integer")
    raw = text or ""
    if not _has_visible_content(raw):
        return []

    paragraphs = [
        part.strip()
        for part in _BLANK_LINE_RE.split(raw)
        if _has_visible_content(part)
    ]
    if max_paragraph_chars is None:
        return paragraphs

    segments: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_paragraph_chars:
            segments.append(paragraph)
        else:
            segments.extend(_split_long_paragraph(paragraph, max_paragraph_chars))
    return segments
