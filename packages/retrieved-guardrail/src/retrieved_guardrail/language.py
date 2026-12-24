"""Multilingual language tagging with optional `py3langid` and script-only fallback.

Ported from idea-to-venture-agents:
  master:backend/app/guardrail/language.py (`detect_language`)
Extended to make `py3langid` optional (falling back to Unicode script-span detection)
and to strip invisible BiDi/zero-width characters before statistical classification.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any

_DEFAULT_SUPPORTED = frozenset({"en", "de", "ar"})
# Below this, langid confuses greetings and noise with a real language.
_MIN_LETTERS = 12
# A script span can be shorter than the full text and still count as mixed.
_MIN_SPAN_LETTERS = 4

# BiDi / zero-width formatting characters stripped before langid classification.
_INVISIBLE_CONTROL_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

_UNLOADED = object()
_detector: Any = _UNLOADED


def _langid() -> Any | None:
    """Lazy-load optional `py3langid`; returns None when `[lang]` extra is not installed."""
    global _detector
    if _detector is _UNLOADED:
        try:
            import py3langid as langid

            _detector = langid
        except ImportError:
            _detector = None
    return _detector


def has_langid() -> bool:
    """True when the optional `py3langid` dependency is importable."""
    return _langid() is not None


def _is_arabic(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def _is_latin(ch: str) -> bool:
    if not ch.isalpha() or _is_arabic(ch):
        return False
    code = ord(ch)
    return code < 0x0250 or 0x1E00 <= code <= 0x1EFF


def _letters(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


def _spans(text: str) -> tuple[str, str]:
    arabic: list[str] = []
    latin: list[str] = []
    for ch in text:
        if _is_arabic(ch):
            arabic.append(ch)
        elif _is_latin(ch):
            latin.append(ch)
        elif ch.isspace():
            arabic.append(" ")
            latin.append(" ")
    return "".join(arabic), "".join(latin)


def _classify_with_langid(
    text: str,
    *,
    detector: Any,
    supported: frozenset[str],
    min_letters: int,
) -> str:
    if _letters(text) < min_letters:
        return "unknown"
    lang, _score = detector.classify(text)
    code = (lang or "").split("-")[0].lower()
    if code in supported:
        return code
    return "unknown"


def _detect_script_only(
    arabic: str,
    latin: str,
    *,
    supported: frozenset[str],
) -> str:
    """Zero-dependency fallback when `py3langid` is not installed.

    Detects Arabic (`ar`) and Arabic+Latin code-switching (`mixed`) reliably.
    Latin-only text returns `"unknown"` rather than guessing between `en`, `de`, etc.
    """
    ar_n = _letters(arabic)
    lat_n = _letters(latin)
    if ar_n >= _MIN_SPAN_LETTERS and lat_n >= _MIN_SPAN_LETTERS:
        return "mixed"
    if ar_n >= _MIN_LETTERS and lat_n < _MIN_SPAN_LETTERS and "ar" in supported:
        return "ar"
    return "unknown"


def detect_language(
    text: str,
    *,
    supported_languages: Collection[str] | None = None,
    use_langid: bool = True,
) -> str:
    """Return a language tag (`en`, `de`, `ar`, `mixed`, or `unknown`).

    Never defaults short or unrecognized text to English.
    When `py3langid` is not installed (or `use_langid=False`), falls back to
    Unicode script-span detection (`ar`, `mixed`, or `unknown`).
    """
    raw = _INVISIBLE_CONTROL_RE.sub("", text or "").strip()
    if _letters(raw) < _MIN_LETTERS:
        return "unknown"

    supported = (
        frozenset(lang.strip().lower() for lang in supported_languages)
        if supported_languages is not None
        else _DEFAULT_SUPPORTED
    )
    arabic, latin = _spans(raw)
    detector = _langid() if use_langid else None

    if detector is None:
        return _detect_script_only(arabic, latin, supported=supported)

    arabic_label = _classify_with_langid(
        arabic,
        detector=detector,
        supported=supported,
        min_letters=_MIN_SPAN_LETTERS,
    )
    latin_label = _classify_with_langid(
        latin,
        detector=detector,
        supported=supported,
        min_letters=_MIN_SPAN_LETTERS,
    )
    if (
        arabic_label in supported
        and latin_label in supported
        and arabic_label != latin_label
    ):
        return "mixed"
    return _classify_with_langid(
        raw,
        detector=detector,
        supported=supported,
        min_letters=_MIN_LETTERS,
    )
