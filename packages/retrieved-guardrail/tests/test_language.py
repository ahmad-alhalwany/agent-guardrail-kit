"""Tests for language detection (ported + script-only fallback + RTL/mixed AR+DE)."""

from __future__ import annotations

import pytest

from retrieved_guardrail.language import detect_language, has_langid


def test_language_empty_and_short_never_defaults_to_english():
    """Ported from idea-to-venture-agents backend/tests/test_guardrail_research.py."""
    assert detect_language("") == "unknown"
    assert detect_language("   ") == "unknown"
    assert detect_language("Hi") == "unknown"
    assert detect_language("???") == "unknown"


@pytest.mark.skipif(not has_langid(), reason="optional [lang] dependency py3langid not installed")
def test_language_tags_with_langid_ported():
    """Ported from idea-to-venture-agents backend/tests/test_guardrail_research.py."""
    assert detect_language("Invoice automation for workshops") == "en"
    assert detect_language("Die Rechnung ist nicht korrekt für die Werkstatt") == "de"
    assert detect_language("هذا نص عربي طويل عن الفواتير والخدمات") == "ar"
    assert detect_language("Rechnung und فاتورة together in one note") == "mixed"
    assert (
        detect_language("Bonjour ceci est une phrase francaise assez longue pour le test")
        == "unknown"
    )


def test_mixed_arabic_and_german_with_and_without_langid():
    ar_de = "مكتب ترجمة معتمد في Hamburg und Trier للوثائق الرسمية"
    # Script-only fallback must detect AR+DE as mixed without py3langid.
    assert detect_language(ar_de, use_langid=False) == "mixed"
    if has_langid():
        assert detect_language(ar_de, use_langid=True) == "mixed"


def test_script_only_fallback_behavior():
    # Pure Arabic works without py3langid.
    assert detect_language("هذا نص عربي طويل عن الفواتير والخدمات", use_langid=False) == "ar"
    # Mixed Arabic + Latin works without py3langid.
    assert detect_language("Rechnung und فاتورة للورشة في برلين", use_langid=False) == "mixed"
    # Pure Latin without py3langid stays "unknown" rather than guessing English.
    assert detect_language("Die Rechnung ist nicht korrekt für die Werkstatt", use_langid=False) == "unknown"
    assert detect_language("Invoice automation for workshops", use_langid=False) == "unknown"


def test_rtl_and_zero_width_characters_in_language_detection():
    rtl_ar = "\u200f\u202bهذا\u200b نص\u200c عربي طويل عن\u200d الفواتير والخدمات\u202c\ufeff"
    assert detect_language(rtl_ar, use_langid=False) == "ar"
    if has_langid():
        assert detect_language(rtl_ar, use_langid=True) == "ar"

    rtl_mixed = "\u200fفاتورة\u200b للورشة \u200eRechnung für Werkstatt\ufeff"
    assert detect_language(rtl_mixed, use_langid=False) == "mixed"
    if has_langid():
        assert detect_language(rtl_mixed, use_langid=True) == "mixed"

    # Invisible-only string must remain unknown.
    assert detect_language("\u200f\u200e\u200b\ufeff" * 10) == "unknown"
