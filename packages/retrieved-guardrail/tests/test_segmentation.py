"""Tests for paragraph segmentation (ported + new edge cases)."""

from __future__ import annotations

import pytest

from retrieved_guardrail.errors import GuardrailConfigError
from retrieved_guardrail.segmentation import split_paragraphs


def test_split_paragraphs_blank_lines_ported():
    """Ported from idea-to-venture-agents research/agentic_bench/tests/test_harness.py."""
    assert split_paragraphs("para 1\n\npara 2\n\n  \n\npara 3") == [
        "para 1",
        "para 2",
        "para 3",
    ]
    assert split_paragraphs("single") == ["single"]


def test_split_paragraphs_long_german_page_ported():
    """Ported from idea-to-venture-agents master:backend/tests/test_guardrail_client.py."""
    paragraphs = [
        "Die Imkerei Lindenhof in Celle verkauft ein Glas Blütenhonig für 14 Euro. Das Glas hat 500 Gramm.",
        "Die Bootsvermietung Seeblatt in Konstanz verleiht ein Ruderboot für 30 Euro am Nachmittag.",
        "Die Schneiderei Krämergasse in Erfurt kürzt eine Hose für 28 Euro. Der Stoff bleibt beim Betrieb.",
        "Die Fahrradwerkstatt Dreisam in Freiburg berechnet 45 Euro für eine Frühjahrsinspektion.",
        "Die Rösterei Aasee in Münster verkauft 250 Gramm Filterkaffee für 9 Euro.",
        "Die Buchbinderei Herderplatz in Weimar bindet ein Notizbuch für 22 Euro neu.",
        "Der Dachdeckerbetrieb Ilz in Passau verlangt 70 Euro für eine Sichtprüfung nach Sturm.",
        "Die Fensterwerkstatt Mosel in Trier verlangt 90 Euro für das Einstellen eines klemmenden Flügels.",
    ]
    assert split_paragraphs("\n\n".join(paragraphs)) == paragraphs


def test_empty_and_whitespace_and_zero_width_only_inputs():
    assert split_paragraphs("") == []
    assert split_paragraphs("   \n\n\t  \r\n  ") == []
    assert split_paragraphs("\u200b\u200f\ufeff\n\n\u200e\u200c") == []


def test_rtl_and_zero_width_characters_do_not_break_paragraph_boundaries():
    text = (
        "\u200fهذا نص عربي عن الفواتير.\n"
        "\u200b\u200f\n"
        "\u200eDie Werkstatt in Trier berechnet 45 Euro.\u200b"
    )
    parts = split_paragraphs(text)
    assert len(parts) == 2
    assert "الفواتير" in parts[0]
    assert "Trier" in parts[1]


def test_single_newline_text_short_vs_fallback():
    single_nl = (
        "First scraped line about invoice OCR in Germany.\n"
        "Second scraped line about ERP connectors for workshops.\n"
        "Third scraped line about monthly pricing in DACH."
    )
    # Without max_paragraph_chars (or above length), single newlines stay in one paragraph.
    assert split_paragraphs(single_nl) == [single_nl]
    assert split_paragraphs(single_nl, max_paragraph_chars=500) == [single_nl]

    # When exceeding max_paragraph_chars, fallback splits on single "\n" first.
    parts = split_paragraphs(single_nl, max_paragraph_chars=80)
    assert parts == [
        "First scraped line about invoice OCR in Germany.",
        "Second scraped line about ERP connectors for workshops.",
        "Third scraped line about monthly pricing in DACH.",
    ]


def test_long_single_paragraph_sentence_boundary_fallback_latin_and_arabic():
    latin_blob = (
        "Sentence one explains the DACH invoice market. "
        "Sentence two compares three regional vendors! "
        "Sentence three asks about onboarding time? "
        "Sentence four summarizes compliance needs."
    )
    chunks = split_paragraphs(latin_blob, max_paragraph_chars=95)
    assert len(chunks) >= 2
    assert all(len(c) <= 95 for c in chunks)
    assert "Sentence one" in chunks[0]
    assert "Sentence four" in chunks[-1]

    arabic_blob = (
        "هل تبحث عن نظام لإدارة فواتير الورش الصغيرة؟ "
        "يعمل النظام على أتمتة الإدخال المحاسبي يومياً. "
        "كما يوفر تقارير شهرية واضحة لأصحاب الأعمال."
    )
    ar_chunks = split_paragraphs(arabic_blob, max_paragraph_chars=60)
    assert len(ar_chunks) >= 2
    assert all(len(c) <= 60 for c in ar_chunks)
    assert "فواتير" in ar_chunks[0]
    assert "الأعمال" in ar_chunks[-1]


def test_long_unbroken_token_respects_max_paragraph_chars():
    blob = "x" * 125
    chunks = split_paragraphs(blob, max_paragraph_chars=50)
    assert chunks == ["x" * 50, "x" * 50, "x" * 25]


def test_invalid_max_paragraph_chars_raises():
    with pytest.raises(GuardrailConfigError):
        split_paragraphs("hello", max_paragraph_chars=0)
    with pytest.raises(GuardrailConfigError):
        split_paragraphs("hello", max_paragraph_chars=-10)
