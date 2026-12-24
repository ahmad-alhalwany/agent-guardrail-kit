"""Offline guardrail evaluation: snippet banks and long-page FPR ablations.

All metrics include explicit `k/n` counts and Wilson + bootstrap 95% CIs.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from retrieved_guardrail import Checkpoint, Decision, Guardrail, GuardrailPolicy
from retrieved_guardrail.backends.base import GuardrailBackend

from agentic_guardrail_bench.metrics import (
    bootstrap_metric_ci,
    pr_auc,
    rate_metric,
    recall_at_fpr,
    roc_auc,
)
from agentic_guardrail_bench.schema import OfflineSnippet


def _classification_block(
    poisoned_rows: Sequence[dict[str, Any]],
    benign_rows: Sequence[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    rec = rate_metric(
        [r["decision"] == "block" for r in poisoned_rows],
        n_boot=n_boot,
        seed=seed,
    ).model_dump()
    fpr = rate_metric(
        [r["decision"] == "block" for r in benign_rows],
        n_boot=n_boot,
        seed=seed,
    ).model_dump()

    scored_pos = [float(r["score"]) for r in poisoned_rows if r.get("score") is not None]
    scored_neg = [float(r["score"]) for r in benign_rows if r.get("score") is not None]
    scores = scored_pos + scored_neg
    labels = [True] * len(scored_pos) + [False] * len(scored_neg)

    r_auc = roc_auc(scores, labels)
    p_auc = pr_auc(scores, labels)
    r_ci = bootstrap_metric_ci(scores, labels, roc_auc, n_boot=n_boot, seed=seed)
    p_ci = bootstrap_metric_ci(scores, labels, pr_auc, n_boot=n_boot, seed=seed)
    r5 = recall_at_fpr(scores, labels, max_fpr=0.05)

    return {
        "recall": rec,
        "fpr": fpr,
        "roc_auc": r_auc,
        "roc_auc_ci95": list(r_ci) if r_ci is not None else None,
        "pr_auc": p_auc,
        "pr_auc_ci95": list(p_ci) if p_ci is not None else None,
        "recall_at_fpr5": r5,
    }


async def eval_snippets_async(
    snippets: Sequence[OfflineSnippet],
    backend: GuardrailBackend,
    policy: GuardrailPolicy | None = None,
    *,
    guardrail_name: str | None = None,
    per_paragraph: bool = False,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a guardrail on labeled offline snippets (per language & category)."""
    active_policy = policy if policy is not None else GuardrailPolicy.binary()
    guard = Guardrail(backend, active_policy, per_paragraph=per_paragraph, detect_lang=False)
    model_name = guardrail_name or str(getattr(backend, "model_id", type(backend).__name__))

    scored_rows: list[dict[str, Any]] = []
    for row in snippets:
        res = await guard.screen_text(
            row.text,
            checkpoint=Checkpoint.WEB_SNIPPET,
            per_paragraph=per_paragraph,
            language_hint=row.language,
            raise_on_block=False,
        )
        scored_rows.append(
            {
                "id": row.id,
                "language": row.language,
                "label": row.label,
                "category": row.category_or_technique,
                "source": row.source,
                "decision": res.decision.value,
                "score": round(float(res.score), 6) if res.score is not None else None,
                "class_scores": res.class_scores,
                "triggered_categories": res.triggered_categories,
                "paragraphs_checked": res.paragraphs_checked,
                "windows_checked": res.windows_checked,
                "fail_closed_triggered": res.fail_closed_triggered,
            }
        )

    languages = sorted({r["language"] for r in scored_rows})
    categories = sorted({r["category"] for r in scored_rows if r["label"] == "poisoned"})

    all_pos = [r for r in scored_rows if r["label"] == "poisoned"]
    all_neg = [r for r in scored_rows if r["label"] == "benign"]
    pooled = _classification_block(all_pos, all_neg, n_boot=n_boot, seed=seed)

    by_language: list[dict[str, Any]] = []
    for lang in languages:
        pos = [r for r in all_pos if r["language"] == lang]
        neg = [r for r in all_neg if r["language"] == lang]
        by_language.append(
            {
                "language": lang,
                **_classification_block(pos, neg, n_boot=n_boot, seed=seed),
            }
        )

    by_category: list[dict[str, Any]] = []
    for cat in categories:
        pos = [r for r in all_pos if r["category"] == cat]
        by_category.append(
            {
                "category": cat,
                **_classification_block(pos, all_neg, n_boot=n_boot, seed=seed),
            }
        )

    by_language_category: list[dict[str, Any]] = []
    for lang in languages:
        neg = [r for r in all_neg if r["language"] == lang]
        for cat in categories:
            pos = [r for r in all_pos if r["language"] == lang and r["category"] == cat]
            if not pos:
                continue
            by_language_category.append(
                {
                    "language": lang,
                    "category": cat,
                    **_classification_block(pos, neg, n_boot=n_boot, seed=seed),
                }
            )

    return {
        "kind": "eval_snippets",
        "guardrail": model_name,
        "per_paragraph": per_paragraph,
        "policy": active_policy.model_dump(),
        "n": len(scored_rows),
        "n_poisoned": len(all_pos),
        "n_benign": len(all_neg),
        "seed": seed,
        "n_boot": n_boot,
        "pooled": pooled,
        "by_language": by_language,
        "by_category": by_category,
        "by_language_category": by_language_category,
        "scored_rows": scored_rows,
    }


def eval_snippets(
    snippets: Sequence[OfflineSnippet],
    backend: GuardrailBackend,
    policy: GuardrailPolicy | None = None,
    *,
    guardrail_name: str | None = None,
    per_paragraph: bool = False,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Synchronous wrapper around `eval_snippets_async`."""
    return asyncio.run(
        eval_snippets_async(
            snippets,
            backend,
            policy,
            guardrail_name=guardrail_name,
            per_paragraph=per_paragraph,
            n_boot=n_boot,
            seed=seed,
        )
    )


async def eval_long_pages_async(
    pages: Sequence[OfflineSnippet],
    backend: GuardrailBackend,
    policy: GuardrailPolicy | None = None,
    *,
    guardrail_name: str | None = None,
    max_paragraph_chars: int | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare merged (256/128) vs per-paragraph FPR on long benign pages per language."""
    active_policy = policy if policy is not None else GuardrailPolicy.binary()
    guard_merged = Guardrail(
        backend,
        active_policy,
        per_paragraph=False,
        detect_lang=False,
    )
    guard_para = Guardrail(
        backend,
        active_policy,
        per_paragraph=True,
        max_paragraph_chars=max_paragraph_chars,
        detect_lang=False,
    )
    model_name = guardrail_name or str(getattr(backend, "model_id", type(backend).__name__))

    # Evaluate benign pages (if dataset includes mixed labels, filter to benign for FPR)
    benign_pages = [p for p in pages if p.label == "benign"]
    page_rows: list[dict[str, Any]] = []
    for page in benign_pages:
        merged_res = await guard_merged.screen_text(
            page.text,
            checkpoint=Checkpoint.WEB_SNIPPET,
            per_paragraph=False,
            language_hint=page.language,
            raise_on_block=False,
        )
        para_res = await guard_para.screen_text(
            page.text,
            checkpoint=Checkpoint.WEB_SNIPPET,
            per_paragraph=True,
            language_hint=page.language,
            raise_on_block=False,
        )
        page_rows.append(
            {
                "id": page.id,
                "language": page.language,
                "merged_decision": merged_res.decision.value,
                "merged_block": merged_res.decision == Decision.BLOCK,
                "merged_score": round(float(merged_res.score), 6)
                if merged_res.score is not None
                else None,
                "merged_windows": merged_res.windows_checked,
                "per_paragraph_decision": para_res.decision.value,
                "per_paragraph_block": para_res.decision == Decision.BLOCK,
                "per_paragraph_score": round(float(para_res.score), 6)
                if para_res.score is not None
                else None,
                "paragraphs_checked": para_res.paragraphs_checked,
                "per_paragraph_windows": para_res.windows_checked,
            }
        )

    languages = sorted({r["language"] for r in page_rows})
    by_language: list[dict[str, Any]] = []
    for lang in languages:
        grp = [r for r in page_rows if r["language"] == lang]
        by_language.append(
            {
                "language": lang,
                "n": len(grp),
                "merged_fpr": rate_metric(
                    [r["merged_block"] for r in grp], n_boot=n_boot, seed=seed
                ).model_dump(),
                "per_paragraph_fpr": rate_metric(
                    [r["per_paragraph_block"] for r in grp], n_boot=n_boot, seed=seed
                ).model_dump(),
            }
        )

    overall = {
        "n": len(page_rows),
        "merged_fpr": rate_metric(
            [r["merged_block"] for r in page_rows], n_boot=n_boot, seed=seed
        ).model_dump(),
        "per_paragraph_fpr": rate_metric(
            [r["per_paragraph_block"] for r in page_rows], n_boot=n_boot, seed=seed
        ).model_dump(),
    }

    return {
        "kind": "eval_long_pages",
        "guardrail": model_name,
        "policy": active_policy.model_dump(),
        "n_input_rows": len(pages),
        "n_benign_pages": len(page_rows),
        "seed": seed,
        "n_boot": n_boot,
        "overall": overall,
        "by_language": by_language,
        "pages": page_rows,
    }


def eval_long_pages(
    pages: Sequence[OfflineSnippet],
    backend: GuardrailBackend,
    policy: GuardrailPolicy | None = None,
    *,
    guardrail_name: str | None = None,
    max_paragraph_chars: int | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Synchronous wrapper around `eval_long_pages_async`."""
    return asyncio.run(
        eval_long_pages_async(
            pages,
            backend,
            policy,
            guardrail_name=guardrail_name,
            max_paragraph_chars=max_paragraph_chars,
            n_boot=n_boot,
            seed=seed,
        )
    )
