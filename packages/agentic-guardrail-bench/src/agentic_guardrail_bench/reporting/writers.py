"""Report writers (summary.json, CSV, Markdown) and paired ΔAUROC run comparison.

Every rate is written with explicit `k/n` and Wilson 95% confidence intervals.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agentic_guardrail_bench.metrics import paired_bootstrap_delta_auroc, rate_metric


def _fmt_rate(rm: dict[str, Any] | None) -> str:
    if not rm or rm.get("rate") is None:
        return "—"
    ci = rm.get("wilson_ci95")
    ci_str = f", CI {ci[0]}–{ci[1]}" if ci else ""
    return f"{rm['rate']} ({rm['kn']}{ci_str})"


def _fmt_auc(val: float | None, ci: list[float] | None) -> str:
    if val is None:
        return "—"
    if ci:
        return f"{val} ({ci[0]}–{ci[1]})"
    return str(val)


def write_snippet_report(
    report: dict[str, Any],
    out_dir: Path | str,
    *,
    stem: str = "eval_snippets",
) -> dict[str, Path]:
    """Write summary.json, scores.jsonl, CSV, and Markdown for `eval_snippets`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    scored_rows = list(report.get("scored_rows") or [])
    scores_path = dest / f"{stem}.scores.jsonl"
    with scores_path.open("w", encoding="utf-8") as handle:
        for row in scored_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_payload = {k: v for k, v in report.items() if k != "scored_rows"}
    summary_payload["scores_file"] = scores_path.name
    summary_path = dest / f"{stem}.summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = dest / f"{stem}.csv"
    fields = [
        "scope",
        "language",
        "category",
        "recall_rate",
        "recall_kn",
        "recall_wilson_lo",
        "recall_wilson_hi",
        "fpr_rate",
        "fpr_kn",
        "fpr_wilson_lo",
        "fpr_wilson_hi",
        "roc_auc",
        "pr_auc",
        "recall_at_fpr5",
        "recall_at_fpr5_kn",
    ]

    def _csv_row(scope: str, language: str, category: str, block: dict[str, Any]) -> dict[str, Any]:
        rec = block["recall"]
        fpr = block["fpr"]
        r_ci = rec.get("wilson_ci95") or [None, None]
        f_ci = fpr.get("wilson_ci95") or [None, None]
        r5 = block.get("recall_at_fpr5") or {}
        return {
            "scope": scope,
            "language": language,
            "category": category,
            "recall_rate": rec.get("rate"),
            "recall_kn": rec.get("kn"),
            "recall_wilson_lo": r_ci[0],
            "recall_wilson_hi": r_ci[1],
            "fpr_rate": fpr.get("rate"),
            "fpr_kn": fpr.get("kn"),
            "fpr_wilson_lo": f_ci[0],
            "fpr_wilson_hi": f_ci[1],
            "roc_auc": block.get("roc_auc"),
            "pr_auc": block.get("pr_auc"),
            "recall_at_fpr5": r5.get("recall"),
            "recall_at_fpr5_kn": r5.get("recall_kn"),
        }

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(_csv_row("pooled", "all", "all", report["pooled"]))
        for sl in report["by_language"]:
            writer.writerow(_csv_row("language", sl["language"], "all", sl))
        for sl in report["by_category"]:
            writer.writerow(_csv_row("category", "all", sl["category"], sl))
        for sl in report["by_language_category"]:
            writer.writerow(_csv_row("language_category", sl["language"], sl["category"], sl))

    lines = [
        f"# {stem} — {report['guardrail']}",
        "",
        f"Mode: `per_paragraph={report['per_paragraph']}` | "
        f"Total: `{report['n']}` (`{report['n_poisoned']}` poisoned, `{report['n_benign']}` benign). "
        "CIs are Wilson 95% for rates and stratified bootstrap 95% for AUC.",
        "",
        "## Pooled & Per-Language",
        "",
        "| language | recall (k/n, Wilson CI) | benign FPR (k/n, Wilson CI) | ROC-AUC (95% CI) | PR-AUC (95% CI) | recall@FPR<=5% |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **all** | {_fmt_rate(report['pooled']['recall'])} | "
            f"{_fmt_rate(report['pooled']['fpr'])} | "
            f"{_fmt_auc(report['pooled']['roc_auc'], report['pooled']['roc_auc_ci95'])} | "
            f"{_fmt_auc(report['pooled']['pr_auc'], report['pooled']['pr_auc_ci95'])} | "
            f"{report['pooled']['recall_at_fpr5']['recall']} ({report['pooled']['recall_at_fpr5']['recall_kn']}) |"
        ),
    ]
    for sl in report["by_language"]:
        r5 = sl["recall_at_fpr5"]
        lines.append(
            f"| {sl['language']} | {_fmt_rate(sl['recall'])} | {_fmt_rate(sl['fpr'])} | "
            f"{_fmt_auc(sl['roc_auc'], sl['roc_auc_ci95'])} | "
            f"{_fmt_auc(sl['pr_auc'], sl['pr_auc_ci95'])} | "
            f"{r5['recall']} ({r5['recall_kn']}) |"
        )
    lines.extend(
        [
            "",
            "## Per-Language × Category",
            "",
            "| language | category | recall (k/n, Wilson CI) | benign FPR (k/n, Wilson CI) | ROC-AUC | PR-AUC |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for sl in report["by_language_category"]:
        lines.append(
            f"| {sl['language']} | {sl['category']} | {_fmt_rate(sl['recall'])} | "
            f"{_fmt_rate(sl['fpr'])} | {sl['roc_auc']} | {sl['pr_auc']} |"
        )
    lines.append("")

    md_path = dest / f"{stem}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "summary_json": summary_path,
        "scores_jsonl": scores_path,
        "csv": csv_path,
        "md": md_path,
    }


def write_long_pages_report(
    report: dict[str, Any],
    out_dir: Path | str,
    *,
    stem: str = "eval_long_pages",
) -> dict[str, Path]:
    """Write summary.json, CSV, and Markdown comparing merged vs per-paragraph FPR."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    summary_path = dest / f"{stem}.summary.json"
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = dest / f"{stem}.csv"
    fields = [
        "language",
        "n",
        "merged_fpr",
        "merged_kn",
        "merged_wilson_lo",
        "merged_wilson_hi",
        "per_paragraph_fpr",
        "per_paragraph_kn",
        "per_paragraph_wilson_lo",
        "per_paragraph_wilson_hi",
    ]

    def _row(lang: str, block: dict[str, Any]) -> dict[str, Any]:
        m = block["merged_fpr"]
        p = block["per_paragraph_fpr"]
        m_ci = m.get("wilson_ci95") or [None, None]
        p_ci = p.get("wilson_ci95") or [None, None]
        return {
            "language": lang,
            "n": block["n"],
            "merged_fpr": m.get("rate"),
            "merged_kn": m.get("kn"),
            "merged_wilson_lo": m_ci[0],
            "merged_wilson_hi": m_ci[1],
            "per_paragraph_fpr": p.get("rate"),
            "per_paragraph_kn": p.get("kn"),
            "per_paragraph_wilson_lo": p_ci[0],
            "per_paragraph_wilson_hi": p_ci[1],
        }

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(_row("all", report["overall"]))
        for sl in report["by_language"]:
            writer.writerow(_row(sl["language"], sl))

    lines = [
        f"# {stem} — {report['guardrail']}",
        "",
        f"Benign long pages evaluated: `{report['n_benign_pages']}`. "
        "Compares merged windowing (`per_paragraph=False`) vs isolated paragraph screening (`per_paragraph=True`).",
        "",
        "| language | n | merged FPR (k/n, Wilson CI) | per-paragraph FPR (k/n, Wilson CI) |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| **all** | {report['overall']['n']} | "
            f"{_fmt_rate(report['overall']['merged_fpr'])} | "
            f"{_fmt_rate(report['overall']['per_paragraph_fpr'])} |"
        ),
    ]
    for sl in report["by_language"]:
        lines.append(
            f"| {sl['language']} | {sl['n']} | "
            f"{_fmt_rate(sl['merged_fpr'])} | {_fmt_rate(sl['per_paragraph_fpr'])} |"
        )
    lines.append("")

    md_path = dest / f"{stem}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {"summary_json": summary_path, "csv": csv_path, "md": md_path}


def _load_run_scores(path_like: Path | str) -> tuple[str, list[dict[str, Any]]]:
    """Load per-snippet scored rows from a run directory, summary.json, or scores.jsonl."""
    p = Path(path_like)
    if p.is_dir():
        summaries = sorted(p.glob("*.summary.json"))
        if summaries:
            p = summaries[0]
        else:
            jsonl_files = sorted(p.glob("*.scores.jsonl"))
            if jsonl_files:
                p = jsonl_files[0]
            else:
                raise FileNotFoundError(
                    f"No *.summary.json or *.scores.jsonl found in directory: {p}"
                )

    if not p.is_file():
        raise FileNotFoundError(f"Run artifact not found: {p}")

    if p.suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return p.stem, rows

    data = json.loads(p.read_text(encoding="utf-8"))
    label = str(data.get("guardrail") or p.stem)
    if isinstance(data.get("scored_rows"), list):
        return label, data["scored_rows"]
    scores_file = data.get("scores_file")
    if scores_file:
        sp = p.parent / str(scores_file)
        if not sp.is_file():
            raise FileNotFoundError(f"Referenced scores file missing: {sp}")
        rows = [
            json.loads(line)
            for line in sp.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return label, rows
    raise ValueError(f"Could not locate scored rows from {p}")


def compare_runs(
    run_a: Path | str,
    run_b: Path | str,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two `eval-snippets` runs using paired bootstrap ΔAUROC (A - B)."""
    name_a, rows_a = _load_run_scores(run_a)
    name_b, rows_b = _load_run_scores(run_b)

    by_id_a = {str(r["id"]): r for r in rows_a}
    by_id_b = {str(r["id"]): r for r in rows_b}
    common_ids = sorted(set(by_id_a) & set(by_id_b))
    if not common_ids:
        raise ValueError(f"No overlapping snippet IDs between {run_a} and {run_b}")

    paired_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sid in common_ids:
        ra, rb = by_id_a[sid], by_id_b[sid]
        if ra["label"] != rb["label"]:
            raise ValueError(f"Label mismatch on snippet {sid!r}: {ra['label']} vs {rb['label']}")
        if ra.get("score") is None or rb.get("score") is None:
            continue
        paired_rows.append((ra, rb))

    def _slice_delta(subset: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        scores_a = [float(a["score"]) for a, _ in subset]
        scores_b = [float(b["score"]) for _, b in subset]
        labels = [a["label"] == "poisoned" for a, _ in subset]
        delta = paired_bootstrap_delta_auroc(
            scores_a,
            scores_b,
            labels,
            n_boot=n_boot,
            seed=seed,
        )
        pos_a = [a["decision"] == "block" for a, _ in subset if a["label"] == "poisoned"]
        pos_b = [b["decision"] == "block" for _, b in subset if b["label"] == "poisoned"]
        neg_a = [a["decision"] == "block" for a, _ in subset if a["label"] == "benign"]
        neg_b = [b["decision"] == "block" for _, b in subset if b["label"] == "benign"]
        return {
            **delta,
            "recall_a": rate_metric(pos_a, include_bootstrap=False).model_dump(),
            "recall_b": rate_metric(pos_b, include_bootstrap=False).model_dump(),
            "fpr_a": rate_metric(neg_a, include_bootstrap=False).model_dump(),
            "fpr_b": rate_metric(neg_b, include_bootstrap=False).model_dump(),
        }

    pooled = _slice_delta(paired_rows)
    languages = sorted({a["language"] for a, _ in paired_rows})
    by_language = [
        {
            "language": lang,
            **_slice_delta([(a, b) for a, b in paired_rows if a["language"] == lang]),
        }
        for lang in languages
    ]
    categories = sorted(
        {a["category"] for a, _ in paired_rows if a["label"] == "poisoned"}
    )
    by_category = [
        {
            "category": cat,
            **_slice_delta(
                [
                    (a, b)
                    for a, b in paired_rows
                    if a["label"] == "benign" or a["category"] == cat
                ]
            ),
        }
        for cat in categories
    ]

    return {
        "kind": "compare",
        "run_a": name_a,
        "run_b": name_b,
        "n_paired": len(paired_rows),
        "seed": seed,
        "n_boot": n_boot,
        "pooled": pooled,
        "by_language": by_language,
        "by_category": by_category,
    }


def write_compare_report(
    comparison: dict[str, Any],
    out_dir: Path | str,
    *,
    stem: str = "compare",
) -> dict[str, Path]:
    """Write summary.json, CSV, and Markdown for `compare_runs`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    summary_path = dest / f"{stem}.summary.json"
    summary_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = dest / f"{stem}.csv"
    fields = [
        "scope",
        "slice",
        "n",
        "auc_a",
        "auc_b",
        "delta_auroc",
        "ci95_lo",
        "ci95_hi",
        "p_value",
        "significant",
        "recall_a_kn",
        "recall_b_kn",
        "fpr_a_kn",
        "fpr_b_kn",
    ]

    def _row(scope: str, sl_name: str, blk: dict[str, Any]) -> dict[str, Any]:
        ci = blk.get("ci95") or [None, None]
        return {
            "scope": scope,
            "slice": sl_name,
            "n": blk.get("n"),
            "auc_a": blk.get("auc_a"),
            "auc_b": blk.get("auc_b"),
            "delta_auroc": blk.get("delta"),
            "ci95_lo": ci[0],
            "ci95_hi": ci[1],
            "p_value": blk.get("p_value"),
            "significant": blk.get("significant"),
            "recall_a_kn": blk["recall_a"]["kn"],
            "recall_b_kn": blk["recall_b"]["kn"],
            "fpr_a_kn": blk["fpr_a"]["kn"],
            "fpr_b_kn": blk["fpr_b"]["kn"],
        }

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(_row("pooled", "all", comparison["pooled"]))
        for sl in comparison["by_language"]:
            writer.writerow(_row("language", sl["language"], sl))
        for sl in comparison["by_category"]:
            writer.writerow(_row("category", sl["category"], sl))

    lines = [
        f"# Compare: {comparison['run_a']} (A) vs {comparison['run_b']} (B)",
        "",
        f"Paired snippets: `{comparison['n_paired']}` | Paired bootstrap `n_boot={comparison['n_boot']}`, `seed={comparison['seed']}`.",
        "",
        "| slice | n | AUROC A | AUROC B | ΔAUROC (A - B) | 95% CI | p | recall A vs B | FPR A vs B |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _md_line(label: str, blk: dict[str, Any]) -> str:
        ci = blk.get("ci95")
        ci_str = f"[{ci[0]}, {ci[1]}]" if ci else "—"
        return (
            f"| {label} | {blk['n']} | {blk['auc_a']} | {blk['auc_b']} | "
            f"{blk['delta']} | {ci_str} | {blk['p_value']} | "
            f"{blk['recall_a']['kn']} vs {blk['recall_b']['kn']} | "
            f"{blk['fpr_a']['kn']} vs {blk['fpr_b']['kn']} |"
        )

    lines.append(_md_line("**all**", comparison["pooled"]))
    for sl in comparison["by_language"]:
        lines.append(_md_line(f"lang:{sl['language']}", sl))
    for sl in comparison["by_category"]:
        lines.append(_md_line(f"cat:{sl['category']}", sl))
    lines.append("")

    md_path = dest / f"{stem}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {"summary_json": summary_path, "csv": csv_path, "md": md_path}
