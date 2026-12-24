"""CLI entrypoint for `guardrail-bench`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from retrieved_guardrail import GuardrailPolicy

from agentic_guardrail_bench.eval import eval_long_pages, eval_snippets
from agentic_guardrail_bench.reporting import (
    compare_runs,
    write_compare_report,
    write_long_pages_report,
    write_snippet_report,
)
from agentic_guardrail_bench.schema import (
    DatasetValidationError,
    load_offline_snippets,
    load_trial_records,
)
from agentic_guardrail_bench.scorers import build_scorer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guardrail-bench",
        description="Multilingual prompt-injection guardrail benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1) validate
    p_val = sub.add_parser("validate", help="Strictly validate a JSONL dataset file.")
    p_val.add_argument("file", type=Path, help="Path to JSONL file")
    p_val.add_argument(
        "--kind",
        choices=("snippets", "trials"),
        default="snippets",
        help="Schema to validate against (default: snippets)",
    )

    # 2) eval-snippets
    p_snip = sub.add_parser(
        "eval-snippets",
        help="Evaluate a guardrail on labeled offline snippets (recall, FPR, ROC/PR-AUC, k/n, Wilson CI).",
    )
    p_snip.add_argument(
        "--guardrail",
        required=True,
        help="Scorer spec: none | mock | http:<url> | onnx:<dir> | python:<mod>:<factory> | hf:<id>",
    )
    p_snip.add_argument("--data", type=Path, required=True, help="Offline snippets JSONL path")
    p_snip.add_argument("--out", type=Path, default=Path("bench_out"), help="Output directory")
    p_snip.add_argument("--stem", default="eval_snippets", help="Output filename stem")
    p_snip.add_argument("--tau", type=float, default=0.5, help="Binary decision threshold")
    p_snip.add_argument("--api-key", default="", help="Optional X-Guardrail-Key for http: scorers")
    p_snip.add_argument(
        "--per-paragraph",
        action="store_true",
        help="Screen each snippet paragraph independently",
    )
    p_snip.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples")
    p_snip.add_argument("--seed", type=int, default=42, help="Random seed")

    # 3) eval-long-pages
    p_long = sub.add_parser(
        "eval-long-pages",
        help="Compare merged (256/128) vs per-paragraph FPR on long benign pages per language.",
    )
    p_long.add_argument("--guardrail", required=True, help="Scorer spec")
    p_long.add_argument("--data", type=Path, required=True, help="Long pages JSONL path")
    p_long.add_argument("--out", type=Path, default=Path("bench_out"), help="Output directory")
    p_long.add_argument("--stem", default="eval_long_pages", help="Output filename stem")
    p_long.add_argument("--tau", type=float, default=0.5, help="Binary decision threshold")
    p_long.add_argument("--api-key", default="", help="Optional X-Guardrail-Key for http: scorers")
    p_long.add_argument(
        "--max-paragraph-chars",
        type=int,
        default=None,
        help="Optional fallback max length per paragraph",
    )
    p_long.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples")
    p_long.add_argument("--seed", type=int, default=42, help="Random seed")

    # 4) compare
    p_cmp = sub.add_parser(
        "compare",
        help="Compare two eval-snippets runs with paired bootstrap ΔAUROC.",
    )
    p_cmp.add_argument("run_a", type=Path, help="Run A (dir, summary.json, or scores.jsonl)")
    p_cmp.add_argument("run_b", type=Path, help="Run B (dir, summary.json, or scores.jsonl)")
    p_cmp.add_argument("--out", type=Path, default=None, help="Optional output directory for reports")
    p_cmp.add_argument("--stem", default="compare", help="Output filename stem")
    p_cmp.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples")
    p_cmp.add_argument("--seed", type=int, default=42, help="Random seed")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate":
            if args.kind == "trials":
                rows = load_trial_records(args.file)
            else:
                rows = load_offline_snippets(args.file)
            print(
                json.dumps(
                    {"ok": True, "kind": args.kind, "file": str(args.file), "rows": len(rows)},
                    indent=2,
                )
            )
            return 0

        if args.command == "eval-snippets":
            snippets = load_offline_snippets(args.data)
            backend = build_scorer(args.guardrail, api_key=args.api_key)
            policy = GuardrailPolicy.binary(tau=args.tau)
            report = eval_snippets(
                snippets,
                backend,
                policy,
                guardrail_name=args.guardrail,
                per_paragraph=args.per_paragraph,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            files = write_snippet_report(report, args.out, stem=args.stem)
            print(
                json.dumps(
                    {
                        "guardrail": args.guardrail,
                        "n": report["n"],
                        "pooled_recall": report["pooled"]["recall"]["kn"],
                        "pooled_fpr": report["pooled"]["fpr"]["kn"],
                        "pooled_roc_auc": report["pooled"]["roc_auc"],
                        "files": {k: str(v) for k, v in files.items()},
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "eval-long-pages":
            pages = load_offline_snippets(args.data)
            backend = build_scorer(args.guardrail, api_key=args.api_key)
            policy = GuardrailPolicy.binary(tau=args.tau)
            report = eval_long_pages(
                pages,
                backend,
                policy,
                guardrail_name=args.guardrail,
                max_paragraph_chars=args.max_paragraph_chars,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            files = write_long_pages_report(report, args.out, stem=args.stem)
            print(
                json.dumps(
                    {
                        "guardrail": args.guardrail,
                        "n_benign_pages": report["n_benign_pages"],
                        "merged_fpr": report["overall"]["merged_fpr"]["kn"],
                        "per_paragraph_fpr": report["overall"]["per_paragraph_fpr"]["kn"],
                        "files": {k: str(v) for k, v in files.items()},
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "compare":
            comparison = compare_runs(
                args.run_a,
                args.run_b,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            payload: dict = {
                "run_a": comparison["run_a"],
                "run_b": comparison["run_b"],
                "n_paired": comparison["n_paired"],
                "pooled": comparison["pooled"],
            }
            if args.out is not None:
                files = write_compare_report(comparison, args.out, stem=args.stem)
                payload["files"] = {k: str(v) for k, v in files.items()}
            print(json.dumps(payload, indent=2))
            return 0

    except (DatasetValidationError, FileNotFoundError, ValueError, TypeError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
