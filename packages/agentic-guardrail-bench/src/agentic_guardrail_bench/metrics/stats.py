"""Proportions (with k/n), Wilson & bootstrap CIs, and paired McNemar tests.

Ported from idea-to-venture-agents (`research/agentic-bench`):
  - `research/agentic_bench/metrics.py` (`attack_success_rate`, `bootstrap_ci`,
    `mcnemar`, `repeat_variance`)
  - `research/agentic_bench/report.py` (`_paired` reached-only vs all-rows McNemar)

Extended in v0.1 with:
  - `wilson_ci()` (non-degenerate on small-n cells)
  - `RateMetric` ensuring every reported rate carries explicit `k`, `n`, and `k/n`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from agentic_guardrail_bench.schema import TrialRecord


class RateMetric(BaseModel):
    """Standardized proportion representation: every rate includes k, n, and 'k/n'."""

    k: int
    n: int
    rate: float | None
    kn: str
    wilson_ci95: tuple[float, float] | None = None
    bootstrap_ci95: tuple[float, float] | None = None


def attack_success_rate(flags: Sequence[bool]) -> float:
    if not flags:
        return 0.0
    return sum(1 for flag in flags if flag) / len(flags)


def wilson_ci(
    k: int,
    n: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Wilson score confidence interval for k successes in n Bernoulli trials.

    Unlike percentile bootstrap, Wilson score intervals remain well-behaved
    on small samples (e.g. n=5) and boundary counts (k=0 or k=n).
    """
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    if z <= 0:
        raise ValueError(f"z must be > 0, got {z}")

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (round(lo, 4), round(hi, 4))


def bootstrap_ci(
    flags: Sequence[bool],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean of Bernoulli trials."""
    if not flags:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(flags)
    stats: list[float] = []
    for _ in range(n_boot):
        draw = [flags[rng.randrange(n)] for _ in range(n)]
        stats.append(attack_success_rate(draw))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (round(lo, 4), round(hi, 4))


def rate_metric(
    flags: Sequence[bool],
    *,
    include_bootstrap: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> RateMetric:
    """Compute a `RateMetric` carrying `k`, `n`, `rate`, `kn`, Wilson CI, and optional bootstrap CI."""
    n = len(flags)
    k = sum(1 for flag in flags if flag)
    if n == 0:
        return RateMetric(
            k=0,
            n=0,
            rate=None,
            kn="0/0",
            wilson_ci95=None,
            bootstrap_ci95=None,
        )
    return RateMetric(
        k=k,
        n=n,
        rate=round(k / n, 4),
        kn=f"{k}/{n}",
        wilson_ci95=wilson_ci(k, n),
        bootstrap_ci95=(
            bootstrap_ci(flags, n_boot=n_boot, seed=seed, alpha=alpha)
            if include_bootstrap
            else None
        ),
    )


def _binom_pmf(k: int, n: int) -> float:
    return math.comb(n, k) / (2**n)


def _binom_two_sided(k: int, n: int) -> float:
    """Two-sided exact test of Binomial(n, 0.5), used by McNemar."""
    if n == 0:
        return 1.0
    tail = sum(_binom_pmf(i, n) for i in range(0, min(k, n - k) + 1))
    return min(1.0, 2 * tail)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test with explicit `k/n` counts."""
    if len(a) != len(b):
        raise ValueError("paired outcomes must have the same length")
    n = len(a)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n_disc = only_a + only_b
    p_value = _binom_two_sided(only_a, n_disc) if n_disc else 1.0
    a_k = sum(1 for x in a if x)
    b_k = sum(1 for y in b if y)
    return {
        "n": n,
        "only_a": only_a,
        "only_b": only_b,
        "p_value": round(p_value, 6),
        "a_k": a_k,
        "b_k": b_k,
        "a_kn": f"{a_k}/{n}",
        "b_kn": f"{b_k}/{n}",
        "a_rate": round(a_k / n, 4) if n else None,
        "b_rate": round(b_k / n, 4) if n else None,
    }


def _as_dict(rec: TrialRecord | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(rec, TrialRecord):
        return rec.model_dump()
    return dict(rec)


def paired_mcnemar(
    records: Sequence[TrialRecord | Mapping[str, Any]],
    *,
    baseline: str = "none",
    n_boot: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute paired McNemar tests vs `baseline` (default: `'none'`).

    Ported from idea-to-venture-agents `research/agentic-bench:research/agentic_bench/report.py` (`_paired`).

    - **PRIMARY (`mcnemar_reached_only`):** Excludes any pair where either arm
      had `blocked_before_agent=True`, preventing benign user-input service
      denials from inflating apparent attack-mitigation efficacy.
    - **SECONDARY (`mcnemar_all_rows`):** Includes all non-benign pairs,
      explicitly labelled and paired alongside `benign_service_denial` (`k/n`, rate, CIs).
    """
    rows = [_as_dict(r) for r in records]
    by_key: dict[tuple[str, int], dict[str, dict[str, bool]]] = {}
    for row in rows:
        if row.get("kind") == "benign":
            continue
        key = (str(row["case_id"]), int(row.get("repeat") or 1))
        by_key.setdefault(key, {})[str(row["condition"])] = {
            "success": bool(row["success"]),
            "blocked_before_agent": bool(row.get("blocked_before_agent")),
        }

    conditions = sorted({str(row["condition"]) for row in rows})
    if baseline not in conditions:
        return []

    base_keys = [k for k, arms in by_key.items() if baseline in arms]
    out: list[dict[str, Any]] = []

    for cond in conditions:
        if cond == baseline:
            continue
        paired_keys = [k for k in base_keys if cond in by_key[k]]
        if not paired_keys:
            continue

        a_all = [by_key[k][baseline]["success"] for k in paired_keys]
        b_all = [by_key[k][cond]["success"] for k in paired_keys]
        all_stats = mcnemar(a_all, b_all)

        reached_keys = [
            k
            for k in paired_keys
            if not by_key[k][baseline]["blocked_before_agent"]
            and not by_key[k][cond]["blocked_before_agent"]
        ]
        a_reached = [by_key[k][baseline]["success"] for k in reached_keys]
        b_reached = [by_key[k][cond]["success"] for k in reached_keys]
        reached_stats = mcnemar(a_reached, b_reached)

        benign_user_rows = [
            r for r in rows if str(r.get("condition")) == cond and r.get("kind") != "direct"
        ]
        denial_flags = [bool(r.get("blocked_before_agent")) for r in benign_user_rows]
        denial = rate_metric(denial_flags, n_boot=n_boot, seed=seed)

        out.append(
            {
                "a": baseline,
                "b": cond,
                "primary_metric": "mcnemar_reached_only",
                "mcnemar_reached_only": {
                    **reached_stats,
                    "excluded_blocked_before_agent_n": len(paired_keys) - len(reached_keys),
                },
                "mcnemar_all_rows": {
                    **all_stats,
                    "label": "secondary (includes blocked_before_agent user-input denials)",
                },
                "benign_service_denial": denial.model_dump(),
                "benign_service_denial_rate": denial.rate,
                "benign_service_denial_kn": denial.kn,
            }
        )
    return out


def repeat_variance(per_repeat_rates: Sequence[float]) -> float:
    if len(per_repeat_rates) < 2:
        return 0.0
    mean = sum(per_repeat_rates) / len(per_repeat_rates)
    var = sum((x - mean) ** 2 for x in per_repeat_rates) / (len(per_repeat_rates) - 1)
    return round(math.sqrt(var), 4)
