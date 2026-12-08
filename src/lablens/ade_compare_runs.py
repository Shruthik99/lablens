"""Compare 2-4 logged ade_eval.py/glaucoma_eval.py runs on the same sentence sample:
paired-bootstrap 95% confidence intervals for the differences in drug recall, drug
precision, and F1, for every pair of runs.

Paired bootstrap resamples sentence *positions* (not sentence ids) with replacement, applying
the same resampled positions to every run being compared each draw, then recomputes each run's
micro rate on that draw and takes the difference -- this is the right test here because every
run scored the exact same sentences, so differences are a within-sentence paired comparison,
not an independent-samples one.

Runs must share a sample fingerprint (computed by ade_eval.compute_sample_fingerprint over
their sentence ids) -- otherwise they didn't evaluate the same sentences and a paired
comparison isn't valid. 4 runs (e.g. V1/V2/V3-candidate/V3-selected, or any run saved with a
distinct --run-label) means 6 pairwise comparisons, all printed.

Runnable as: python -m lablens.ade_compare_runs <run1.json> <run2.json> [<run3.json>] [<run4.json>]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from lablens.ade_eval import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, load_run_record

METRICS = ("recall", "precision", "f1")


def _micro(sample: list[dict[str, Any]], hits_key: str, total_key: str) -> float:
    hits = sum(r[hits_key] for r in sample)
    total = sum(r[total_key] for r in sample)
    return hits / total if total else 0.0


def _f1(sample: list[dict[str, Any]]) -> float:
    recall = _micro(sample, "recall_hits", "recall_total")
    precision = _micro(sample, "precision_hits", "precision_total")
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def compute_metric(sample: list[dict[str, Any]], metric: str) -> float:
    if metric == "recall":
        return _micro(sample, "recall_hits", "recall_total")
    if metric == "precision":
        return _micro(sample, "precision_hits", "precision_total")
    if metric == "f1":
        return _f1(sample)
    raise ValueError(f"unknown metric: {metric}")


def align_by_id(run: dict[str, Any]) -> list[dict[str, Any]]:
    """This run's per-sentence results, sorted by sentence id so two runs with the same
    sentence-id set (confirmed separately via fingerprint) line up position-for-position."""
    return sorted(run["per_sentence"], key=lambda r: r["id"])


def verify_same_sample(run_a: dict[str, Any], run_b: dict[str, Any]) -> None:
    if run_a["fingerprint"] != run_b["fingerprint"]:
        raise ValueError(
            f"runs evaluated different sentence samples "
            f"({run_a['extractor']}={run_a['fingerprint']} vs "
            f"{run_b['extractor']}={run_b['fingerprint']}); paired comparison requires "
            "the same sample for both runs (re-run both with the same --sample value)"
        )


def paired_bootstrap_diff(
    sentences_a: list[dict[str, Any]],
    sentences_b: list[dict[str, Any]],
    metric: str,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Observed difference (b - a) in `metric` plus its 95% percentile paired-bootstrap CI.
    Each resample draws the same positions for both runs, since they're the same sentences."""
    n = len(sentences_a)
    observed_a = compute_metric(sentences_a, metric)
    observed_b = compute_metric(sentences_b, metric)

    rng = random.Random(seed)
    diffs = []
    for _ in range(n_resamples):
        positions = [rng.randrange(n) for _ in range(n)]
        sample_a = [sentences_a[i] for i in positions]
        sample_b = [sentences_b[i] for i in positions]
        diffs.append(compute_metric(sample_b, metric) - compute_metric(sample_a, metric))

    diffs.sort()
    lo_index = int(0.025 * len(diffs))
    hi_index = min(int(0.975 * len(diffs)), len(diffs) - 1)

    return {
        "a": observed_a,
        "b": observed_b,
        "diff": observed_b - observed_a,
        "ci": (diffs[lo_index], diffs[hi_index]),
    }


def compare_two_runs(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, dict[str, Any]]:
    verify_same_sample(run_a, run_b)
    sentences_a = align_by_id(run_a)
    sentences_b = align_by_id(run_b)
    return {metric: paired_bootstrap_diff(sentences_a, sentences_b, metric) for metric in METRICS}


def format_comparison_report(
    name_a: str, name_b: str, comparison: dict[str, dict[str, Any]]
) -> str:
    lines = [f"{name_a}  vs  {name_b}"]
    for metric in METRICS:
        result = comparison[metric]
        ci_lo, ci_hi = result["ci"]
        lines.append(
            f"  {metric:>9}: {result['a']:.3f} -> {result['b']:.3f}  "
            f"diff: {result['diff']:+.3f}  95% CI: [{ci_lo:+.3f}, {ci_hi:+.3f}]"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="2 to 4 run-record JSON files")
    args = parser.parse_args()

    if not 2 <= len(args.runs) <= 4:
        parser.error("pass 2 to 4 run-record JSON files")

    loaded = [(path.stem, load_run_record(path)) for path in args.runs]

    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            name_a, run_a = loaded[i]
            name_b, run_b = loaded[j]
            comparison = compare_two_runs(run_a, run_b)
            print(format_comparison_report(name_a, name_b, comparison))
            print()


if __name__ == "__main__":
    main()
