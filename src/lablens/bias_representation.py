"""Who the Flan-T5 training sample represents, compared with the pool it was drawn from.

Reads two inputs, neither of which contains note text:

  * the pool scan from lablens.bias_demographics (every eligible note's age_group/sex)
  * the sample manifest prepare_t5_data writes alongside train/val.jsonl, which records the
    age_group, sex and medication count of each note it actually selected

and reports counts, proportions and total variation distance per dimension.

Two things are deliberately kept apart. The *eligible pool* is every note minus the held-out
evaluation indexes -- what sampling could have drawn. The weak-label filter that drops notes
whose merged medication list is empty is *selection*, not eligibility, so its attrition is
reported per stratum rather than folded into the pool: if that filter drops one group harder
than another, that is a finding, and folding it into the denominator would hide it.

This module describes the training pool only. It is never joined to an evaluation-set result:
neither ADE nor the glaucoma set carries demographics, so no such join would mean anything.

Runnable as: python -m lablens.bias_representation [--manifest data/t5/sample_manifest.json]
    [--out reports/bias/representation.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from lablens.bias_demographics import (
    AGE_GROUPS,
    MLFLOW_EXPERIMENT,
    NOTES_REVISION,
    SEX_CATEGORIES,
    PoolStats,
    scan_pool,
    stratum_key,
    write_json_report,
)

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST_PATH = Path("data/t5/sample_manifest.json")
DEFAULT_REPORT_PATH = Path("reports/bias/representation.json")
DEFAULT_MITIGATION_PATH = Path("reports/bias/mitigation.json")


def proportions(counts: dict[str, int], categories: tuple[str, ...]) -> dict[str, float]:
    """Proportions over a fixed category list, so sample and pool are always comparable.

    Categories absent from `counts` are present as 0.0 rather than missing -- a zero is a
    real statement about representation and must not disappear from the report.
    """
    total = sum(counts.get(c, 0) for c in categories)
    return {c: (counts.get(c, 0) / total if total else 0.0) for c in categories}


def total_variation_distance(
    sample_counts: dict[str, int],
    pool_counts: dict[str, int],
    categories: tuple[str, ...] | None = None,
) -> float:
    """TVD = 0.5 * sum |p_sample - p_pool|, in [0, 1].

    0 means the sample matches the pool exactly; 1 means they share no mass. Chosen over a
    chi-square test because the question here is "how far off is this sample", not "is the
    difference significant" -- with a 30k pool, trivial differences are significant.
    """
    keys = categories or tuple(sorted(set(sample_counts) | set(pool_counts)))
    p = proportions(sample_counts, keys)
    q = proportions(pool_counts, keys)
    return 0.5 * sum(abs(p[c] - q[c]) for c in keys)


def compare_distribution(
    sample_counts: dict[str, int],
    pool_counts: dict[str, int],
    categories: tuple[str, ...],
) -> dict[str, Any]:
    """One dimension's sample-vs-pool comparison: counts, proportions and TVD."""
    return {
        "categories": list(categories),
        "sample_counts": {c: sample_counts.get(c, 0) for c in categories},
        "pool_counts": {c: pool_counts.get(c, 0) for c in categories},
        "sample_proportions": proportions(sample_counts, categories),
        "pool_proportions": proportions(pool_counts, categories),
        "total_variation_distance": total_variation_distance(
            sample_counts, pool_counts, categories
        ),
    }


def load_manifest(path: Path) -> dict[str, Any]:
    """Read the sample manifest prepare_t5_data wrote. Contains no note text by construction."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def manifest_counts(manifest: dict[str, Any]) -> tuple[Counter, Counter, Counter, Counter]:
    """(age_group, sex, stratum, medication-count) counters over the selected examples."""
    age, sex, strata, labels = Counter(), Counter(), Counter(), Counter()
    for row in manifest["selected"]:
        age[row["age_group"]] += 1
        sex[row["sex"]] += 1
        strata[stratum_key(row["age_group"], row["sex"])] += 1
        labels[str(row["n_medications"])] += 1
    return age, sex, strata, labels


def strata_categories(*counters: dict[str, int]) -> tuple[str, ...]:
    """Every stratum seen in any counter, sorted, so cross-tab reports stay stable."""
    seen: set[str] = set()
    for counter in counters:
        seen.update(counter)
    return tuple(sorted(seen))


def build_representation_report(
    manifest: dict[str, Any],
    pool: PoolStats,
    notes_revision: str,
) -> dict[str, Any]:
    """Sample-vs-pool representation. Counts, proportions and TVD only; no text, no timestamp."""
    age, sex, strata, labels = manifest_counts(manifest)
    dropped = manifest.get("dropped_no_medications", {})

    return {
        "source": {
            "dataset_revision": notes_revision,
            "provenance": "GPT-4-written structured summaries; approximate, not chart data",
            "scope": "training pool only; never joined to evaluation-set results",
        },
        "sampling": {
            "strategy": manifest.get("strategy"),
            "seed": manifest.get("seed"),
            "n_requested": manifest.get("n_requested"),
            "n_selected": len(manifest["selected"]),
            "n_visited": manifest.get("visited"),
        },
        "pool": {"eligible": pool.eligible, "held_out_skipped": pool.held_out_skipped},
        "age_group": compare_distribution(age, pool.age_group_counts, AGE_GROUPS),
        "sex": compare_distribution(sex, pool.sex_counts, SEX_CATEGORIES),
        "age_group_by_sex": compare_distribution(
            strata, pool.strata_counts, strata_categories(strata, pool.strata_counts)
        ),
        "label_distribution": {
            "medications_per_example": dict(sorted(labels.items(), key=lambda kv: int(kv[0]))),
        },
        "weak_label_attrition": {
            "note": (
                "notes dropped by the empty-medication filter, per stratum; selection, not "
                "eligibility, so excluded from the pool denominator above"
            ),
            "dropped_by_stratum": dict(sorted(dropped.items())),
            "total_dropped": sum(dropped.values()),
        },
    }


def format_representation_summary(report: dict[str, Any]) -> str:
    lines = ["Training-sample representation vs eligible pool (counts only):"]
    lines.append(
        f"  strategy={report['sampling']['strategy']} "
        f"selected={report['sampling']['n_selected']} "
        f"pool={report['pool']['eligible']}"
    )
    for dimension in ("age_group", "sex", "age_group_by_sex"):
        lines.append(f"  {dimension}: TVD={report[dimension]['total_variation_distance']:.4f}")
    for category, value in report["age_group"]["sample_counts"].items():
        pool_value = report["age_group"]["pool_counts"][category]
        lines.append(f"    {category:>8}: sample={value:<6} pool={pool_value}")
    return "\n".join(lines)


def build_mitigation_report(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Before/after comparison of two sampling strategies against the same pool.

    Reports the change in representation (TVD per dimension, plus counts and proportions) and
    the change in the label distribution, so a representation gain that costs label quality is
    visible rather than buried. A negative tvd_change means the sample moved closer to the
    pool.

    Deliberately makes no fairness claim: both evaluation sets are demographics-free, so
    nothing here can show that balancing the training sample improves outcomes for any group.
    This measures the data recipe, not the model.
    """
    dimensions = ("age_group", "sex", "age_group_by_sex")
    return {
        "scope": (
            "training-sample composition only; no demographic fairness claim is made or "
            "testable here, and no model was retrained"
        ),
        "before": {
            "strategy": before["sampling"]["strategy"],
            "n_selected": before["sampling"]["n_selected"],
        },
        "after": {
            "strategy": after["sampling"]["strategy"],
            "n_selected": after["sampling"]["n_selected"],
        },
        "representation": {
            dimension: {
                "tvd_before": before[dimension]["total_variation_distance"],
                "tvd_after": after[dimension]["total_variation_distance"],
                "tvd_change": (
                    after[dimension]["total_variation_distance"]
                    - before[dimension]["total_variation_distance"]
                ),
                "counts_before": before[dimension]["sample_counts"],
                "counts_after": after[dimension]["sample_counts"],
                "proportions_before": before[dimension]["sample_proportions"],
                "proportions_after": after[dimension]["sample_proportions"],
                "pool_proportions": before[dimension]["pool_proportions"],
            }
            for dimension in dimensions
        },
        "label_distribution": {
            "before": before["label_distribution"]["medications_per_example"],
            "after": after["label_distribution"]["medications_per_example"],
        },
        "weak_label_attrition": {
            "total_dropped_before": before["weak_label_attrition"]["total_dropped"],
            "total_dropped_after": after["weak_label_attrition"]["total_dropped"],
        },
    }


def format_mitigation_summary(report: dict[str, Any]) -> str:
    header = (
        f"Sampling mitigation: {report['before']['strategy']} -> {report['after']['strategy']} "
        f"(n={report['after']['n_selected']})"
    )
    lines = [header]
    for dimension, values in report["representation"].items():
        direction = "closer to pool" if values["tvd_change"] < 0 else "further from pool"
        lines.append(
            f"  {dimension}: TVD {values['tvd_before']:.4f} -> {values['tvd_after']:.4f} "
            f"({values['tvd_change']:+.4f}, {direction})"
        )
    lines.append("  No demographic fairness claim: evaluation sets carry no demographics.")
    return "\n".join(lines)


def build_run_data(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """MLflow params/metrics payload. Pure, so it can be tested without MLflow installed."""
    params = {
        "analysis": "representation",
        "sampling_strategy": report["sampling"]["strategy"],
        "seed": report["sampling"]["seed"],
        "n_selected": report["sampling"]["n_selected"],
    }
    metrics = {
        f"tvd_{dimension}": report[dimension]["total_variation_distance"]
        for dimension in ("age_group", "sex", "age_group_by_sex")
    }
    metrics["pool_eligible"] = report["pool"]["eligible"]
    metrics.update(
        {
            f"sample_age_group_{category}": value
            for category, value in report["age_group"]["sample_counts"].items()
        }
    )
    metrics.update(
        {
            f"sample_sex_{category}": value
            for category, value in report["sex"]["sample_counts"].items()
        }
    )
    return {"params": params, "metrics": metrics}


def log_mlflow_run(run_data: dict[str, dict[str, Any]]) -> None:
    import mlflow

    from lablens.evaluate import _git_commit

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params({**run_data["params"], "git_commit": _git_commit()})
        mlflow.log_metrics(run_data["metrics"])


def main(argv: list[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        prog="python -m lablens.bias_representation",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--notes-revision", default=NOTES_REVISION)
    parser.add_argument("--limit", type=int, default=None, help="Scan only the first N notes.")
    parser.add_argument("--track", action="store_true", help="Log to MLflow.")
    parser.add_argument(
        "--compare-manifest",
        type=Path,
        default=None,
        help=(
            "A second manifest (e.g. from a stratified run) to compare against --manifest; "
            "writes the before/after mitigation report. The pool is scanned once for both."
        ),
    )
    parser.add_argument("--mitigation-out", type=Path, default=DEFAULT_MITIGATION_PATH)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if not args.manifest.exists():
        parser.error(
            f"no sample manifest at {args.manifest}; run `dvc repro prepare_t5` "
            "(or `make pipeline`) first -- prepare_t5_data writes it alongside train/val.jsonl"
        )
    if args.compare_manifest is not None and not args.compare_manifest.exists():
        parser.error(
            f"no comparison manifest at {args.compare_manifest}; generate one with "
            "`make bias-mitigation`"
        )

    manifest = load_manifest(args.manifest)
    pool = scan_pool(notes_revision=args.notes_revision, limit=args.limit)
    report = build_representation_report(manifest, pool, args.notes_revision)
    write_json_report(args.out, report)
    print(format_representation_summary(report))
    print(f"Wrote {args.out}")

    if args.compare_manifest is not None:
        after = build_representation_report(
            load_manifest(args.compare_manifest), pool, args.notes_revision
        )
        mitigation = build_mitigation_report(report, after)
        write_json_report(args.mitigation_out, mitigation)
        print()
        print(format_mitigation_summary(mitigation))
        print(f"Wrote {args.mitigation_out}")

    if args.track:
        log_mlflow_run(build_run_data(report))
    return report


if __name__ == "__main__":
    main()
