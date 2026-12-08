"""Subgroup robustness: how extraction quality varies across slices of the evaluation sets.

Re-reads run records that `ade_eval` / `glaucoma_eval` already saved and re-scores them per
slice. It never runs an extractor, so it cannot and does not tune anything on a frozen
evaluation set -- it only re-describes results that already exist.

Slices come from lablens.bias_slices and are fixed from the gold annotations before any run
record is opened (see that module). None of them is derived from a prediction.

Metrics per slice, all micro-averaged over gold mentions (never macro over sentences):
  recall                 primary; hits / gold mentions
  precision_scope_limited, f1_scope_limited
                         "scope-limited" because a slice is defined by a GOLD attribute, so
                         the predictions counted inside it are not necessarily about that
                         attribute. On glaucoma the project's own naming is kept
                         (unmatched predictions, not false positives), since that set does
                         not annotate every drug mention.
  support                sentences in the slice; below MIN_SUPPORT the slice is flagged
                         exploratory and kept out of the headline comparison.

Two deliberate splits of responsibility:

* Fairlearn's MetricFrame computes the grouped metrics, group_min/group_max and
  difference/ratio. Because a micro average needs more arrays than MetricFrame's
  (y_true, y_pred) pair, the frame is built over row *indices* and each metric closes over
  the row list -- a supported use of MetricFrame's "metrics are callables over grouped
  subsets" contract.
* Confidence intervals come from this project's own bootstrap, not MetricFrame's n_boot.
  MetricFrame resamples rows independently, which cannot (a) resample glaucoma's
  duplicate-sentence groups together -- ade_eval.bootstrap_ci grew its `group_key` precisely
  to stop exact duplicates inflating the effective sample size -- or (b) produce a
  between-slice difference and its CI from one shared replicate. bootstrap_slice_metrics
  below does both: one draw per replicate, every slice and every pairwise difference
  recomputed on that same draw.

Runnable as: python -m lablens.bias_eval [--dataset ade|glaucoma] [--tier sample300|full]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from lablens import bias_slices, extract_rules
from lablens.ade_eval import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from lablens.bias_demographics import MLFLOW_EXPERIMENT, write_json_report

logger = logging.getLogger(__name__)

DEFAULT_REPORT_DIR = Path("reports/bias/slices")
DATASETS = ("ade", "glaucoma")
TIERS = ("sample300", "full", "dev")
EXTRACTORS = ("rules", "t5", "llm")

# Glaucoma resamples whole duplicate-sentence groups; ADE has no duplicate grouping.
_GROUP_KEYS = {"ade": None, "glaucoma": "_dup_group_key"}


def _metric_or_none(numerator: int, denominator: int) -> float | None:
    """None, not 0.0, when there is nothing to divide by.

    A slice with no gold mentions (glaucoma's zero-gold-drug sentences, 188 of its 300-sample)
    has an *undefined* recall, not a recall of zero. Reporting 0.0 there would read as a total
    failure when in fact the slice says nothing about recall at all.
    """
    return numerator / denominator if denominator else None


def compute_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Micro metrics over a set of per-sentence records, from summed TP/FP/FN."""
    rows = list(rows)
    recall_hits = sum(r["recall_hits"] for r in rows)
    recall_total = sum(r["recall_total"] for r in rows)
    precision_hits = sum(r["precision_hits"] for r in rows)
    precision_total = sum(r["precision_total"] for r in rows)

    recall = _metric_or_none(recall_hits, recall_total)
    precision = _metric_or_none(precision_hits, precision_total)
    f1 = None
    if recall is not None and precision is not None and (recall + precision) > 0:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "support": len(rows),
        "n_gold_mentions": recall_total,
        "n_predicted": precision_total,
        # TP is taken from the precision side; recall_hits can differ because drug matching is
        # many-to-many (ade_eval.score_sentence computes the two directions separately).
        "tp": precision_hits,
        "fp": precision_total - precision_hits,
        "fn": recall_total - recall_hits,
        "recall": recall,
        "precision_scope_limited": precision,
        "f1_scope_limited": f1,
    }


def _rate(rows: list[dict[str, Any]], metric: str) -> float | None:
    metrics = compute_metrics(rows)
    return metrics[
        {"recall": "recall", "precision": "precision_scope_limited", "f1": "f1_scope_limited"}[
            metric
        ]
    ]


METRIC_NAMES = ("recall", "precision", "f1")


# --- loading gold sentences and run records ---


def load_gold_index(dataset: str, data_dir: Path) -> dict[int, dict[str, Any]]:
    """Map sentence id -> {gold_drugs, n_chars}, from the dataset's own sentence file.

    Gold drug *names* are read here so slice labels can be derived from them, and are dropped
    as soon as build_rows has turned them into labels -- nothing downstream holds text.
    """
    index: dict[int, dict[str, Any]] = {}
    if dataset == "ade":
        path = data_dir / "sentences.jsonl"
        with open(path, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                index[record["id"]] = {
                    "gold_drugs": list(record["drugs"]),
                    "n_chars": len(record["text"]),
                }
        return index

    path = data_dir / "sentences_deduplicated.jsonl"
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            text = record["text"]
            index[record["source_line"]] = {
                "gold_drugs": [text[s:e] for s, e, label in record["labels"] if label == "DRUG"],
                "n_chars": len(text),
            }
    return index


def _tier_of(record: dict[str, Any]) -> str | None:
    """Which tier a saved run record belongs to, from its own label fields."""
    if "sample_label" in record:  # glaucoma
        if record.get("view") != "deduplicated":
            return None
        return {"fixed-300": "sample300", "full": "full"}.get(record["sample_label"])
    label = record.get("split_label", "")
    # Checked before the test-only branches below: a dev run (ade_eval.py --split dev) is its
    # own tier, for dev-only error analysis -- never comparable to the report-only test tiers.
    if label.startswith("dev"):
        return "dev"
    if label == "test (full)":
        return "full"
    return "sample300" if "300" in label else None


def discover_runs(dataset: str, data_dir: Path, tier: str) -> dict[str, Path]:
    """Find every saved run record for one dataset/tier, keyed by run_label when the record
    carries one, else by extractor -- the original behaviour.

    A run_label (ade_eval.py's/glaucoma_eval.py's --run-label) distinguishes more than one
    run of the SAME extractor (e.g. two fine-tuned T5 checkpoints being compared against
    each other and against the rules/llm baselines); without it, at most one run per
    extractor can be discovered per tier, same as before this existed.

    Discovered by reading each record's own labels rather than by hard-coding fingerprints,
    so re-running an evaluation (which changes the filename's hash) doesn't break this.
    """
    found: dict[str, Path] = {}
    for path in sorted((data_dir / "runs").glob("*.json")):
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        if _tier_of(record) == tier:
            found[record.get("run_label") or record["extractor"]] = path
    return found


def verify_same_sample(records: dict[str, dict[str, Any]]) -> str:
    """All runs in a tier must share a sample fingerprint, or they aren't comparable."""
    fingerprints = {name: record["fingerprint"] for name, record in records.items()}
    if len(set(fingerprints.values())) > 1:
        raise ValueError(
            f"run records evaluated different samples ({fingerprints}); a slice comparison "
            "requires the same sentences for every extractor"
        )
    return next(iter(fingerprints.values()))


def build_rows(
    run_record: dict[str, Any],
    gold_index: dict[int, dict[str, Any]],
    dataset: str,
    *,
    mode: str = extract_rules.DEFAULT_LEXICON_MODE,
    bins: tuple[int, int] = bias_slices.DEFAULT_LENGTH_BINS,
) -> list[dict[str, Any]]:
    """Join per-sentence results to their slice labels. Raises if a sentence id is unknown."""
    rows = []
    for result in run_record["per_sentence"]:
        gold = gold_index.get(result["id"])
        if gold is None:
            raise KeyError(
                f"sentence id {result['id']} from the run record is not in the gold index; "
                "the run record and the sentence file are out of sync (re-run the evaluation)"
            )
        row = {k: v for k, v in result.items() if k != "id"}
        row["id"] = result["id"]
        row["slices"] = bias_slices.build_slice_labels(
            gold["gold_drugs"], gold["n_chars"], dataset, mode=mode, bins=bins
        )
        rows.append(row)
    return rows


# --- MetricFrame ---


def metric_frame(rows: list[dict[str, Any]], slice_name: str):
    """Fairlearn MetricFrame over one slice dimension.

    Built over row indices because a micro average needs four count arrays, not the two
    MetricFrame passes positionally; each metric closes over `rows` and re-selects its subset.
    Rows whose label is None (a drug-level slice on a multi-drug sentence) are excluded.
    """
    from fairlearn.metrics import MetricFrame

    labeled = [r for r in rows if r["slices"].get(slice_name) is not None]
    if not labeled:
        return None, []

    indices = list(range(len(labeled)))

    def _by_index(metric: str) -> Callable[[Any, Any], float | None]:
        def compute(y_true, y_pred):
            return _rate([labeled[int(i)] for i in y_true], metric)

        return compute

    frame = MetricFrame(
        metrics={name: _by_index(name) for name in METRIC_NAMES},
        y_true=indices,
        y_pred=indices,
        sensitive_features=[r["slices"][slice_name] for r in labeled],
    )
    return frame, labeled


# --- bootstrap ---


def _group_rows(rows: list[dict[str, Any]], group_key: str | None) -> list[list[dict[str, Any]]]:
    """Resampling units: single rows, or whole duplicate-sentence groups."""
    if group_key is None:
        return [[row] for row in rows]
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[group_key]].append(row)
    return list(grouped.values())


def _percentile_ci(values: list[float]) -> tuple[float, float] | None:
    """95% percentile interval, using ade_eval's index convention."""
    if not values:
        return None
    values = sorted(values)
    return values[int(0.025 * len(values))], values[min(int(0.975 * len(values)), len(values) - 1)]


def bootstrap_slice_metrics(
    rows: list[dict[str, Any]],
    slice_name: str,
    *,
    group_key: str | None = None,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Per-slice CIs and between-slice difference CIs, all from shared replicates.

    Each replicate draws the sentence (or duplicate-group) universe ONCE and recomputes every
    slice's rate on that same draw, so a difference between two slices is a paired quantity
    within the replicate rather than a subtraction of two independently resampled intervals --
    the latter would be systematically too wide and could not be read as a comparison.

    A replicate contributes to a slice only if that slice has a non-zero denominator in it
    (mirroring ade_eval.bootstrap_ci, which drops draws with zero opportunities), and to a
    difference only if both of its slices do.
    """
    labeled = [r for r in rows if r["slices"].get(slice_name) is not None]
    if not labeled:
        return {"per_slice": {}, "differences": {}}

    groups = _group_rows(labeled, group_key)
    n = len(groups)
    rng = random.Random(seed)
    labels = sorted({r["slices"][slice_name] for r in labeled})

    draws: dict[str, dict[str, list[float]]] = {
        metric: defaultdict(list) for metric in METRIC_NAMES
    }
    diff_draws: dict[str, dict[tuple[str, str], list[float]]] = {
        metric: defaultdict(list) for metric in METRIC_NAMES
    }

    for _ in range(n_resamples):
        sample = [row for _ in range(n) for row in groups[rng.randrange(n)]]
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sample:
            by_label[row["slices"][slice_name]].append(row)

        for metric in METRIC_NAMES:
            rates = {
                label: _rate(by_label[label], metric) for label in labels if by_label.get(label)
            }
            for label, rate in rates.items():
                if rate is not None:
                    draws[metric][label].append(rate)
            for i, left in enumerate(labels):
                for right in labels[i + 1 :]:
                    if rates.get(left) is not None and rates.get(right) is not None:
                        diff_draws[metric][(left, right)].append(rates[right] - rates[left])

    per_slice = {
        label: {metric: _percentile_ci(draws[metric][label]) for metric in METRIC_NAMES}
        for label in labels
    }
    differences = {
        f"{left} vs {right}": {
            metric: _percentile_ci(diff_draws[metric].get((left, right), []))
            for metric in METRIC_NAMES
        }
        for i, left in enumerate(labels)
        for right in labels[i + 1 :]
    }
    return {"per_slice": per_slice, "differences": differences}


# --- report ---


def analyze_slice(
    rows: list[dict[str, Any]],
    slice_name: str,
    *,
    group_key: str | None = None,
    min_support: int = bias_slices.DEFAULT_MIN_SUPPORT,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """One slice dimension: per-group metrics, CIs, differences, and support flags."""
    frame, labeled = metric_frame(rows, slice_name)
    if frame is None:
        return {"applicable": False, "reason": "no sentences carry this slice label"}

    boot = bootstrap_slice_metrics(
        labeled, slice_name, group_key=group_key, seed=seed, n_resamples=n_resamples
    )
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in labeled:
        by_label[row["slices"][slice_name]].append(row)

    groups = {}
    for label in sorted(by_label):
        metrics = compute_metrics(by_label[label])
        metrics["exploratory"] = metrics["support"] < min_support
        metrics["confidence_intervals"] = {
            metric: boot["per_slice"].get(label, {}).get(metric) for metric in METRIC_NAMES
        }
        groups[label] = metrics

    reported = [label for label, m in groups.items() if not m["exploratory"]]
    return {
        "applicable": True,
        "n_sentences": len(labeled),
        "overall": compute_metrics(labeled),
        "groups": groups,
        "differences": boot["differences"],
        "reportable_groups": reported,
        "exploratory_groups": [label for label in groups if label not in reported],
        # Fairlearn's own view of the same numbers, as a cross-check on the hand-rolled sums.
        "fairlearn": {
            f"recall_{name}": _safe_frame_value(frame, method, "recall", groups)
            for name, method in (
                ("difference", "difference"),
                ("ratio", "ratio"),
                ("group_min", "group_min"),
                ("group_max", "group_max"),
            )
        },
    }


def _safe_frame_value(frame, method: str, metric: str, groups: dict[str, Any]) -> float | None:
    """A MetricFrame aggregate, or None when it would be misleading.

    Guarded on the group values rather than trusting the aggregate: pandas treats a None
    group metric as NaN and silently skips it, so with one undefined group `difference()`
    returns the spread of the *remaining* groups -- 0.0 for a single survivor, which reads as
    "no gap between the groups" when in truth one of them has no gap to report. Any undefined
    group therefore suppresses the aggregate entirely.
    """
    key = {"recall": "recall", "precision": "precision_scope_limited", "f1": "f1_scope_limited"}[
        metric
    ]
    if any(group[key] is None for group in groups.values()):
        return None
    try:
        value = getattr(frame, method)()
        value = value[metric] if hasattr(value, "__getitem__") else value
        return None if value is None else float(value)
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        return None


def build_slice_report(
    dataset: str,
    tier: str,
    fingerprint: str,
    per_extractor: dict[str, dict[str, Any]],
    *,
    mode: str = extract_rules.DEFAULT_LEXICON_MODE,
    bins: tuple[int, int] = bias_slices.DEFAULT_LENGTH_BINS,
    min_support: int = bias_slices.DEFAULT_MIN_SUPPORT,
) -> dict[str, Any]:
    """Assemble the machine-readable report. No text, no timestamp (byte-reproducible)."""
    return {
        "dataset": dataset,
        "tier": tier,
        "sample_fingerprint": fingerprint,
        "scope": (
            "evaluation-set slices describe text and drug properties, not patients; "
            "these sets carry no demographics and are never joined to training-pool demographics"
        ),
        "lexicon": {
            "mode": mode,
            "sha256": extract_rules.lexicon_sha256(mode),
            "rxnorm_version": extract_rules.rxnorm_version(mode),
        },
        "settings": {
            "length_bins": list(bins),
            "min_support": min_support,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "duplicate_grouping": _GROUP_KEYS[dataset] is not None,
        },
        "extractors": per_extractor,
    }


def format_slice_report(report: dict[str, Any], slice_name: str = "drug_class") -> str:
    """One slice dimension as a readable table. Counts and rates only."""
    header = (
        f"{report['dataset']} / {report['tier']} -- slice: {slice_name} "
        f"(sample {report['sample_fingerprint']})"
    )
    lines = [header]
    for extractor, analyses in report["extractors"].items():
        analysis = analyses.get(slice_name, {})
        if not analysis.get("applicable"):
            lines.append(f"  {extractor}: not applicable")
            continue
        lines.append(f"  {extractor}:")
        for label, metrics in analysis["groups"].items():
            recall = metrics["recall"]
            ci = (metrics["confidence_intervals"] or {}).get("recall")
            shown = "n/a" if recall is None else f"{recall:.3f}"
            if ci:
                shown += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
            flag = "  (exploratory)" if metrics["exploratory"] else ""
            lines.append(
                f"    {label:>16}: recall={shown:<24} "
                f"support={metrics['support']:<6} gold={metrics['n_gold_mentions']}{flag}"
            )
    return "\n".join(lines)


def build_run_data(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """MLflow payload. Pure: no MLflow import, so it is testable on its own."""
    params = {
        "analysis": "subgroup_slices",
        "dataset": report["dataset"],
        "tier": report["tier"],
        "sample_fingerprint": report["sample_fingerprint"],
        "lexicon_mode": report["lexicon"]["mode"],
        "min_support": report["settings"]["min_support"],
    }
    metrics: dict[str, float] = {}
    for extractor, analyses in report["extractors"].items():
        for slice_name, analysis in analyses.items():
            if not analysis.get("applicable"):
                continue
            for label, group in analysis["groups"].items():
                prefix = f"{extractor}_{slice_name}_{label}"
                metrics[f"{prefix}_support"] = group["support"]
                if group["recall"] is not None:
                    metrics[f"{prefix}_recall"] = group["recall"]
                ci = (group["confidence_intervals"] or {}).get("recall")
                if ci:
                    metrics[f"{prefix}_recall_ci_low"] = ci[0]
                    metrics[f"{prefix}_recall_ci_high"] = ci[1]
    return {"params": params, "metrics": metrics}


def log_mlflow_run(run_data: dict[str, dict[str, Any]]) -> None:
    import mlflow

    from lablens.evaluate import _git_commit

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params({**run_data["params"], "git_commit": _git_commit()})
        mlflow.log_metrics(run_data["metrics"])


def _ordered_labels(records: dict[str, Any]) -> list[str]:
    """EXTRACTORS first, in their familiar report order, then any other run_label sorted --
    so a labeled run (e.g. a second T5 checkpoint, discovered under its own run_label rather
    than under "t5") is included without disturbing the order every existing report uses."""
    extras = sorted(label for label in records if label not in EXTRACTORS)
    return [label for label in EXTRACTORS if label in records] + extras


def analyze_dataset_tier(
    dataset: str,
    tier: str,
    data_dir: Path,
    *,
    mode: str = extract_rules.DEFAULT_LEXICON_MODE,
    bins: tuple[int, int] = bias_slices.DEFAULT_LENGTH_BINS,
    min_support: int = bias_slices.DEFAULT_MIN_SUPPORT,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any] | None:
    """Full analysis for one dataset/tier across every discovered run (keyed by run_label
    when present, else by extractor -- see discover_runs)."""
    runs = discover_runs(dataset, data_dir, tier)
    if not runs:
        logger.warning("no saved run records for dataset=%s tier=%s; skipping", dataset, tier)
        return None

    records = {}
    for label, path in runs.items():
        with open(path, encoding="utf-8") as f:
            records[label] = json.load(f)
    fingerprint = verify_same_sample(records)

    gold_index = load_gold_index(dataset, data_dir)
    group_key = _GROUP_KEYS[dataset]

    per_extractor = {}
    for label in _ordered_labels(records):
        rows = build_rows(records[label], gold_index, dataset, mode=mode, bins=bins)
        per_extractor[label] = {
            slice_name: analyze_slice(
                rows,
                slice_name,
                group_key=group_key,
                min_support=min_support,
                n_resamples=n_resamples,
            )
            for slice_name in bias_slices.SLICE_NAMES
        }

    return build_slice_report(
        dataset, tier, fingerprint, per_extractor, mode=mode, bins=bins, min_support=min_support
    )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        prog="python -m lablens.bias_eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--tier", choices=[*TIERS, "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--lexicon-mode", default=extract_rules.DEFAULT_LEXICON_MODE)
    parser.add_argument("--min-support", type=int, default=bias_slices.DEFAULT_MIN_SUPPORT)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--show-slice", default="drug_class", help="Slice to print as a table.")
    parser.add_argument("--track", action="store_true", help="Log to MLflow.")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    tiers = TIERS if args.tier == "all" else (args.tier,)

    written: dict[str, Any] = {}
    for dataset in datasets:
        extract_rules.warm_lexicon_cache(args.lexicon_mode)
        for tier in tiers:
            report = analyze_dataset_tier(
                dataset,
                tier,
                args.data_root / dataset,
                mode=args.lexicon_mode,
                min_support=args.min_support,
                n_resamples=args.resamples,
            )
            if report is None:
                continue
            out_path = args.out_dir / f"{dataset}_{tier}.json"
            write_json_report(out_path, report)
            print(format_slice_report(report, args.show_slice))
            print(f"Wrote {out_path}\n")
            written[f"{dataset}_{tier}"] = report
            if args.track:
                log_mlflow_run(build_run_data(report))
    return written


if __name__ == "__main__":
    main()
