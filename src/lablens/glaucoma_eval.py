"""Evaluate an extractor against the frozen glaucoma external evaluation set
(data/glaucoma/sentences_{deduplicated,original}.jsonl, built by glaucoma_data.py).

Primary metric: ophthalmic DRUG recall (identity-based, via ade_eval.drugs_match -- not
exact-string-only). Secondary: exact/partial span scores and scope-limited precision/F1
against the dataset's own published gold labels (this dataset doesn't label every drug
mention, so an unmatched prediction may be a real, unannotated drug, not a clinical error --
reported as "unmatched predictions per 100 sentences," never as "false positives"). ROUTE and
FREQUENCY are scored as span extraction and reported on their own; STRENGTH, DOSAGE, and
DURATION are scored the same way but reported as exploratory (TP/gold denominator + 95% CI).
Drug-attribute linking (associating a field with the one drug it belongs to) is scored only
on sentences with exactly one gold DRUG label. DRUG USE, ADHERENCE, and DRUG STOP have no
corresponding Medication field (see glaucoma_data.LABEL_FIELD_MAP) and are never scored --
only their raw counts are reported.

Predicted Medication.start/end are whole-sentence bounds in every extractor (not the matched
phrase's own span -- extract_rules.py discards its own drug_start/drug_end before building
Medication; extract_t5.py/extract_llm.py ground via grounding.find_evidence_line, which
returns the whole line too), so they are never used for span scoring here. Instead,
locate_span re-finds each predicted value's own position in the sentence text directly.

This evaluation never tunes, fixes, or special-cases anything in extract_rules.py /
extract_llm.py / extract_t5.py -- test-only, frozen, report-only. RxClass is not used for any
filtering or scoring anywhere in this module: drug class and ophthalmic indication are not
the same thing.

Bootstrap CIs resample by duplicate group (ade_eval.bootstrap_ci's group_key), not raw
record -- an exact-duplicate sentence shouldn't inflate the effective sample size. This
dataset has no reliable per-sentence note identifier (see glaucoma_data.py's documented
limitation), so patient/note independence is unknown and these intervals may still be
narrower than the true uncertainty across patients.

Runnable as: python -m lablens.glaucoma_eval [--extractor {rules,llm,t5}] [--view
    {deduplicated,original}] [--sample full|300] [--run-label LABEL] [--track]

Each run is saved to data/glaucoma/runs/{extractor}_{view}_{sample_label}_{fingerprint}.json,
or with "_{run_label}" appended when --run-label is given, so more than one run of the same
extractor (e.g. two fine-tuned T5 checkpoints) can coexist without overwriting each other --
bias_eval.py's discover_runs keys on run_label when present, falling back to extractor
otherwise. extract_fn selection and grounding-stats collection are shared with ade_eval.py via
ade_eval.build_extract_fn.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lablens import ade_eval, extract_rules, extract_t5, glaucoma_views
from lablens.evaluate import _git_commit, _sha256_file
from lablens.glaucoma_data import LABEL_FIELD_MAP, count_labels
from lablens.schema import Medication

DEFAULT_DATA_DIR = Path("data/glaucoma")
FIXED_SAMPLE_SIZE = 300
SAMPLE_SEED = 42

MLFLOW_EXPERIMENT = "glaucoma-eval"

DRUG_LABEL = "DRUG"
SPAN_EXTRACTION_FIELDS = ("ROUTE", "FREQUENCY", "STRENGTH", "DOSAGE", "DURATION")
EXPLORATORY_FIELDS = ("STRENGTH", "DOSAGE", "DURATION")
NUMERIC_FIELDS = frozenset({"STRENGTH", "DOSAGE", "DURATION"})
UNMAPPED_LABELS = tuple(name for name, field in LABEL_FIELD_MAP.items() if field is None)


# --- span location primitives ---


def _pattern_body(value: str) -> str:
    """Escaped `value`, tokenized on whitespace and re-joined with \\s+ so any run of
    whitespace in `value` lines up with any run of whitespace in the haystack."""
    tokens = value.strip().split()
    return r"\s+".join(re.escape(token) for token in tokens)


def _build_pattern(value: str, *, numeric: bool) -> str:
    body = _pattern_body(value)
    if numeric:
        # Digit-boundary guard, same rule as ade_eval._contains_with_number_boundary: "5 mg"
        # must not match inside "25 mg".
        return r"(?<![0-9.])" + body + r"(?!\d)"
    # Whole-word/phrase guard, same rule as grounding.is_drug_grounded.
    return r"\b" + body + r"\b"


def locate_span(text: str, value: str | None, *, numeric: bool = False) -> tuple[int, int] | None:
    """First occurrence of `value` in `text`, as offsets into `text` itself -- unlike
    grounding.normalize(), this never reindexes the haystack, so the result is directly
    comparable to this dataset's gold [start, end] spans. Case-insensitive. None if `value`
    is None/blank or not found."""
    if not value or not value.strip():
        return None
    match = re.search(_build_pattern(value, numeric=numeric), text, re.IGNORECASE)
    return match.span() if match else None


def locate_all_spans(
    text: str, value: str | None, *, numeric: bool = False
) -> list[tuple[int, int]]:
    if not value or not value.strip():
        return []
    return [
        m.span() for m in re.finditer(_build_pattern(value, numeric=numeric), text, re.IGNORECASE)
    ]


def span_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def classify_span_match(gold_span: tuple[int, int], predicted_span: tuple[int, int] | None) -> str:
    """ "exact" (identical offsets), "partial" (any overlap, not identical), or "miss"
    (no predicted span, or no overlap)."""
    if predicted_span is None:
        return "miss"
    if gold_span == predicted_span:
        return "exact"
    if span_overlap(gold_span, predicted_span):
        return "partial"
    return "miss"


def _labels_of(record: dict[str, Any], label_name: str) -> list[tuple[int, int]]:
    return [(start, end) for start, end, name in record["labels"] if name == label_name]


# --- DRUG recall/precision/span (policy 4) ---


def collect_predicted_field_values(predicted: list[Medication], label_name: str) -> list[str]:
    field_name = LABEL_FIELD_MAP[label_name]
    seen: list[str] = []
    for med in predicted:
        value = getattr(med, field_name)
        if value is not None and value not in seen:
            seen.append(value)
    return seen


def score_drug_sentence(record: dict[str, Any], predicted: list[Medication]) -> dict[str, Any]:
    """Per-sentence DRUG scoring: identity-based recall/precision (ade_eval.drugs_match, not
    bare string equality), plus exact/partial span credit restricted to identity-matched
    predictions (policy 4)."""
    text = record["text"]
    gold_spans = _labels_of(record, DRUG_LABEL)
    gold_texts = [text[start:end] for start, end in gold_spans]
    predicted_names = ade_eval._dedupe_drug_names(predicted)

    recall_hits = 0
    exact_span_hits = 0
    partial_span_hits = 0
    for start, end in gold_spans:
        gold_text = text[start:end]
        matched_name = next(
            (name for name in predicted_names if ade_eval.drugs_match(name, gold_text)), None
        )
        if matched_name is None:
            continue
        recall_hits += 1
        outcome = classify_span_match((start, end), locate_span(text, matched_name))
        if outcome == "exact":
            exact_span_hits += 1
            partial_span_hits += 1
        elif outcome == "partial":
            partial_span_hits += 1

    precision_hits = sum(
        1
        for name in predicted_names
        if any(ade_eval.drugs_match(name, gold_text) for gold_text in gold_texts)
    )

    return {
        "recall_hits": recall_hits,
        "recall_total": len(gold_spans),
        "precision_hits": precision_hits,
        "precision_total": len(predicted_names),
        "unmatched_predictions": len(predicted_names) - precision_hits,
        "exact_span_hits": exact_span_hits,
        "partial_span_hits": partial_span_hits,
        "span_total": len(gold_spans),
    }


# --- span extraction (drug-independent) and drug-attribute linking (policies 6/7) ---


def score_field_span_extraction(
    record: dict[str, Any], predicted: list[Medication], label_name: str
) -> dict[str, int]:
    """Drug-independent: does this gold field span's value appear anywhere in the predicted
    output, correctly -- regardless of which Medication it came from (policy 7)."""
    text = record["text"]
    numeric = label_name in NUMERIC_FIELDS
    gold_spans = _labels_of(record, label_name)
    predicted_values = collect_predicted_field_values(predicted, label_name)

    exact_hits = 0
    partial_hits = 0
    for gold_span in gold_spans:
        best = "miss"
        for value in predicted_values:
            outcome = classify_span_match(gold_span, locate_span(text, value, numeric=numeric))
            if outcome == "exact":
                best = "exact"
                break
            if outcome == "partial":
                best = "partial"
        if best == "exact":
            exact_hits += 1
            partial_hits += 1
        elif best == "partial":
            partial_hits += 1

    return {"exact_hits": exact_hits, "partial_hits": partial_hits, "gold_total": len(gold_spans)}


def single_drug_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sentences with exactly one gold DRUG label -- the only scope in which a non-drug
    attribute can be unambiguously linked to a specific drug (policy 7)."""
    return [r for r in records if len(_labels_of(r, DRUG_LABEL)) == 1]


def score_linking_sentence(
    record: dict[str, Any], predicted: list[Medication], label_name: str
) -> dict[str, int]:
    """On a single-gold-DRUG sentence, does the ONE identity-matched predicted Medication's
    own field carry the gold value -- not just anywhere in the sentence (that's
    score_field_span_extraction's job), but specifically on the correctly identified drug."""
    text = record["text"]
    numeric = label_name in NUMERIC_FIELDS
    field_name = LABEL_FIELD_MAP[label_name]
    gold_spans = _labels_of(record, label_name)

    ((drug_start, drug_end),) = _labels_of(record, DRUG_LABEL)
    gold_drug_text = text[drug_start:drug_end]
    matched = next((m for m in predicted if ade_eval.drugs_match(m.drug, gold_drug_text)), None)
    value = getattr(matched, field_name) if matched is not None else None

    exact_hits = 0
    partial_hits = 0
    for gold_span in gold_spans:
        outcome = classify_span_match(gold_span, locate_span(text, value, numeric=numeric))
        if outcome == "exact":
            exact_hits += 1
            partial_hits += 1
        elif outcome == "partial":
            partial_hits += 1

    return {"exact_hits": exact_hits, "partial_hits": partial_hits, "gold_total": len(gold_spans)}


def aggregate_span_rates(
    results: list[dict[str, int]], *, group_key: str = "_dup_group_key"
) -> dict[str, Any]:
    return {
        "exact_hits": sum(r["exact_hits"] for r in results),
        "partial_hits": sum(r["partial_hits"] for r in results),
        "n_gold": sum(r["gold_total"] for r in results),
        "exact_rate": ade_eval.micro_rate(results, "exact_hits", "gold_total"),
        "exact_ci": ade_eval.bootstrap_ci(results, "exact_hits", "gold_total", group_key=group_key),
        "partial_rate": ade_eval.micro_rate(results, "partial_hits", "gold_total"),
        "partial_ci": ade_eval.bootstrap_ci(
            results, "partial_hits", "gold_total", group_key=group_key
        ),
    }


def unmapped_label_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Raw counts of labels with no corresponding Medication field (DRUG USE, ADHERENCE,
    DRUG STOP) -- never scored, never assumed to map onto any current field (policy 7)."""
    counts = count_labels(records)
    return {name: counts.get(name, 0) for name in UNMAPPED_LABELS}


# --- orchestration ---


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(pct * len(ordered)), len(ordered) - 1)
    return ordered[index]


def evaluate_view(records: list[dict[str, Any]], extract_fn: Any) -> dict[str, Any]:
    """Run extract_fn exactly once per record, scoring every metric (drug recall, span
    extraction, drug-attribute linking) from that single prediction set."""
    drug_results: list[dict[str, Any]] = []
    field_results: dict[str, list[dict[str, int]]] = {f: [] for f in SPAN_EXTRACTION_FIELDS}
    linking_results: dict[str, list[dict[str, int]]] = {f: [] for f in SPAN_EXTRACTION_FIELDS}
    durations: list[float] = []

    single_drug_lines = {r["source_line"] for r in single_drug_records(records)}

    for record in records:
        started = time.perf_counter()
        predicted = extract_fn(record["text"])
        durations.append(time.perf_counter() - started)

        drug_result = score_drug_sentence(record, predicted)
        drug_result["id"] = record["source_line"]
        drug_result["_dup_group_key"] = record["_dup_group_key"]
        drug_results.append(drug_result)

        is_single_drug = record["source_line"] in single_drug_lines
        for field in SPAN_EXTRACTION_FIELDS:
            field_result = score_field_span_extraction(record, predicted, field)
            field_result["_dup_group_key"] = record["_dup_group_key"]
            field_results[field].append(field_result)
            if is_single_drug:
                linking_result = score_linking_sentence(record, predicted, field)
                linking_result["_dup_group_key"] = record["_dup_group_key"]
                linking_results[field].append(linking_result)

    n_sentences = len(records)
    precision = ade_eval.micro_rate(drug_results, "precision_hits", "precision_total")
    recall = ade_eval.micro_rate(drug_results, "recall_hits", "recall_total")
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    unmatched_total = sum(r["unmatched_predictions"] for r in drug_results)

    drug_metrics = {
        "n_gold_drugs": sum(r["recall_total"] for r in drug_results),
        "recall": recall,
        "recall_ci": ade_eval.bootstrap_ci(
            drug_results, "recall_hits", "recall_total", group_key="_dup_group_key"
        ),
        "exact_span_rate": ade_eval.micro_rate(drug_results, "exact_span_hits", "span_total"),
        "exact_span_ci": ade_eval.bootstrap_ci(
            drug_results, "exact_span_hits", "span_total", group_key="_dup_group_key"
        ),
        "partial_span_rate": ade_eval.micro_rate(drug_results, "partial_span_hits", "span_total"),
        "partial_span_ci": ade_eval.bootstrap_ci(
            drug_results, "partial_span_hits", "span_total", group_key="_dup_group_key"
        ),
        "precision_scope_limited": precision,
        "precision_ci": ade_eval.bootstrap_ci(
            drug_results, "precision_hits", "precision_total", group_key="_dup_group_key"
        ),
        "f1_scope_limited": f1,
        "unmatched_predictions_per_100_sentences": (
            100 * unmatched_total / n_sentences if n_sentences else 0.0
        ),
    }

    field_metrics = {f: aggregate_span_rates(field_results[f]) for f in SPAN_EXTRACTION_FIELDS}
    linking_metrics = {f: aggregate_span_rates(linking_results[f]) for f in SPAN_EXTRACTION_FIELDS}

    return {
        "n_sentences": n_sentences,
        "drug": drug_metrics,
        "fields": field_metrics,
        "linking": linking_metrics,
        "n_single_drug_sentences": len(single_drug_lines),
        "unmapped_label_counts": unmapped_label_counts(records),
        "avg_seconds_per_sentence": sum(durations) / len(durations) if durations else 0.0,
        "median_seconds_per_sentence": statistics.median(durations) if durations else 0.0,
        "p95_seconds_per_sentence": _percentile(durations, 0.95),
        "per_sentence": drug_results,
    }


def format_report(
    view: str,
    metrics: dict[str, Any],
    exclusion_stats: dict[str, Any],
    grounding: dict[str, int] | None = None,
) -> str:
    drug = metrics["drug"]
    lines = [
        f"Glaucoma external evaluation -- view: {view}  N sentences scored: {metrics['n_sentences']}",
        (
            f"Excluded {exclusion_stats['conflicting_groups_excluded']} conflicting-duplicate "
            f"group(s) ({exclusion_stats['original_records_excluded']} original records) -- "
            "conflicting gold labels are never merged, only excluded from scoring; source "
            "records are preserved in data/glaucoma/sentences_*.jsonl unchanged."
        ),
        "",
        (
            f"Ophthalmic DRUG recall (PRIMARY metric, {drug['n_gold_drugs']} gold DRUG "
            f"mentions): {ade_eval._fmt_rate(drug['recall'], drug['recall_ci'])}"
        ),
        f"  exact span: {ade_eval._fmt_rate(drug['exact_span_rate'], drug['exact_span_ci'])}",
        (
            "  partial span (any overlap): "
            f"{ade_eval._fmt_rate(drug['partial_span_rate'], drug['partial_span_ci'])}"
        ),
        (
            "  scope-limited precision (against this dataset's published gold DRUG labels "
            "only -- an unmatched prediction may be a real, unannotated drug mention, not a "
            f"clinical error): {ade_eval._fmt_rate(drug['precision_scope_limited'], drug['precision_ci'])}"
        ),
        f"  scope-limited F1: {drug['f1_scope_limited']:.3f}",
        (
            "  unmatched predictions per 100 sentences (not 'false positives' -- this "
            "dataset doesn't label every drug mention): "
            f"{drug['unmatched_predictions_per_100_sentences']:.1f}"
        ),
        "",
        "ROUTE / FREQUENCY (span extraction, drug-independent):",
    ]
    for field in ("ROUTE", "FREQUENCY"):
        m = metrics["fields"][field]
        lines.append(
            f"  {field}: exact {m['exact_hits']}/{m['n_gold']} "
            f"({ade_eval._fmt_rate(m['exact_rate'], m['exact_ci'])})  "
            f"partial {ade_eval._fmt_rate(m['partial_rate'], m['partial_ci'])}"
        )
    lines.append("")
    lines.append(
        "STRENGTH / DOSAGE / DURATION (EXPLORATORY -- span extraction, likely small samples):"
    )
    for field in EXPLORATORY_FIELDS:
        m = metrics["fields"][field]
        lines.append(
            f"  {field}: exact {m['exact_hits']}/{m['n_gold']} "
            f"({ade_eval._fmt_rate(m['exact_rate'], m['exact_ci'])})"
        )
    lines.append("")
    lines.append(
        f"Drug-attribute linking (scored only on {metrics['n_single_drug_sentences']} "
        "sentences with exactly one gold DRUG label -- field value must belong to that "
        "specific identified drug, not just appear anywhere in the sentence):"
    )
    for field in SPAN_EXTRACTION_FIELDS:
        m = metrics["linking"][field]
        lines.append(f"  {field}: exact {m['exact_hits']}/{m['n_gold']} ({m['exact_rate']:.3f})")
    lines.append("")
    lines.append("Unmapped labels (no corresponding Medication field -- never scored):")
    for name, count in metrics["unmapped_label_counts"].items():
        lines.append(f"  {name}: {count}")
    lines.append("")
    lines.append(
        f"Latency/sentence -- avg: {metrics['avg_seconds_per_sentence']:.3f}s  "
        f"median: {metrics['median_seconds_per_sentence']:.3f}s  "
        f"p95: {metrics['p95_seconds_per_sentence']:.3f}s"
    )
    lines.append("")
    lines.append(
        "Note: bootstrap CIs resample by duplicate group, not raw record (an exact-duplicate "
        "sentence shouldn't inflate the effective sample size). This dataset has no reliable "
        "per-sentence note identifier, so patient/note independence is unknown -- these "
        "intervals may still be narrower than the true uncertainty across patients."
    )
    grounding_line = ade_eval.format_grounding_line(grounding)
    if grounding_line is not None:
        lines.append(grounding_line)
    lines.append(
        "Note: RxClass is not used anywhere in this evaluation, for filtering or scoring -- "
        "drug class and ophthalmic indication are not the same thing."
    )
    return "\n".join(lines)


def resolve_records(
    data_dir: Path, view: str, sample: str
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """sample="full" (the default for every extractor here, unlike ade_eval.py's convention
    of shrinking llm/t5 to a sample by default -- the "Also" requirements call for rules and
    Flan-T5 on all scored records) or "300" for the fixed random comparison sample."""
    records, exclusion_stats = glaucoma_views.load_scored_view(data_dir, view)
    if sample == "full":
        return records, exclusion_stats, "full"
    n = min(FIXED_SAMPLE_SIZE, len(records))
    sampled = random.Random(SAMPLE_SEED).sample(records, n)
    return sampled, exclusion_stats, f"fixed-{n}"


def build_run_data(
    extractor: str,
    view: str,
    sample_label: str,
    metrics: dict[str, Any],
    exclusion_stats: dict[str, Any],
    *,
    sentences_sha256: str,
    git_commit: str | None,
    sample_fingerprint: str | None = None,
    model: str | None = None,
    model_dir: str | None = None,
    run_label: str | None = None,
    grounding: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build the MLflow params/metrics payload for one glaucoma evaluation run."""
    drug = metrics["drug"]
    params: dict[str, Any] = {
        "dataset": "glaucoma_med_dataset",
        "view": view,
        "sample": sample_label,
        "seed": SAMPLE_SEED,
        "sample_size": metrics["n_sentences"],
        "extractor": extractor,
        "sentences_sha256": sentences_sha256,
        "conflicting_groups_excluded": exclusion_stats["conflicting_groups_excluded"],
        "original_records_excluded": exclusion_stats["original_records_excluded"],
    }
    if sample_fingerprint is not None:
        params["sample_fingerprint"] = sample_fingerprint
    if git_commit:
        params["git_commit"] = git_commit
    if model is not None:
        params["model"] = model
    if model_dir is not None:
        params["model_dir"] = model_dir
    if run_label is not None:
        params["run_label"] = run_label

    run_metrics: dict[str, Any] = {
        "drug_recall": drug["recall"],
        "exact_span_rate": drug["exact_span_rate"],
        "partial_span_rate": drug["partial_span_rate"],
        "precision_scope_limited": drug["precision_scope_limited"],
        "f1_scope_limited": drug["f1_scope_limited"],
        "unmatched_predictions_per_100_sentences": drug["unmatched_predictions_per_100_sentences"],
        "n_gold_drugs": drug["n_gold_drugs"],
        "avg_seconds_per_sentence": metrics["avg_seconds_per_sentence"],
        "median_seconds_per_sentence": metrics["median_seconds_per_sentence"],
        "p95_seconds_per_sentence": metrics["p95_seconds_per_sentence"],
        "n_single_drug_sentences": metrics["n_single_drug_sentences"],
    }
    if drug["recall_ci"] is not None:
        run_metrics["drug_recall_ci_low"], run_metrics["drug_recall_ci_high"] = drug["recall_ci"]
    if drug["precision_ci"] is not None:
        run_metrics["precision_ci_low"], run_metrics["precision_ci_high"] = drug["precision_ci"]

    for field in ("ROUTE", "FREQUENCY"):
        m = metrics["fields"][field]
        prefix = field.lower()
        run_metrics[f"{prefix}_exact_rate"] = m["exact_rate"]
        run_metrics[f"{prefix}_partial_rate"] = m["partial_rate"]
        run_metrics[f"{prefix}_n_gold"] = m["n_gold"]
        if m["exact_ci"] is not None:
            run_metrics[f"{prefix}_exact_ci_low"], run_metrics[f"{prefix}_exact_ci_high"] = m[
                "exact_ci"
            ]

    for field in EXPLORATORY_FIELDS:
        m = metrics["fields"][field]
        prefix = f"exploratory_{field.lower()}"
        run_metrics[f"{prefix}_exact_rate"] = m["exact_rate"]
        run_metrics[f"{prefix}_n_gold"] = m["n_gold"]
        if m["exact_ci"] is not None:
            run_metrics[f"{prefix}_exact_ci_low"], run_metrics[f"{prefix}_exact_ci_high"] = m[
                "exact_ci"
            ]

    for field in SPAN_EXTRACTION_FIELDS:
        m = metrics["linking"][field]
        run_metrics[f"linking_{field.lower()}_exact_rate"] = m["exact_rate"]
        run_metrics[f"linking_{field.lower()}_n_gold"] = m["n_gold"]

    for name, count in metrics["unmapped_label_counts"].items():
        run_metrics["n_unmapped_" + name.lower().replace(" ", "_")] = count

    if grounding is not None:
        run_metrics.update({f"grounding_{key}": value for key, value in grounding.items()})

    return {"params": params, "metrics": run_metrics}


def log_mlflow_run(
    extractor: str,
    view: str,
    sample_label: str,
    metrics: dict[str, Any],
    exclusion_stats: dict[str, Any],
    *,
    sentences_path: Path,
    sample_fingerprint: str | None = None,
    model: str | None = None,
    model_dir: str | None = None,
    run_label: str | None = None,
    grounding: dict[str, int] | None = None,
) -> None:
    """Log one glaucoma evaluation run to MLflow, experiment "glaucoma-eval" (kept separate
    from "ade-corpus-eval"/"medication-extraction": different params/metrics shape)."""
    import mlflow

    run_data = build_run_data(
        extractor,
        view,
        sample_label,
        metrics,
        exclusion_stats,
        sentences_sha256=_sha256_file(str(sentences_path)),
        git_commit=_git_commit(),
        sample_fingerprint=sample_fingerprint,
        model=model,
        model_dir=model_dir,
        run_label=run_label,
        grounding=grounding,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(run_data["params"])
        mlflow.log_metrics(run_data["metrics"])


def save_run_record(
    path: Path,
    *,
    extractor: str,
    view: str,
    sample_label: str,
    fingerprint: str,
    metrics: dict[str, Any],
    run_label: str | None = None,
    grounding: dict[str, int] | None = None,
) -> None:
    """Save this run's per-sentence results alongside its aggregate metrics, for
    ade_compare_runs.py -- per_sentence entries use ADE-compatible key names
    (recall_hits/recall_total/precision_hits/precision_total/id) so that module is reusable
    unmodified.

    run_label/grounding mirror ade_eval.save_run_record -- see its docstring."""
    record = {
        "extractor": extractor,
        "run_label": run_label,
        "view": view,
        "sample_label": sample_label,
        "fingerprint": fingerprint,
        "grounding": grounding,
        "metrics": {k: v for k, v in metrics.items() if k != "per_sentence"},
        "per_sentence": metrics["per_sentence"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f)


def load_run_record(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _sample_arg_type(value: str) -> str:
    if value not in ("full", "300"):
        raise argparse.ArgumentTypeError("--sample must be 'full' or '300'")
    return value


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Evaluate an extractor against the frozen glaucoma external eval set."
    )
    parser.add_argument("--extractor", choices=["rules", "llm", "t5"], default="rules")
    parser.add_argument("--view", choices=["deduplicated", "original"], default="deduplicated")
    parser.add_argument(
        "--sample",
        type=_sample_arg_type,
        default="full",
        help=f"'full' (default) or '300' (fixed random sample, seed {SAMPLE_SEED}).",
    )
    parser.add_argument(
        "--model", default="qwen3:4b", help="Ollama model to use when --extractor=llm."
    )
    parser.add_argument(
        "--model-dir",
        default=extract_t5.DEFAULT_MODEL_DIR,
        help=f"Fine-tuned model directory when --extractor=t5 (default: {extract_t5.DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--lexicon-mode",
        choices=list(extract_rules.LEXICON_MODES),
        default=extract_rules.DEFAULT_LEXICON_MODE,
        help=f"Lexicon mode when --extractor=rules (default: {extract_rules.DEFAULT_LEXICON_MODE}).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--track", action="store_true", help="Log this run to MLflow (experiment 'glaucoma-eval')."
    )
    parser.add_argument(
        "--run-label",
        default=None,
        help=(
            "Distinguishes this run from another run of the same --extractor (e.g. two "
            "fine-tuned T5 checkpoints). Stored in the run record and appended to the "
            "saved filename; bias_eval.py's discover_runs keys on it when present. Omit "
            "for the original single-run-per-extractor behaviour."
        ),
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    records, exclusion_stats, sample_label = resolve_records(args.data_dir, args.view, args.sample)

    extract_fn, grounding_stats = ade_eval.build_extract_fn(
        args.extractor,
        model=args.model,
        model_dir=args.model_dir,
        lexicon_mode=args.lexicon_mode,
    )

    metrics = evaluate_view(records, extract_fn)
    grounding = asdict(grounding_stats) if grounding_stats is not None else None
    print(format_report(args.view, metrics, exclusion_stats, grounding))

    fingerprint = ade_eval.compute_sample_fingerprint([r["source_line"] for r in records])
    print(f"Sample fingerprint: {fingerprint} ({len(records)} sentences)")

    sentences_path = args.data_dir / glaucoma_views.VIEW_FILENAMES[args.view]
    label_suffix = f"_{args.run_label}" if args.run_label else ""
    run_record_path = (
        args.data_dir
        / "runs"
        / f"{args.extractor}{label_suffix}_{args.view}_{sample_label}_{fingerprint}.json"
    )
    save_run_record(
        run_record_path,
        extractor=args.extractor,
        view=args.view,
        sample_label=sample_label,
        fingerprint=fingerprint,
        metrics=metrics,
        run_label=args.run_label,
        grounding=grounding,
    )
    print(f"Saved run record to {run_record_path} (for ade_compare_runs.py)")

    if args.track:
        log_mlflow_run(
            args.extractor,
            args.view,
            sample_label,
            metrics,
            exclusion_stats,
            sentences_path=sentences_path,
            sample_fingerprint=fingerprint,
            model=args.model if args.extractor == "llm" else None,
            model_dir=args.model_dir if args.extractor == "t5" else None,
            run_label=args.run_label,
            grounding=grounding,
        )

    return metrics


if __name__ == "__main__":
    main()
