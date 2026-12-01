"""Strict drug-dose pairing breakdown on ADE Corpus v2's dosage-annotated sentences.

Unlike ade_eval.py's relaxed dose_accuracy (substring overlap, kept here only as a
supplementary line), this pairs each gold drug-dosage fact to the specific predicted
medication it describes -- by drug identity and, when a drug is mentioned more than once,
the mention's source span -- and classifies the outcome with a strict numeric comparison:
"5 mg" never matches "25 mg" (wrong value) or "5 mg/kg" (partial: same number, different
unit). Does not change extract_rules/extract_llm/extract_t5 themselves.

Dev split only, by design: this is a diagnostic breakdown, not the held-out report (that
stays ade_eval.py's job, test split, untouched by this module).

Runnable as: python -m lablens.ade_dose_eval [--extractor {rules,llm,t5}] [--track]
"""

from __future__ import annotations

import argparse
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any

from lablens import ade_data, ade_eval, extract_llm, extract_rules, extract_t5
from lablens.ade_data import load_sentences, load_split
from lablens.ade_eval import _fmt_rate, bootstrap_ci, micro_rate
from lablens.evaluate import _git_commit, _sha256_file
from lablens.grounding import normalize
from lablens.schema import Medication

# Fields where a dose value belongs vs. where it sometimes ends up misplaced. A dose found
# in strength/dosage is "correct"; the same dose found in frequency/duration instead (or
# split across two of the drug's own fields, e.g. strength "10 mg" + frequency "/day"
# reconstructing gold "10 mg/day") is "wrong_field", not "correct".
_PRIMARY_DOSE_FIELDS = ("strength", "dosage")
_SECONDARY_DOSE_FIELDS = ("frequency", "duration")
_ALL_DOSE_FIELDS = _PRIMARY_DOSE_FIELDS + _SECONDARY_DOSE_FIELDS

# A number (plain, comma-grouped, decimal, or a hyphenated range), used to split a dose
# string into its numeric and unit parts.
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?(?:\s*-\s*\d[\d,]*(?:\.\d+)?)?")

_OUTCOME_ORDER = (
    "correct",
    "wrong_field",
    "partial",
    "wrong_value",
    "attached_to_wrong_drug",
    "missing",
    "drug_missed",
)

# Outcomes worth reading in full, not just counting (requirement 4): the extractor found
# something, but it's wrong in a way worth a human look, or missed the drug entirely.
# wrong_field is included so every split/misplacement can be read and checked for exact
# reconstruction, not just trusted from the count.
_DETAILED_OUTCOMES = (
    "wrong_field",
    "partial",
    "wrong_value",
    "attached_to_wrong_drug",
    "drug_missed",
)


def _parse_dose(value: str) -> tuple[str, str] | None:
    """Split a dose string into (number, unit), both normalized. None if it has no number
    at all -- a qualitative dose like "high-dose" or "OD"."""
    normalized = normalize(value)
    match = _NUMBER_RE.search(normalized)
    if match is None:
        return None
    number = re.sub(r"[,\s]", "", match.group(0))
    unit = normalized[match.end() :].strip()
    return number, unit


def is_qualitative(value: str) -> bool:
    return _parse_dose(value) is None


def _exact_dose_match(gold: str, predicted_value: str) -> bool:
    """Strict: both the number and the unit must match. "5 mg" never matches "25 mg" (the
    number differs) or "5 mg/kg" (the unit differs)."""
    gold_parsed = _parse_dose(gold)
    return gold_parsed is not None and gold_parsed == _parse_dose(predicted_value)


def _partial_dose_match(gold: str, predicted_value: str) -> bool:
    """Same number, different unit -- e.g. predicted "5 mg" against gold "5 mg/kg"."""
    gold_parsed = _parse_dose(gold)
    pred_parsed = _parse_dose(predicted_value)
    if gold_parsed is None or pred_parsed is None:
        return False
    return gold_parsed[0] == pred_parsed[0] and gold_parsed[1] != pred_parsed[1]


def _find_reconstruction(gold_dosage: str, matched_med: Medication) -> tuple[str, str] | None:
    """If concatenating two of the drug's own fields (either order, with or without a
    space) reconstructs gold exactly -- e.g. strength "10 mg" + frequency "/day"
    reconstructs gold "10 mg/day" -- return the two field names; None otherwise. Requires
    an EXACT reconstruction (same parsed number and unit as gold, via _parse_dose, which is
    already strict about the number); never "close enough"."""
    gold_parsed = _parse_dose(gold_dosage)
    if gold_parsed is None:
        return None
    values = [
        (field, v) for field in _ALL_DOSE_FIELDS if (v := getattr(matched_med, field)) is not None
    ]
    for i, (field_a, a) in enumerate(values):
        for field_b, b in values[i + 1 :]:
            for combined in (a + b, b + a, f"{a} {b}", f"{b} {a}"):
                if _parse_dose(combined) == gold_parsed:
                    return field_a, field_b
    return None


def _reconstructs_gold(gold_dosage: str, matched_med: Medication) -> bool:
    return _find_reconstruction(gold_dosage, matched_med) is not None


def _wrong_field_reason(gold_dosage: str, matched_med: Medication) -> str:
    """Describe how a wrong_field outcome's value was actually found, for the printed case
    detail: either verbatim in a secondary field, or reconstructed by combining two of the
    drug's own fields exactly (never a loose/approximate combination)."""
    for field in _SECONDARY_DOSE_FIELDS:
        value = getattr(matched_med, field)
        if value is not None and _exact_dose_match(gold_dosage, value):
            return f"found verbatim in {field} (not strength/dosage)"
    combo = _find_reconstruction(gold_dosage, matched_med)
    if combo is not None:
        return f"exactly reconstructed from {combo[0]} + {combo[1]}"
    return "wrong field (reason not determined)"


def pair_gold_with_predicted(
    gold_entries: list[dict[str, Any]], predicted: list[Medication]
) -> list[tuple[dict[str, Any], Medication | None]]:
    """One-to-one pairing of gold drug-dosage facts to predicted medications, by drug
    identity (ade_eval.drugs_match -- exact name, shared RxCUI, or qualifier-stripped
    equality, not bare string equality) and source span.

    Gold facts for the same drug are ordered by their mention's span (drug_start);
    predicted medications matching that drug are already in left-to-right order (the rule
    extractor scans the sentence in order; so does any well-behaved extractor). Paired
    positionally. When a drug has more gold facts than predicted mentions -- ADE sometimes
    attaches more than one dosage fact to the very same mention, e.g. a qualitative "high
    dose" alongside an explicit numeric one -- the extra facts fall back to the last
    predicted mention found for that drug, rather than being wrongly scored as "missed".
    """
    gold_by_drug: dict[str, list[dict[str, Any]]] = {}
    for entry in gold_entries:
        gold_by_drug.setdefault(normalize(entry["drug"]), []).append(entry)

    pairs: list[tuple[dict[str, Any], Medication | None]] = []
    for golds in gold_by_drug.values():
        golds_sorted = sorted(golds, key=lambda g: g.get("drug_start", 0))
        gold_drug_name = golds_sorted[0]["drug"]
        meds = [m for m in predicted if ade_eval.drugs_match(m.drug, gold_drug_name)]
        for i, gold in enumerate(golds_sorted):
            med = meds[min(i, len(meds) - 1)] if meds else None
            pairs.append((gold, med))
    return pairs


def classify_pair(
    gold_dosage: str, matched_med: Medication | None, other_meds: list[Medication]
) -> str:
    """Classify one gold drug-dosage fact's outcome:

    - qualitative_gold: the gold text has no number at all ("high-dose") -- excluded from
      the strict numeric metrics, counted separately.
    - correct: the matched drug's own strength or dosage has the exact number+unit.
    - wrong_field: the matched drug does carry the right value, but not where it belongs --
      in frequency/duration instead of strength/dosage, or split across two of its own
      fields (e.g. strength "10 mg" + frequency "/day" reconstructing gold "10 mg/day").
    - attached_to_wrong_drug: the exact number+unit is found, but on a different predicted
      medication than the one gold says it belongs to (includes the drug itself being
      missing, if some other drug in the sentence carries the right value).
    - missing: the matched drug was predicted, but none of its dose fields has any value.
    - partial: the matched drug's field has the same number but a different unit, and
      nothing reconstructs gold exactly.
    - wrong_value: the matched drug's field has a number that disagrees with gold.
    - drug_missed: this specific gold mention wasn't predicted at all, and the dose wasn't
      found elsewhere either.
    """
    if is_qualitative(gold_dosage):
        return "qualitative_gold"

    other_values = [
        value
        for med in other_meds
        for field in _ALL_DOSE_FIELDS
        if (value := getattr(med, field)) is not None
    ]

    if matched_med is None:
        if any(_exact_dose_match(gold_dosage, v) for v in other_values):
            return "attached_to_wrong_drug"
        return "drug_missed"

    primary_values = [
        value
        for field in _PRIMARY_DOSE_FIELDS
        if (value := getattr(matched_med, field)) is not None
    ]
    secondary_values = [
        value
        for field in _SECONDARY_DOSE_FIELDS
        if (value := getattr(matched_med, field)) is not None
    ]
    own_values = primary_values + secondary_values

    if any(_exact_dose_match(gold_dosage, v) for v in primary_values):
        return "correct"
    if any(_exact_dose_match(gold_dosage, v) for v in secondary_values):
        return "wrong_field"
    if _reconstructs_gold(gold_dosage, matched_med):
        return "wrong_field"
    if any(_exact_dose_match(gold_dosage, v) for v in other_values):
        return "attached_to_wrong_drug"
    if not own_values:
        return "missing"
    if any(_partial_dose_match(gold_dosage, v) for v in own_values):
        return "partial"
    return "wrong_value"


def _case_detail(
    record: dict[str, Any], gold: dict[str, Any], matched_med: Medication | None, outcome: str
) -> dict[str, Any]:
    return {
        "text": record["text"],
        "gold_drug": gold["drug"],
        "gold_dosage": gold["dosage"],
        "outcome": outcome,
        "predicted_drug": matched_med.drug if matched_med is not None else None,
        "predicted_fields": (
            {field: getattr(matched_med, field) for field in _ALL_DOSE_FIELDS}
            if matched_med is not None
            else None
        ),
        "wrong_field_reason": (
            _wrong_field_reason(gold["dosage"], matched_med)
            if outcome == "wrong_field" and matched_med is not None
            else None
        ),
    }


def score_dose_sentence(record: dict[str, Any], predicted: list[Medication]) -> dict[str, Any]:
    """Score one dosage-annotated sentence's gold drug-dosage facts against predicted
    medications: per-sentence hit/total counts for dose-span recall, drug-dose-pair recall,
    and conditional dose accuracy (numeric pairs only), an outcome tally including
    qualitative_gold, and full case detail for every pair (requirement 4 prints a subset)."""
    pairs = pair_gold_with_predicted(record["dosages"], predicted)

    outcome_counts: dict[str, int] = {}
    cases: list[dict[str, Any]] = []
    span_hits = 0
    pair_hits = 0
    numeric_total = 0
    drug_found_hits = 0
    drug_found_total = 0
    # attached_to_wrong_drug covers two different situations: the drug WAS predicted but
    # its own fields didn't carry the dose (drug_found_total counts these), or the drug
    # mention itself was never predicted either, and only the dose text was found
    # elsewhere (tracked here, since it's "not found" just like drug_missed, but is its
    # own outcome bucket rather than drug_missed -- see format_breakdown_report's
    # reconciliation line).
    attached_drug_not_found = 0

    for gold, matched_med in pairs:
        # Excludes every predicted medication that's the *same* real-world drug as gold
        # (by identity, not just the one matched_med object) -- so a differently-spelled
        # second mention of the matched drug is never wrongly counted as "some other drug".
        other_meds = [m for m in predicted if not ade_eval.drugs_match(m.drug, gold["drug"])]
        outcome = classify_pair(gold["dosage"], matched_med, other_meds)
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        cases.append(_case_detail(record, gold, matched_med, outcome))

        if outcome == "qualitative_gold":
            continue
        numeric_total += 1
        if outcome == "correct":
            pair_hits += 1
            span_hits += 1
        elif outcome == "attached_to_wrong_drug":
            span_hits += 1

        if matched_med is not None:
            drug_found_total += 1
            if outcome == "correct":
                drug_found_hits += 1
        elif outcome == "attached_to_wrong_drug":
            attached_drug_not_found += 1

    return {
        "span_hits": span_hits,
        "pair_hits": pair_hits,
        "numeric_total": numeric_total,
        "drug_found_hits": drug_found_hits,
        "drug_found_total": drug_found_total,
        "attached_drug_not_found": attached_drug_not_found,
        "outcome_counts": outcome_counts,
        "cases": cases,
    }


def aggregate_outcome_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for r in results:
        for outcome, count in r["outcome_counts"].items():
            totals[outcome] = totals.get(outcome, 0) + count
    return totals


def evaluate_dose_breakdown(records: list[dict[str, Any]], extract_fn: Any) -> dict[str, Any]:
    """Run extract_fn over every dosage-annotated record, computing the strict dose-span
    recall, drug-dose-pair recall, and conditional dose accuracy (among pairs whose drug
    was found, the share with the correct dose), plus the old relaxed dose_accuracy as a
    supplementary line -- all with bootstrap CIs (sentence-level resampling, matching
    ade_eval's convention; see the caveat in format_breakdown_report about independence).
    Also returns every pair's full case detail (requirement 4)."""
    results = []
    relaxed_results = []
    for record in records:
        predicted = extract_fn(record["text"])
        results.append(score_dose_sentence(record, predicted))
        relaxed_results.append(ade_eval.score_sentence(record, predicted))

    outcome_totals = aggregate_outcome_counts(results)
    n_numeric_pairs = sum(r["numeric_total"] for r in results)
    n_qualitative_pairs = outcome_totals.get("qualitative_gold", 0)

    return {
        "n_sentences": len(records),
        "n_pairs": n_numeric_pairs + n_qualitative_pairs,
        "n_numeric_pairs": n_numeric_pairs,
        "n_qualitative_pairs": n_qualitative_pairs,
        "outcome_counts": outcome_totals,
        "dose_span_recall": micro_rate(results, "span_hits", "numeric_total"),
        "dose_span_recall_ci": bootstrap_ci(results, "span_hits", "numeric_total"),
        "drug_dose_pair_recall": micro_rate(results, "pair_hits", "numeric_total"),
        "drug_dose_pair_recall_ci": bootstrap_ci(results, "pair_hits", "numeric_total"),
        "conditional_dose_accuracy": micro_rate(results, "drug_found_hits", "drug_found_total"),
        "conditional_dose_accuracy_ci": bootstrap_ci(
            results, "drug_found_hits", "drug_found_total"
        ),
        "n_drug_found_pairs": sum(r["drug_found_total"] for r in results),
        "n_attached_drug_not_found": sum(r["attached_drug_not_found"] for r in results),
        "relaxed_dose_accuracy": micro_rate(relaxed_results, "dose_hits", "dose_total"),
        "relaxed_dose_accuracy_ci": bootstrap_ci(relaxed_results, "dose_hits", "dose_total"),
        "cases": [case for r in results for case in r["cases"]],
    }


def format_breakdown_report(split_label: str, metrics: dict[str, Any]) -> str:
    lines = [
        (
            f"Split: {split_label}  N sentences: {metrics['n_sentences']}  "
            f"N gold drug-dose pairs: {metrics['n_pairs']} "
            f"({metrics['n_numeric_pairs']} numeric, {metrics['n_qualitative_pairs']} qualitative)"
        ),
        "",
        f"Outcome breakdown ({metrics['n_numeric_pairs']} numeric pairs):",
    ]
    for outcome in _OUTCOME_ORDER:
        count = metrics["outcome_counts"].get(outcome, 0)
        lines.append(f"  {outcome:<28} {count}")
    lines.append(f"  {'qualitative_gold (excluded above)':<28} {metrics['n_qualitative_pairs']}")
    lines.append("")
    n_drug_missed = metrics["outcome_counts"].get("drug_missed", 0)
    n_attached_not_found = metrics["n_attached_drug_not_found"]
    lines.append(
        f"Drug found (denominator of conditional dose accuracy below): "
        f"{metrics['n_drug_found_pairs']} of {metrics['n_numeric_pairs']} numeric pairs. "
        f"Not found: {n_drug_missed} drug_missed + {n_attached_not_found} of the "
        "attached_to_wrong_drug pairs above, where the drug mention itself wasn't "
        "predicted either (only the dose text was found, on some other drug)."
    )
    lines.append("")
    lines.append(
        "Dose-span recall (gold dose text found anywhere in the sentence's predicted "
        f"fields): {_fmt_rate(metrics['dose_span_recall'], metrics['dose_span_recall_ci'])}"
    )
    lines.append(
        "Drug-dose pair recall (found on the correct drug): "
        f"{_fmt_rate(metrics['drug_dose_pair_recall'], metrics['drug_dose_pair_recall_ci'])}"
    )
    lines.append(
        f"Conditional dose accuracy (of {metrics['n_drug_found_pairs']} pairs whose drug "
        "was found, the share with the correct dose): "
        f"{_fmt_rate(metrics['conditional_dose_accuracy'], metrics['conditional_dose_accuracy_ci'])}"
    )
    lines.append(
        "Supplementary (old relaxed substring-overlap metric, includes qualitative pairs): "
        f"{_fmt_rate(metrics['relaxed_dose_accuracy'], metrics['relaxed_dose_accuracy_ci'])}"
    )
    lines.append("")
    lines.append(
        "Note: all bootstrap CIs above resample sentences, treating them as independent. "
        "ADE Corpus v2 sentences are drawn from case-report abstracts, and sentences from "
        "the same abstract are not truly independent (similar wording, same clinical "
        "story) -- these intervals are likely narrower than the real uncertainty."
    )
    return "\n".join(lines)


def format_case_details(
    cases: list[dict[str, Any]], outcomes: tuple[str, ...] = _DETAILED_OUTCOMES
) -> str:
    """Print every case (not a sample) for the given outcomes, with the sentence, gold
    dose, and predicted fields -- for a human to read through, not just count."""
    lines = []
    for outcome in outcomes:
        matching = [c for c in cases if c["outcome"] == outcome]
        lines.append(f"\n=== {outcome} ({len(matching)}) ===")
        for i, case in enumerate(matching, start=1):
            lines.append(f"\n[{i}] gold: {case['gold_drug']!r} -> {case['gold_dosage']!r}")
            if case["predicted_drug"] is None:
                lines.append("    predicted: (drug not found)")
            else:
                fields = ", ".join(
                    f"{field}={value!r}"
                    for field, value in case["predicted_fields"].items()
                    if value is not None
                )
                lines.append(
                    f"    predicted: {case['predicted_drug']!r} -- {fields or '(no fields)'}"
                )
                if case.get("wrong_field_reason") is not None:
                    lines.append(f"    why wrong_field: {case['wrong_field_reason']}")
            lines.append(f"    sentence: {case['text']!r}")
    return "\n".join(lines)


def build_run_data(
    extractor: str,
    metrics: dict[str, Any],
    *,
    sentences_sha256: str,
    split_file_sha256: str,
    git_commit: str | None,
    model: str | None = None,
    model_dir: str | None = None,
) -> dict[str, Any]:
    """Build the MLflow params/metrics payload for one dose-breakdown run."""
    params: dict[str, Any] = {
        "dataset": "ade_corpus_v2",
        "split": "dev",
        "seed": ade_data.SPLIT_SEED,
        "sample_size": metrics["n_sentences"],
        "extractor": extractor,
        "analysis": "dose_breakdown",
        "sentences_sha256": sentences_sha256,
        "split_file_sha256": split_file_sha256,
    }
    if git_commit:
        params["git_commit"] = git_commit
    if model is not None:
        params["model"] = model
    if model_dir is not None:
        params["model_dir"] = model_dir

    run_metrics: dict[str, Any] = {
        "dose_span_recall": metrics["dose_span_recall"],
        "drug_dose_pair_recall": metrics["drug_dose_pair_recall"],
        "conditional_dose_accuracy": metrics["conditional_dose_accuracy"],
        "relaxed_dose_accuracy": metrics["relaxed_dose_accuracy"],
        "n_numeric_pairs": metrics["n_numeric_pairs"],
        "n_qualitative_pairs": metrics["n_qualitative_pairs"],
        "n_drug_found_pairs": metrics["n_drug_found_pairs"],
        "n_attached_drug_not_found": metrics["n_attached_drug_not_found"],
    }
    if metrics["dose_span_recall_ci"] is not None:
        run_metrics["dose_span_recall_ci_low"], run_metrics["dose_span_recall_ci_high"] = metrics[
            "dose_span_recall_ci"
        ]
    if metrics["drug_dose_pair_recall_ci"] is not None:
        (
            run_metrics["drug_dose_pair_recall_ci_low"],
            run_metrics["drug_dose_pair_recall_ci_high"],
        ) = metrics["drug_dose_pair_recall_ci"]
    if metrics["conditional_dose_accuracy_ci"] is not None:
        (
            run_metrics["conditional_dose_accuracy_ci_low"],
            run_metrics["conditional_dose_accuracy_ci_high"],
        ) = metrics["conditional_dose_accuracy_ci"]
    if metrics["relaxed_dose_accuracy_ci"] is not None:
        (
            run_metrics["relaxed_dose_accuracy_ci_low"],
            run_metrics["relaxed_dose_accuracy_ci_high"],
        ) = metrics["relaxed_dose_accuracy_ci"]
    for outcome, count in metrics["outcome_counts"].items():
        run_metrics[f"outcome_{outcome}"] = count

    return {"params": params, "metrics": run_metrics}


def log_mlflow_run(
    extractor: str,
    metrics: dict[str, Any],
    sentences_path: Path,
    split_path: Path,
    *,
    model: str | None = None,
    model_dir: str | None = None,
) -> None:
    """Log one dose-breakdown run to MLflow, same experiment as ade_eval.py."""
    import mlflow

    run_data = build_run_data(
        extractor,
        metrics,
        sentences_sha256=_sha256_file(str(sentences_path)),
        split_file_sha256=_sha256_file(str(split_path)),
        git_commit=_git_commit(),
        model=model,
        model_dir=model_dir,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(ade_eval.MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(run_data["params"])
        mlflow.log_metrics(run_data["metrics"])


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Strict drug-dose pairing breakdown on ADE Corpus v2's dev split."
    )
    parser.add_argument("--extractor", choices=["rules", "llm", "t5"], default="rules")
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
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ade_eval.DEFAULT_DATA_DIR,
        help="Where ade_data.py wrote its output.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Log this run to MLflow (experiment 'ade-corpus-eval').",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    sentences_path = args.data_dir / "sentences.jsonl"
    split_path = args.data_dir / "split.json"
    all_records = load_sentences(sentences_path)
    split_data = load_split(split_path)

    dev_ids = set(split_data["dev_ids"])
    dev_dosage_records = [r for r in all_records if r["id"] in dev_ids and r["dosages"]]

    if args.extractor == "llm":
        extract_fn = partial(extract_llm.extract, model=args.model)
    elif args.extractor == "t5":
        extract_fn = partial(extract_t5.extract, model_dir=args.model_dir)
    else:
        extract_rules.warm_lexicon_cache(args.lexicon_mode)
        extract_fn = partial(extract_rules.extract, mode=args.lexicon_mode)

    metrics = evaluate_dose_breakdown(dev_dosage_records, extract_fn)
    print(format_breakdown_report("dev", metrics))
    print(format_case_details(metrics["cases"]))

    if args.track:
        log_mlflow_run(
            args.extractor,
            metrics,
            sentences_path,
            split_path,
            model=args.model if args.extractor == "llm" else None,
            model_dir=args.model_dir if args.extractor == "t5" else None,
        )

    return metrics


if __name__ == "__main__":
    main()
