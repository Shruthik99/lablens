"""Pre-registered Phase 4 validation (docs/architecture.md section 6): compare rules-only,
the gated cascade, and the full union of rules+T5 on development data only -- ADE dev split
and the synthetic TRAIN_FAMILIES documents (data/synthetic/documents_train.jsonl). Never ADE
test, glaucoma, or any synthetic held-out/test split.

Reuses ade_eval.main / synthetic_eval.main (called in-process via their importable main(argv)
entry points, not subprocess) for running each extractor and saving its run record the normal
way, and ade_compare_runs.paired_bootstrap_diff for the paired comparisons.

**ADE dev decides adoption.** The acceptance rule, pre-registered before this script existed:
  - cascade adopted over rules-only only if recall's paired diff is clearly higher (95% CI
    entirely above zero) and precision's paired diff is not clearly lower (95% CI not
    entirely below zero).
  - union adopted over the cascade only if it additionally adds recall without a precision
    loss (same two conditions) *and* stays within the pre-registered 5 s/document
    (extraction-only) latency budget.

**Synthetic train_dev is a guard, not a second recall test.** Rules-only already scores
1.000 recall there by construction (generated against the same lexicon rules matches on --
see docs/architecture.md's Limitations), so there is no headroom for a candidate to improve
on. Instead: precision must not be clearly worse (same paired-bootstrap test), and the
candidate must introduce no new non_prescriptions leaks (its total leaked count, summed
across kinds, must not exceed the baseline it's compared against). Status accuracy
(action/setting exactness) is reported alongside -- not auto-gated, since this is the first
time any extractor populates action/setting and there is no prior baseline for it to be "not
worse than."

This script reports results and exits -- see docs/decisions/README.md's existing
"pre-registered, decided before results are read" convention. It does not alter the gate,
dedup, acceptance thresholds, or latency budget based on what it finds; that is a decision
for whoever reads its output.

Runnable as: python -m lablens.extract_cascade_eval --model-dir MODELS/FLAN-T5-V2-S42
    [--latency-budget-seconds 5.0] [--run-label-prefix LABEL]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from lablens import ade_compare_runs, ade_eval, extract_t5, synthetic_eval

# synthetic_eval._load_jsonl is private; imported directly rather than duplicating a one-line
# jsonl reader, same cross-module-reuse convention extract_cascade.py already uses for
# extract_rules' context regexes.
from lablens.synthetic_eval import _load_jsonl

EXTRACTORS = ("rules", "cascade", "union")
DEFAULT_LATENCY_BUDGET_SECONDS = 5.0
DEFAULT_SYNTHETIC_DIR = Path("data/synthetic")


def _run_label(prefix: str | None, extractor: str) -> str:
    return f"{prefix}_{extractor}" if prefix else extractor


def _sorted_by_id(per_sentence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(per_sentence, key=lambda r: r["id"])


def _entirely_above_zero(ci: tuple[float, float]) -> bool:
    return ci[0] > 0


def _entirely_below_zero(ci: tuple[float, float]) -> bool:
    return ci[1] < 0


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def score_status_accuracy(records: list[dict[str, Any]], extract_fn: Any) -> dict[str, Any]:
    """Action/setting exactness vs synthetic gold, matched by an overlapping span AND
    ade_eval.drugs_match identity -- not exact line_span-tuple equality. Unlike
    synthetic_eval.score_document's non-chunked extractors, a chunked extractor (cascade or
    union) can split one physical line into several sentence-level chunks (see
    sectioning.chunk_document's sentence-splitting), so extract_rules run per-chunk can
    return a span narrower than gold's whole-physical-line line_span even when it found the
    right drug; exact-tuple grouping would then miss a real match. Overlap + identity is
    robust to that granularity difference, same strategy as count_non_prescription_leaks.

    n_*_scorable excludes gold mentions whose action/setting is "unknown" (never assigned by
    the generating template for that family) -- only sections the cascade's status mapping
    actually claims to set are graded."""
    action_hits = action_total = 0
    setting_hits = setting_total = 0
    for record in records:
        predicted = extract_fn(record["text"])
        for gold in record["medications"]:
            gold_action = gold.get("action", "unknown")
            gold_setting = gold.get("setting", "unknown")
            if gold_action == "unknown" and gold_setting == "unknown":
                continue
            line_start, line_end = gold["line_span"]
            match = next(
                (
                    p
                    for p in predicted
                    if _overlaps(p.start, p.end, line_start, line_end)
                    and ade_eval.drugs_match(p.drug, gold["drug"])
                ),
                None,
            )
            if gold_action != "unknown":
                action_total += 1
                if match is not None and match.action == gold_action:
                    action_hits += 1
            if gold_setting != "unknown":
                setting_total += 1
                if match is not None and match.setting == gold_setting:
                    setting_hits += 1
    return {
        "action_accuracy": action_hits / action_total if action_total else None,
        "setting_accuracy": setting_hits / setting_total if setting_total else None,
        "n_action_scorable": action_total,
        "n_setting_scorable": setting_total,
    }


def count_non_prescription_leaks(records: list[dict[str, Any]], extract_fn: Any) -> dict[str, int]:
    """Counts only, by non_prescription 'kind' (allergy, ambiguous_abbreviation,
    non_drug_abbreviation, full_name_restatement), of gold non_prescriptions reported as a
    predicted medication. A leak requires BOTH an overlapping span AND a matching drug
    identity (ade_eval.drugs_match) -- span overlap alone is not enough, since extract_rules
    grounds at line granularity and a real medication can share a line with an allergy
    mention without naming it."""
    leaked: dict[str, int] = defaultdict(int)
    for record in records:
        predicted = extract_fn(record["text"])
        for entry in record.get("non_prescriptions", []):
            leaked_here = any(
                _overlaps(p.start, p.end, entry["start"], entry["end"])
                and ade_eval.drugs_match(p.drug, entry["text"])
                for p in predicted
            )
            if leaked_here:
                leaked[entry["kind"]] += 1
    return dict(leaked)


def _print_leak_table(leaks_by_extractor: dict[str, dict[str, int]]) -> None:
    kinds = sorted({kind for leaks in leaks_by_extractor.values() for kind in leaks})
    if not kinds:
        print("Non_prescription leaks: none found for any kind.")
        return
    print("Non_prescription leaks (counts only):")
    for extractor in EXTRACTORS:
        leaks = leaks_by_extractor.get(extractor, {})
        parts = ", ".join(f"{kind}={leaks.get(kind, 0)}" for kind in kinds)
        print(f"  {extractor}: {parts}")


def _print_status_accuracy(status_by_extractor: dict[str, dict[str, Any]]) -> None:
    print("Status accuracy (synthetic train_dev, action/setting vs gold):")
    for extractor in EXTRACTORS:
        status = status_by_extractor[extractor]
        action = status["action_accuracy"]
        setting = status["setting_accuracy"]
        action_str = f"{action:.3f}" if action is not None else "n/a"
        setting_str = f"{setting:.3f}" if setting is not None else "n/a"
        print(
            f"  {extractor}: action_accuracy={action_str} (n={status['n_action_scorable']}) "
            f"setting_accuracy={setting_str} (n={status['n_setting_scorable']})"
        )


def _apply_acceptance_rule(
    name: str,
    baseline_sentences: list[dict[str, Any]],
    candidate_sentences: list[dict[str, Any]],
    *,
    check_latency: bool = False,
    candidate_avg_seconds: float | None = None,
    latency_budget_seconds: float = DEFAULT_LATENCY_BUDGET_SECONDS,
) -> bool:
    recall_diff = ade_compare_runs.paired_bootstrap_diff(
        baseline_sentences, candidate_sentences, "recall"
    )
    precision_diff = ade_compare_runs.paired_bootstrap_diff(
        baseline_sentences, candidate_sentences, "precision"
    )
    recall_ok = _entirely_above_zero(recall_diff["ci"])
    precision_ok = not _entirely_below_zero(precision_diff["ci"])
    latency_ok = True
    if check_latency:
        latency_ok = (
            candidate_avg_seconds is not None and candidate_avg_seconds <= latency_budget_seconds
        )

    passed = recall_ok and precision_ok and latency_ok
    print(
        f"{name}: recall diff {recall_diff['diff']:+.3f} "
        f"CI [{recall_diff['ci'][0]:+.3f}, {recall_diff['ci'][1]:+.3f}] "
        f"({'clearly higher' if recall_ok else 'not clearly higher'}); "
        f"precision diff {precision_diff['diff']:+.3f} "
        f"CI [{precision_diff['ci'][0]:+.3f}, {precision_diff['ci'][1]:+.3f}] "
        f"({'not clearly worse' if precision_ok else 'clearly worse'})"
        + (
            f"; latency {candidate_avg_seconds:.3f}s/doc vs {latency_budget_seconds:.1f}s budget "
            f"({'within budget' if latency_ok else 'OVER BUDGET'})"
            if check_latency
            else ""
        )
    )
    print(f"{name}: {'PASS' if passed else 'FAIL'}")
    return passed


def _apply_synthetic_guard(
    name: str,
    baseline_sentences: list[dict[str, Any]],
    candidate_sentences: list[dict[str, Any]],
    *,
    baseline_leak_total: int,
    candidate_leak_total: int,
) -> bool:
    """Synthetic train_dev is a guard, not a recall test: rules already scores 1.000 recall
    there by construction (docs/architecture.md section 6), so there is no headroom for a
    candidate to improve recall on this set at all -- recall is not checked here. The guard
    is precision not clearly worse (same paired-bootstrap test as the ADE dev rule) and no
    new non_prescriptions leaks relative to the baseline being compared against (cascade vs
    rules-only, union vs cascade). Status accuracy is reported separately
    (_print_status_accuracy) and not gated here -- there is no prior baseline for it to be
    "not worse than"."""
    precision_diff = ade_compare_runs.paired_bootstrap_diff(
        baseline_sentences, candidate_sentences, "precision"
    )
    precision_ok = not _entirely_below_zero(precision_diff["ci"])
    leak_ok = candidate_leak_total <= baseline_leak_total

    passed = precision_ok and leak_ok
    print(
        f"{name}: precision diff {precision_diff['diff']:+.3f} "
        f"CI [{precision_diff['ci'][0]:+.3f}, {precision_diff['ci'][1]:+.3f}] "
        f"({'not clearly worse' if precision_ok else 'clearly worse'}); "
        f"non_prescription leaks {candidate_leak_total} vs baseline {baseline_leak_total} "
        f"({'no new leaks' if leak_ok else 'NEW LEAKS'})"
    )
    print(f"{name}: {'PASS' if passed else 'FAIL'} (guard only -- not a recall test)")
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default=extract_t5.DEFAULT_MODEL_DIR,
        help=f"Fine-tuned T5 checkpoint for cascade/union (default: {extract_t5.DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--latency-budget-seconds",
        type=float,
        default=DEFAULT_LATENCY_BUDGET_SECONDS,
        help=(
            "Pre-registered extraction-only latency budget for the union-over-cascade rule "
            f"(default: {DEFAULT_LATENCY_BUDGET_SECONDS}; see docs/architecture.md section 6)."
        ),
    )
    parser.add_argument("--run-label-prefix", default=None)
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYNTHETIC_DIR)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    ade_metrics: dict[str, dict[str, Any]] = {}
    synthetic_metrics: dict[str, dict[str, Any]] = {}
    leaks_by_extractor: dict[str, dict[str, int]] = {}
    status_by_extractor: dict[str, dict[str, Any]] = {}

    train_dev_records = _load_jsonl(args.synthetic_dir / "documents_train.jsonl")

    for extractor in EXTRACTORS:
        label = _run_label(args.run_label_prefix, extractor)

        print(f"\n=== {extractor}: ADE dev ===")
        ade_metrics[extractor] = ade_eval.main(
            [
                "--extractor",
                extractor,
                "--model-dir",
                args.model_dir,
                "--sample",
                "full",
                "--split",
                "dev",
                "--run-label",
                label,
            ]
        )

        print(f"\n=== {extractor}: synthetic train_dev ===")
        synthetic_metrics[extractor] = synthetic_eval.main(
            [
                "--eval-set",
                "train_dev",
                "--extractor",
                extractor,
                "--model-dir",
                args.model_dir,
                "--synthetic-dir",
                str(args.synthetic_dir),
                "--run-label",
                label,
            ]
        )

        extract_fn, _ = ade_eval.build_extract_fn(extractor, model_dir=args.model_dir)
        leaks_by_extractor[extractor] = count_non_prescription_leaks(train_dev_records, extract_fn)
        status_by_extractor[extractor] = score_status_accuracy(train_dev_records, extract_fn)

    print("\n--- Caveats ---")
    print(
        "sectioning.py was developed and tested against the TRAIN_FAMILIES layouts used "
        "here, so these synthetic train_dev scores are expected to be somewhat optimistic "
        "for the same reason any dev-set score is. The honest check is the held-out "
        "TEST_FAMILIES set, deliberately not used in this comparison -- future work, once "
        "the cascade design is frozen from this dev-only comparison."
    )
    print(
        "cascade/union run extract_rules per chunk, and a chunk can be a sentence-level "
        "sub-span of a physical line (sectioning.chunk_document sentence-splits prose), "
        "unlike rules-only's direct whole-document call. synthetic_eval.score_document "
        "groups by exact line_span, so cascade/union's recall/precision here may be "
        "measurably affected by this granularity difference on prose-style families, "
        "separate from any real extraction-quality difference."
    )

    print("\n--- Non_prescription leak check ---")
    _print_leak_table(leaks_by_extractor)

    print("\n--- Status accuracy ---")
    _print_status_accuracy(status_by_extractor)

    print("\n--- Acceptance rules: ADE dev ---")
    ade_rules_sentences = _sorted_by_id(ade_metrics["rules"]["per_sentence"])
    ade_cascade_sentences = _sorted_by_id(ade_metrics["cascade"]["per_sentence"])
    ade_union_sentences = _sorted_by_id(ade_metrics["union"]["per_sentence"])
    ade_cascade_pass = _apply_acceptance_rule(
        "ADE dev: cascade vs rules-only", ade_rules_sentences, ade_cascade_sentences
    )
    ade_union_pass = _apply_acceptance_rule(
        "ADE dev: union vs cascade",
        ade_cascade_sentences,
        ade_union_sentences,
        check_latency=True,
        candidate_avg_seconds=ade_metrics["union"]["avg_seconds_per_sentence"],
        latency_budget_seconds=args.latency_budget_seconds,
    )

    print("\n--- Guard rules: synthetic train_dev (not a recall test -- see module docstring) ---")
    syn_rules_sentences = _sorted_by_id(synthetic_metrics["rules"]["per_sentence"])
    syn_cascade_sentences = _sorted_by_id(synthetic_metrics["cascade"]["per_sentence"])
    syn_union_sentences = _sorted_by_id(synthetic_metrics["union"]["per_sentence"])
    rules_leak_total = sum(leaks_by_extractor["rules"].values())
    cascade_leak_total = sum(leaks_by_extractor["cascade"].values())
    union_leak_total = sum(leaks_by_extractor["union"].values())
    syn_cascade_pass = _apply_synthetic_guard(
        "synthetic train_dev: cascade vs rules-only",
        syn_rules_sentences,
        syn_cascade_sentences,
        baseline_leak_total=rules_leak_total,
        candidate_leak_total=cascade_leak_total,
    )
    syn_union_pass = _apply_synthetic_guard(
        "synthetic train_dev: union vs cascade",
        syn_cascade_sentences,
        syn_union_sentences,
        baseline_leak_total=cascade_leak_total,
        candidate_leak_total=union_leak_total,
    )

    all_passed = ade_cascade_pass and ade_union_pass and syn_cascade_pass and syn_union_pass
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
