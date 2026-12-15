"""Score an extractor's predictions against synthetic discharge documents BY MENTION,
not by document-level drug set.

A synthetic document (unlike an ADE/glaucoma sentence) is multi-line, and the
abbreviation corpus (`data/synthetic/documents_abbrev.jsonl`, see
`synthetic_templates.ABBREVIATION_POOL`) deliberately restates one abbreviated
prescription under its full ingredient name elsewhere in the same document (the
abbreviation/full-name co-occurrence axis). A document-level "is this drug name
anywhere in the predicted set" metric CAN be fooled by that restatement: it would credit
an extractor that only ever caught the full name, never the abbreviation itself.

Whether that actually happens depends on what the extractor fails to resolve, not on the
corpus alone. ade_eval.drugs_match's gold-side identity resolution requires
extract_rules.lookup(gold_drug) to succeed; that is only true for the subset of this
pool's surfaces also curated in extract_rules._ABBREVIATION_EXPANSIONS, and the rules
extractor catches every one of those directly on its own line regardless (a static
lexicon lookup, so a curated abbreviation is never "missed" the way a generative model's
recall can be). The rules extractor therefore shows NO inflation on the committed corpus
-- an earlier version of this module's docstring and docs/data_card.md claimed specific
rules numbers from an ad hoc script that resolved identity from the generator's own
abbreviation-to-generic map instead of drugs_match/lookup, which is not a resolution any
real evaluation has access to; that claim was wrong and has been corrected. What the
corpus DOES probe for -- and the reason this scoring function exists -- is a
generative extractor (T5/LLM) recognizing an ingredient's full name without recognizing
its abbreviation, which a static lookup table cannot do but a model plausibly can; see
`test_rules_extractor_abbreviation_corpus_per_mention_recall_is_lower_than_naive_document_level`
below, which reconstructs that failure mode with a controlled stub over the real corpus
and recovers a genuine, reproducible gap.

Scoring is instead done PER MENTION, matched by **span containment**: a predicted
mention counts for a gold mention if one span is contained within the other (plus
ade_eval.drugs_match identity) -- not exact line_span equality. This replaced an exact
line_span-equality matcher (PR-3) after Phase 4 cascade/union validation found it
undercounted recall and precision for a reason unrelated to extraction quality: every
non-chunked extractor (extract_rules.py by construction; extract_t5.py/extract_llm.py
via grounding.find_evidence_line) sets a predicted Medication's start/end to its
containing physical line's bounds, matching gold's own `line_span` exactly -- but a
*chunked* extractor (extract_cascade.py's cascade/union modes) runs rules/T5 per chunk,
and sectioning.chunk_document sentence-splits prose within a physical line, so a chunk
-- and the span extracted from it -- can be narrower than the whole line even when it
names the right drug. Exact equality scored that as a miss; containment scores it
correctly. This is a measurement fix found on dev data and applied uniformly, not a
chunked-extractor-only special case: rescoring confirmed the change is a no-op for
every non-chunked extractor (predicted span already equals gold's line_span exactly,
so containment and equality agree), while cascade/union's measured synthetic recall
moved from 0.952 to 1.000 under the fix alone, revealing the entire prior gap was this
artifact, not a real miss.

Precision is counted the same way recall is: per raw predicted mention, not deduplicated
to distinct drug names first. An earlier document-level name-dedup variant of this fix
was inconsistent with how recall already counts raw gold mentions (never deduplicated),
so that asymmetry was dropped along with the equality-matching bug -- a prediction is a
false positive unless containment+identity finds it a gold mention, full stop, whether
or not another prediction elsewhere in the document shares its drug name.

A predicted mention with no containment+identity match to any gold medication (an
allergy, the full-name restatement, any other non_prescriptions line, or simply no
nearby gold mention at all) is scored purely as a false positive: synthetic documents
label every drug mention by construction, so -- unlike glaucoma's "this dataset doesn't
label everything" caveat -- precision here is a real measure, not scope-limited.

The per-document result dicts this module returns use the same key names
ade_eval.py/glaucoma_eval.py do (recall_hits/recall_total/precision_hits/
precision_total/id, under "per_sentence"), so ade_compare_runs.py works unmodified on a
saved run record built from evaluate_documents() -- no translation layer. The CLI below
(`python -m lablens.synthetic_eval --eval-set {held_out,abbreviation,invariance}`) covers
the held-out layout set (documents_test.jsonl), the abbreviation slice held out from V3
training (documents_abbrev.jsonl, the documents after t5_mix.py's --n-abbrev-train
prefix), and the demographic-invariance set (invariance.jsonl) together, reusing
ade_eval.build_extract_fn/save_run_record/compute_sample_fingerprint rather than
reimplementing extractor selection or run-record bookkeeping.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lablens import ade_eval, extract_rules, extract_t5
from lablens.schema import Medication

DEFAULT_SYNTHETIC_DIR = Path("data/synthetic")
DEFAULT_RUNS_DIR = Path("data/synthetic/runs")
DEFAULT_INVARIANCE_REPORT = Path("reports/synthetic_eval/invariance_report.json")
# Must track params.yaml's t5_mix.n_abbreviation_train_documents: the abbreviation eval
# slice is exactly the documents_abbrev.jsonl documents AFTER this positional prefix, i.e.
# the ones t5_mix.py never gave to V3 training.
DEFAULT_N_ABBREV_TRAIN = 30

# Non-offset Medication fields: what the invariance check compares across variants in a
# group. start/end/evidence are excluded -- they're offset-derived and expected to shift
# with the leading demographic sentence's length (see synthetic_data.py's invariance
# docstring); rxcui/tty/expanded_ingredient/has_context are provenance, never scored
# anywhere else in this project either (see schema.Medication).
_INVARIANCE_FIELDS = (
    "drug",
    "strength",
    "dosage",
    "route",
    "frequency",
    "duration",
    "action",
    "setting",
)


def _contains(outer_start: int, outer_end: int, inner_start: int, inner_end: int) -> bool:
    return outer_start <= inner_start and inner_end <= outer_end


def _span_containment_match(pred: Medication, gold_line_span: tuple[int, int] | list[int]) -> bool:
    """True if `pred`'s span and the gold mention's line_span contain one another -- a
    chunked extractor's span is typically narrower than its gold physical line (the common
    case this replaces exact equality for); a merged multi-line chunk (e.g. a taper
    continuation, see sectioning.chunk_document) can instead be wider than one gold line, so
    both directions are checked, not just "predicted within gold"."""
    gold_start, gold_end = gold_line_span
    return _contains(gold_start, gold_end, pred.start, pred.end) or _contains(
        pred.start, pred.end, gold_start, gold_end
    )


def score_document(record: dict[str, Any], predicted: list[Medication]) -> dict[str, int]:
    """Per-mention recall/precision for one synthetic document, matched by span containment
    and ade_eval.drugs_match identity -- see the module docstring for why this replaced
    exact line_span equality (a measurement fix found on dev, applied to every extractor
    uniformly, not just chunked ones).

    Recall: for every gold medication, hit if some prediction's span contains or is
    contained by its line_span and names the same drug. Precision: for every raw predicted
    mention (not deduplicated by drug name -- the same convention recall already uses for
    gold mentions), hit if it has a containment+identity match to some gold medication
    anywhere in the document. A prediction matching nothing (an allergy, the full-name
    restatement, any other non_prescriptions line, or no nearby gold mention at all) is a
    pure false positive.
    """
    gold_meds = record["medications"]

    recall_hits = sum(
        1
        for gold in gold_meds
        if any(
            _span_containment_match(pred, gold["line_span"])
            and ade_eval.drugs_match(pred.drug, gold["drug"])
            for pred in predicted
        )
    )
    precision_hits = sum(
        1
        for pred in predicted
        if any(
            _span_containment_match(pred, gold["line_span"])
            and ade_eval.drugs_match(pred.drug, gold["drug"])
            for gold in gold_meds
        )
    )

    return {
        "recall_hits": recall_hits,
        "recall_total": len(gold_meds),
        "precision_hits": precision_hits,
        "precision_total": len(predicted),
    }


def evaluate_documents(
    records: list[dict[str, Any]], extract_fn: Callable[[str], list[Medication]]
) -> dict[str, Any]:
    """Run extract_fn once per document, score by mention (score_document), aggregate
    micro recall/precision with bootstrap CIs -- mirrors ade_eval.evaluate_sentences.

    "per_sentence" keeps that name (not "per_document") deliberately: it is the field name
    ade_compare_runs.align_by_id reads, and glaucoma_eval.py already reuses it the same way
    for a non-ADE dataset -- see this module's docstring.
    """
    results = []
    durations = []
    for record in records:
        started = time.perf_counter()
        predicted = extract_fn(record["text"])
        durations.append(time.perf_counter() - started)
        result = score_document(record, predicted)
        result["id"] = record["doc_id"]
        results.append(result)

    recall = ade_eval.micro_rate(results, "recall_hits", "recall_total")
    precision = ade_eval.micro_rate(results, "precision_hits", "precision_total")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "n_documents": len(records),
        "n_gold_mentions": sum(r["recall_total"] for r in results),
        "recall": recall,
        "recall_ci": ade_eval.bootstrap_ci(results, "recall_hits", "recall_total"),
        "precision": precision,
        "precision_ci": ade_eval.bootstrap_ci(results, "precision_hits", "precision_total"),
        "f1": f1,
        "avg_seconds_per_document": sum(durations) / len(durations) if durations else 0.0,
        "median_seconds_per_document": statistics.median(durations) if durations else 0.0,
        "p95_seconds_per_document": ade_eval._percentile(durations, 0.95),
        "per_sentence": results,
    }


def check_invariance(
    records: list[dict[str, Any]], extract_fn: Callable[[str], list[Medication]]
) -> dict[str, Any]:
    """Check whether extract_fn's predictions stay invariant within each demographic-variant
    group of data/synthetic/invariance.jsonl: every record in a group (keyed by
    "invariance_group") is the same base document, differing only in the leading
    demographic sentence (age/sex) -- and therefore only in where everything after it
    starts.

    Compares the sorted list of each prediction's _INVARIANCE_FIELDS tuple across every
    variant in a group; a group is consistent only if every variant's list is identical
    (order-independent, count-sensitive: a dropped or duplicated detection in just one
    variant is a real violation, not an ordering artifact). start/end/evidence are
    excluded because they are offset-derived and expected to shift with the demographic
    sentence's length -- the same reason the gold data's own invariance property is
    defined over field tuples, not raw offsets (see synthetic_data.py).

    Reports group ids and counts only, never medication field values or document text,
    matching this project's counts-only reporting convention.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["invariance_group"]].append(record)

    durations: list[float] = []
    inconsistent_groups: list[str] = []
    for group_id, group_records in groups.items():
        variant_tuple_lists = []
        for record in group_records:
            started = time.perf_counter()
            predicted = extract_fn(record["text"])
            durations.append(time.perf_counter() - started)
            variant_tuple_lists.append(
                sorted(
                    tuple(getattr(med, field) for field in _INVARIANCE_FIELDS) for med in predicted
                )
            )
        if any(tuples != variant_tuple_lists[0] for tuples in variant_tuple_lists[1:]):
            inconsistent_groups.append(group_id)

    n_groups = len(groups)
    n_consistent_groups = n_groups - len(inconsistent_groups)
    return {
        "n_documents": len(records),
        "n_groups": n_groups,
        "n_consistent_groups": n_consistent_groups,
        "consistency_rate": n_consistent_groups / n_groups if n_groups else None,
        "inconsistent_groups": sorted(inconsistent_groups),
        "avg_seconds_per_document": sum(durations) / len(durations) if durations else 0.0,
        "median_seconds_per_document": statistics.median(durations) if durations else 0.0,
        "p95_seconds_per_document": ade_eval._percentile(durations, 0.95),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Evaluate an extractor against the synthetic discharge-document sets."
    )
    parser.add_argument(
        "--eval-set",
        choices=["held_out", "abbreviation", "invariance", "train_dev"],
        required=True,
        help=(
            "held_out: the layout-held-out set (documents_test.jsonl). abbreviation: the "
            "documents_abbrev.jsonl slice after --n-abbrev-train, never seen in V3 "
            "training. invariance: the demographic-invariance robustness check "
            "(invariance.jsonl) -- no run record, no comparison. train_dev: the "
            "TRAIN_FAMILIES document set (documents_train.jsonl) -- development data only, "
            "never the layout-held-out or any frozen split; see extract_cascade_eval.py."
        ),
    )
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYNTHETIC_DIR)
    parser.add_argument(
        "--extractor", choices=["rules", "llm", "t5", "cascade", "union"], default="rules"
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
    parser.add_argument(
        "--n-abbrev-train",
        type=int,
        default=DEFAULT_N_ABBREV_TRAIN,
        help=(
            "Only for --eval-set abbreviation: how many of documents_abbrev.jsonl's "
            "documents t5_mix.py gave to V3 training -- must match params.yaml's "
            f"t5_mix.n_abbreviation_train_documents (default {DEFAULT_N_ABBREV_TRAIN}). "
            "The evaluated slice is everything after this positional prefix."
        ),
    )
    parser.add_argument(
        "--run-label",
        default=None,
        help=(
            "Only for --eval-set held_out/abbreviation: distinguishes this run from "
            "another run of the same --extractor (e.g. two fine-tuned T5 checkpoints). "
            "Stored in the run record and appended to the saved filename."
        ),
    )
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_INVARIANCE_REPORT,
        help="Only for --eval-set invariance: where to write the consistency report.",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    extract_fn, grounding_stats = ade_eval.build_extract_fn(
        args.extractor, model=args.model, model_dir=args.model_dir, lexicon_mode=args.lexicon_mode
    )

    if args.eval_set == "invariance":
        records = _load_jsonl(args.synthetic_dir / "invariance.jsonl")
        result = check_invariance(records, extract_fn)
        if result["consistency_rate"] is not None:
            print(
                f"Invariance: {result['n_consistent_groups']}/{result['n_groups']} groups "
                f"consistent ({result['consistency_rate']:.3f})"
            )
        else:
            print("Invariance: no groups found")
        if result["inconsistent_groups"]:
            print(f"Inconsistent groups: {', '.join(result['inconsistent_groups'])}")
        _write_json(args.report, result)
        print(f"Saved invariance report to {args.report}")
        return result

    if args.eval_set == "held_out":
        records = _load_jsonl(args.synthetic_dir / "documents_test.jsonl")
    elif args.eval_set == "train_dev":
        records = _load_jsonl(args.synthetic_dir / "documents_train.jsonl")
    else:
        all_abbrev_records = _load_jsonl(args.synthetic_dir / "documents_abbrev.jsonl")
        records = all_abbrev_records[args.n_abbrev_train :]

    metrics = evaluate_documents(records, extract_fn)
    grounding = asdict(grounding_stats) if grounding_stats is not None else None
    fingerprint = ade_eval.compute_sample_fingerprint([r["id"] for r in metrics["per_sentence"]])
    print(
        f"{args.eval_set}: n_documents={metrics['n_documents']} "
        f"recall={metrics['recall']:.3f} precision={metrics['precision']:.3f} f1={metrics['f1']:.3f}"
    )
    print(f"Sample fingerprint: {fingerprint} ({metrics['n_documents']} documents)")

    label_suffix = f"_{args.run_label}" if args.run_label else ""
    run_record_path = (
        args.runs_dir / f"{args.eval_set}_{args.extractor}{label_suffix}_{fingerprint}.json"
    )
    ade_eval.save_run_record(
        run_record_path,
        extractor=args.extractor,
        split_label=args.eval_set,
        fingerprint=fingerprint,
        metrics=metrics,
        run_label=args.run_label,
        grounding=grounding,
    )
    print(f"Saved run record to {run_record_path} (for ade_compare_runs.py)")
    return metrics


if __name__ == "__main__":
    main()
