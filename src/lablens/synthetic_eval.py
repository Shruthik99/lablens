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

Scoring is instead done PER LINE. Every extractor in this project sets a predicted
Medication's start/end to its containing line's bounds (extract_rules.py by
construction; extract_t5.py/extract_llm.py via grounding.find_evidence_line, which
returns the whole line too), and every synthetic gold medication carries its own
`line_span`. Grouping both gold and predicted mentions by line and reusing
ade_eval.score_sentence's identity-based matching (the same drugs_match used
everywhere else in this project, never a new matching rule) gives recall/precision
attributed to the mention that earned it.

A predicted mention on a line with no gold medication at all (an allergy, the
full-name restatement, any other non_prescriptions line) is scored purely as a false
positive: synthetic documents label every drug mention by construction, so -- unlike
glaucoma's "this dataset doesn't label everything" caveat -- precision here is a real
measure, not scope-limited.

This module is a library only, deliberately without a CLI or MLflow wiring: the full
synthetic evaluation harness (covering the held-out layout set, the abbreviation
slice, and the invariance set together, plus run-record saving for
ade_compare_runs.py) is scoped to the training/selection work, not this PR. The
per-document result dicts this module returns already use the same key names
ade_eval.py/glaucoma_eval.py do (recall_hits/recall_total/precision_hits/
precision_total/id, under "per_sentence"), so that harness -- and ade_compare_runs.py
unmodified -- can consume a saved run record built from evaluate_documents() without
any translation layer.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from lablens import ade_eval
from lablens.schema import Medication

# What score_document sums per line; dose_hits/dose_total from ade_eval.score_sentence's
# return are deliberately not among these and are dropped -- dose accuracy on synthetic
# documents is out of scope here (no synthetic family's gold data has been reviewed for it).
_RECALL_PRECISION_KEYS = ("recall_hits", "recall_total", "precision_hits", "precision_total")


def _group_by_line(
    gold_medications: list[dict[str, Any]], predicted: list[Medication]
) -> dict[tuple[int, int], tuple[list[str], list[Medication]]]:
    """Every line carrying a gold medication, a predicted medication, or both, mapped to
    (gold drug names on that line, predicted Medications anchored to that line)."""
    gold_by_line: dict[tuple[int, int], list[str]] = defaultdict(list)
    pred_by_line: dict[tuple[int, int], list[Medication]] = defaultdict(list)
    for med in gold_medications:
        gold_by_line[tuple(med["line_span"])].append(med["drug"])
    for pred in predicted:
        pred_by_line[(pred.start, pred.end)].append(pred)

    lines = set(gold_by_line) | set(pred_by_line)
    return {line: (gold_by_line.get(line, []), pred_by_line.get(line, [])) for line in lines}


def score_document(record: dict[str, Any], predicted: list[Medication]) -> dict[str, int]:
    """Per-mention recall/precision for one synthetic document.

    Each gold medication (and each prediction) is attributed to its own line rather than
    to the document as a whole. Reuses ade_eval.score_sentence's identity matching
    (drugs_match) per line, then sums the per-line counts -- the same matching rule as
    every other evaluation in this project, scoped to the unit a synthetic document's gold
    labels are actually anchored to. A line with gold medications but no matching
    prediction contributes misses; a line with predictions but no gold medication (e.g. a
    non_prescriptions line) contributes pure false positives.
    """
    totals = dict.fromkeys(_RECALL_PRECISION_KEYS, 0)
    for gold_names, preds_on_line in _group_by_line(record["medications"], predicted).values():
        line_result = ade_eval.score_sentence({"drugs": gold_names, "dosages": []}, preds_on_line)
        for key in totals:
            totals[key] += line_result[key]
    return totals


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
