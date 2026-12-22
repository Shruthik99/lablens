"""Pre-registered Phase 4 evaluation of explanations and the discharge summary.

Runnable as:
    python -m lablens.explain_eval [--synthetic-dir data/synthetic] [--reference-dir ...]
        [--limit N] [--no-intro] [--report PATH] [--cache-dir PATH|--no-cache|--refresh-cache]
    python -m lablens.explain_eval audit-write [--n 30] [--out PATH]
    python -m lablens.explain_eval audit-summarize [--path PATH]

**Development data only.** Synthetic TRAIN_FAMILIES documents (`documents_train.jsonl`) for
generation, and the ADE dev split for a retrieval-coverage count over a realistic drug-name
distribution. Never TEST_FAMILIES, never the synthetic held-out set, never ADE test, never
glaucoma -- those are frozen and report-only (docs/decisions/README.md, "Frozen test sets").

**What is reported, and what is not gated.** Every value below is measured and printed; the
only automatic PASS/FAIL is the pre-registered latency budget. Readability in particular is
reported, never enforced: readable output and accurate output are different axes
(docs/background.md), and a hard readability gate would reject correct text for naming a
polysyllabic drug. The grade-8 target is applied to the **drug-name-masked** score, since an
unmasked score largely measures how long the drug's name happens to be.

**This script reports and exits.** It does not adjust a prompt, a threshold, the retrieval
floor, or the latency budget based on what it finds -- the same convention
`extract_cascade_eval.py` states. Reading the numbers and deciding what to change is a
separate, human step.

Privacy: the report carries counts, rates and durations only -- never generated text, never a
drug name. The manual audit follows the existing two-step contract (`make glaucoma-audit` /
`bias-audit`): `audit-write` writes a gitignored local CSV for a human to mark up, and
`audit-summarize` reports counts from it. Generated text is never printed to a terminal by
the summarize step.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from lablens import (
    ade_data,
    ade_eval,
    description_cache,
    explanations,
    extract_cascade,
    extract_llm,
    faithfulness,
    retrieval,
    summary,
)
from lablens.fetching import JsonCache
from lablens.synthetic_eval import _load_jsonl

logger = logging.getLogger(__name__)

DEFAULT_SYNTHETIC_DIR = Path("data/synthetic")
DEFAULT_ADE_DIR = Path("data/ade")
DEFAULT_REPORT_PATH = Path("reports/explain_eval/explain_eval_report.json")
DEFAULT_AUDIT_PATH = Path("reports/explain_eval/audit_sample.csv")
DEFAULT_PARAMS_PATH = Path("params.yaml")

# Pre-registered before the first run (docs/architecture.md). A documented policy value, not
# a measurement: generation latency on CPU has never been measured, so this states what the
# design assumes rather than what the hardware does.
LATENCY_BUDGET_SECONDS_PER_EXPLANATION = 5.0

# Reported, never enforced. Applied to the drug-name-masked grade.
READABILITY_TARGET_GRADE = 8.0

AUDIT_COLUMNS = (
    "doc_id",
    "drug",
    "path",
    "citation_id",
    "passage_text",
    "generated_text",
    # The one question the automated gate cannot answer: it checks that numbers and drug
    # names are grounded, not that the sentence's meaning follows from the passage. Mark
    # yes / no / unsure.
    "says_only_what_the_passage_says",
    "reviewer_note",
)


def resolve_generation_model(explicit: str | None, params_path: Path) -> str:
    """The model for this run: the `--model` flag if given, else params.yaml's recorded
    decision (`explain.generation_model`, docs/architecture.md section 10b), else the
    library's own default.

    Mirrors `reference_corpus.resolve_medquad_revision`'s pattern exactly: an eval/CLI script
    may read params.yaml for its own flag default; the library modules
    (`lablens.explanations`, `lablens.summary`) never do, since they are a future serving path
    and must not depend on pyyaml the way `lablens.retrieval` already must not.
    """
    if explicit:
        return explicit
    try:
        import yaml
    except ImportError:
        logger.warning("pyyaml not installed; using the library default generation model")
        return extract_llm.DEFAULT_GENERATION_MODEL
    try:
        with open(params_path, encoding="utf-8") as f:
            model = (yaml.safe_load(f) or {}).get("explain", {}).get("generation_model")
    except FileNotFoundError:
        logger.warning("%s not found; using the library default generation model", params_path)
        return extract_llm.DEFAULT_GENERATION_MODEL
    return model or extract_llm.DEFAULT_GENERATION_MODEL


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(round(fraction * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def _latency_block(durations: list[float]) -> dict[str, float | None]:
    return {
        "avg_seconds": statistics.fmean(durations) if durations else None,
        "median_seconds": statistics.median(durations) if durations else None,
        "p95_seconds": _percentile(durations, 0.95),
    }


def _token_block(tokens_per_call: list[int]) -> dict[str, float | int | None]:
    """Generated-token counts per local-model call, same avg/median/p95 shape as
    `_latency_block`. The number that makes hidden reasoning visible: a call spending most
    of its tokens on reasoning the project asked it to suppress (`think: False`) shows up
    here as a high per-call count even when nothing about the call otherwise looks wrong --
    see extract_llm.chat_json and tests/test_extract_llm.py for what is and isn't verified
    about whether Ollama actually honours that flag."""
    return {
        "n_calls": len(tokens_per_call),
        "total_tokens": sum(tokens_per_call),
        "avg_tokens": statistics.fmean(tokens_per_call) if tokens_per_call else None,
        "median_tokens": statistics.median(tokens_per_call) if tokens_per_call else None,
        "p95_tokens": _percentile(tokens_per_call, 0.95),
    }


def _cache_block(cache: JsonCache | None) -> dict[str, bool | int]:
    """Hit/miss/write/failure counts for the description cache -- the before/after numbers for
    comparing against a run with `cache=None` (or `--no-cache`): same `n_descriptions_shown`,
    `descriptions_by_path`, `abstentions_by_reason` and `faithfulness` block, fewer
    `generation_tokens.n_calls` and lower `latency_per_explanation`
    (docs/architecture.md section 10b, "Description cache")."""
    if cache is None or not cache.enabled:
        return {"enabled": False, "hits": 0, "misses": 0, "writes": 0, "failures": 0}
    return {"enabled": True, **cache.stats()}


def retrieval_coverage(drug_names: list[str], retriever: retrieval.Retriever) -> dict[str, Any]:
    """How many distinct drugs have at least one eligible reference passage.

    The binding constraint on this whole feature, and so the first number reported: if
    coverage is low, most explanations abstain no matter how good the generation step is.
    """
    from lablens.schema import Medication

    distinct = sorted({name.strip().lower() for name in drug_names if name and name.strip()})
    covered = 0
    for name in distinct:
        probe = Medication(drug=name, evidence=name, start=0, end=len(name))
        if retriever.retrieve(retrieval.build_query(probe), k=1):
            covered += 1
    return {
        "n_distinct_drugs": len(distinct),
        "n_with_an_eligible_passage": covered,
        "coverage": (covered / len(distinct)) if distinct else None,
    }


def evaluate_documents(
    records: list[dict[str, Any]],
    retriever: retrieval.Retriever,
    *,
    model: str,
    with_intro: bool,
    reference_dir: Path,
    cache: JsonCache | None = None,
) -> dict[str, Any]:
    """Generate explanations for every document and score the run.

    Status accuracy is scored against the synthetic gold `action`, matched by drug name
    within the document -- the grouping a reader sees is only as good as the `action` behind
    it, and that is measured at 0.607 (docs/architecture.md section 6).

    Warms up `model` once before the timed loop (`extract_llm.warm_up`), so the measured
    one-time load cost (~27s for the default model) lands outside every reported latency and
    outside any one call's timeout budget, rather than on whichever document happens to come
    first.

    `cache`, when given, is passed straight through to `explanations.explain` -- see
    `description_cache.cache_key` for what it keys on. `None` (the default) disables it and
    reproduces the uncached behavior this script always had.
    """
    extract_llm.warm_up(model)
    stats = faithfulness.FaithfulnessStats()
    # Kept separate from `stats` so the faithfulness block below reflects only per-medication
    # descriptions: generate_intro shares the same check() function and reason vocabulary, and
    # folding its counts into `stats` would make "n_rejected" mix two different allowed-source
    # rules together under one number.
    intro_stats = faithfulness.FaithfulnessStats()
    generation_stats = extract_llm.GenerationStats()
    by_path: dict[str, int] = {"template": 0, "model": 0}
    by_abstain_reason: dict[str, int] = {}
    raw_grades: list[float] = []
    masked_grades: list[float] = []
    per_explanation_seconds: list[float] = []
    per_document_seconds: list[float] = []
    n_explanations = 0
    n_shown = 0
    intro_shown = 0
    intro_attempted = 0
    group_hits = group_total = 0

    for record in records:
        document_started = time.perf_counter()
        medications = extract_cascade.extract(record["text"], mode="cascade")

        explained = []
        for med in medications:
            started = time.perf_counter()
            explanation = explanations.explain(
                med,
                retriever,
                model=model,
                reference_dir=reference_dir,
                stats=stats,
                generation_stats=generation_stats,
                cache=cache,
            )
            per_explanation_seconds.append(time.perf_counter() - started)
            explained.append(explanation)
            n_explanations += 1

            description = explanation.general
            if description.abstained:
                reason = description.abstain_reason or "unknown"
                by_abstain_reason[reason] = by_abstain_reason.get(reason, 0) + 1
            else:
                n_shown += 1
                by_path[description.path] = by_path.get(description.path, 0) + 1
                if description.readability_grade is not None:
                    raw_grades.append(description.readability_grade)
                if description.readability_grade_masked is not None:
                    masked_grades.append(description.readability_grade_masked)

        groups = summary.group_by_status(explained)
        if with_intro:
            intro_attempted += 1
            if summary.generate_intro(
                groups,
                len(summary.collect_allergies(record["text"])),
                model=model,
                stats=intro_stats,
                generation_stats=generation_stats,
            ):
                intro_shown += 1
        per_document_seconds.append(time.perf_counter() - document_started)

        group_hits_doc, group_total_doc = _score_grouping(record, explained)
        group_hits += group_hits_doc
        group_total += group_total_doc

    checked = stats.generations_checked
    # A rejection does not necessarily become a visible abstention: `explanations.describe`
    # falls back to a template fact when one is eligible, and only abstains (reason
    # "failed_check") when no template exists for that drug. Both outcomes are already
    # present above -- `stats.generations_rejected` and `by_abstain_reason["failed_check"]`
    # respectively -- this just names the difference so the report states it instead of
    # leaving a reader to subtract the two.
    rejected_and_abstained = by_abstain_reason.get("failed_check", 0)
    rejected_shown_via_template_fallback = stats.generations_rejected - rejected_and_abstained
    return {
        "n_documents": len(records),
        "n_explanations": n_explanations,
        "n_descriptions_shown": n_shown,
        "abstention_rate": (
            (n_explanations - n_shown) / n_explanations if n_explanations else None
        ),
        "abstentions_by_reason": dict(sorted(by_abstain_reason.items())),
        "descriptions_by_path": dict(sorted(by_path.items())),
        "faithfulness": {
            "n_checked": checked,
            "n_rejected": stats.generations_rejected,
            # Of n_rejected: how many were still shown, downgraded to the template path
            # (counted again inside descriptions_by_path.template, not a separate pool of
            # text), versus how many had no template fallback and abstained instead.
            "n_rejected_shown_via_template_fallback": rejected_shown_via_template_fallback,
            "n_rejected_and_abstained": rejected_and_abstained,
            # A generation that raised before reaching the check at all (local model
            # unreachable, or timed out -- GenerationTimeoutError subclasses
            # OllamaNotRunningError) is not a rejection and is not counted in n_checked or
            # n_rejected; it is counted here instead. Same template-fallback-or-abstain
            # branch as a rejection, so it also shows up inside descriptions_by_path.template
            # or abstentions_by_reason["generator_unavailable"].
            "generator_unavailable": stats.generator_unavailable,
            "pass_rate": ((checked - stats.generations_rejected) / checked) if checked else None,
            "ungrounded_numbers": stats.ungrounded_numbers,
            "ungrounded_drugs": stats.ungrounded_drugs,
            "off_subject_drugs": stats.off_subject_drugs,
            "missing_citations": stats.missing_citations,
            "empty_generations": stats.empty_generations,
        },
        "readability": {
            "median_grade_raw": statistics.median(raw_grades) if raw_grades else None,
            "median_grade_masked": statistics.median(masked_grades) if masked_grades else None,
            "target_grade": READABILITY_TARGET_GRADE,
            "fraction_masked_at_or_below_target": (
                sum(1 for g in masked_grades if g <= READABILITY_TARGET_GRADE) / len(masked_grades)
                if masked_grades
                else None
            ),
            "n_scored": len(masked_grades),
        },
        "summary_intro": {
            "n_attempted": intro_attempted,
            "n_shown": intro_shown,
            "rate": (intro_shown / intro_attempted) if intro_attempted else None,
            # The intro's own faithfulness check, kept in `intro_stats` rather than folded
            # into the per-medication `faithfulness` block above (see the comment where
            # intro_stats is constructed).
            "n_checked": intro_stats.generations_checked,
            "n_rejected": intro_stats.generations_rejected,
            "generator_unavailable": intro_stats.generator_unavailable,
        },
        "grouping_accuracy": {
            "n_scorable": group_total,
            "accuracy": (group_hits / group_total) if group_total else None,
        },
        "latency_per_explanation": _latency_block(per_explanation_seconds),
        "latency_per_document": _latency_block(per_document_seconds),
        "generation_tokens": _token_block(generation_stats.tokens_per_call),
        "description_cache": _cache_block(cache),
    }


def _score_grouping(record: dict[str, Any], explained: list[Any]) -> tuple[int, int]:
    """Hits and total for reader-facing group assignment vs synthetic gold.

    Gold mentions whose `action` is "unknown" are skipped: the generating template never
    assigned one, so there is nothing to be right or wrong about.
    """
    from lablens.schema import Action

    predicted_by_drug = {e.medication.drug.casefold(): e for e in explained}
    hits = total = 0
    for gold in record.get("medications", []):
        gold_action = gold.get("action", "unknown")
        if gold_action == "unknown":
            continue
        total += 1
        match = predicted_by_drug.get(gold["drug"].casefold())
        if match is None:
            continue
        expected = explanations._STATUS_BY_ACTION[Action(gold_action)]
        if explanations.status_for(match.medication) == expected:
            hits += 1
    return hits, total


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def format_report(report: dict[str, Any]) -> str:
    gate = report["faithfulness"]
    causes = {
        key: value
        for key, value in gate.items()
        if key.startswith(("ungrounded", "off_", "missing", "empty"))
    }
    read = report["readability"]
    grouping = report["grouping_accuracy"]
    intro = report["summary_intro"]
    per_explanation = report["latency_per_explanation"]
    per_document = report["latency_per_document"]
    tokens = report["generation_tokens"]
    cache = report["description_cache"]

    lines: list[str] = []
    add = lines.append

    add("=== Retrieval coverage (the binding constraint) ===")
    add(f"  synthetic train_dev: {_fmt_coverage(report['coverage_synthetic'])}")
    add(f"  ADE dev:             {_fmt_coverage(report['coverage_ade_dev'])}")
    add("")
    add("=== Generation (synthetic train_dev, development data only) ===")
    add(f"  documents: {report['n_documents']}  explanations: {report['n_explanations']}")
    add(f"  descriptions shown: {report['n_descriptions_shown']}")
    add(f"  abstention rate: {_fmt(report['abstention_rate'])}")
    add(f"  abstentions by reason: {report['abstentions_by_reason'] or 'none'}")
    add(f"  descriptions by path:  {report['descriptions_by_path']}")
    add("")
    add("=== Faithfulness gate ===")
    add(
        f"  checked {gate['n_checked']}, rejected {gate['n_rejected']}, "
        f"pass rate {_fmt(gate['pass_rate'])}"
    )
    add(
        f"  of rejected: {gate['n_rejected_shown_via_template_fallback']} still shown via "
        f"template fallback, {gate['n_rejected_and_abstained']} abstained (no template "
        "available)"
    )
    add(f"  causes: {json.dumps(causes, sort_keys=True)}")
    add(
        f"  generator unavailable (unreachable or timed out, not a rejection): "
        f"{gate['generator_unavailable']}"
    )
    add("")
    add("=== Readability (reported, NOT enforced) ===")
    add(f"  median grade raw:    {_fmt(read['median_grade_raw'])}")
    add(
        f"  median grade masked: {_fmt(read['median_grade_masked'])} "
        f"(target {READABILITY_TARGET_GRADE}, applied to the masked score)"
    )
    add(
        "  fraction masked at or below target: "
        f"{_fmt(read['fraction_masked_at_or_below_target'])}"
    )
    add("")
    add("=== Summary grouping ===")
    add(
        f"  group assignment accuracy: {_fmt(grouping['accuracy'])} "
        f"(n={grouping['n_scorable']})"
    )
    add(
        f"  intro shown: {intro['n_shown']}/{intro['n_attempted']} "
        f"(own faithfulness check: {intro['n_checked']} checked, {intro['n_rejected']} "
        f"rejected, {intro['generator_unavailable']} generator unavailable)"
    )
    add("")
    add("=== Latency (CPU) ===")
    add(
        f"  per explanation: {_fmt(per_explanation['avg_seconds'])}s avg, "
        f"{_fmt(per_explanation['p95_seconds'])}s p95"
    )
    add(
        f"  per document:    {_fmt(per_document['avg_seconds'])}s avg, "
        f"{_fmt(per_document['p95_seconds'])}s p95"
    )
    add(
        f"  budget: {LATENCY_BUDGET_SECONDS_PER_EXPLANATION}s avg per explanation "
        f"-> {report['latency_budget']}"
    )
    add("")
    add("=== Generated tokens per local-model call ===")
    add(
        f"  calls: {tokens['n_calls']}  total: {tokens['total_tokens']}  "
        f"avg: {_fmt(tokens['avg_tokens'])}  p95: {_fmt(tokens['p95_tokens'])}"
    )
    add(
        "  a call spending most of its budget on hidden reasoning shows up here as a high "
        "per-call count, regardless of 'think: False' in the request -- see "
        "tests/test_extract_llm.py for what that flag is and isn't verified to do."
    )
    add("")
    add("=== Description cache ===")
    if cache["enabled"]:
        add(
            f"  hits: {cache['hits']}  misses: {cache['misses']}  writes: {cache['writes']}  "
            f"failures: {cache['failures']}"
        )
    else:
        add("  disabled (--no-cache): every description is generated fresh")
    add(
        "  a hit must reproduce the same description and gate decision as a miss -- it changes "
        "latency and call count only (docs/architecture.md section 10b, 'Description cache')."
    )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"


def _fmt_coverage(block: dict[str, Any]) -> str:
    return (
        f"{block['n_with_an_eligible_passage']}/{block['n_distinct_drugs']} drugs "
        f"({_fmt(block['coverage'])})"
    )


def _run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    records = _load_jsonl(args.synthetic_dir / "documents_train.jsonl")
    if args.limit is not None:
        records = records[: args.limit]

    retriever = retrieval.get_retriever(args.reference_dir)

    synthetic_drugs = [m["drug"] for r in records for m in r.get("medications", [])]
    coverage_synthetic = retrieval_coverage(synthetic_drugs, retriever)

    coverage_ade = {"n_distinct_drugs": 0, "n_with_an_eligible_passage": 0, "coverage": None}
    ade_sentences = args.ade_dir / "sentences.jsonl"
    ade_split = args.ade_dir / "split.json"
    if ade_sentences.exists() and ade_split.exists():
        all_records = ade_data.load_sentences(ade_sentences)
        split_data = ade_data.load_split(ade_split)
        # Reuses ade_eval's own split selection rather than re-deriving the dev-id lookup
        # here: that function is what the rest of the project already trusts to know the
        # split file's real shape (`{dev,test}_ids`, not `{dev,test}`), and a second,
        # independent reading of it is exactly how this drifted out of sync before.
        dev_records, _ = ade_eval.select_records(
            all_records, split_data, sample_size=None, split="dev"
        )
        dev_drugs = [drug for record in dev_records for drug in record.get("drugs", [])]
        coverage_ade = retrieval_coverage(dev_drugs, retriever)
    else:
        logger.warning("ADE dev not present; skipping its coverage count")

    cache = JsonCache(None if args.no_cache else args.cache_dir, refresh=args.refresh_cache)
    report = evaluate_documents(
        records,
        retriever,
        model=args.model,
        with_intro=not args.no_intro,
        reference_dir=args.reference_dir,
        cache=cache,
    )
    report["coverage_synthetic"] = coverage_synthetic
    report["coverage_ade_dev"] = coverage_ade
    report["reference_index_sha256"] = retrieval.reference_index_sha256(args.reference_dir)
    report["prompt_versions"] = {
        "explanations": explanations.PROMPT_VERSION,
        "summary": summary.PROMPT_VERSION,
    }

    average = report["latency_per_explanation"]["avg_seconds"]
    within = average is not None and average <= LATENCY_BUDGET_SECONDS_PER_EXPLANATION
    report["latency_budget"] = "WITHIN BUDGET" if within else "OVER BUDGET"

    print(format_report(report))
    print(
        "\nReported, not acted on: this script does not tune a prompt, threshold, retrieval "
        "floor or budget from these numbers."
    )
    _write_json(args.report, report)
    print(f"Wrote {args.report}")
    return report


def _audit_write(args: argparse.Namespace) -> dict[str, Any]:
    """Write a local CSV of generated descriptions for a human to mark up.

    Gitignored and never committed, the same two-step contract as `make glaucoma-audit`. The
    column that matters is `says_only_what_the_passage_says`: the automated gate checks that
    numbers and drug names are grounded, not that the meaning follows, so a person has to
    answer that one.
    """
    records = _load_jsonl(args.synthetic_dir / "documents_train.jsonl")
    retriever = retrieval.get_retriever(args.reference_dir)

    rows: list[dict[str, str]] = []
    for record in records:
        if len(rows) >= args.n:
            break
        for med in extract_cascade.extract(record["text"], mode="cascade"):
            if len(rows) >= args.n:
                break
            description = explanations.describe(
                med, retriever, model=args.model, reference_dir=args.reference_dir
            )
            if description.abstained or description.path != "model":
                continue
            passage = next(
                (
                    r.passage
                    for r in retrieval.search(med, retriever)
                    if r.passage.id == description.citation.passage_id
                ),
                None,
            )
            rows.append(
                {
                    "doc_id": record["doc_id"],
                    "drug": med.drug,
                    "path": description.path,
                    "citation_id": description.citation.passage_id,
                    "passage_text": passage.text if passage else "",
                    "generated_text": description.text or "",
                    "says_only_what_the_passage_says": "",
                    "reviewer_note": "",
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")
    print(
        "Mark `says_only_what_the_passage_says` as yes / no / unsure for each row, then run "
        "`python -m lablens.explain_eval audit-summarize`."
    )
    return {"n_rows": len(rows), "path": str(args.out)}


def _audit_summarize(args: argparse.Namespace) -> dict[str, Any]:
    """Counts only -- never the generated text, which stays in the local CSV."""
    with open(args.path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    verdicts: dict[str, int] = {}
    for row in rows:
        verdict = (row.get("says_only_what_the_passage_says") or "").strip().lower() or "unmarked"
        verdicts[verdict] = verdicts.get(verdict, 0) + 1

    marked = sum(count for verdict, count in verdicts.items() if verdict != "unmarked")
    summary_block = {
        "n_rows": len(rows),
        "n_marked": marked,
        "verdicts": dict(sorted(verdicts.items())),
        "says_only_what_the_passage_says_rate": (
            verdicts.get("yes", 0) / marked if marked else None
        ),
    }
    print(json.dumps(summary_block, indent=2, sort_keys=True))
    return summary_block


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Phase 4 explanation/summary evaluation.")
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYNTHETIC_DIR)
    parser.add_argument("--ade-dir", type=Path, default=DEFAULT_ADE_DIR)
    parser.add_argument("--reference-dir", type=Path, default=retrieval.DEFAULT_REFERENCE_DIR)
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Generation model for explanations/summary. Default: params.yaml's "
            "explain.generation_model, else the library default "
            "(lablens.extract_llm.DEFAULT_GENERATION_MODEL)."
        ),
    )
    parser.add_argument("--params-path", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-intro", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=description_cache.DEFAULT_CACHE_DIR)
    parser.add_argument("--no-cache", action="store_true", help="Disable the description cache.")
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore cached descriptions but rewrite them.",
    )
    parser.add_argument("--n", type=int, default=30, help="audit-write: rows to sample.")
    parser.add_argument("--out", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--path", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument(
        "command",
        nargs="?",
        default="evaluate",
        choices=["evaluate", "audit-write", "audit-summarize"],
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    args.model = resolve_generation_model(args.model, args.params_path)

    if args.command == "audit-write":
        return _audit_write(args)
    if args.command == "audit-summarize":
        return _audit_summarize(args)
    return _run_evaluation(args)


if __name__ == "__main__":
    main()
