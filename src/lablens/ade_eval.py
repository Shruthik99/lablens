"""Evaluate an extractor's drug recall, precision vs relation-limited ADE annotations, and
dose accuracy against ADE Corpus v2's gold drug/dosage annotations.

Rules runs (fast, no model) over every test-split sentence by default; llm/t5 (slow, local
models) default to a fixed random 300-sentence sample of the test split. --sample overrides
this for any extractor: "full" for every test sentence, or a number for a fixed sample of
that size (same seed, so e.g. "rules" and "t5" both passed --sample 300 draw the identical
300 sentences). Test is report-only: nothing here tunes against it. Requires
data/ade/sentences.jsonl and data/ade/split.json (python -m lablens.ade_data first). Each run
is saved to data/ade/runs/{extractor}_{fingerprint}.json for ade_compare_runs.py.

Runnable as: python -m lablens.ade_eval [--extractor {rules,llm,t5}] [--sample full|N] [--track]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

from lablens import extract_llm, extract_rules, extract_t5
from lablens.ade_data import load_sentences, load_split
from lablens.evaluate import _git_commit, _sha256_file
from lablens.grounding import normalize
from lablens.schema import Medication

DEFAULT_DATA_DIR = Path("data/ade")
LLM_T5_SAMPLE_SIZE = 300
SAMPLE_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42

MLFLOW_EXPERIMENT = "ade-corpus-eval"


def _contains_with_number_boundary(needle: str, haystack: str) -> bool:
    """True if needle occurs in haystack, not as a digit substring of a larger number --
    "500 mg" must not match inside "1500 mg/m2"."""
    pattern = r"(?<![0-9.])" + re.escape(needle) + r"(?!\d)"
    return re.search(pattern, haystack) is not None


def _dose_values_overlap(a: str, b: str) -> bool:
    return _contains_with_number_boundary(a, b) or _contains_with_number_boundary(b, a)


def _strip_trailing_qualifier_tokens(name: str) -> tuple[str, ...]:
    """Drop trailing single-letter tokens, whole words only -- a chemical-variant letter
    like the "C" in "mitomycin C", not a real word. "iron deficiency" keeps "deficiency"
    (10 letters, not a qualifier), so it never reduces to "iron"."""
    tokens = normalize(name).split()
    while len(tokens) > 1 and len(tokens[-1]) == 1 and tokens[-1].isalpha():
        tokens.pop()
    return tuple(tokens)


def drugs_match(
    predicted_drug: str, gold_drug: str, mode: str = extract_rules.DEFAULT_LEXICON_MODE
) -> bool:
    """True if a predicted drug name should be treated as the same real-world drug as a
    gold drug name: an exact (normalized) match; they share an RxCUI via
    extract_rules.lookup (e.g. a brand name and its ingredient); or the normalized name
    equals the gold name with trailing single-letter qualifier tokens removed, whole words
    only ("mitomycin" matches "mitomycin c", but "iron" never matches "iron deficiency")."""
    if normalize(predicted_drug) == normalize(gold_drug):
        return True
    if _strip_trailing_qualifier_tokens(predicted_drug) == _strip_trailing_qualifier_tokens(
        gold_drug
    ):
        return True
    predicted_entry = extract_rules.lookup(predicted_drug, mode=mode)
    gold_entry = extract_rules.lookup(gold_drug, mode=mode)
    return (
        predicted_entry is not None
        and gold_entry is not None
        and predicted_entry.rxcui is not None
        and predicted_entry.rxcui == gold_entry.rxcui
    )


def _dedupe_drug_names(predicted: list[Medication]) -> list[str]:
    """Distinct predicted drug names (first spelling seen wins), by normalized identity --
    matches the de-duplication score_sentence's precision_total has always used."""
    seen: dict[str, str] = {}
    for med in predicted:
        seen.setdefault(normalize(med.drug), med.drug)
    return list(seen.values())


def score_sentence(record: dict[str, Any], predicted: list[Medication]) -> dict[str, int]:
    """Score one sentence's predicted medications against its ADE gold annotations.

    Drug recall/precision use drugs_match (RxCUI-shared or qualifier-stripped identity,
    not just exact string equality). Dose accuracy (only on sentences with a gold dosage)
    is relaxed: a hit is the normalized gold dosage overlapping (either way) the matched
    drug's strength, dosage, or frequency field -- route/duration excluded.
    """
    gold_drugs = record["drugs"]
    predicted_drugs = _dedupe_drug_names(predicted)

    recall_hits = sum(1 for g in gold_drugs if any(drugs_match(p, g) for p in predicted_drugs))
    precision_hits = sum(1 for p in predicted_drugs if any(drugs_match(p, g) for g in gold_drugs))

    dose_hits = 0
    for dosage_entry in record["dosages"]:
        med = next((m for m in predicted if drugs_match(m.drug, dosage_entry["drug"])), None)
        if med is None:
            continue
        gold_dose = normalize(dosage_entry["dosage"])
        for field_value in (med.strength, med.dosage, med.frequency):
            if field_value is None:
                continue
            pred_value = normalize(field_value)
            if _dose_values_overlap(gold_dose, pred_value):
                dose_hits += 1
                break

    return {
        "recall_hits": recall_hits,
        "recall_total": len(gold_drugs),
        "precision_hits": precision_hits,
        "precision_total": len(predicted_drugs),
        "dose_hits": dose_hits,
        "dose_total": len(record["dosages"]),
    }


def find_recall_improvements(
    records: list[dict[str, Any]], extract_fn: Any
) -> list[dict[str, Any]]:
    """For each sentence, gold drugs an exact (normalized string) match would have missed,
    but drugs_match (RxCUI-shared or qualifier-stripped) finds -- i.e. exactly how many
    gold drugs flip from missed to found because of the fuzzy identity matching."""
    improvements = []
    for record in records:
        predicted_drugs = _dedupe_drug_names(extract_fn(record["text"]))
        for gold_drug in record["drugs"]:
            if any(normalize(p) == normalize(gold_drug) for p in predicted_drugs):
                continue
            match = next((p for p in predicted_drugs if drugs_match(p, gold_drug)), None)
            if match is not None:
                improvements.append(
                    {"gold_drug": gold_drug, "predicted_drug": match, "text": record["text"]}
                )
    return improvements


def micro_rate(results: list[dict[str, int]], hits_key: str, total_key: str) -> float:
    hits = sum(r[hits_key] for r in results)
    total = sum(r[total_key] for r in results)
    return hits / total if total else 0.0


def bootstrap_ci(
    results: list[dict[str, int]],
    hits_key: str,
    total_key: str,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    group_key: str | None = None,
) -> tuple[float, float] | None:
    """95% percentile bootstrap CI for a micro rate: resample sentences (the independent
    unit) with replacement, recompute the rate each time. None if there's nothing to
    resample, or every resample happens to have zero opportunities.

    group_key, if given, resamples whole groups (every result sharing the same
    result[group_key]) together instead of individual results -- e.g. duplicate sentences in
    the glaucoma eval, so an exact-duplicate sentence appearing N times doesn't inflate the
    effective sample size to N independent draws. Default (None) resamples individual
    results, exactly as before -- every existing call site is unaffected.
    """
    if not results:
        return None
    rng = random.Random(seed)

    if group_key is None:
        groups = [[r] for r in results]
    else:
        grouped: dict[Any, list[dict[str, int]]] = {}
        for r in results:
            grouped.setdefault(r[group_key], []).append(r)
        groups = list(grouped.values())
    n = len(groups)

    rates = []
    for _ in range(n_resamples):
        sample = [r for _ in range(n) for r in groups[rng.randrange(n)]]
        hits = sum(r[hits_key] for r in sample)
        total = sum(r[total_key] for r in sample)
        if total:
            rates.append(hits / total)
    if not rates:
        return None
    rates.sort()
    lo = rates[int(0.025 * len(rates))]
    hi = rates[min(int(0.975 * len(rates)), len(rates) - 1)]
    return lo, hi


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(pct * len(ordered)), len(ordered) - 1)
    return ordered[index]


def evaluate_sentences(records: list[dict[str, Any]], extract_fn: Any) -> dict[str, Any]:
    """Run extract_fn over every record, computing micro recall/precision/dose-accuracy
    with bootstrap CIs, gold drug-mention/dose-pair counts, and per-sentence latency (avg,
    median, p95). "per_sentence" (each result tagged with its sentence id) is kept for
    ade_compare_runs.py's paired bootstrap, which needs matched per-sentence data, not just
    the aggregate rates below."""
    results = []
    durations = []
    for record in records:
        started = time.perf_counter()
        predicted = extract_fn(record["text"])
        durations.append(time.perf_counter() - started)
        result = score_sentence(record, predicted)
        result["id"] = record["id"]
        results.append(result)

    dose_results = [r for r in results if r["dose_total"] > 0]
    dose_accuracy = micro_rate(dose_results, "dose_hits", "dose_total") if dose_results else None

    return {
        "n_sentences": len(records),
        "n_gold_drugs": sum(r["recall_total"] for r in results),
        "n_gold_dose_pairs": sum(r["dose_total"] for r in results),
        "recall": micro_rate(results, "recall_hits", "recall_total"),
        "recall_ci": bootstrap_ci(results, "recall_hits", "recall_total"),
        "precision_vs_relation_limited": micro_rate(results, "precision_hits", "precision_total"),
        "precision_ci": bootstrap_ci(results, "precision_hits", "precision_total"),
        "dose_accuracy": dose_accuracy,
        "dose_ci": bootstrap_ci(dose_results, "dose_hits", "dose_total"),
        "n_dose_sentences": len(dose_results),
        "avg_seconds_per_sentence": sum(durations) / len(durations) if durations else 0.0,
        "median_seconds_per_sentence": statistics.median(durations) if durations else 0.0,
        "p95_seconds_per_sentence": _percentile(durations, 0.95),
        "per_sentence": results,
    }


def _fmt_rate(rate: float, ci: tuple[float, float] | None) -> str:
    if ci is None:
        return f"{rate:.3f}"
    return f"{rate:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def format_report(extractor: str, split_label: str, metrics: dict[str, Any]) -> str:
    lines = [
        f"Extractor: {extractor}  Split: {split_label}  N sentences: {metrics['n_sentences']}",
        (
            f"Drug recall (main metric, {metrics['n_gold_drugs']} gold drug mentions): "
            f"{_fmt_rate(metrics['recall'], metrics['recall_ci'])}"
        ),
        (
            "Drug precision vs relation-limited ADE annotations (ADE only labels drugs "
            "in an ADE/dosage relation, so an unmatched prediction may be a real, "
            "unannotated drug): "
            f"{_fmt_rate(metrics['precision_vs_relation_limited'], metrics['precision_ci'])}"
        ),
    ]
    if metrics["dose_accuracy"] is None:
        lines.append(
            "Dose accuracy: n/a (0 dosage-annotated sentences, "
            f"{metrics['n_gold_dose_pairs']} gold dose pairs in this sample)"
        )
    else:
        lines.append(
            f"Dose accuracy ({metrics['n_dose_sentences']} dosage-annotated sentences, "
            f"{metrics['n_gold_dose_pairs']} gold dose pairs): "
            f"{_fmt_rate(metrics['dose_accuracy'], metrics['dose_ci'])}"
        )
    lines.append(
        f"Latency/sentence -- avg: {metrics['avg_seconds_per_sentence']:.3f}s  "
        f"median: {metrics['median_seconds_per_sentence']:.3f}s  "
        f"p95: {metrics['p95_seconds_per_sentence']:.3f}s"
    )
    return "\n".join(lines)


def resolve_sample_size(sample_arg: str | None, extractor: str) -> int | None:
    """None means "every test sentence". sample_arg is the --sample CLI value: "full",
    a number, or not given at all (preserves the original per-extractor default: full for
    rules, LLM_T5_SAMPLE_SIZE for llm/t5)."""
    if sample_arg is None:
        return None if extractor == "rules" else LLM_T5_SAMPLE_SIZE
    if sample_arg == "full":
        return None
    return int(sample_arg)


def select_records(
    all_records: list[dict[str, Any]],
    split_data: dict[str, Any],
    sample_size: int | None,
    split: str = "test",
) -> tuple[list[dict[str, Any]], str]:
    """sample_size=None means every sentence in `split`; otherwise a fixed random sample
    (SAMPLE_SEED) of that size, usable for any extractor -- e.g. "rules" and "t5" on the
    same --sample 300 draw the identical 300 sentences, since the draw depends only on the
    split's ids, the seed, and the size, never on which extractor is running.

    `split="dev"` is for development/error-analysis use only (ade_false_positives.py,
    ade_dose_eval.py's dev pairs, and this function) -- test stays report-only, the one
    nothing here tunes against."""
    split_ids = set(split_data[f"{split}_ids"])
    split_records = [r for r in all_records if r["id"] in split_ids]
    if sample_size is None:
        return split_records, f"{split} (full)"
    n = min(sample_size, len(split_records))
    sample = random.Random(SAMPLE_SEED).sample(split_records, n)
    return sample, f"{split} (random {n}-sample)"


def compute_sample_fingerprint(sentence_ids: list[int]) -> str:
    """Short, deterministic fingerprint of a sentence sample (order-independent), so
    ade_compare_runs.py can confirm two logged runs evaluated the exact same sentences
    before computing a paired difference."""
    joined = ",".join(str(i) for i in sorted(sentence_ids))
    return hashlib.sha256(joined.encode()).hexdigest()[:12]


def build_run_data(
    extractor: str,
    split_label: str,
    metrics: dict[str, Any],
    *,
    sentences_sha256: str,
    split_file_sha256: str,
    git_commit: str | None,
    sample_fingerprint: str | None = None,
    model: str | None = None,
    model_dir: str | None = None,
) -> dict[str, Any]:
    """Build the MLflow params/metrics payload for one ADE Corpus v2 evaluation run."""
    params: dict[str, Any] = {
        "dataset": "ade_corpus_v2",
        "split": split_label,
        "seed": SAMPLE_SEED,
        "sample_size": metrics["n_sentences"],
        "extractor": extractor,
        "sentences_sha256": sentences_sha256,
        "split_file_sha256": split_file_sha256,
    }
    if sample_fingerprint is not None:
        params["sample_fingerprint"] = sample_fingerprint
    if git_commit:
        params["git_commit"] = git_commit
    if model is not None:
        params["model"] = model
    if model_dir is not None:
        params["model_dir"] = model_dir

    run_metrics: dict[str, Any] = {
        "drug_recall": metrics["recall"],
        "drug_precision_vs_relation_limited": metrics["precision_vs_relation_limited"],
        "n_gold_drugs": metrics["n_gold_drugs"],
        "n_gold_dose_pairs": metrics["n_gold_dose_pairs"],
        "avg_seconds_per_sentence": metrics["avg_seconds_per_sentence"],
        "median_seconds_per_sentence": metrics["median_seconds_per_sentence"],
        "p95_seconds_per_sentence": metrics["p95_seconds_per_sentence"],
        "n_dose_sentences": metrics["n_dose_sentences"],
    }
    if metrics["recall_ci"] is not None:
        run_metrics["drug_recall_ci_low"], run_metrics["drug_recall_ci_high"] = metrics["recall_ci"]
    if metrics["precision_ci"] is not None:
        run_metrics["drug_precision_ci_low"], run_metrics["drug_precision_ci_high"] = metrics[
            "precision_ci"
        ]
    if metrics["dose_accuracy"] is not None:
        run_metrics["dose_accuracy"] = metrics["dose_accuracy"]
        if metrics["dose_ci"] is not None:
            run_metrics["dose_accuracy_ci_low"], run_metrics["dose_accuracy_ci_high"] = metrics[
                "dose_ci"
            ]

    return {"params": params, "metrics": run_metrics}


def log_mlflow_run(
    extractor: str,
    split_label: str,
    metrics: dict[str, Any],
    sentences_path: Path,
    split_path: Path,
    *,
    sample_fingerprint: str | None = None,
    model: str | None = None,
    model_dir: str | None = None,
) -> None:
    """Log one ADE Corpus v2 evaluation run to MLflow, experiment "ade-corpus-eval" (kept
    separate from "medication-extraction": different params/metrics shape)."""
    import mlflow

    run_data = build_run_data(
        extractor,
        split_label,
        metrics,
        sentences_sha256=_sha256_file(str(sentences_path)),
        split_file_sha256=_sha256_file(str(split_path)),
        git_commit=_git_commit(),
        sample_fingerprint=sample_fingerprint,
        model=model,
        model_dir=model_dir,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(run_data["params"])
        mlflow.log_metrics(run_data["metrics"])


def save_run_record(
    path: Path, *, extractor: str, split_label: str, fingerprint: str, metrics: dict[str, Any]
) -> None:
    """Save this run's per-sentence results (keyed by sentence id) alongside its aggregate
    metrics, for ade_compare_runs.py -- a paired bootstrap needs matched per-sentence data
    from two runs, not just their aggregate rates."""
    record = {
        "extractor": extractor,
        "split_label": split_label,
        "fingerprint": fingerprint,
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
    if value != "full":
        int(value)  # raises ValueError -> argparse reports a clean usage error
    return value


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Evaluate an extractor against ADE Corpus v2.")
    parser.add_argument("--extractor", choices=["rules", "llm", "t5"], default="rules")
    parser.add_argument(
        "--sample",
        type=_sample_arg_type,
        default=None,
        help=(
            "'full' for every test sentence, or a number for a fixed random sample (seed "
            f"{SAMPLE_SEED}), for any extractor. Default: full for rules, "
            f"{LLM_T5_SAMPLE_SIZE} for llm/t5."
        ),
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
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where ade_data.py wrote its output.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Log this run to MLflow (experiment 'ade-corpus-eval').",
    )
    parser.add_argument(
        "--split",
        choices=["test", "dev"],
        default="test",
        help=(
            "Which split to evaluate (default: test, report-only). 'dev' is for "
            "development/error-analysis use only -- same convention as "
            "ade_false_positives.py."
        ),
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    sentences_path = args.data_dir / "sentences.jsonl"
    split_path = args.data_dir / "split.json"
    all_records = load_sentences(sentences_path)
    split_data = load_split(split_path)

    sample_size = resolve_sample_size(args.sample, args.extractor)
    records, split_label = select_records(all_records, split_data, sample_size, args.split)
    fingerprint = compute_sample_fingerprint([r["id"] for r in records])

    if args.extractor == "llm":
        extract_fn = partial(extract_llm.extract, model=args.model)
    elif args.extractor == "t5":
        extract_fn = partial(extract_t5.extract, model_dir=args.model_dir)
    else:
        extract_rules.warm_lexicon_cache(args.lexicon_mode)
        extract_fn = partial(extract_rules.extract, mode=args.lexicon_mode)

    metrics = evaluate_sentences(records, extract_fn)
    print(format_report(args.extractor, split_label, metrics))
    print(f"Sample fingerprint: {fingerprint} ({len(records)} sentences)")

    run_record_path = args.data_dir / "runs" / f"{args.extractor}_{fingerprint}.json"
    save_run_record(
        run_record_path,
        extractor=args.extractor,
        split_label=split_label,
        fingerprint=fingerprint,
        metrics=metrics,
    )
    print(f"Saved run record to {run_record_path} (for ade_compare_runs.py)")

    if args.track:
        log_mlflow_run(
            args.extractor,
            split_label,
            metrics,
            sentences_path,
            split_path,
            sample_fingerprint=fingerprint,
            model=args.model if args.extractor == "llm" else None,
            model_dir=args.model_dir if args.extractor == "t5" else None,
        )

    return metrics


if __name__ == "__main__":
    main()
