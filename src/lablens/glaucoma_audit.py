"""Audit a fixed-seed sample of unmatched drug predictions from the glaucoma eval set, for
reporting annotation limitations only -- never for tuning the extractor (glaucoma stays
test-only).

Two-step workflow, with sentence text confined to a local file, never printed or logged:

1. `write` runs an extractor, collects every predicted drug that doesn't identity-match any
   gold DRUG span in its sentence, samples up to N of them (fixed seed, default 50), and
   writes them to data/glaucoma/audit/unmatched_sample_<extractor>.csv (git-ignored) for the
   user to open in Excel and fill in the category column by hand. Prints only a count of
   rows written -- never the records themselves.
2. `summarize` reads that user-categorized CSV back (same --extractor, so it finds the right
   file by default) and prints/returns ONLY the counts per category -- never a record's text,
   predicted drug, or gold labels.

Runnable as: python -m lablens.glaucoma_audit write [--extractor {rules,llm,t5}] [--n 50] [--seed 42]
             python -m lablens.glaucoma_audit summarize [--extractor {rules,llm,t5}] [--track]

Run `python -m lablens.glaucoma_audit write --help` or `... summarize --help` for the full
option list of each subcommand.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from functools import partial
from pathlib import Path
from typing import Any

from lablens import ade_eval, extract_llm, extract_rules, extract_t5, glaucoma_eval, glaucoma_views
from lablens.evaluate import _git_commit

DEFAULT_DATA_DIR = Path("data/glaucoma")
DEFAULT_SAMPLE_SIZE = 50
DEFAULT_SEED = 42
EXTRACTOR_CHOICES = ("rules", "llm", "t5")

ALLOWED_CATEGORIES = (
    "in_scope_unlabeled_drug",
    "out_of_scope_drug",
    "actual_error",
    "uncertain",
)
CATEGORY_HEADER = f"category (one of: {', '.join(ALLOWED_CATEGORIES)})"
_FIELDS = ("source_line", "text", "predicted_drug", "predicted_fields", "gold_labels")


def audit_path_for_extractor(extractor: str, *, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Default audit file for one extractor -- named after it so write/summarize runs for
    different extractors never collide or get confused with each other."""
    return Path(data_dir) / "audit" / f"unmatched_sample_{extractor}.csv"


def collect_unmatched_predictions(
    records: list[dict[str, Any]], extract_fn: Any
) -> list[dict[str, Any]]:
    """Every predicted drug that fails identity-match against its sentence's gold DRUG
    spans, paired with the sentence and its gold labels -- the one place sentence text is
    deliberately retained, to be written straight to a local file and never printed."""
    unmatched = []
    for record in records:
        text = record["text"]
        gold_drug_texts = [
            text[start:end] for start, end, name in record["labels"] if name == "DRUG"
        ]
        predicted = extract_fn(text)
        for name in ade_eval._dedupe_drug_names(predicted):
            if any(ade_eval.drugs_match(name, gold) for gold in gold_drug_texts):
                continue
            med = next(m for m in predicted if m.drug == name)
            unmatched.append(
                {
                    "source_line": record["source_line"],
                    "text": text,
                    "predicted_drug": name,
                    "predicted_fields": {
                        "strength": med.strength,
                        "dosage": med.dosage,
                        "route": med.route,
                        "frequency": med.frequency,
                        "duration": med.duration,
                    },
                    "gold_labels": record["labels"],
                }
            )
    return unmatched


def sample_for_audit(
    unmatched: list[dict[str, Any]], n: int = DEFAULT_SAMPLE_SIZE, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    size = min(n, len(unmatched))
    return random.Random(seed).sample(unmatched, size)


def write_audit_file(path: Path, sample: list[dict[str, Any]]) -> None:
    """Writes a CSV with an empty category column for hand-categorization in Excel. Never
    calls print() on `sample` -- the only acceptable destination for this data is the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*_FIELDS, CATEGORY_HEADER])
        for row in sample:
            writer.writerow(
                [
                    row["source_line"],
                    row["text"],
                    row["predicted_drug"],
                    json.dumps(row["predicted_fields"]),
                    json.dumps(row["gold_labels"]),
                    "",
                ]
            )


def read_audit_file(path: Path) -> list[dict[str, Any]]:
    """Reads the audit CSV with utf-8-sig, so a BOM added by Excel's "CSV UTF-8" export
    (which otherwise turns the first header into "\\ufeffsource_line") doesn't break column
    lookup -- utf-8-sig also reads a file with no BOM correctly. Raises a clear ValueError
    naming the expected and found column names (never row contents) if a required column is
    missing."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        found = reader.fieldnames or []
        expected = [*_FIELDS, CATEGORY_HEADER]
        missing = [name for name in expected if name not in found]
        if missing:
            raise ValueError(
                f"audit file {path} is missing expected column(s) {missing}; "
                f"expected columns {expected}, found {list(found)}"
            )
        rows = []
        for row in reader:
            rows.append(
                {
                    "source_line": int(row["source_line"]),
                    "predicted_drug": row["predicted_drug"],
                    "predicted_fields": json.loads(row["predicted_fields"]),
                    "gold_labels": json.loads(row["gold_labels"]),
                    "category": row[CATEGORY_HEADER].strip(),
                }
            )
        return rows


def summarize_categories(records: list[dict[str, Any]]) -> dict[str, int]:
    """Counts only -- raises ValueError (naming the row's source_line, never its text) on any
    non-blank category value that isn't exactly one of ALLOWED_CATEGORIES, so a typo in the
    hand-filled column fails loudly instead of being silently dropped or misbucketed."""
    counts = {category: 0 for category in ALLOWED_CATEGORIES}
    counts["uncategorized"] = 0
    for record in records:
        category = record["category"]
        if not category:
            counts["uncategorized"] += 1
            continue
        if category not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"source_line {record['source_line']}: category {category!r} is not one of "
                f"{ALLOWED_CATEGORIES}"
            )
        counts[category] += 1
    return counts


def format_audit_summary(counts: dict[str, int]) -> str:
    lines = ["Glaucoma unmatched-prediction audit -- category counts (text never shown here):"]
    for category, count in counts.items():
        lines.append(f"  {category}: {count}")
    return "\n".join(lines)


def _build_extract_fn(args: argparse.Namespace) -> Any:
    if args.extractor == "llm":
        return partial(extract_llm.extract, model=args.model)
    if args.extractor == "t5":
        return partial(extract_t5.extract, model_dir=args.model_dir)
    extract_rules.warm_lexicon_cache(args.lexicon_mode)
    return partial(extract_rules.extract, mode=args.lexicon_mode)


def _add_write_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--extractor",
        choices=EXTRACTOR_CHOICES,
        default="rules",
        help="Extractor to audit (default: rules).",
    )
    parser.add_argument(
        "--view",
        choices=["deduplicated", "original"],
        default="deduplicated",
        help="Glaucoma view to audit (default: deduplicated).",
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
        help="Where glaucoma_data.py wrote its output (default: data/glaucoma).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Number of unmatched predictions to sample (default: {DEFAULT_SAMPLE_SIZE}).",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"Sample seed (default: {DEFAULT_SEED})."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output CSV path (default: data/glaucoma/audit/unmatched_sample_<extractor>.csv, "
            "named after --extractor)."
        ),
    )


def _add_summarize_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--extractor",
        choices=EXTRACTOR_CHOICES,
        default="rules",
        help="Which extractor's audit file to summarize (default: rules).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Used only to locate the default audit file (default: data/glaucoma).",
    )
    parser.add_argument(
        "--audit-file",
        type=Path,
        default=None,
        help=(
            "Audit CSV to read (default: data/glaucoma/audit/unmatched_sample_<extractor>.csv, "
            "named after --extractor)."
        ),
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Recorded as the audit_sample_size MLflow param, not re-derived from the file.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Recorded as the audit_seed MLflow param."
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Log category counts to MLflow (experiment 'glaucoma-eval').",
    )


def run_write(args: argparse.Namespace) -> None:
    out_path = (
        args.out
        if args.out is not None
        else audit_path_for_extractor(args.extractor, data_dir=args.data_dir)
    )

    records, _exclusion_stats = glaucoma_views.load_scored_view(args.data_dir, args.view)
    extract_fn = _build_extract_fn(args)

    unmatched = collect_unmatched_predictions(records, extract_fn)
    sample = sample_for_audit(unmatched, n=args.n, seed=args.seed)
    write_audit_file(out_path, sample)
    print(
        f"Wrote {len(sample)} unmatched-prediction samples for extractor={args.extractor!r} "
        f"to {out_path} for manual categorization."
    )


def run_summarize(args: argparse.Namespace) -> dict[str, int]:
    audit_path = (
        args.audit_file
        if args.audit_file is not None
        else audit_path_for_extractor(args.extractor, data_dir=args.data_dir)
    )

    records = read_audit_file(audit_path)
    counts = summarize_categories(records)
    print(format_audit_summary(counts))

    if args.track:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(glaucoma_eval.MLFLOW_EXPERIMENT)
        with mlflow.start_run():
            mlflow.log_params(
                {
                    "extractor": args.extractor,
                    "audit_sample_size": args.n,
                    "audit_seed": args.seed,
                    "git_commit": _git_commit(),
                }
            )
            mlflow.log_metrics({f"audit_category_{k}": v for k, v in counts.items()})

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lablens.glaucoma_audit",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    write_parser = subparsers.add_parser(
        "write",
        help="Extract predictions and write a fixed-seed sample to a local CSV for manual categorization.",
    )
    _add_write_arguments(write_parser)

    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Read a hand-categorized CSV and print/return category counts only.",
    )
    _add_summarize_arguments(summarize_parser)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    if args.command == "write":
        run_write(args)
    else:
        run_summarize(args)


if __name__ == "__main__":
    main()
