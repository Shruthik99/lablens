"""Build the V3 training mix: cleaned real weak-label data plus a small synthetic share.

V2 trains on `data/t5` (real notes only, the output of prepare_t5_data). V3 trains on
`data/t5-mixed`, which is V2's training file plus synthetic discharge documents converted
to the same input/target format. Everything else about the two runs is identical, so the
mix is the only variable -- except the optimizer-step count, which rises with the example
count and is reported rather than controlled (see build_mix_report).

Ratio: one synthetic example per four real ones (`--synthetic-to-real 0.25`). Small on
purpose. The synthetic corpus exists to cover notation the real weak labels never show --
abbreviated drug names above all -- not to become the training distribution.

What goes in, in this order:

  1. the first `--n-abbrev-train` documents of documents_abbrev.jsonl (abbreviated drug
     names; the reason this mix exists at all), then
  2. documents_train.jsonl (the layout TRAIN split) to fill the remaining budget.

documents_test.jsonl is never read here -- it is the layout held-out set, and training on
it would destroy the one thing it measures. The abbreviation documents beyond
`--n-abbrev-train` are likewise left alone, so there is an abbreviation set V3 has not
seen. Both boundaries are positional, and generate_split is append-only, so raising a
corpus size never moves an existing document across them.

A synthetic document whose linearized target exceeds `--max-target-tokens` is dropped, not
truncated: train_t5 would otherwise cut the label mid-list and teach the model to stop
early. Roughly a quarter of documents_train.jsonl is affected, because the list-style
families draw up to 15 medications and every field of every one is linearized. See
take_fitting_examples for why dropping beats raising the cap.

The validation file is copied byte-for-byte from the real one: V2 and V3 must be scored on
the same examples for their validation losses to mean anything next to each other, and a
synthetic-contaminated validation set would measure a different thing for each. Those
labels are weak either way (see prepare_t5_data) -- this keeps them comparably weak, not
good.

Runnable as: python -m lablens.t5_mix [--real-dir data/t5] [--synthetic-dir data/synthetic]
    [--out data/t5-mixed] [--synthetic-to-real 0.25] [--n-abbrev-train 30]
    [--max-input-tokens 768] [--report reports/t5_mix_report.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lablens.t5_format import linearize_medications

logger = logging.getLogger(__name__)

T5_PREFIX = "extract medications: "
TARGET_FIELDS = ("drug", "strength", "dosage", "route", "frequency", "duration")

DEFAULT_SYNTHETIC_TO_REAL = 0.25
DEFAULT_N_ABBREV_TRAIN = 30
DEFAULT_MAX_INPUT_TOKENS = 768
# Matches train_t5.py's --max-target default. A synthetic document whose target is longer
# would be truncated at training time into a malformed label (see take_fitting_examples).
DEFAULT_MAX_TARGET_TOKENS = 256

SOURCE_REAL = "real"
SOURCE_SYNTHETIC_ABBREV = "synthetic_abbrev"
SOURCE_SYNTHETIC_LAYOUT = "synthetic_layout"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """LF-only, UTF-8 JSONL, matching prepare_t5_data._write_jsonl so the same content
    hashes identically on every OS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def document_to_example(
    document: dict[str, Any], truncate: Callable[[str], str] | None = None
) -> dict[str, str]:
    """Convert one synthetic document into a T5 input/target pair.

    Drug values are carried across exactly as the document wrote them -- an abbreviated
    prescription stays abbreviated in the target, and the non-scored `generic` expansion is
    dropped rather than substituted. The target format and the "extract medications: "
    prefix are prepare_t5_data's, so a mixed file is indistinguishable in shape from a
    real-only one.
    """
    text = T5_PREFIX + document["text"]
    if truncate is not None:
        text = truncate(text)
    medications = [
        {field: medication.get(field) for field in TARGET_FIELDS}
        for medication in document["medications"]
    ]
    return {"input": text, "target": linearize_medications(medications)}


def abbreviation_budget(n_available: int, *, n_target: int, n_abbrev_train: int) -> int:
    """How many abbreviation documents the mix may draw on, as a positional prefix.

    Capped by BOTH `n_abbrev_train` and the overall budget, so a small `n_target` can never
    swallow the whole abbreviation corpus and leave nothing held out. A prefix rather than a
    sample because generate_split is append-only and index-stable: a prefix is reproducible
    with no seed and stays put when the corpus grows, which is what keeps the held-out
    boundary (`abbrev_documents[n_abbrev_train:]`) meaningful across regenerations.
    """
    return max(0, min(n_abbrev_train, n_available, n_target))


def take_fitting_examples(
    documents: list[dict[str, Any]],
    n_wanted: int,
    to_example: Callable[[dict[str, Any]], dict[str, str]],
    fits: Callable[[dict[str, str]], bool],
) -> tuple[list[dict[str, str]], int]:
    """Convert documents in order, keeping those whose target fits, until n_wanted.

    Returns (examples, n_skipped). A synthetic document whose linearized target is longer
    than the training cap would be silently TRUNCATED by train_t5's tokenizer, and a
    truncated target is a malformed label -- it teaches the model to stop mid-list. The
    alternative, raising --max-target for V3, would make V3 differ from V2 by a training
    setting as well as by the data, which is exactly what this ablation is built not to do.
    So the oversized documents are dropped instead, and counted in the mix report: dropping
    them skews the synthetic share toward shorter medication lists, which is a real cost,
    but a visible one.

    Only ever applied to SYNTHETIC candidates. Real examples pass through untouched -- they
    must, or data/t5-mixed would stop being a superset of data/t5 (see
    validate_data.validate_mixed_is_superset_of_real).
    """
    examples: list[dict[str, str]] = []
    skipped = 0
    for document in documents:
        if len(examples) >= n_wanted:
            break
        example = to_example(document)
        if fits(example):
            examples.append(example)
        else:
            skipped += 1
    return examples, skipped


def target_synthetic_count(n_real: int, synthetic_to_real: float) -> int:
    """How many synthetic examples accompany n_real real ones. Floored at 0.

    Rounds halves UP rather than using round(), whose banker's rounding sends 112.5 to 112
    and 113.5 to 114 -- a count that depends on the parity of a number nobody chose
    directly is a confusing thing to find in a data report.
    """
    return max(0, int(n_real * synthetic_to_real + 0.5))


def count_tokens(
    examples: list[dict[str, str]], encode: Callable[[str], list[int]]
) -> dict[str, int]:
    """Input/target token totals for a group of examples."""
    return {
        "examples": len(examples),
        "input_tokens": sum(len(encode(example["input"])) for example in examples),
        "target_tokens": sum(len(encode(example["target"])) for example in examples),
    }


def build_mix_report(
    by_source: dict[str, dict[str, int]],
    *,
    n_val: int,
    synthetic_to_real: float,
    n_abbrev_train: int,
    n_abbrev_held_out: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    max_target_tokens: int = 0,
    n_skipped_oversized: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Counts and token totals per source, plus the optimizer-step confound.

    No example text appears here. The step counts are the point of the `training` block: V2
    and V3 run the same number of EPOCHS over different-sized training sets, so V3 takes
    more optimizer steps. That is a confound with the mix itself, and it is reported here
    so a V3 win is never read as "synthetic data helped" when "more steps helped" fits the
    evidence equally well.
    """
    real = by_source[SOURCE_REAL]["examples"]
    synthetic = sum(
        by_source[source]["examples"]
        for source in (SOURCE_SYNTHETIC_ABBREV, SOURCE_SYNTHETIC_LAYOUT)
    )
    total = real + synthetic

    def _steps(n_examples: int) -> int:
        per_epoch = -(-n_examples // (batch_size * grad_accum))  # ceil
        return per_epoch * epochs

    return {
        "ratio": {
            "requested_synthetic_to_real": synthetic_to_real,
            "actual_synthetic_to_real": (synthetic / real) if real else 0.0,
        },
        "by_source": by_source,
        "totals": {
            "train_examples": total,
            "real_examples": real,
            "synthetic_examples": synthetic,
            "val_examples": n_val,
        },
        "abbreviation_corpus": {
            "trained_on": n_abbrev_train,
            "held_out": n_abbrev_held_out,
            "note": (
                "Positional split of documents_abbrev.jsonl. Documents beyond "
                "trained_on are never in the mix, so there is an abbreviation set the "
                "mixed model has not seen."
            ),
        },
        "oversized_targets": {
            "max_target_tokens": max_target_tokens,
            "skipped": dict(n_skipped_oversized or {}),
            "note": (
                "Synthetic documents whose linearized target exceeds train_t5's "
                "--max-target are dropped rather than truncated: a truncated target is a "
                "malformed label that teaches the model to stop mid-list. Raising "
                "--max-target for V3 instead would make it differ from V2 by a training "
                "setting as well as by the data. Dropping them skews the synthetic share "
                "toward shorter medication lists -- a real cost, recorded here."
            ),
        },
        "training": {
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "epochs": epochs,
            "v2_optimizer_steps": _steps(real),
            "v3_optimizer_steps": _steps(total),
            "confound": (
                "V2 and V3 run the same number of epochs over different-sized training "
                "sets, so V3 takes more optimizer steps. Any V3 improvement is "
                "confounded with the extra steps and must be reported as such."
            ),
        },
        "validation": (
            "val.jsonl is copied byte-for-byte from the real set, so V2 and V3 are scored "
            "on identical examples. Those labels are weak (see prepare_t5_data); copying "
            "keeps them comparably weak, not good."
        ),
        "provenance": (
            "Synthetic documents are template-generated, never real patient data. They "
            "train only this ablation and are never part of the frozen ADE/glaucoma "
            "evaluations (see docs/data_card.md)."
        ),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Build the mixed real+synthetic T5 training set.")
    parser.add_argument("--real-dir", type=Path, default=Path("data/t5"))
    parser.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("data/t5-mixed"))
    parser.add_argument(
        "--synthetic-to-real",
        type=float,
        default=DEFAULT_SYNTHETIC_TO_REAL,
        help="Synthetic examples per real example (default: 0.25, i.e. 1 synthetic : 4 real).",
    )
    parser.add_argument(
        "--n-abbrev-train",
        type=int,
        default=DEFAULT_N_ABBREV_TRAIN,
        help=(
            "How many documents_abbrev.jsonl documents may enter the mix. The rest stay "
            "held out for reporting."
        ),
    )
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument(
        "--max-target-tokens",
        type=int,
        default=DEFAULT_MAX_TARGET_TOKENS,
        help=(
            "Synthetic documents whose linearized target exceeds this are dropped rather "
            "than truncated (default: 256, matching train_t5.py's --max-target). Real "
            "examples are never filtered."
        ),
    )
    parser.add_argument("--report", type=Path, default=Path("reports/t5_mix_report.json"))
    # Mirror train_t5.py's defaults so the reported step counts describe the run that will
    # actually happen; they are reporting-only here and change no output file.
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=True)

    def truncate(text: str) -> str:
        ids = encode(text)
        if len(ids) <= args.max_input_tokens:
            return text
        return tokenizer.decode(ids[: args.max_input_tokens], skip_special_tokens=True)

    real_train = load_jsonl(args.real_dir / "train.jsonl")
    real_val = load_jsonl(args.real_dir / "val.jsonl")
    abbrev_documents = load_jsonl(args.synthetic_dir / "documents_abbrev.jsonl")
    layout_documents = load_jsonl(args.synthetic_dir / "documents_train.jsonl")

    def to_example(document: dict[str, Any]) -> dict[str, str]:
        return document_to_example(document, truncate)

    def fits(example: dict[str, str]) -> bool:
        return len(encode(example["target"])) <= args.max_target_tokens

    n_target = target_synthetic_count(len(real_train), args.synthetic_to_real)
    n_abbrev = abbreviation_budget(
        len(abbrev_documents), n_target=n_target, n_abbrev_train=args.n_abbrev_train
    )
    # The abbreviation share stays inside its positional cap even when documents are
    # dropped, so the held-out boundary is always abbrev_documents[n_abbrev_train:] --
    # filtering can shrink what is trained on, never move what is held out. The layout
    # corpus has no such boundary, so filtering there simply reads further down the list.
    abbrev_examples, abbrev_skipped = take_fitting_examples(
        abbrev_documents[:n_abbrev], n_abbrev, to_example, fits
    )
    layout_examples, layout_skipped = take_fitting_examples(
        layout_documents, n_target - len(abbrev_examples), to_example, fits
    )
    if abbrev_skipped or layout_skipped:
        logger.warning(
            "Dropped %d synthetic documents whose target exceeds --max-target-tokens %d "
            "(%d abbreviation, %d layout): a truncated target is a malformed label.",
            abbrev_skipped + layout_skipped,
            args.max_target_tokens,
            abbrev_skipped,
            layout_skipped,
        )

    mixed_train = real_train + abbrev_examples + layout_examples
    write_jsonl(args.out / "train.jsonl", mixed_train)
    write_jsonl(args.out / "val.jsonl", real_val)

    report = build_mix_report(
        {
            SOURCE_REAL: count_tokens(real_train, encode),
            SOURCE_SYNTHETIC_ABBREV: count_tokens(abbrev_examples, encode),
            SOURCE_SYNTHETIC_LAYOUT: count_tokens(layout_examples, encode),
        },
        n_val=len(real_val),
        synthetic_to_real=args.synthetic_to_real,
        n_abbrev_train=len(abbrev_examples),
        n_abbrev_held_out=len(abbrev_documents) - args.n_abbrev_train,
        max_target_tokens=args.max_target_tokens,
        n_skipped_oversized={"abbrev": abbrev_skipped, "layout": layout_skipped},
        batch_size=args.batch,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    logger.info(
        "Mixed %d real + %d synthetic (%d abbrev, %d layout) = %d train, %d val",
        len(real_train),
        len(abbrev_examples) + len(layout_examples),
        len(abbrev_examples),
        len(layout_examples),
        len(mixed_train),
        len(real_val),
    )
    logger.info(
        "Optimizer steps: V2 %d, V3 %d (same epochs, different example counts -- confound)",
        report["training"]["v2_optimizer_steps"],
        report["training"]["v3_optimizer_steps"],
    )
    logger.info("Wrote %s and %s", args.out, args.report)
    return report


if __name__ == "__main__":
    main()
