"""Print a fixed-seed random sample of predicted dose values on ADE Corpus v2's dev split
that match no gold drug-dosage pair, with sentence context, for manual review.

Complements ade_dose_eval.py's outcome breakdown: this surfaces predicted
strength/dosage/frequency/duration values that don't correspond to anything ADE annotated
for that sentence -- either because the sentence has no dosage annotation at all, or
because the value just isn't one of the gold doses (strict match, same rule as
ade_dose_eval.py). Dev only; test stays report-only. Requires data/ade/sentences.jsonl and
data/ade/split.json (python -m lablens.ade_data first).

Runnable as: python -m lablens.ade_dose_false_positives [--sample 25] [--seed 42]
"""

from __future__ import annotations

import argparse
import random
import sys
from functools import partial
from pathlib import Path
from typing import Any

from lablens import extract_rules
from lablens.ade_data import load_sentences, load_split
from lablens.ade_dose_eval import _ALL_DOSE_FIELDS, _exact_dose_match

DEFAULT_DATA_DIR = Path("data/ade")


def collect_unmatched_doses(records: list[dict[str, Any]], extract_fn: Any) -> list[dict[str, str]]:
    """Every predicted dose-bearing field value that matches no gold drug-dosage pair for
    its sentence (strict number+unit match), paired with the predicting drug and field."""
    unmatched = []
    for record in records:
        gold_doses = [d["dosage"] for d in record["dosages"]]
        for med in extract_fn(record["text"]):
            for field in _ALL_DOSE_FIELDS:
                value = getattr(med, field)
                if value is None:
                    continue
                if any(_exact_dose_match(gold, value) for gold in gold_doses):
                    continue
                unmatched.append(
                    {"drug": med.drug, "field": field, "value": value, "text": record["text"]}
                )
    return unmatched


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sample predicted doses ADE Corpus v2's gold pairs don't account for, "
        "from the dev split."
    )
    parser.add_argument("--sample", type=int, default=25, help="Number to print (default: 25).")
    parser.add_argument("--seed", type=int, default=42, help="Sample seed (default: 42).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where ade_data.py wrote its output.",
    )
    parser.add_argument(
        "--lexicon-mode",
        choices=list(extract_rules.LEXICON_MODES),
        default=extract_rules.DEFAULT_LEXICON_MODE,
        help=f"Lexicon mode to evaluate (default: {extract_rules.DEFAULT_LEXICON_MODE}).",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    all_records = load_sentences(args.data_dir / "sentences.jsonl")
    split_data = load_split(args.data_dir / "split.json")
    dev_ids = set(split_data["dev_ids"])
    dev_records = [r for r in all_records if r["id"] in dev_ids]

    extract_rules.warm_lexicon_cache(args.lexicon_mode)
    extract_fn = partial(extract_rules.extract, mode=args.lexicon_mode)

    unmatched = collect_unmatched_doses(dev_records, extract_fn)
    print(
        f"Predicted doses matching no gold pair, in dev split ({len(dev_records)} "
        f"sentences): {len(unmatched)}"
    )
    print(
        "(Most dev sentences carry no dosage annotation at all, so this includes doses "
        "that are simply outside ADE's gold coverage, not necessarily wrong.)"
    )

    sample_size = min(args.sample, len(unmatched))
    sample = random.Random(args.seed).sample(unmatched, sample_size)
    for i, item in enumerate(sample, start=1):
        print(f"\n[{i}] {item['drug']} -- {item['field']}={item['value']!r}")
        print(f"    {item['text']!r}")


if __name__ == "__main__":
    main()
