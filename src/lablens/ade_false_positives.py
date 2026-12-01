"""Print a fixed-seed random sample of predicted drugs not in ADE Corpus v2's gold
annotations, from the dev split, for manual review.

These are "false positives" only relative to ADE's own labels: ADE only annotates a drug
when it participates in a drug-ADE or drug-dosage relation, so some of these will be real,
unannotated drug mentions rather than extractor errors -- see ade_eval's precision lower
bound. Dev only; test stays report-only. Requires data/ade/sentences.jsonl and
data/ade/split.json (python -m lablens.ade_data first).

Runnable as: python -m lablens.ade_false_positives [--sample 25] [--seed 42]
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
from lablens.grounding import normalize

DEFAULT_DATA_DIR = Path("data/ade")


def collect_false_positives(records: list[dict[str, Any]], extract_fn: Any) -> list[dict[str, str]]:
    """Every predicted drug not in a sentence's gold set, paired with that sentence."""
    false_positives = []
    for record in records:
        gold = {normalize(d) for d in record["drugs"]}
        for med in extract_fn(record["text"]):
            if normalize(med.drug) not in gold:
                false_positives.append({"drug": med.drug, "text": record["text"]})
    return false_positives


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sample predicted drugs ADE Corpus v2 doesn't label, from the dev split."
    )
    parser.add_argument(
        "--sample", type=int, default=25, help="Number of false positives to print (default: 25)."
    )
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

    false_positives = collect_false_positives(dev_records, extract_fn)
    print(
        f"'False positives' found in dev split ({len(dev_records)} sentences): {len(false_positives)}"
    )
    print(
        "(ADE only labels drugs in an ADE/dosage relation -- some of these are real, "
        "unannotated drug mentions, not extractor errors.)"
    )

    sample_size = min(args.sample, len(false_positives))
    sample = random.Random(args.seed).sample(false_positives, sample_size)
    for i, fp in enumerate(sample, start=1):
        print(f"\n[{i}] {fp['drug']}")
        print(f"    {fp['text']!r}")


if __name__ == "__main__":
    main()
