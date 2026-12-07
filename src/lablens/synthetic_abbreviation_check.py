"""False-positive sanity check: does the rules extractor's curated clinical-abbreviation
table (extract_rules._ABBREVIATION_EXPANSIONS) fire on this repo's own discharge-style
synthetic text?

Compares extract_rules.extract() with include_abbreviations=False ("before") against the
default ("after") over data/synthetic/documents_train.jsonl -- 200 generated documents, not
real patient data, never used in the frozen ADE/glaucoma evaluations (see synthetic_data.py).
Every new match in the "after" run that came from an abbreviation entry (med.expanded_ingredient
is not None) is tallied by its surface form. Counts only: this never prints document or
sentence text, per the repo's rule against surfacing dataset text into a Claude Code session.

Runnable as: python -m lablens.synthetic_abbreviation_check [--data-dir data/synthetic]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from lablens import extract_rules

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data/synthetic")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def count_new_abbreviation_matches(records: list[dict[str, Any]]) -> tuple[Counter, int]:
    """Tally new abbreviation-sourced matches per surface form, and how many documents have
    at least one. Never returns or logs document/sentence text."""
    counts: Counter = Counter()
    n_documents_affected = 0

    for record in records:
        before = extract_rules.extract(record["text"], include_abbreviations=False)
        after = extract_rules.extract(record["text"], include_abbreviations=True)

        before_keys = {(med.drug, med.start, med.end) for med in before}
        new_abbrev_matches = [
            med
            for med in after
            if med.expanded_ingredient is not None
            and (med.drug, med.start, med.end) not in before_keys
        ]
        if new_abbrev_matches:
            n_documents_affected += 1
        for med in new_abbrev_matches:
            counts[med.drug] += 1

    return counts, n_documents_affected


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where synthetic_data.py wrote its output.",
    )
    parser.add_argument(
        "--data-file",
        default="documents_train.jsonl",
        help=(
            "Which corpus under --data-dir to check (default: documents_train.jsonl). "
            "Use documents_abbrev.jsonl for the corpus built to exercise abbreviated "
            "drug names specifically."
        ),
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    records = _load_jsonl(args.data_dir / args.data_file)
    extract_rules.warm_lexicon_cache()
    counts, n_documents_affected = count_new_abbreviation_matches(records)

    print(f"Synthetic documents checked ({args.data_file}): {len(records)}")
    print(f"Documents with a new abbreviation match: {n_documents_affected}")
    print(f"New abbreviation matches by surface form: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
