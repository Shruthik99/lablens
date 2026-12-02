"""Near-duplicate check between glaucoma eval sentences and the 450 Flan-T5 training notes
(data/t5/train.jsonl), reusing ade_shingle_check.py's word-shingle containment functions
unmodified -- they only need {"id", "text"}-shaped records.

Report-only: never excludes anything or modifies data/glaucoma/sentences_*.jsonl.

Unlike ade_shingle_check.format_report, this module's report never includes sentence or note
text -- only source_line, containment score, and counts.

Runnable as: python -m lablens.glaucoma_shingle_check [--view deduplicated|original]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from lablens import glaucoma_views
from lablens.ade_shingle_check import (
    SHINGLE_SIZE,
    find_shingle_near_duplicates,
    load_training_notes,
)

DEFAULT_DATA_DIR = Path("data/glaucoma")
DEFAULT_TRAIN_PATH = Path("data/t5/train.jsonl")


def to_shingle_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapts glaucoma's {"source_line", "text"} records to the {"id", "text"} shape
    ade_shingle_check.find_shingle_near_duplicates expects."""
    return [{"id": r["source_line"], "text": r["text"]} for r in records]


def format_report(matches: list[dict[str, Any]], n_sentences: int, n_notes: int) -> str:
    """Text-free report: source_line and containment score only -- never sentence/note text
    (ade_shingle_check.format_report prints both, so it is deliberately not reused here)."""
    lines = [
        (
            f"Checked {n_sentences} glaucoma sentences against {n_notes} Flan-T5 training "
            f"notes (word shingles, size={SHINGLE_SIZE})."
        ),
        f"Near-duplicates found: {len(matches)}",
    ]
    for match in matches:
        lines.append(
            f"  source_line {match['sentence_id']}: containment={match['containment']:.3f} "
            f"(training note index {match['note_index']})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--view", choices=["deduplicated", "original"], default="deduplicated")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    records, _exclusion_stats = glaucoma_views.load_scored_view(args.data_dir, args.view)
    shingle_records = to_shingle_records(records)
    training_notes = load_training_notes(args.train)

    matches = find_shingle_near_duplicates(shingle_records, training_notes)
    print(format_report(matches, len(shingle_records), len(training_notes)))


if __name__ == "__main__":
    main()
