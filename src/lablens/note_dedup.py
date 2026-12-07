"""Content-based deduplication of the clinical-note pool.

The note pool (AGBonnet/augmented-clinical-notes) carries notes whose text is identical
once whitespace and letter case are set aside. Left alone, a note repeated N times gets N
chances to be sampled, so the training set over-represents it and the representation
report's denominators describe a pool that isn't the one being drawn from.

Normalization is deliberately minimal: casefold and collapse whitespace, nothing else
(`lablens.grounding.normalize`, reused so this module and the extractors agree on what
"the same text" means). Punctuation is NOT stripped -- "2.5 mg" and "25 mg" differ by a
period alone, and a normalization that dropped it would merge two notes that prescribe
different doses. See tests/test_note_dedup.py.

Representative choice is seed-independent by construction. `resolve_duplicate_ids` walks
the dataset in its original, unshuffled load order and keeps the FIRST row position of
each duplicate group, returning the dataset `idx` ids of the rest -- the losers. Callers
then filter with `row["idx"] in <those ids>` no matter what order they later iterate in.
This mirrors lablens.splits.resolve_held_out_ids exactly, and for the same reason: the
two consumers disagree about iteration order (bias_demographics.scan_pool reads the pool
unshuffled, prepare_t5_data reads it after .shuffle(seed)), so a "first one wins"
rule applied during iteration would pick a different representative in each, and the
sampled pool would stop matching the described pool.

Nothing here returns, logs or stores note text -- only ids, counts and hashes.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from lablens.grounding import normalize

# The column that actually becomes training input (prepare_t5_data._iter_examples and
# ade_data._training_sentences both read `note`, not `full_note`), so it is the one whose
# duplication would bias training.
NOTE_COLUMN = "note"


def content_key(text: str) -> str:
    """Stable hash of a note's normalized text.

    A literal two-character "\\n" is treated as whitespace before hashing, matching what
    prepare_t5_data._fix_literal_newlines does for extraction: two notes that differ only
    in how their line breaks are encoded are the same note, and must hash alike.
    """
    return hashlib.sha256(normalize(text.replace("\\n", " ")).encode("utf-8")).hexdigest()


@dataclass
class DedupStats:
    """What deduplication saw and dropped. Integers only -- never note text."""

    total_notes: int = 0
    unique_notes: int = 0
    duplicates_dropped: int = 0
    # group size -> how many groups had that size. Size 1 included, so the histogram
    # accounts for every note rather than only the repeated ones.
    group_size_counts: Counter = field(default_factory=Counter)

    @property
    def largest_group(self) -> int:
        return max(self.group_size_counts, default=0)

    def as_report(self) -> dict[str, Any]:
        """Report block for bias_demographics.build_validation_report. Counts only."""
        return {
            "normalization": "casefold and collapse whitespace only; punctuation preserved",
            "representative": "first row position in the dataset's original, unshuffled load order",
            "note_column": NOTE_COLUMN,
            "before": self.total_notes,
            "after": self.unique_notes,
            "duplicates_dropped": self.duplicates_dropped,
            "largest_group": self.largest_group,
            "group_size_counts": {
                str(size): count for size, count in sorted(self.group_size_counts.items())
            },
        }


def resolve_duplicate_ids(
    dataset: Any,
    *,
    note_column: str = NOTE_COLUMN,
    stats: DedupStats | None = None,
) -> frozenset[str]:
    """Return the dataset `idx` ids of every note that is a duplicate of an earlier one.

    Call this on `dataset` immediately after `load_dataset(...)` and before any
    `.shuffle()` -- see the module docstring for why the representative must be chosen in
    unshuffled order. The returned ids are the ones to DROP; the representative of each
    group is never in the set.
    """
    first_seen: dict[str, str] = {}
    group_sizes: Counter = Counter()
    duplicates: set[str] = set()

    for row in dataset:
        key = content_key(row[note_column])
        group_sizes[key] += 1
        if key in first_seen:
            duplicates.add(row["idx"])
        else:
            first_seen[key] = row["idx"]

    if stats is not None:
        stats.total_notes = sum(group_sizes.values())
        stats.unique_notes = len(group_sizes)
        stats.duplicates_dropped = len(duplicates)
        stats.group_size_counts = Counter(group_sizes.values())

    return frozenset(duplicates)
