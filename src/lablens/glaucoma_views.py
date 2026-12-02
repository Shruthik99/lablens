"""Shared record loading/filtering for the frozen glaucoma external evaluation.

Every eval/audit/shingle-check module loads glaucoma records through here, so the
dedup-primary / conflict-exclusion / no-label-sentences-kept policy exists in exactly one
place rather than being re-derived independently by each consumer.

Conflicting-duplicate groups (same text, differing label sets, per glaucoma_data.py) are
excluded from scoring in BOTH the "deduplicated" and "original" views -- never merged, never
deleted from the underlying .jsonl files, just filtered out of the record set a consumer
scores. Because glaucoma_data.py never collapses a conflicting-duplicate group in either
view, re-deriving groups via group_by_text/classify_duplicate_group over whichever view is in
play finds the same conflicting source lines either way.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from lablens.glaucoma_data import classify_duplicate_group, group_by_text

VIEW_FILENAMES: dict[str, str] = {
    "deduplicated": "sentences_deduplicated.jsonl",
    "original": "sentences_original.jsonl",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def exclude_conflicting_groups(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop every record belonging to a conflicting-duplicate group (same text, differing
    label sets) from `records`. Counts and excluded line numbers only -- never text."""
    duplicate_groups = group_by_text(records)
    conflicting_source_lines: set[int] = set()
    conflicting_groups = 0
    for text_group in duplicate_groups.values():
        if classify_duplicate_group(text_group) == "conflicting_duplicate":
            conflicting_groups += 1
            conflicting_source_lines.update(r["source_line"] for r in text_group)

    kept = [r for r in records if r["source_line"] not in conflicting_source_lines]
    stats = {
        "conflicting_groups_excluded": conflicting_groups,
        "original_records_excluded": len(conflicting_source_lines),
        "excluded_source_lines": sorted(conflicting_source_lines),
    }
    return kept, stats


def duplicate_group_key(record: dict[str, Any], view: str) -> str:
    """The bootstrap resampling unit for policy 9's duplicate-aware CIs. In the deduplicated
    view, exact-duplicate groups already collapsed to one representative row, so each row is
    its own group (keyed by its own source_line). In the original view, every record sharing
    identical text (after conflict exclusion, so only exact-duplicate texts remain grouped)
    is one group, keyed by a hash of the text so raw text need not be carried downstream."""
    if view == "deduplicated":
        return str(record["source_line"])
    return hashlib.sha256(record["text"].encode("utf-8")).hexdigest()[:12]


def load_scored_view(data_dir: Path, view: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one view's records, excluding conflicting-duplicate groups (policies 1-2).
    No-label sentences are kept (policy 3) -- nothing here filters on label presence."""
    path = Path(data_dir) / VIEW_FILENAMES[view]
    records = load_jsonl(path)
    kept, stats = exclude_conflicting_groups(records)
    for record in kept:
        record["_dup_group_key"] = duplicate_group_key(record, view)
    return kept, stats


def no_ophthalmic_annotations(record: dict[str, Any]) -> bool:
    return len(record["labels"]) == 0
