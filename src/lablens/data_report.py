"""Summarize generated T5 and ADE data for human review (PR diffs, data-drift sanity
checks). Depends on reports/validation_report.json and
reports/data_quality/data_quality_report.json purely to force the DVC `validate` and
`data_quality` stages to run first; this stage does not re-check content itself.

Runnable as: python -m lablens.data_report [--t5-dir data/t5] [--ade-dir data/ade]
    [--ade-revision <sha>] [--notes-revision <sha>] [--out reports/data_report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lablens.ade_data import ADE_REVISION, NOTES_REVISION
from lablens.glaucoma_data import GLAUCOMA_REPO, GLAUCOMA_REVISION
from lablens.t5_format import parse_medications


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def compute_t5_stats(train_path: Path, val_path: Path) -> dict[str, Any]:
    """Parse every target in both files (skip any that fail to parse -- validate already
    reports those as violations) and summarize example/medication counts and field
    coverage."""
    examples = load_jsonl(train_path) + load_jsonl(val_path)

    medications = []
    for example in examples:
        parsed = parse_medications(example.get("target", ""))
        if parsed:
            medications.extend(parsed)

    total = len(medications)
    return {
        "total_examples": len(examples),
        "total_unique_medications": total,
        "share_with_strength": _share(medications, "strength"),
        "share_with_route": _share(medications, "route"),
        "share_with_frequency": _share(medications, "frequency"),
    }


def _share(medications: list[dict[str, Any]], field: str) -> float:
    if not medications:
        return 0.0
    return sum(1 for med in medications if med.get(field) is not None) / len(medications)


def compute_ade_split_sizes(split_path: Path) -> dict[str, int]:
    with open(split_path, encoding="utf-8") as f:
        data = json.load(f)
    return {"dev_size": len(data["dev_ids"]), "test_size": len(data["test_ids"])}


def compute_glaucoma_stats(original_path: Path, deduplicated_path: Path) -> dict[str, Any]:
    """Counts-only summary of the already-validated glaucoma sentence files (assumes
    `validate` already ran; skips anything unparseable silently -- validate already
    reports those as violations). No sentence or note text appears in the output. The
    richer ingest-time detail (rejection reasons, hash verification, note-matching
    coverage, label mapping) lives in reports/glaucoma_quality_report.json, produced
    directly by glaucoma_data.py -- not duplicated here."""
    original = load_jsonl(original_path)
    deduplicated = load_jsonl(deduplicated_path)

    label_counts: dict[str, int] = {}
    with_labels = 0
    total_labels = 0
    for record in original:
        labels = record.get("labels", [])
        if labels:
            with_labels += 1
        total_labels += len(labels)
        for _start, _end, name in labels:
            label_counts[name] = label_counts.get(name, 0) + 1

    return {
        "total_sentences": len(original),
        "sentences_with_medications": with_labels,
        "sentences_without_medications": len(original) - with_labels,
        "label_counts": dict(sorted(label_counts.items())),
        "label_names_found": sorted(label_counts),
        "avg_labels_per_sentence": (total_labels / len(original)) if original else 0.0,
        "deduplicated_total": len(deduplicated),
        "duplicate_groups_collapsed": sum(1 for r in deduplicated if "duplicate_of_lines" in r),
        "conflicting_groups": sum(1 for r in deduplicated if r.get("conflict_variant_index") == 0),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize generated ADE and T5 data.")
    parser.add_argument("--t5-dir", type=Path, default=Path("data/t5"))
    parser.add_argument("--ade-dir", type=Path, default=Path("data/ade"))
    parser.add_argument("--glaucoma-dir", type=Path, default=Path("data/glaucoma"))
    parser.add_argument("--ade-revision", default=ADE_REVISION)
    parser.add_argument("--notes-revision", default=NOTES_REVISION)
    parser.add_argument("--glaucoma-repo", default=GLAUCOMA_REPO)
    parser.add_argument("--glaucoma-revision", default=GLAUCOMA_REVISION)
    parser.add_argument("--out", type=Path, default=Path("reports/data_report.json"))
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    report = {
        "t5": compute_t5_stats(args.t5_dir / "train.jsonl", args.t5_dir / "val.jsonl"),
        "ade_split": compute_ade_split_sizes(args.ade_dir / "split.json"),
        "glaucoma": compute_glaucoma_stats(
            args.glaucoma_dir / "sentences_original.jsonl",
            args.glaucoma_dir / "sentences_deduplicated.jsonl",
        ),
        "hf_revisions": {
            "ade_corpus_v2": args.ade_revision,
            "augmented_clinical_notes": args.notes_revision,
        },
        "glaucoma_source": {
            "repo": args.glaucoma_repo,
            "revision": args.glaucoma_revision,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
