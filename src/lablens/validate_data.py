"""Validate generated ADE and T5 training data before downstream use.

Collects every violation across train.jsonl, val.jsonl, sentences.jsonl, and split.json
(doesn't stop at the first), writes them to a JSON report, and exits non-zero if any were
found -- so this fails its DVC stage on bad data rather than silently letting a corrupted
artifact flow downstream.

Runnable as: python -m lablens.validate_data [--t5-dir data/t5] [--ade-dir data/ade]
    [--out reports/validation_report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lablens.t5_format import parse_medications

REQUIRED_ADE_SENTENCE_FIELDS = ("id", "text", "drugs", "dosages")
REQUIRED_GLAUCOMA_FIELDS = ("source_line", "text", "labels")


def validate_t5_file(path: Path) -> list[str]:
    """Every non-blank line must be valid JSON with non-empty string 'input'/'target',
    and 'target' must parse via t5_format.parse_medications. Returns a list of
    human-readable violation strings; empty list = pass."""
    if not path.exists():
        return [f"{path}: file does not exist"]

    violations = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                violations.append(f"{path}:{line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(record, dict):
                violations.append(f"{path}:{line_no}: not a JSON object")
                continue

            for field in ("input", "target"):
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    violations.append(f"{path}:{line_no}: missing or empty '{field}'")

            target = record.get("target")
            if isinstance(target, str) and target.strip() and parse_medications(target) is None:
                violations.append(f"{path}:{line_no}: 'target' does not parse: {target!r}")

    return violations


def validate_ade_sentences(path: Path) -> list[str]:
    """Every record must have the required fields, with non-empty 'text'. Returns a list
    of human-readable violation strings; empty list = pass."""
    if not path.exists():
        return [f"{path}: file does not exist"]

    violations = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                violations.append(f"{path}:{line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(record, dict):
                violations.append(f"{path}:{line_no}: not a JSON object")
                continue

            for field in REQUIRED_ADE_SENTENCE_FIELDS:
                if field not in record:
                    violations.append(f"{path}:{line_no}: missing field '{field}'")

            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                violations.append(f"{path}:{line_no}: missing or empty 'text'")

    return violations


def validate_ade_split(path: Path) -> list[str]:
    """split.json's 'dev_ids' and 'test_ids' must both be present and disjoint. Returns a
    list of human-readable violation strings; empty list = pass."""
    if not path.exists():
        return [f"{path}: file does not exist"]

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        return [f"{path}: invalid JSON ({exc})"]

    violations = []
    dev_ids = data.get("dev_ids")
    test_ids = data.get("test_ids")

    if dev_ids is None:
        violations.append(f"{path}: missing 'dev_ids'")
    if test_ids is None:
        violations.append(f"{path}: missing 'test_ids'")

    if dev_ids is not None and test_ids is not None:
        overlap = set(dev_ids) & set(test_ids)
        if overlap:
            violations.append(f"{path}: dev_ids and test_ids overlap: {sorted(overlap)}")

    return violations


def validate_glaucoma_sentences(path: Path) -> list[str]:
    """Every record must have the required fields, non-empty 'text', and 'labels' must be
    a list of [start, end, name] triples with in-bounds integer offsets and a non-empty
    string name. This only guards against a corrupted or hand-edited output file reaching
    downstream code -- it does not re-derive the duplicate/conflict/label-mapping
    conclusions glaucoma_data.py already made at ingest time. Returns a list of
    human-readable violation strings; empty list = pass."""
    if not path.exists():
        return [f"{path}: file does not exist"]

    violations = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                violations.append(f"{path}:{line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(record, dict):
                violations.append(f"{path}:{line_no}: not a JSON object")
                continue

            for field in REQUIRED_GLAUCOMA_FIELDS:
                if field not in record:
                    violations.append(f"{path}:{line_no}: missing field '{field}'")

            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                violations.append(f"{path}:{line_no}: missing or empty 'text'")
                continue

            labels = record.get("labels")
            if "labels" not in record:
                continue
            if not isinstance(labels, list):
                violations.append(f"{path}:{line_no}: 'labels' is not a list")
                continue

            for label in labels:
                if (
                    not isinstance(label, list)
                    or len(label) != 3
                    or not isinstance(label[0], int)
                    or not isinstance(label[1], int)
                    or not isinstance(label[2], str)
                    or not label[2]
                ):
                    violations.append(f"{path}:{line_no}: malformed label entry {label!r}")
                    continue
                start, end, _name = label
                if not (0 <= start < end <= len(text)):
                    violations.append(f"{path}:{line_no}: out-of-bounds label span {label!r}")

    return violations


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate generated ADE and T5 data.")
    parser.add_argument("--t5-dir", type=Path, default=Path("data/t5"))
    parser.add_argument("--ade-dir", type=Path, default=Path("data/ade"))
    parser.add_argument("--glaucoma-dir", type=Path, default=Path("data/glaucoma"))
    parser.add_argument("--out", type=Path, default=Path("reports/validation_report.json"))
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    violations: list[str] = []
    violations += validate_t5_file(args.t5_dir / "train.jsonl")
    violations += validate_t5_file(args.t5_dir / "val.jsonl")
    violations += validate_ade_sentences(args.ade_dir / "sentences.jsonl")
    violations += validate_ade_split(args.ade_dir / "split.json")
    violations += validate_glaucoma_sentences(args.glaucoma_dir / "sentences_original.jsonl")
    violations += validate_glaucoma_sentences(args.glaucoma_dir / "sentences_deduplicated.jsonl")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ok": not violations, "violations": violations}, f, indent=2)

    print(
        f"Checked {args.t5_dir}, {args.ade_dir}, and {args.glaucoma_dir}: "
        f"{len(violations)} violation(s)"
    )
    for violation in violations:
        print(f"  {violation}")
    print(f"Wrote {args.out}")

    if violations:
        sys.exit(1)


if __name__ == "__main__":
    main()
