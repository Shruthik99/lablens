"""Validate generated ADE and T5 training data before downstream use.

Collects every violation across train.jsonl, val.jsonl, sentences.jsonl, and split.json
(doesn't stop at the first), writes them to a JSON report, and exits non-zero if any were
found -- so this fails its DVC stage on bad data rather than silently letting a corrupted
artifact flow downstream.

Runnable as: python -m lablens.validate_data [--t5-dir data/t5] [--ade-dir data/ade]
    [--glaucoma-dir data/glaucoma] [--synthetic-dir data/synthetic]
    [--out reports/validation_report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lablens.t5_format import parse_medications

REQUIRED_ADE_SENTENCE_FIELDS = ("id", "text", "drugs", "dosages")
REQUIRED_GLAUCOMA_FIELDS = ("source_line", "text", "labels")
REQUIRED_SYNTHETIC_DOCUMENT_FIELDS = ("doc_id", "family", "split", "text", "medications")
REQUIRED_SYNTHETIC_MEDICATION_FIELDS = ("drug", "evidence", "start", "end", "spans", "line_span")
REQUIRED_SYNTHETIC_NON_PRESCRIPTION_FIELDS = ("text", "start", "end", "kind")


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


def _validate_synthetic_medication(
    path: Path, line_no: int, text: str, medication: Any
) -> list[str]:
    """Structural re-check of one synthetic medication, on disk: required fields
    present, every span in-bounds and matching the text it claims to label (the
    "drug" span must equal medication["start"]/["end"], exactly as
    tests/test_synthetic_data.py already asserts at generation time -- this is the
    defense-in-depth check against a corrupted or hand-edited artifact, the same role
    validate_glaucoma_sentences plays for glaucoma labels)."""
    violations = []
    prefix = f"{path}:{line_no}"

    for field in REQUIRED_SYNTHETIC_MEDICATION_FIELDS:
        if field not in medication:
            violations.append(f"{prefix}: medication missing field '{field}'")
    if violations:
        return violations

    drug = medication.get("drug")
    if not isinstance(drug, str) or not drug:
        violations.append(f"{prefix}: medication has missing or empty 'drug'")

    start, end = medication.get("start"), medication.get("end")
    if (
        not isinstance(start, int)
        or not isinstance(end, int)
        or not (0 <= start < end <= len(text))
    ):
        violations.append(f"{prefix}: medication has out-of-bounds span [{start}, {end})")
    elif isinstance(drug, str) and text[start:end] != drug:
        violations.append(f"{prefix}: medication 'drug' span does not match the text")

    line_span = medication.get("line_span")
    if (
        not isinstance(line_span, list)
        or len(line_span) != 2
        or not all(isinstance(v, int) for v in line_span)
        or not (0 <= line_span[0] < line_span[1] <= len(text))
    ):
        violations.append(f"{prefix}: medication has out-of-bounds line_span {line_span!r}")
    elif text[line_span[0] : line_span[1]] != medication.get("evidence"):
        violations.append(f"{prefix}: medication 'evidence' does not match line_span")

    spans = medication.get("spans")
    if not isinstance(spans, dict) or "drug" not in spans:
        violations.append(f"{prefix}: medication 'spans' missing or missing 'drug' entry")
    else:
        for field, span in spans.items():
            if (
                not isinstance(span, list)
                or len(span) != 2
                or not all(isinstance(v, int) for v in span)
                or not (0 <= span[0] < span[1] <= len(text))
            ):
                violations.append(f"{prefix}: medication spans['{field}'] is out-of-bounds")
                continue
            value = drug if field == "drug" else medication.get(field)
            if isinstance(value, str) and text[span[0] : span[1]] != value:
                violations.append(f"{prefix}: medication spans['{field}'] does not match its value")

    return violations


def _validate_synthetic_non_prescription(
    path: Path, line_no: int, text: str, entry: Any
) -> list[str]:
    violations = []
    prefix = f"{path}:{line_no}"

    if not isinstance(entry, dict):
        return [f"{prefix}: non_prescriptions entry is not an object"]
    for field in REQUIRED_SYNTHETIC_NON_PRESCRIPTION_FIELDS:
        if field not in entry:
            violations.append(f"{prefix}: non_prescriptions entry missing field '{field}'")
    if violations:
        return violations

    start, end, value = entry.get("start"), entry.get("end"), entry.get("text")
    if (
        not isinstance(start, int)
        or not isinstance(end, int)
        or not (0 <= start < end <= len(text))
    ):
        violations.append(f"{prefix}: non_prescriptions entry has out-of-bounds span")
    elif isinstance(value, str) and text[start:end] != value:
        violations.append(f"{prefix}: non_prescriptions entry text does not match its span")

    return violations


def validate_synthetic_documents(path: Path) -> list[str]:
    """Every non-blank line must be a JSON object with the required document fields,
    non-empty 'text', and every medication/non_prescription span in-bounds and
    matching the text it claims to label. Returns a list of human-readable violation
    strings; empty list = pass."""
    if not path.exists():
        return [f"{path}: file does not exist"]

    violations: list[str] = []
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

            for field in REQUIRED_SYNTHETIC_DOCUMENT_FIELDS:
                if field not in record:
                    violations.append(f"{path}:{line_no}: missing field '{field}'")

            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                violations.append(f"{path}:{line_no}: missing or empty 'text'")
                continue

            if "family" in record and not record["family"]:
                violations.append(f"{path}:{line_no}: missing or empty 'family'")
            if "split" in record and not record["split"]:
                violations.append(f"{path}:{line_no}: missing or empty 'split'")

            medications = record.get("medications")
            if not isinstance(medications, list):
                violations.append(f"{path}:{line_no}: 'medications' is not a list")
            else:
                for medication in medications:
                    if not isinstance(medication, dict):
                        violations.append(f"{path}:{line_no}: medication entry is not an object")
                        continue
                    violations += _validate_synthetic_medication(path, line_no, text, medication)

            for entry in record.get("non_prescriptions") or []:
                violations += _validate_synthetic_non_prescription(path, line_no, text, entry)

    return violations


def validate_synthetic_manifest(path: Path) -> list[str]:
    """manifest.json must exist, be valid JSON, and carry the 'seed' and 'counts' keys
    every downstream consumer relies on. Returns a list of human-readable violation
    strings; empty list = pass."""
    if not path.exists():
        return [f"{path}: file does not exist"]

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        return [f"{path}: invalid JSON ({exc})"]

    violations = []
    for field in ("seed", "counts", "families"):
        if field not in data:
            violations.append(f"{path}: missing '{field}'")
    return violations


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate generated ADE and T5 data.")
    parser.add_argument("--t5-dir", type=Path, default=Path("data/t5"))
    parser.add_argument("--ade-dir", type=Path, default=Path("data/ade"))
    parser.add_argument("--glaucoma-dir", type=Path, default=Path("data/glaucoma"))
    parser.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("reports/validation_report.json"))
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    violations: list[str] = []
    violations += validate_t5_file(args.t5_dir / "train.jsonl")
    violations += validate_t5_file(args.t5_dir / "val.jsonl")
    violations += validate_ade_sentences(args.ade_dir / "sentences.jsonl")
    violations += validate_ade_split(args.ade_dir / "split.json")
    violations += validate_glaucoma_sentences(args.glaucoma_dir / "sentences_original.jsonl")
    violations += validate_glaucoma_sentences(args.glaucoma_dir / "sentences_deduplicated.jsonl")
    violations += validate_synthetic_documents(args.synthetic_dir / "documents_train.jsonl")
    violations += validate_synthetic_documents(args.synthetic_dir / "documents_test.jsonl")
    violations += validate_synthetic_documents(args.synthetic_dir / "invariance.jsonl")
    violations += validate_synthetic_manifest(args.synthetic_dir / "manifest.json")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ok": not violations, "violations": violations}, f, indent=2)

    print(
        f"Checked {args.t5_dir}, {args.ade_dir}, {args.glaucoma_dir}, and "
        f"{args.synthetic_dir}: {len(violations)} violation(s)"
    )
    for violation in violations:
        print(f"  {violation}")
    print(f"Wrote {args.out}")

    if violations:
        sys.exit(1)


if __name__ == "__main__":
    main()
