"""Download and validate the Glaucoma_Med_Dataset medication annotations for frozen,
test-only external evaluation (Phase 1: ingestion only; Phase 2 evaluation is a
separate, later change).

Chen et al., "Glaucoma_Med_Dataset" (jche253/Glaucoma_Med_Dataset), BSD 3-Clause,
Data Descriptor, Transl Vis Sci Technol. 2022;11(11):20. See DATA_LICENSES.md --
local evaluation only, never redistributed.

The upstream release has no reliable per-sentence note identifier: the combined
annotations file carries no note-linking field, and matching sentence text against the
released per-note files only succeeds for a fraction of sentences (the two files come
from different extraction passes). So this module never assigns or groups records by
note; it only reports a best-effort, descriptive note-matching coverage percentage.
There is no dev/test split -- the whole accepted set is a frozen, test-only eval set.

Privacy: only the public Glaucoma_Med_Dataset repo is fetched. No document text is ever
sent anywhere else, and this module never prints or logs any sentence or note text --
only counts, label names, and hashes.

Runnable as: python -m lablens.glaucoma_data [--out data/glaucoma]
    [--repo jche253/Glaucoma_Med_Dataset] [--revision <sha>]
    [--expected-blob-sha1 <sha1>] [--note-match-min-chars 15]
    [--quality-report reports/glaucoma_quality_report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GLAUCOMA_REPO = "jche253/Glaucoma_Med_Dataset"
# Pinned upstream commit SHA (2022-10-22, the repo's most recent commit at the time this
# was verified) so an upstream update can't silently change pipeline output between
# runs; override via --revision (or params.yaml) to deliberately bump it.
GLAUCOMA_REVISION = "15e67ea86ed0678425ec0948032f3fe9f77f30db"
# Git blob SHA-1 of Annotations/Combined_annotations.jsonl at GLAUCOMA_REVISION,
# verified independently -- guards against a corrupted download or an unnoticed
# upstream content change under an unchanged-looking commit reference.
EXPECTED_ANNOTATIONS_BLOB_SHA1 = "b25b418be604145bdb6833fece0c9eb28f0eee08"

ZIPBALL_URL_TEMPLATE = "https://codeload.github.com/{repo}/zip/{revision}"
ANNOTATIONS_SUFFIX = "Annotations/Combined_annotations.jsonl"
NOTES_DIR_SUFFIX = "Deidentified_Notes/"

DEFAULT_NOTE_MATCH_MIN_CHARS = 15
DEFAULT_TIMEOUT = 120.0
DEFAULT_RETRIES = 3

# Confirmed real label vocabulary (9 names) and the Lab Lens Medication field each maps
# to (src/lablens/schema.py), or None for "no corresponding field."
LABEL_FIELD_MAP: dict[str, str | None] = {
    "DRUG": "drug",
    "STRENGTH": "strength",
    "DOSAGE": "dosage",
    "ROUTE": "route",
    "FREQUENCY": "frequency",
    "DURATION": "duration",
    "DRUG USE": None,
    "ADHERENCE": None,
    "DRUG STOP": None,
}
CORRUPTED_LABEL_NAME = "***"


class GlaucomaDataError(RuntimeError):
    """Raised when the download is corrupted, the pinned hash doesn't match, or the
    source archive doesn't have the expected members."""


@dataclass
class ProcessingResult:
    """Everything learned while parsing Combined_annotations.jsonl, split into the
    buckets the quality report needs. Never holds anything but structural facts about
    rejected/dropped entries -- reasons, line numbers, label names -- never the
    sentence/note text that caused a rejection."""

    valid_records: list[dict[str, Any]] = field(default_factory=list)
    rejected_records: list[dict[str, Any]] = field(default_factory=list)
    dropped_labels: list[dict[str, Any]] = field(default_factory=list)
    total_non_blank_lines: int = 0
    parsed_without_repair: int = 0
    repaired_asterisk_id: int = 0


def git_blob_sha1(content: bytes) -> str:
    """Git's blob object hash: sha1("blob {len}\\0" + content). Lets a downloaded file be
    verified against the same hash `git`/GitHub already report for it, with no GitHub API
    call needed at run time."""
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content).hexdigest()


def verify_blob_sha1(content: bytes, expected: str) -> None:
    actual = git_blob_sha1(content)
    if actual != expected:
        raise GlaucomaDataError(
            f"annotations file hash mismatch: expected {expected}, got {actual} "
            "(corrupted download, or upstream content changed under an unchanged revision)"
        )


def download_repo_zip(repo: str, revision: str, *, timeout: float, retries: int) -> bytes:
    """GET a repo's zipball at a pinned commit, retrying with linear backoff on network
    errors. No `git` binary required."""
    url = ZIPBALL_URL_TEMPLATE.format(repo=repo, revision=revision)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"Accept": "application/zip"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    raise GlaucomaDataError(f"could not download {url} after {retries + 1} attempts: {last_error}")


def extract_member_bytes(zip_bytes: bytes, suffix: str) -> bytes:
    """Read the single zip member whose path ends with `suffix`. GitHub zipballs wrap
    their contents in an unpredictable "<repo>-<short-sha>/" prefix, so members are
    located by suffix rather than a hardcoded full path."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        matches = [name for name in archive.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise GlaucomaDataError(
                f"expected exactly one zip member ending with {suffix!r}, found {len(matches)}"
            )
        return archive.read(matches[0])


def extract_dir_texts(zip_bytes: bytes, dir_suffix: str) -> list[str]:
    """Decode the text content of every file under a directory (matched by path suffix,
    for the same reason as extract_member_bytes). Used only transiently to compute
    note-matching coverage -- never written to disk."""
    marker = dir_suffix if dir_suffix.startswith("/") else "/" + dir_suffix
    texts = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            if marker in "/" + info.filename:
                texts.append(archive.read(info.filename).decode("utf-8", errors="replace"))
    return texts


def repair_asterisk_id(line: str) -> str:
    """The only repair this module attempts: some upstream lines have their JSON "id"
    field's value itself redacted to a run of asterisks (an over-aggressive
    PHI-redaction artifact), which breaks strict JSON parsing. Replace it with `null` --
    the id isn't used downstream anyway (source_line is the stable identifier here)."""
    return re.sub(r'"id":\s*\*+\s*,', '"id": null,', line)


def parse_line(line: str) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Parse one JSONL line, applying `repair_asterisk_id` only as a fallback. Returns
    (record, was_repaired, rejection_reason); record is None iff rejection_reason is
    set. No broader try/except-and-skip is ever applied."""
    try:
        return json.loads(line), False, None
    except json.JSONDecodeError:
        pass

    repaired = repair_asterisk_id(line)
    was_repaired = repaired != line
    if was_repaired:
        try:
            return json.loads(repaired), True, None
        except json.JSONDecodeError:
            pass
    return None, was_repaired, "unparseable JSON"


def validate_record_schema(record: Any) -> str | None:
    """Structural check on a parsed record. Returns a rejection reason, or None if OK."""
    if not isinstance(record, dict):
        return "not a JSON object"
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        return "missing or empty 'text'"
    if "labels" not in record:
        return "missing 'labels'"
    if not isinstance(record["labels"], list):
        return "'labels' is not a list"
    return None


def validate_label(label: Any, text_len: int) -> tuple[list[Any] | None, dict[str, Any] | None]:
    """Validate one raw [start, end, name] label triple. Returns (cleaned_label, None) if
    valid, or (None, drop_report) if not -- never the record's text, and the label name
    only when it's a real (non-redacted) string."""

    def _drop(
        reason: str, start: Any = None, end: Any = None, name: Any = None
    ) -> tuple[None, dict]:
        return None, {
            "reason": reason,
            "start": start if isinstance(start, int) else None,
            "end": end if isinstance(end, int) else None,
            "label_name": name if isinstance(name, str) else None,
        }

    if not isinstance(label, (list, tuple)) or len(label) != 3:
        return _drop("malformed label entry")

    start, end, name = label
    if name == CORRUPTED_LABEL_NAME:
        return _drop("corrupted label name", start, end, name)
    if not isinstance(name, str) or not name:
        return _drop("malformed label entry", start, end)
    if name not in LABEL_FIELD_MAP:
        return _drop("unrecognized label name", start, end, name)
    if (
        not isinstance(start, int)
        or not isinstance(end, int)
        or isinstance(start, bool)
        or isinstance(end, bool)
    ):
        return _drop(
            "non-integer span",
            start if isinstance(start, int) else None,
            end if isinstance(end, int) else None,
            name,
        )
    if start < 0 or end <= start or end > text_len:
        return _drop("out-of-bounds span", start, end, name)

    return [start, end, name], None


def validate_labels(
    text: str, raw_labels: list[Any]
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Validate every label independently: a bad label is dropped on its own, the
    record's text and its other valid labels survive."""
    kept: list[list[Any]] = []
    dropped: list[dict[str, Any]] = []
    for raw_label in raw_labels:
        cleaned, drop_report = validate_label(raw_label, len(text))
        if cleaned is not None:
            kept.append(cleaned)
        else:
            assert drop_report is not None
            dropped.append(drop_report)
    return kept, dropped


def process_lines(raw_lines: list[str]) -> ProcessingResult:
    """Parse, repair, and validate every non-blank line of the raw annotations file."""
    result = ProcessingResult()

    for source_line, raw in enumerate(raw_lines, start=1):
        line = raw.strip()
        if not line:
            continue
        result.total_non_blank_lines += 1

        record, was_repaired, reason = parse_line(line)
        if record is None:
            result.rejected_records.append({"source_line": source_line, "reason": reason})
            continue
        if was_repaired:
            result.repaired_asterisk_id += 1
        else:
            result.parsed_without_repair += 1

        schema_reason = validate_record_schema(record)
        if schema_reason is not None:
            result.rejected_records.append({"source_line": source_line, "reason": schema_reason})
            continue

        text = record["text"]
        kept_labels, dropped = validate_labels(text, record["labels"])
        for drop_report in dropped:
            result.dropped_labels.append({"source_line": source_line, **drop_report})

        result.valid_records.append(
            {
                "source_line": source_line,
                "text": text,
                "labels": kept_labels,
                "was_repaired": was_repaired,
            }
        )

    return result


def group_by_text(valid_records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records by **exact** text equality -- no normalization of any kind (not even
    whitespace collapsing), per the requirement to never normalize quantities, units,
    negation, or frequency. Returns only groups with more than one member."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in valid_records:
        groups.setdefault(record["text"], []).append(record)
    return {text: records for text, records in groups.items() if len(records) > 1}


def classify_duplicate_group(records: list[dict[str, Any]]) -> str:
    """ "exact_duplicate" if every record's label set is identical, else
    "conflicting_duplicate"."""
    label_sets = {tuple(sorted(tuple(label) for label in r["labels"])) for r in records}
    return "exact_duplicate" if len(label_sets) == 1 else "conflicting_duplicate"


def build_views(
    valid_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build the "original" (unchanged) and "deduplicated" views of the valid records.

    An exact-duplicate group (identical text and identical labels) collapses to one
    representative in the deduplicated view, tagged with the line numbers it absorbed. A
    conflicting-duplicate group (identical text, differing labels) keeps every variant in
    both views -- picking one would silently invent a decided ground truth the dataset
    doesn't actually give.
    """
    duplicate_groups = group_by_text(valid_records)

    deduplicated: list[dict[str, Any]] = []
    handled_lines: set[int] = set()
    exact_duplicate_groups = 0
    conflicting_duplicate_groups = 0
    records_collapsed = 0
    records_kept_as_conflict_variants = 0

    for record in valid_records:
        line = record["source_line"]
        if line in handled_lines:
            continue

        group = duplicate_groups.get(record["text"])
        if group is None:
            deduplicated.append(record)
            handled_lines.add(line)
            continue

        ordered_group = sorted(group, key=lambda r: r["source_line"])
        for member in ordered_group:
            handled_lines.add(member["source_line"])

        if classify_duplicate_group(ordered_group) == "exact_duplicate":
            exact_duplicate_groups += 1
            representative, *rest = ordered_group
            records_collapsed += len(rest)
            deduped_record = dict(representative)
            deduped_record["duplicate_of_lines"] = [r["source_line"] for r in rest]
            deduplicated.append(deduped_record)
        else:
            conflicting_duplicate_groups += 1
            group_size = len(ordered_group)
            for index, member in enumerate(ordered_group):
                variant = dict(member)
                variant["conflict_group_size"] = group_size
                variant["conflict_variant_index"] = index
                deduplicated.append(variant)
                records_kept_as_conflict_variants += 1

    duplicate_stats = {
        "exact_duplicate_groups": exact_duplicate_groups,
        "conflicting_duplicate_groups": conflicting_duplicate_groups,
        "records_collapsed": records_collapsed,
        "records_kept_as_conflict_variants": records_kept_as_conflict_variants,
    }
    return valid_records, deduplicated, duplicate_stats


def normalize_for_matching(text: str) -> str:
    """Whitespace-collapse and asterisk-run-collapse, used transiently in memory only for
    the note-matching coverage check -- never applied to stored text/spans."""
    text = re.sub(r"\*+", "***", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_matching_coverage(
    records: list[dict[str, Any]], note_texts: list[str], *, min_chars: int
) -> dict[str, Any]:
    """Best-effort, descriptive-only coverage estimate: for every record whose raw text is
    at least `min_chars` long, check whether its normalized text appears anywhere in the
    normalized note corpus. Never gates inclusion or assigns a note id -- counts only."""
    separator = "\x00"
    blob = separator.join(normalize_for_matching(text) for text in note_texts)

    eligible = 0
    matched = 0
    for record in records:
        text = record["text"]
        if len(text) < min_chars:
            continue
        eligible += 1
        if normalize_for_matching(text) in blob:
            matched += 1

    return {
        "eligible_sentences": eligible,
        "matched_sentences": matched,
        "coverage_fraction": (matched / eligible) if eligible else 0.0,
        "min_chars_threshold": min_chars,
    }


def count_labels(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        for _start, _end, name in record["labels"]:
            counts[name] = counts.get(name, 0) + 1
    return counts


def compute_label_mapping_report(label_counts: dict[str, int]) -> dict[str, dict[str, Any]]:
    """For every label name actually observed, report its count and whether it maps to a
    Lab Lens Medication field or is unused. Stored records keep the original label name
    strings -- turning labels into Medication objects is Phase 2's job."""
    report: dict[str, dict[str, Any]] = {}
    for name in sorted(label_counts):
        maps_to = LABEL_FIELD_MAP.get(name)
        entry: dict[str, Any] = {"maps_to": maps_to, "count": label_counts[name]}
        if maps_to is None:
            entry["status"] = "unused"
        report[name] = entry
    return report


def build_quality_report(
    *,
    source_repo: str,
    source_revision: str,
    expected_blob_sha1: str,
    actual_blob_sha1: str,
    processing: ProcessingResult,
    duplicate_stats: dict[str, Any],
    note_coverage: dict[str, Any],
    label_counts: dict[str, int],
) -> dict[str, Any]:
    """Assemble the machine-readable quality report. Counts, label names, and hashes
    only -- no sentence or note text appears anywhere in it."""
    rejected_by_reason: dict[str, int] = {}
    for rejected in processing.rejected_records:
        rejected_by_reason[rejected["reason"]] = rejected_by_reason.get(rejected["reason"], 0) + 1

    dropped_by_reason: dict[str, int] = {}
    for dropped in processing.dropped_labels:
        dropped_by_reason[dropped["reason"]] = dropped_by_reason.get(dropped["reason"], 0) + 1

    with_labels = sum(1 for r in processing.valid_records if r["labels"])

    return {
        "source": {
            "repo": source_repo,
            "revision": source_revision,
            "expected_annotations_blob_sha1": expected_blob_sha1,
            "actual_annotations_blob_sha1": actual_blob_sha1,
            "hash_verified": expected_blob_sha1 == actual_blob_sha1,
        },
        "ingestion": {
            "total_non_blank_lines": processing.total_non_blank_lines,
            "parsed_without_repair": processing.parsed_without_repair,
            "repaired_asterisk_id": processing.repaired_asterisk_id,
            "valid_records": len(processing.valid_records),
            "rejected_records": len(processing.rejected_records),
            "rejected_by_reason": rejected_by_reason,
        },
        "label_entries": {
            "kept_by_label": dict(sorted(label_counts.items())),
            "dropped_by_reason": dropped_by_reason,
        },
        "label_mapping": compute_label_mapping_report(label_counts),
        "sentences": {
            "with_labels": with_labels,
            "without_labels": len(processing.valid_records) - with_labels,
        },
        "duplicates": duplicate_stats,
        "note_matching_coverage": note_coverage,
        "limitations": [
            (
                "No reliable per-sentence note identifier exists in this dataset; "
                "Combined_annotations.jsonl carries no note-linking field."
            ),
            (
                "Best-effort substring matching against Deidentified_Notes/*.txt covers "
                "only a fraction of eligible sentences (see note_matching_coverage); this "
                "is a coverage estimate, not a note assignment, and is never used to link "
                "records to notes or to group/split them."
            ),
            (
                "Sequential/ordered note reconstruction was evaluated and does not work "
                "reliably; it is not attempted here."
            ),
            (
                "This dataset is a frozen, test-only external evaluation set: there is no "
                "dev/test split."
            ),
            (
                "No sentence or note text appears anywhere in this report -- counts, "
                "label names, and hashes only."
            ),
        ],
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download and validate the Glaucoma_Med_Dataset.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/glaucoma"),
        help="Output directory (default: data/glaucoma).",
    )
    parser.add_argument("--repo", default=GLAUCOMA_REPO, help="GitHub repo to pin (owner/name).")
    parser.add_argument("--revision", default=GLAUCOMA_REVISION, help="Commit SHA to pin.")
    parser.add_argument(
        "--expected-blob-sha1",
        default=EXPECTED_ANNOTATIONS_BLOB_SHA1,
        help="Expected git blob SHA-1 of the annotations file at --revision.",
    )
    parser.add_argument(
        "--note-match-min-chars",
        type=int,
        default=DEFAULT_NOTE_MATCH_MIN_CHARS,
        help="Minimum sentence length considered for the note-matching coverage estimate.",
    )
    parser.add_argument(
        "--quality-report",
        type=Path,
        default=Path("reports/glaucoma_quality_report.json"),
        help="Where to write the machine-readable quality report.",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    logger.info("Downloading %s@%s", args.repo, args.revision)
    zip_bytes = download_repo_zip(
        args.repo, args.revision, timeout=args.timeout, retries=args.retries
    )

    annotations_bytes = extract_member_bytes(zip_bytes, ANNOTATIONS_SUFFIX)
    actual_sha1 = git_blob_sha1(annotations_bytes)
    verify_blob_sha1(annotations_bytes, args.expected_blob_sha1)
    logger.info("Annotations hash verified: %s", actual_sha1)

    raw_lines = annotations_bytes.decode("utf-8").splitlines()
    processing = process_lines(raw_lines)
    logger.info(
        "Parsed %d lines: %d clean, %d repaired, %d rejected",
        processing.total_non_blank_lines,
        processing.parsed_without_repair,
        processing.repaired_asterisk_id,
        len(processing.rejected_records),
    )

    original_records, deduplicated_records, duplicate_stats = build_views(processing.valid_records)
    logger.info(
        "Duplicate groups: %d exact, %d conflicting",
        duplicate_stats["exact_duplicate_groups"],
        duplicate_stats["conflicting_duplicate_groups"],
    )

    note_texts = extract_dir_texts(zip_bytes, NOTES_DIR_SUFFIX)
    coverage = compute_matching_coverage(
        processing.valid_records, note_texts, min_chars=args.note_match_min_chars
    )
    logger.info(
        "Note-matching coverage: %d/%d sentences (%.1f%%)",
        coverage["matched_sentences"],
        coverage["eligible_sentences"],
        coverage["coverage_fraction"] * 100,
    )

    label_counts = count_labels(processing.valid_records)
    report = build_quality_report(
        source_repo=args.repo,
        source_revision=args.revision,
        expected_blob_sha1=args.expected_blob_sha1,
        actual_blob_sha1=actual_sha1,
        processing=processing,
        duplicate_stats=duplicate_stats,
        note_coverage=coverage,
        label_counts=label_counts,
    )

    original_path = args.out / "sentences_original.jsonl"
    deduplicated_path = args.out / "sentences_deduplicated.jsonl"
    write_jsonl(original_path, original_records)
    write_jsonl(deduplicated_path, deduplicated_records)

    args.quality_report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.quality_report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)

    logger.info("Wrote %s, %s, %s", original_path, deduplicated_path, args.quality_report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
