"""Demographic metadata for the Flan-T5 training pool: parse it, measure how much of it is
missing or unusable, and audit a small sample of it by hand.

The age and sex here come from GPT-4-written structured summaries of each note
(AGBonnet/augmented-clinical-notes, column "summary", key "patient information"), not from a
chart or a registry. They are approximations of what the note says, produced by a model, and
every report this module writes says so. They are used to describe the TRAINING POOL only --
never joined to an evaluation-set result, because neither evaluation set carries demographics.

Two rules shape the parsing:

1. Explicit unknown, never imputed. A missing, unparseable or unrecognized value becomes the
   literal category "unknown", which flows through representation and the stratified sampler
   as a stratum in its own right. Nothing is filled in from a mean, a mode or a neighbour.
2. Counts only, never text. The pool scan and the validation report emit integers; the audit
   confines note text to one local CSV and the summarize step drops that column at parse time.

Runnable as:
    python -m lablens.bias_demographics validate [--out reports/bias/demographics_validation.json]
    python -m lablens.bias_demographics audit-write [--n 20] [--seed 42]
    python -m lablens.bias_demographics audit-summarize [--track]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lablens.note_dedup import DedupStats, resolve_duplicate_ids
from lablens.prepare_t5_data import NOTES_DATASET, NOTES_REVISION, _loose_json
from lablens.splits import HELD_OUT_NOTE_INDEXES, resolve_held_out_ids

logger = logging.getLogger(__name__)

DEFAULT_REPORT_PATH = Path("reports/bias/demographics_validation.json")
DEFAULT_AUDIT_PATH = Path("data/bias/audit/demographics_sample.csv")
DEFAULT_AUDIT_SAMPLE_SIZE = 20
DEFAULT_SEED = 42
MLFLOW_EXPERIMENT = "bias-analysis"

SUMMARY_KEY = "patient information"

UNKNOWN = "unknown"

# --- sex ---

FEMALE = "female"
MALE = "male"
OTHER = "other"
SEX_CATEGORIES = (FEMALE, MALE, OTHER, UNKNOWN)

_FEMALE_TERMS = frozenset({"f", "female", "woman", "girl", "fem"})
_MALE_TERMS = frozenset({"m", "male", "man", "boy"})

# Values that mean "the summary did not record this", whatever spelling the generator used.
# Superset of prepare_t5_data._clean's null set, which only covers "" and "none"; the extra
# terms come from the dataset inspection in notebooks/01_inspect_notes.ipynb.
_NULL_TERMS = frozenset(
    {"", "none", "n/a", "na", "unknown", "not specified", "not stated", "unspecified", "null"}
)

# --- age ---

AGE_GROUPS = ("0-17", "18-44", "45-64", "65-79", "80+", UNKNOWN)

# Documented policy bounds, not derived from the data: ages outside this range are recording
# errors rather than patients, and are reported as out_of_range instead of being clamped.
MIN_AGE = 0
MAX_AGE = 120

# Sub-year ages ("3 months", "6 weeks", "2 days") are real patients in a case-report corpus
# and must land in 0-17, not in unknown.
_SUBYEAR_UNITS = ("month", "week", "day", "hour")
_NEWBORN_TERMS = ("newborn", "neonate", "neonatal", "infant", "baby")
_NUMBER_RE = re.compile(r"\d+")

# --- age: number words ---
# Ages are sometimes spelled out ("three-year-old", "twenty-five years old") rather than
# written as digits -- the demographics hand audit found exactly this case (see docs/bias.md).
# _parse_number_word below covers zero through one hundred twenty, including hyphenated
# compounds (hyphens are normalized to spaces by parse_age before this runs) and "a"/"an"
# meaning one directly before a unit ("a month old").

_ONES_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS_WORDS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORD_VALUES = {**_ONES_WORDS, **_TENS_WORDS}
# Longest-first so alternation can't stop at a short word that's a prefix of a longer one
# (e.g. "seven" inside "seventeen") before backtracking would otherwise sort it out.
_NUMBER_WORD_ALTS = "|".join(sorted(_NUMBER_WORD_VALUES, key=len, reverse=True))

# A run of number words, e.g. "twenty five" or "one hundred and five". "and" is only
# consumed directly after "hundred", so two unrelated number words elsewhere in a sentence
# don't get merged into one bogus compound.
_NUMBER_WORD_RUN = (
    rf"(?:hundred(?:\s+and)?|(?:{_NUMBER_WORD_ALTS}))"
    rf"(?:\s+(?:hundred(?:\s+and)?|(?:{_NUMBER_WORD_ALTS})))*"
)
_UNIT_WORDS = r"(?:year|years|month|months|week|weeks|day|days|hour|hours)"
# A number-word phrase immediately before a unit word, e.g. "three year", "twenty five years".
_NUMBER_WORD_BEFORE_UNIT_RE = re.compile(rf"\b({_NUMBER_WORD_RUN})\s+{_UNIT_WORDS}\b")
# The entire value is nothing but a number-word phrase, e.g. "three", "twenty five" -- the
# literal case the demographics hand audit found ("three" alone, no unit, no other text).
_NUMBER_WORD_WHOLE_RE = re.compile(rf"^({_NUMBER_WORD_RUN})$")
# "a"/"an" directly before a unit word means one of that unit ("a month old", "an hour old"),
# scoped narrowly to this construct -- "a"/"an" is not read as one anywhere else.
_A_AN_UNIT_RE = re.compile(rf"\b(?:a|an)\s+{_UNIT_WORDS}\b")


def _words_to_number(phrase: str) -> int:
    """Combine a matched run of number words (see _NUMBER_WORD_RUN) into an integer."""
    words = [w for w in phrase.split() if w != "and"]
    if "hundred" in words:
        i = words.index("hundred")
        base = (_ONES_WORDS.get(words[i - 1], 1) if i > 0 else 1) * 100
        return base + sum(_NUMBER_WORD_VALUES.get(w, 0) for w in words[i + 1 :])
    return sum(_NUMBER_WORD_VALUES.get(w, 0) for w in words)


def _parse_number_word(token: str) -> int | None:
    """Parse a cardinal number spelled out in words (zero to one hundred twenty) out of an
    already-normalized token (lowercased, hyphens replaced with spaces), or None if it
    doesn't contain one.

    Deliberately narrow about *where* a number word counts as an age, so a stray number word
    in unrelated text isn't picked up: either the whole value is nothing but the number
    phrase ("three", "twenty five"), or the number phrase sits immediately before a unit word
    ("three year[s]", "twenty five years"). A number word with neither -- e.g. "three" inside
    "one of three siblings", which has no unit next to it and isn't the whole value -- matches
    neither pattern and is left unparsed.
    """
    whole = _NUMBER_WORD_WHOLE_RE.match(token)
    if whole:
        return _words_to_number(whole.group(1))
    before_unit = _NUMBER_WORD_BEFORE_UNIT_RE.search(token)
    if before_unit:
        return _words_to_number(before_unit.group(1))
    return None


# --- audit ---

AUDIT_CHECKS = ("agree", "disagree", "not_stated", "uncertain")
_AUDIT_FIELDS = ("idx", "note_text", "parsed_age", "parsed_age_group", "parsed_sex")
AGE_CHECK_HEADER = f"age_check (one of: {', '.join(AUDIT_CHECKS)})"
SEX_CHECK_HEADER = f"sex_check (one of: {', '.join(AUDIT_CHECKS)})"


def _is_null_term(value: Any) -> bool:
    return not isinstance(value, str) or value.strip().lower() in _NULL_TERMS


def parse_demographics(summary_raw: Any) -> dict[str, str | None]:
    """Pull the raw age/sex strings out of a (possibly string-encoded) summary.

    Returns None for either field when the summary is unparseable, has no "patient
    information" object, or records a null-ish placeholder there.
    """
    summary = _loose_json(summary_raw)
    if not isinstance(summary, dict):
        return {"age_raw": None, "sex_raw": None}
    info = summary.get(SUMMARY_KEY)
    if not isinstance(info, dict):
        return {"age_raw": None, "sex_raw": None}
    return {
        "age_raw": None if _is_null_term(info.get("age")) else str(info["age"]).strip(),
        "sex_raw": None if _is_null_term(info.get("sex")) else str(info["sex"]).strip(),
    }


def normalize_sex(raw: str | None) -> str:
    """Map a raw sex string to a fixed category.

    A value that is present but not recognizable as female/male becomes "other" rather than
    "unknown", so that a genuine recording oddity is never silently merged with a missing
    value. validate_pool counts the two separately.
    """
    if raw is None or _is_null_term(raw):
        return UNKNOWN
    token = raw.strip().lower().rstrip(".")
    if token in _FEMALE_TERMS:
        return FEMALE
    if token in _MALE_TERMS:
        return MALE
    return OTHER


def parse_age(raw: str | None) -> int | None:
    """Parse a free-text age into whole years, or None if it can't be trusted.

    Rules, in order: a digit, if present, is taken first (the leftmost one -- "45-year-old"
    -> 45, a "40-50" range -> 40, the low end). Failing that, a spelled-out cardinal number is
    tried (zero to one hundred twenty, including hyphenated compounds like "twenty-five" and
    "a"/"an" meaning one before a unit, e.g. "a month old" -- see _parse_number_word). Either
    way, a sub-year unit (months/weeks/days/hours) then forces the result to 0, matching a
    case-report age written in sub-year terms; with no number found at all, a bare newborn
    term ("newborn", "infant", ...) is also 0. Anything else, or a number outside
    MIN_AGE..MAX_AGE, is None.
    """
    if raw is None or _is_null_term(raw):
        return None
    token = re.sub(r"\s+", " ", raw.strip().lower().replace("-", " "))

    match = _NUMBER_RE.search(token)
    if match is not None:
        value = int(match.group())
    else:
        value = _parse_number_word(token)
        if value is None and _A_AN_UNIT_RE.search(token):
            value = 1
        if value is None:
            return 0 if any(term in token for term in _NEWBORN_TERMS) else None

    if any(unit in token for unit in _SUBYEAR_UNITS):
        return 0
    return value if MIN_AGE <= value <= MAX_AGE else None


def age_group(age: int | None) -> str:
    """Bin an age in years. None -> the explicit unknown category, never an imputed bin."""
    if age is None:
        return UNKNOWN
    if age < 18:
        return "0-17"
    if age < 45:
        return "18-44"
    if age < 65:
        return "45-64"
    if age < 80:
        return "65-79"
    return "80+"


def stratum_key(group: str, sex: str) -> str:
    """Join an (age_group, sex) pair into one stable stratum label."""
    return f"{group}|{sex}"


@dataclass
class PoolStats:
    """Demographic counts over the eligible training pool. Integers only."""

    total_notes: int = 0
    held_out_skipped: int = 0
    duplicates_skipped: int = 0
    age_missing: int = 0
    age_unparseable: int = 0
    sex_missing: int = 0
    sex_unrecognized: int = 0
    age_group_counts: Counter = field(default_factory=Counter)
    sex_counts: Counter = field(default_factory=Counter)
    strata_counts: Counter = field(default_factory=Counter)
    note_indexes: list[int] = field(default_factory=list)
    dedup: DedupStats | None = None

    @property
    def eligible(self) -> int:
        return self.total_notes - self.held_out_skipped - self.duplicates_skipped


def record_note(stats: PoolStats, summary_raw: Any, idx: int | None = None) -> tuple[str, str]:
    """Fold one note's demographics into stats; return its (age_group, sex) labels."""
    raw = parse_demographics(summary_raw)
    age = parse_age(raw["age_raw"])
    group = age_group(age)
    sex = normalize_sex(raw["sex_raw"])

    if raw["age_raw"] is None:
        stats.age_missing += 1
    elif age is None:
        stats.age_unparseable += 1
    if raw["sex_raw"] is None:
        stats.sex_missing += 1
    elif sex == OTHER:
        stats.sex_unrecognized += 1

    stats.age_group_counts[group] += 1
    stats.sex_counts[sex] += 1
    stats.strata_counts[stratum_key(group, sex)] += 1
    if idx is not None:
        stats.note_indexes.append(idx)
    return group, sex


def scan_pool(
    *,
    notes_revision: str | None = None,
    limit: int | None = None,
    keep_indexes: bool = False,
    deduplicate: bool = True,
) -> PoolStats:
    """One demographics-only pass over the eligible pool (all notes minus the held-out set
    and, with deduplicate=True, minus every content duplicate of an earlier note).

    Deliberately cheap: it parses the summary JSON and nothing else -- no tokenizer, no rules
    extraction -- so it can cover all 30k notes in seconds. Held-out and duplicate notes are
    skipped here exactly as prepare_t5_data skips them, so the pool this describes is the pool
    that sampling actually draws from.

    Deduplication runs across the WHOLE dataset, held-out notes included, so a training note
    whose text duplicates a reserved evaluation note is dropped rather than kept: the held-out
    note is the earlier position in some groups, and letting its twin stay would put evaluation
    content back into training through the side door.
    """
    from datasets import load_dataset

    dataset = load_dataset(NOTES_DATASET, split="train", revision=notes_revision or NOTES_REVISION)
    held_out_ids = resolve_held_out_ids(dataset)

    stats = PoolStats()
    duplicate_ids: frozenset[str] = frozenset()
    if deduplicate:
        stats.dedup = DedupStats()
        duplicate_ids = resolve_duplicate_ids(dataset, stats=stats.dedup)

    for row in dataset:
        # Deliberately the same predicates prepare_t5_data uses, in the same order, so this
        # describes the pool that sampling actually draws from rather than an idealized one.
        if row["idx"] in held_out_ids:
            stats.held_out_skipped += 1
            continue
        if row["idx"] in duplicate_ids:
            stats.duplicates_skipped += 1
            continue
        stats.total_notes += 1
        record_note(stats, row["summary"], idx=row["idx"] if keep_indexes else None)
        if limit is not None and stats.total_notes >= limit:
            break
    stats.total_notes += stats.held_out_skipped + stats.duplicates_skipped
    _warn_if_held_out_exclusion_is_incomplete(stats)
    return stats


def _warn_if_held_out_exclusion_is_incomplete(stats: PoolStats) -> None:
    """Shout if the held-out filter didn't exclude all of it, instead of silently under-counting.

    These indexes are the pilot gold-labeling notes reserved for evaluation
    (lablens.splits.resolve_held_out_ids resolves them to this dataset's string `idx` ids
    before any shuffle); a shortfall here -- not just a clean zero -- means some reserved
    evaluation note is leaking into training, e.g. because the pinned dataset revision
    changed and row positions no longer point at the same notes. See the
    held_out_exclusion block in build_validation_report for the detail.
    """
    if stats.held_out_skipped != len(HELD_OUT_NOTE_INDEXES):
        logger.warning(
            "held-out exclusion matched %d of %d reserved note indexes (expected all of "
            "them): some reserved evaluation notes may not be excluded from training. "
            "Reported as held_out_exclusion.effective=false.",
            stats.held_out_skipped,
            len(HELD_OUT_NOTE_INDEXES),
        )


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def build_validation_report(stats: PoolStats, notes_revision: str) -> dict[str, Any]:
    """Machine-readable validation report. Counts, rates and labels only -- no note text.

    Carries the pinned dataset revision as provenance instead of a timestamp, so the file is
    byte-reproducible across runs (the convention every other report in reports/ follows).
    """
    eligible = stats.eligible
    return {
        "source": {
            "dataset": NOTES_DATASET,
            "revision": notes_revision,
            "provenance": "GPT-4-written structured summaries; approximate, not chart data",
        },
        "pool": {
            "total_notes": stats.total_notes,
            "held_out_skipped": stats.held_out_skipped,
            "duplicates_skipped": stats.duplicates_skipped,
            "eligible": eligible,
        },
        "deduplication": (
            stats.dedup.as_report()
            if stats.dedup is not None
            else {"enabled": False, "note": "pool scanned without content deduplication"}
        ),
        "held_out_exclusion": {
            "reserved_indexes": len(HELD_OUT_NOTE_INDEXES),
            "actually_excluded": stats.held_out_skipped,
            "effective": stats.held_out_skipped == len(HELD_OUT_NOTE_INDEXES),
            "note": (
                "HELD_OUT_NOTE_INDEXES holds int row positions in the dataset's original, "
                "unshuffled load order (notebooks/02_pilot_labeling.ipynb selected them "
                "positionally via ds[i]). prepare_t5_data, ade_data, audit_weak_labels and "
                "this scan all resolve those positions to the dataset's string idx ids via "
                "lablens.splits.resolve_held_out_ids before any shuffle, then filter on "
                "`row['idx'] in <those ids>`. When actually_excluded is below "
                "reserved_indexes, some reserved evaluation notes are not being held out of "
                "training somewhere in the pipeline."
            ),
        },
        "fields": {
            "age": {
                "missing": stats.age_missing,
                "unparseable": stats.age_unparseable,
                "missing_rate": _rate(stats.age_missing, eligible),
                "unparseable_rate": _rate(stats.age_unparseable, eligible),
            },
            "sex": {
                "missing": stats.sex_missing,
                "unrecognized": stats.sex_unrecognized,
                "missing_rate": _rate(stats.sex_missing, eligible),
                "unrecognized_rate": _rate(stats.sex_unrecognized, eligible),
            },
        },
        "age_group_counts": {g: stats.age_group_counts.get(g, 0) for g in AGE_GROUPS},
        "sex_counts": {s: stats.sex_counts.get(s, 0) for s in SEX_CATEGORIES},
        "strata_counts": dict(sorted(stats.strata_counts.items())),
        "unknown_rate": {
            "age_group": _rate(stats.age_group_counts.get(UNKNOWN, 0), eligible),
            "sex": _rate(stats.sex_counts.get(UNKNOWN, 0), eligible),
        },
        "imputation": "none; unknown is an explicit category",
    }


def write_json_report(path: Path, report: dict[str, Any]) -> None:
    """Write a report the way every other reports/ writer in this project does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def format_validation_summary(report: dict[str, Any]) -> str:
    lines = ["Training-pool demographic metadata (counts only, no note text):"]
    lines.append(f"  eligible notes: {report['pool']['eligible']}")
    dedup = report["deduplication"]
    if dedup.get("enabled") is not False:
        lines.append(
            f"  content deduplication: {dedup['before']} -> {dedup['after']} notes "
            f"({dedup['duplicates_dropped']} dropped, largest group {dedup['largest_group']})"
        )
    for name, stats in report["fields"].items():
        parts = ", ".join(f"{k}={v}" for k, v in stats.items() if not k.endswith("_rate"))
        lines.append(f"  {name}: {parts}")
    lines.append(
        "  age groups: " + ", ".join(f"{k}={v}" for k, v in report["age_group_counts"].items())
    )
    lines.append("  sex: " + ", ".join(f"{k}={v}" for k, v in report["sex_counts"].items()))
    return "\n".join(lines)


# --- audit: write ---


def sample_notes_for_audit(
    rows: list[dict[str, Any]], n: int = DEFAULT_AUDIT_SAMPLE_SIZE, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """Fixed-seed sample of notes to check by hand, capped at what's available."""
    return random.Random(seed).sample(rows, min(n, len(rows)))


def build_audit_rows(sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair each sampled note's text with what the parser made of its demographics.

    This is the one place note text is deliberately retained, and its only destination is the
    local CSV written by write_audit_file -- mirroring glaucoma_audit's contract.
    """
    rows = []
    for row in sample:
        raw = parse_demographics(row["summary"])
        age = parse_age(raw["age_raw"])
        rows.append(
            {
                "idx": row["idx"],
                "note_text": row["note"],
                "parsed_age": "" if age is None else age,
                "parsed_age_group": age_group(age),
                "parsed_sex": normalize_sex(raw["sex_raw"]),
            }
        )
    return rows


def write_audit_file(path: Path, rows: list[dict[str, Any]]) -> None:
    """CSV with two empty check columns for hand-filling in Excel. Never prints `rows`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*_AUDIT_FIELDS, AGE_CHECK_HEADER, SEX_CHECK_HEADER])
        for row in rows:
            writer.writerow([*(row[name] for name in _AUDIT_FIELDS), "", ""])


# --- audit: summarize ---


def read_audit_file(path: Path) -> list[dict[str, Any]]:
    """Read the hand-filled CSV back WITHOUT the note_text column.

    Dropping the text at parse time is the structural guarantee: everything downstream of
    this function is physically incapable of printing a note. utf-8-sig so Excel's "CSV UTF-8"
    BOM doesn't corrupt the first header. Errors name columns, never row contents.
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        found = reader.fieldnames or []
        expected = [*_AUDIT_FIELDS, AGE_CHECK_HEADER, SEX_CHECK_HEADER]
        missing = [name for name in expected if name not in found]
        if missing:
            raise ValueError(
                f"audit file {path} is missing expected column(s) {missing}; "
                f"expected columns {expected}, found {list(found)}"
            )
        return [
            {
                "idx": int(row["idx"]),
                "parsed_age_group": row["parsed_age_group"],
                "parsed_sex": row["parsed_sex"],
                "age_check": row[AGE_CHECK_HEADER].strip(),
                "sex_check": row[SEX_CHECK_HEADER].strip(),
            }
            for row in reader
        ]


def summarize_agreement(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Agreement counts per field. Raises on a typo'd check value, naming only the idx."""
    counts = {
        field_name: {check: 0 for check in (*AUDIT_CHECKS, "unchecked")}
        for field_name in ("age", "sex")
    }
    for record in records:
        for field_name in ("age", "sex"):
            value = record[f"{field_name}_check"]
            if not value:
                counts[field_name]["unchecked"] += 1
                continue
            if value not in AUDIT_CHECKS:
                raise ValueError(
                    f"idx {record['idx']}: {field_name}_check {value!r} is not one of "
                    f"{AUDIT_CHECKS}"
                )
            counts[field_name][value] += 1
    return counts


def format_agreement_summary(counts: dict[str, dict[str, int]]) -> str:
    lines = ["Demographic parse audit -- agreement counts (note text never shown here):"]
    for field_name, per_check in counts.items():
        lines.append(f"  {field_name}: " + ", ".join(f"{k}={v}" for k, v in per_check.items()))
    return "\n".join(lines)


# --- CLI ---


def _load_pool_rows(notes_revision: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Eligible notes as plain dicts, for the audit sampler."""
    from datasets import load_dataset

    dataset = load_dataset(NOTES_DATASET, split="train", revision=notes_revision)
    held_out_ids = resolve_held_out_ids(dataset)
    rows = []
    for row in dataset:
        if row["idx"] in held_out_ids:
            continue
        rows.append({"idx": row["idx"], "note": row["note"], "summary": row["summary"]})
        if limit is not None and len(rows) >= limit:
            break
    return rows


def run_validate(args: argparse.Namespace) -> dict[str, Any]:
    stats = scan_pool(
        notes_revision=args.notes_revision, limit=args.limit, deduplicate=args.deduplicate
    )
    report = build_validation_report(stats, args.notes_revision)
    write_json_report(args.out, report)
    print(format_validation_summary(report))
    print(f"Wrote {args.out}")
    return report


def run_audit_write(args: argparse.Namespace) -> None:
    rows = _load_pool_rows(args.notes_revision, limit=args.limit)
    sample = sample_notes_for_audit(rows, n=args.n, seed=args.seed)
    audit_rows = build_audit_rows(sample)
    write_audit_file(args.out, audit_rows)
    print(
        f"Wrote {len(audit_rows)} sampled notes to {args.out} for manual age/sex checking. "
        f"Fill in the two check columns, then run: make bias-audit-summarize"
    )


def run_audit_summarize(args: argparse.Namespace) -> dict[str, dict[str, int]]:
    records = read_audit_file(args.audit_file)
    counts = summarize_agreement(records)
    print(format_agreement_summary(counts))

    if args.track:
        import mlflow

        from lablens.evaluate import _git_commit

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run():
            mlflow.log_params(
                {
                    "analysis": "demographics_audit",
                    "audit_sample_size": len(records),
                    "audit_seed": args.seed,
                    "git_commit": _git_commit(),
                }
            )
            mlflow.log_metrics(
                {
                    f"audit_{field_name}_{check}": value
                    for field_name, per_check in counts.items()
                    for check, value in per_check.items()
                }
            )
    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lablens.bias_demographics",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Scan the pool and write the report.")
    validate.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    validate.add_argument("--notes-revision", default=NOTES_REVISION)
    validate.add_argument("--limit", type=int, default=None, help="Scan only the first N notes.")
    validate.add_argument(
        "--deduplicate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Drop notes whose text duplicates an earlier one (default: on). "
            "--no-deduplicate reports the pool as it was before deduplication, for the "
            "before/after comparison."
        ),
    )

    audit_write = subparsers.add_parser(
        "audit-write", help="Write a fixed-seed sample of notes to a local CSV for hand-checking."
    )
    audit_write.add_argument("--out", type=Path, default=DEFAULT_AUDIT_PATH)
    audit_write.add_argument("--notes-revision", default=NOTES_REVISION)
    audit_write.add_argument("--n", type=int, default=DEFAULT_AUDIT_SAMPLE_SIZE)
    audit_write.add_argument("--seed", type=int, default=DEFAULT_SEED)
    audit_write.add_argument("--limit", type=int, default=None)

    audit_summarize = subparsers.add_parser(
        "audit-summarize", help="Read the hand-filled CSV and print agreement counts only."
    )
    audit_summarize.add_argument("--audit-file", type=Path, default=DEFAULT_AUDIT_PATH)
    audit_summarize.add_argument("--seed", type=int, default=DEFAULT_SEED)
    audit_summarize.add_argument("--track", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    if args.command == "validate":
        run_validate(args)
    elif args.command == "audit-write":
        run_audit_write(args)
    else:
        run_audit_summarize(args)


if __name__ == "__main__":
    main()
