from pathlib import Path

import pytest

from lablens.glaucoma_audit import (
    _FIELDS,
    CATEGORY_HEADER,
    audit_path_for_extractor,
    build_parser,
    collect_unmatched_predictions,
    read_audit_file,
    sample_for_audit,
    summarize_categories,
    write_audit_file,
)
from lablens.schema import Medication


def make_med(drug: str, **overrides) -> Medication:
    defaults = {
        "strength": None,
        "dosage": None,
        "route": None,
        "frequency": None,
        "duration": None,
        "evidence": drug,
        "start": 0,
        "end": len(drug),
    }
    defaults.update(overrides)
    return Medication(drug=drug, **defaults)


def make_record(source_line=1, text="text", labels=()):
    return {"source_line": source_line, "text": text, "labels": list(labels)}


# --- collect_unmatched_predictions ---


def test_collect_unmatched_predictions_skips_identity_matched_drugs():
    text = "Latanoprost and aspirin."
    record = make_record(text=text, labels=[[0, 11, "DRUG"]])

    def stub_extract(_text):
        return [make_med("latanoprost"), make_med("aspirin")]

    unmatched = collect_unmatched_predictions([record], stub_extract)

    assert len(unmatched) == 1
    assert unmatched[0]["predicted_drug"] == "aspirin"
    assert unmatched[0]["source_line"] == 1


# --- sample_for_audit ---


def test_sample_for_audit_is_deterministic_and_capped():
    unmatched = [{"source_line": i} for i in range(10)]
    sample_a = sample_for_audit(unmatched, n=3, seed=1)
    sample_b = sample_for_audit(unmatched, n=3, seed=1)
    assert sample_a == sample_b
    assert len(sample_a) == 3


# --- write_audit_file / read_audit_file CSV round-trip ---


def test_write_and_read_audit_file_round_trip(tmp_path):
    path = tmp_path / "unmatched_sample.csv"
    sample = [
        {
            "source_line": 42,
            "text": "Patient on aspirin daily.",
            "predicted_drug": "aspirin",
            "predicted_fields": {
                "strength": None,
                "dosage": None,
                "route": None,
                "frequency": "daily",
                "duration": None,
            },
            "gold_labels": [[0, 5, "DRUG USE"]],
        }
    ]
    write_audit_file(path, sample)

    rows = read_audit_file(path)

    assert len(rows) == 1
    assert rows[0]["source_line"] == 42
    assert rows[0]["predicted_drug"] == "aspirin"
    assert rows[0]["predicted_fields"]["frequency"] == "daily"
    assert rows[0]["gold_labels"] == [[0, 5, "DRUG USE"]]
    assert rows[0]["category"] == ""


def _build_csv_text(category_value: str) -> str:
    # Built via csv.writer (like write_audit_file itself) rather than hand-joined strings,
    # since CATEGORY_HEADER contains commas and must be quoted correctly.
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([*_FIELDS, CATEGORY_HEADER])
    writer.writerow([7, "Synthetic sentence.", "aspirin", "{}", "[]", category_value])
    return buf.getvalue()


def test_read_audit_file_handles_excel_utf8_bom(tmp_path):
    # Excel's "CSV UTF-8" export prepends a BOM, which (decoded as plain utf-8) turns the
    # first header into "﻿source_line" and breaks row["source_line"] lookups.
    path = tmp_path / "unmatched_sample_bom.csv"
    content = _build_csv_text("in_scope_unlabeled_drug").encode("utf-8")
    path.write_bytes(b"\xef\xbb\xbf" + content)

    rows = read_audit_file(path)

    assert len(rows) == 1
    assert rows[0]["source_line"] == 7
    assert rows[0]["predicted_drug"] == "aspirin"
    assert rows[0]["category"] == "in_scope_unlabeled_drug"


def test_read_audit_file_without_bom_still_works(tmp_path):
    path = tmp_path / "unmatched_sample_no_bom.csv"
    path.write_text(_build_csv_text("uncertain"), encoding="utf-8")

    rows = read_audit_file(path)

    assert rows[0]["source_line"] == 7
    assert rows[0]["category"] == "uncertain"


def test_read_audit_file_raises_clear_error_listing_columns_on_missing_column(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("source_line,text,predicted_drug\n1,hello,aspirin\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing expected column"):
        read_audit_file(path)


# --- summarize_categories ---


def test_summarize_categories_counts_each_bucket():
    records = [
        {"source_line": 1, "category": "in_scope_unlabeled_drug"},
        {"source_line": 2, "category": "in_scope_unlabeled_drug"},
        {"source_line": 3, "category": "out_of_scope_drug"},
        {"source_line": 4, "category": ""},
    ]
    counts = summarize_categories(records)

    assert counts["in_scope_unlabeled_drug"] == 2
    assert counts["out_of_scope_drug"] == 1
    assert counts["actual_error"] == 0
    assert counts["uncertain"] == 0
    assert counts["uncategorized"] == 1


def test_summarize_categories_raises_loudly_on_unrecognized_value():
    records = [{"source_line": 9, "category": "typo_category"}]

    with pytest.raises(ValueError, match="source_line 9"):
        summarize_categories(records)


# --- audit_path_for_extractor ---


def test_audit_path_for_extractor_includes_extractor_in_filename():
    assert audit_path_for_extractor("t5") == Path("data/glaucoma/audit/unmatched_sample_t5.csv")
    assert audit_path_for_extractor("rules") == Path(
        "data/glaucoma/audit/unmatched_sample_rules.csv"
    )


def test_audit_path_for_extractor_respects_data_dir():
    path = audit_path_for_extractor("llm", data_dir=Path("somewhere/else"))
    assert path == Path("somewhere/else/audit/unmatched_sample_llm.csv")


# --- CLI: build_parser (write/summarize subcommands, --extractor, --n) ---


def test_parser_requires_a_subcommand():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_parser_write_defaults():
    parser = build_parser()
    args = parser.parse_args(["write"])
    assert args.command == "write"
    assert args.extractor == "rules"
    assert args.n == 50
    assert args.out is None


def test_parser_write_accepts_extractor_and_n():
    parser = build_parser()
    args = parser.parse_args(["write", "--extractor", "t5", "--n", "25"])
    assert args.extractor == "t5"
    assert args.n == 25


def test_parser_summarize_defaults():
    parser = build_parser()
    args = parser.parse_args(["summarize"])
    assert args.command == "summarize"
    assert args.extractor == "rules"
    assert args.audit_file is None


def test_parser_summarize_accepts_extractor():
    parser = build_parser()
    args = parser.parse_args(["summarize", "--extractor", "llm"])
    assert args.extractor == "llm"


def test_parser_write_help_exits_cleanly(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["write", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--extractor" in out
    assert "--n" in out


def test_parser_top_level_help_lists_subcommands(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "write" in out
    assert "summarize" in out
