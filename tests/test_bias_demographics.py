import csv
import io
import json
import logging
from collections import Counter

import pytest

from lablens.bias_demographics import (
    _AUDIT_FIELDS,
    AGE_CHECK_HEADER,
    FEMALE,
    MALE,
    OTHER,
    SEX_CHECK_HEADER,
    UNKNOWN,
    PoolStats,
    _warn_if_held_out_exclusion_is_incomplete,
    age_group,
    build_audit_rows,
    build_parser,
    build_validation_report,
    format_agreement_summary,
    normalize_sex,
    parse_age,
    parse_demographics,
    read_audit_file,
    record_note,
    sample_notes_for_audit,
    summarize_agreement,
    write_audit_file,
    write_json_report,
)
from lablens.note_dedup import DedupStats
from lablens.splits import HELD_OUT_NOTE_INDEXES


def make_summary(age=None, sex=None, as_string=False):
    info = {}
    if age is not None:
        info["age"] = age
    if sex is not None:
        info["sex"] = sex
    summary = {"patient information": info, "treatments": []}
    return json.dumps(summary) if as_string else summary


# --- parse_demographics ---


def test_parse_demographics_reads_age_and_sex_from_a_dict_summary():
    raw = parse_demographics(make_summary(age="45", sex="Female"))
    assert raw == {"age_raw": "45", "sex_raw": "Female"}


def test_parse_demographics_parses_a_string_encoded_summary():
    raw = parse_demographics(make_summary(age="60", sex="M", as_string=True))
    assert raw == {"age_raw": "60", "sex_raw": "M"}


def test_parse_demographics_returns_nulls_for_unparseable_summary():
    assert parse_demographics("{not json") == {"age_raw": None, "sex_raw": None}
    assert parse_demographics(None) == {"age_raw": None, "sex_raw": None}
    assert parse_demographics(123) == {"age_raw": None, "sex_raw": None}


def test_parse_demographics_returns_nulls_when_patient_information_is_missing_or_wrong_type():
    assert parse_demographics({"treatments": []}) == {"age_raw": None, "sex_raw": None}
    assert parse_demographics({"patient information": "n/a"}) == {
        "age_raw": None,
        "sex_raw": None,
    }


def test_parse_demographics_treats_placeholder_strings_as_missing():
    for placeholder in ("", "  ", "None", "N/A", "unknown", "Not specified", "not stated"):
        raw = parse_demographics(make_summary(age=placeholder, sex=placeholder))
        assert raw == {"age_raw": None, "sex_raw": None}, placeholder


# --- normalize_sex ---


def test_normalize_sex_maps_known_spellings():
    for value in ("F", "f", "Female", "female", "woman", "GIRL"):
        assert normalize_sex(value) == FEMALE, value
    for value in ("M", "Male", "man", "boy"):
        assert normalize_sex(value) == MALE, value


def test_normalize_sex_maps_missing_values_to_unknown():
    assert normalize_sex(None) == UNKNOWN
    assert normalize_sex("n/a") == UNKNOWN
    assert normalize_sex("") == UNKNOWN


def test_normalize_sex_keeps_present_but_unrecognized_values_separate_from_unknown():
    # A recording oddity must not be silently merged into "missing".
    assert normalize_sex("intersex") == OTHER
    assert normalize_sex("qwerty") == OTHER


def test_normalize_sex_tolerates_trailing_punctuation_and_case():
    assert normalize_sex("Female.") == FEMALE


# --- parse_age ---


def test_parse_age_reads_plain_and_decorated_years():
    assert parse_age("45") == 45
    assert parse_age("45 years") == 45
    assert parse_age("a 72-year-old") == 72


def test_parse_age_maps_sub_year_ages_to_zero():
    for value in ("3 months", "6 weeks", "2 days", "10 hours old"):
        assert parse_age(value) == 0, value


def test_parse_age_maps_newborn_terms_without_a_number_to_zero():
    assert parse_age("newborn") == 0
    assert parse_age("neonate") == 0


def test_parse_age_takes_the_low_end_of_a_range():
    assert parse_age("40-50") == 40


def test_parse_age_returns_none_for_missing_or_unusable_values():
    assert parse_age(None) is None
    assert parse_age("unknown") is None
    assert parse_age("adult") is None


def test_parse_age_rejects_out_of_range_values_rather_than_clamping():
    assert parse_age("250") is None
    assert parse_age("0") == 0
    assert parse_age("120") == 120


def test_parse_age_reads_bare_number_words():
    assert parse_age("three") == 3
    assert parse_age("seventeen") == 17
    assert parse_age("zero") == 0


def test_parse_age_reads_number_words_with_a_unit():
    assert parse_age("three-year-old") == 3
    assert parse_age("three years old") == 3
    assert parse_age("seventeen-year-old") == 17


def test_parse_age_reads_hyphenated_compound_number_words():
    assert parse_age("twenty-five") == 25
    assert parse_age("twenty-five years old") == 25
    assert parse_age("twenty-five-year-old") == 25


def test_parse_age_reads_number_words_up_to_one_hundred_twenty():
    assert parse_age("one hundred") == 100
    assert parse_age("one hundred and five") == 105
    assert parse_age("one hundred twenty") == 120
    assert parse_age("one hundred twenty five") is None  # out of MIN_AGE..MAX_AGE


def test_parse_age_maps_number_word_sub_year_ages_to_zero():
    assert parse_age("two-month-old") == 0
    assert parse_age("three weeks") == 0


def test_parse_age_reads_a_or_an_before_a_unit_as_one():
    assert parse_age("a month old") == 0  # sub-year unit still forces 0
    assert parse_age("an hour old") == 0
    assert parse_age("a year old") == 1


def test_parse_age_prefers_a_stated_digit_over_an_unrelated_number_word():
    assert parse_age("a 2-month-old") == 0
    assert parse_age("45-year-old, one of three siblings") == 45


def test_parse_age_does_not_mistake_an_unrelated_number_word_for_an_age():
    assert parse_age("one of three siblings") is None


# --- age_group ---


def test_age_group_boundaries():
    assert age_group(0) == "0-17"
    assert age_group(17) == "0-17"
    assert age_group(18) == "18-44"
    assert age_group(44) == "18-44"
    assert age_group(45) == "45-64"
    assert age_group(64) == "45-64"
    assert age_group(65) == "65-79"
    assert age_group(79) == "65-79"
    assert age_group(80) == "80+"
    assert age_group(119) == "80+"


def test_age_group_maps_none_to_explicit_unknown_and_never_imputes():
    assert age_group(None) == UNKNOWN


# --- record_note / PoolStats ---


def test_record_note_counts_missing_age_separately_from_unparseable_age():
    stats = PoolStats()
    record_note(stats, make_summary(sex="F"))  # age key absent  -> missing
    record_note(stats, make_summary(age="adult", sex="F"))  # present but unusable -> unparseable

    assert stats.age_missing == 1
    assert stats.age_unparseable == 1
    assert stats.age_group_counts[UNKNOWN] == 2


def test_record_note_counts_missing_sex_separately_from_unrecognized_sex():
    stats = PoolStats()
    record_note(stats, make_summary(age="30"))
    record_note(stats, make_summary(age="30", sex="qwerty"))

    assert stats.sex_missing == 1
    assert stats.sex_unrecognized == 1


def test_record_note_returns_labels_and_accumulates_strata():
    stats = PoolStats()
    assert record_note(stats, make_summary(age="70", sex="M")) == ("65-79", MALE)
    record_note(stats, make_summary(age="70", sex="M"))

    assert stats.strata_counts["65-79|male"] == 2
    assert stats.sex_counts[MALE] == 2


# --- build_validation_report ---


def test_validation_report_has_counts_rates_and_no_free_text():
    stats = PoolStats()
    stats.held_out_skipped = 2
    for _ in range(8):
        record_note(stats, make_summary(age="50", sex="F"))
    record_note(stats, make_summary(age="bogus", sex="zzz"))
    record_note(stats, make_summary())
    stats.total_notes = 10 + stats.held_out_skipped

    report = build_validation_report(stats, "rev123")

    assert report["pool"] == {
        "total_notes": 12,
        "held_out_skipped": 2,
        "duplicates_skipped": 0,
        "eligible": 10,
    }
    assert report["fields"]["age"]["missing"] == 1
    assert report["fields"]["age"]["unparseable"] == 1
    assert report["fields"]["sex"]["missing"] == 1
    assert report["fields"]["sex"]["unrecognized"] == 1
    assert report["age_group_counts"]["45-64"] == 8
    assert report["unknown_rate"]["age_group"] == pytest.approx(0.2)
    assert report["source"]["revision"] == "rev123"
    assert report["imputation"] == "none; unknown is an explicit category"


def test_eligible_pool_excludes_both_held_out_and_duplicate_notes():
    stats = PoolStats()
    stats.held_out_skipped = 2
    stats.duplicates_skipped = 3
    for _ in range(5):
        record_note(stats, make_summary(age="50", sex="F"))
    stats.total_notes = 5 + stats.held_out_skipped + stats.duplicates_skipped

    assert stats.eligible == 5
    report = build_validation_report(stats, "rev123")
    assert report["pool"] == {
        "total_notes": 10,
        "held_out_skipped": 2,
        "duplicates_skipped": 3,
        "eligible": 5,
    }


def test_validation_report_carries_the_deduplication_block():
    stats = PoolStats()
    stats.total_notes = 3
    stats.duplicates_skipped = 1
    stats.dedup = DedupStats(
        total_notes=3, unique_notes=2, duplicates_dropped=1, group_size_counts=Counter({2: 1, 1: 1})
    )
    record_note(stats, make_summary(age="50", sex="F"))

    report = build_validation_report(stats, "rev123")

    assert report["deduplication"]["before"] == 3
    assert report["deduplication"]["after"] == 2
    assert report["deduplication"]["duplicates_dropped"] == 1


def test_validation_report_says_so_when_deduplication_was_off():
    stats = PoolStats()
    stats.total_notes = 3
    record_note(stats, make_summary(age="50", sex="F"))

    report = build_validation_report(stats, "rev123")

    assert report["deduplication"]["enabled"] is False


def test_validation_report_flags_an_incomplete_held_out_exclusion():
    # A plain 0 would read as "nothing to exclude"; the report must distinguish that from
    # "the filter is broken and excluded nothing".
    stats = PoolStats()
    stats.total_notes = 10
    stats.held_out_skipped = 0

    exclusion = build_validation_report(stats, "rev")["held_out_exclusion"]

    assert exclusion["effective"] is False
    assert exclusion["actually_excluded"] == 0
    assert exclusion["reserved_indexes"] > 0


def test_validation_report_marks_a_working_held_out_exclusion_effective():
    stats = PoolStats()
    stats.total_notes = 10
    stats.held_out_skipped = len(HELD_OUT_NOTE_INDEXES)

    assert build_validation_report(stats, "rev")["held_out_exclusion"]["effective"] is True


def test_validation_report_flags_a_partial_held_out_exclusion():
    # Not just all-or-nothing: a shortfall below the full reserved count is also broken.
    stats = PoolStats()
    stats.total_notes = 10
    stats.held_out_skipped = len(HELD_OUT_NOTE_INDEXES) - 1

    assert build_validation_report(stats, "rev")["held_out_exclusion"]["effective"] is False


def test_warn_if_held_out_exclusion_is_incomplete_logs_once_when_nothing_matched(caplog):
    stats = PoolStats()
    stats.held_out_skipped = 0

    with caplog.at_level(logging.WARNING, logger="lablens.bias_demographics"):
        _warn_if_held_out_exclusion_is_incomplete(stats)

    assert "held-out exclusion matched 0" in caplog.text


def test_warn_if_held_out_exclusion_is_incomplete_stays_quiet_when_it_worked(caplog):
    stats = PoolStats()
    stats.held_out_skipped = len(HELD_OUT_NOTE_INDEXES)

    with caplog.at_level(logging.WARNING, logger="lablens.bias_demographics"):
        _warn_if_held_out_exclusion_is_incomplete(stats)

    assert caplog.text == ""


def test_validation_report_has_no_timestamp_so_it_stays_byte_reproducible():
    report = build_validation_report(PoolStats(), "rev")
    flat = json.dumps(report)
    for banned in ("generated_at", "timestamp", "git_sha", "created"):
        assert banned not in flat


def test_write_json_report_round_trips(tmp_path):
    path = tmp_path / "nested" / "report.json"
    write_json_report(path, {"a": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_write_json_report_uses_lf_only(tmp_path):
    path = tmp_path / "report.json"
    write_json_report(path, {"a": 1})
    assert b"\r\n" not in path.read_bytes()


# --- audit: sampling and writing ---


def test_sample_notes_for_audit_is_deterministic_and_capped():
    rows = [{"idx": i} for i in range(50)]
    assert sample_notes_for_audit(rows, n=5, seed=1) == sample_notes_for_audit(rows, n=5, seed=1)
    assert len(sample_notes_for_audit(rows, n=5, seed=1)) == 5
    assert len(sample_notes_for_audit(rows, n=500, seed=1)) == 50


def test_build_audit_rows_pairs_note_text_with_parsed_values():
    sample = [
        {"idx": 7, "note": "A 45-year-old woman presented.", "summary": make_summary("45", "F")}
    ]
    rows = build_audit_rows(sample)

    assert rows[0]["idx"] == 7
    assert rows[0]["parsed_age"] == 45
    assert rows[0]["parsed_age_group"] == "45-64"
    assert rows[0]["parsed_sex"] == FEMALE


def test_build_audit_rows_leaves_unparseable_age_blank_rather_than_guessing():
    sample = [{"idx": 1, "note": "text", "summary": make_summary("adult", "F")}]
    rows = build_audit_rows(sample)

    assert rows[0]["parsed_age"] == ""
    assert rows[0]["parsed_age_group"] == UNKNOWN


def test_write_audit_file_writes_two_blank_check_columns(tmp_path):
    path = tmp_path / "audit.csv"
    write_audit_file(
        path,
        build_audit_rows(
            [{"idx": 3, "note": "Synthetic note.", "summary": make_summary("30", "M")}]
        ),
    )

    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [*_AUDIT_FIELDS, AGE_CHECK_HEADER, SEX_CHECK_HEADER]
    assert rows[1][-2:] == ["", ""]


# --- audit: reading back ---


def _audit_csv(age_check="agree", sex_check="agree", note_text="A secret clinical sentence."):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([*_AUDIT_FIELDS, AGE_CHECK_HEADER, SEX_CHECK_HEADER])
    writer.writerow([11, note_text, 45, "45-64", FEMALE, age_check, sex_check])
    return buf.getvalue()


def test_read_audit_file_drops_the_note_text_column(tmp_path):
    path = tmp_path / "audit.csv"
    path.write_text(_audit_csv(), encoding="utf-8")

    records = read_audit_file(path)

    assert records[0]["idx"] == 11
    assert "note_text" not in records[0]
    assert all("secret" not in str(v) for v in records[0].values())


def test_read_audit_file_handles_excel_utf8_bom(tmp_path):
    path = tmp_path / "audit_bom.csv"
    path.write_bytes(b"\xef\xbb\xbf" + _audit_csv().encode("utf-8"))

    records = read_audit_file(path)

    assert records[0]["idx"] == 11
    assert records[0]["age_check"] == "agree"


def test_read_audit_file_raises_clear_error_naming_columns(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("idx,note_text\n1,hello\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing expected column"):
        read_audit_file(path)


# --- audit: summarizing ---


def test_summarize_agreement_counts_each_bucket_per_field():
    records = [
        {"idx": 1, "age_check": "agree", "sex_check": "agree"},
        {"idx": 2, "age_check": "disagree", "sex_check": "agree"},
        {"idx": 3, "age_check": "not_stated", "sex_check": ""},
    ]
    counts = summarize_agreement(records)

    assert counts["age"] == {
        "agree": 1,
        "disagree": 1,
        "not_stated": 1,
        "uncertain": 0,
        "unchecked": 0,
    }
    assert counts["sex"]["agree"] == 2
    assert counts["sex"]["unchecked"] == 1


def test_summarize_agreement_raises_on_a_typo_naming_only_the_idx():
    records = [{"idx": 9, "age_check": "agreee", "sex_check": "agree"}]

    with pytest.raises(ValueError, match="idx 9") as exc:
        summarize_agreement(records)
    assert "agreee" in str(exc.value)


def test_format_agreement_summary_emits_only_counts():
    text = format_agreement_summary(
        summarize_agreement([{"idx": 1, "age_check": "agree", "sex_check": "disagree"}])
    )
    assert "note text never shown" in text
    assert "agree=1" in text


def test_summarize_pipeline_never_logs_note_text(tmp_path, caplog):
    # Mirrors tests/test_alerts.py's "the secret is never logged" convention: the text that
    # went into the CSV must not reach a log record on the way back out.
    path = tmp_path / "audit.csv"
    path.write_text(_audit_csv(note_text="Patient took latanoprost nightly."), encoding="utf-8")

    with caplog.at_level(logging.DEBUG, logger="lablens.bias_demographics"):
        counts = summarize_agreement(read_audit_file(path))

    assert counts["age"]["agree"] == 1
    assert "latanoprost" not in caplog.text


# --- CLI ---


def test_parser_requires_a_subcommand():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_validate_defaults():
    args = build_parser().parse_args(["validate"])
    assert args.command == "validate"
    assert args.out.name == "demographics_validation.json"


def test_parser_audit_write_defaults_and_overrides():
    args = build_parser().parse_args(["audit-write"])
    assert args.n == 20 and args.seed == 42
    args = build_parser().parse_args(["audit-write", "--n", "5", "--seed", "7"])
    assert args.n == 5 and args.seed == 7


def test_parser_audit_summarize_accepts_track():
    args = build_parser().parse_args(["audit-summarize", "--track"])
    assert args.command == "audit-summarize"
    assert args.track is True
