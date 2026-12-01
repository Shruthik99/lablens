import pytest

from lablens.glaucoma_data import (
    GlaucomaDataError,
    build_views,
    classify_duplicate_group,
    compute_label_mapping_report,
    compute_matching_coverage,
    git_blob_sha1,
    group_by_text,
    parse_line,
    process_lines,
    repair_asterisk_id,
    validate_label,
    validate_labels,
    validate_record_schema,
    verify_blob_sha1,
)


def test_repair_asterisk_id_replaces_redacted_id_with_null():
    line = '{"id": *****, "text": "x", "labels": []}'

    assert repair_asterisk_id(line) == '{"id": null, "text": "x", "labels": []}'


def test_repair_asterisk_id_leaves_a_normal_id_untouched():
    line = '{"id": 42, "text": "x", "labels": []}'

    assert repair_asterisk_id(line) == line


def test_parse_line_parses_well_formed_json_without_repair():
    line = '{"id": 1, "text": "Latanoprost qhs OU.", "labels": []}'

    record, was_repaired, reason = parse_line(line)

    assert record == {"id": 1, "text": "Latanoprost qhs OU.", "labels": []}
    assert was_repaired is False
    assert reason is None


def test_parse_line_repairs_asterisk_id_and_parses_successfully():
    line = '{"id": *****, "text": "Latanoprost qhs OU.", "labels": []}'

    record, was_repaired, reason = parse_line(line)

    assert record == {"id": None, "text": "Latanoprost qhs OU.", "labels": []}
    assert was_repaired is True
    assert reason is None


def test_parse_line_reports_unparseable_json_when_repair_does_not_help():
    line = '{"id": 1, "text": "unterminated'

    record, was_repaired, reason = parse_line(line)

    assert record is None
    assert was_repaired is False
    assert reason == "unparseable JSON"


def test_validate_record_schema_accepts_a_well_formed_record():
    record = {"text": "Latanoprost qhs OU.", "labels": [[0, 11, "DRUG"]]}

    assert validate_record_schema(record) is None


def test_validate_record_schema_rejects_missing_text():
    assert validate_record_schema({"labels": []}) == "missing or empty 'text'"


def test_validate_record_schema_rejects_non_list_labels():
    record = {"text": "Latanoprost qhs OU.", "labels": "not a list"}

    assert validate_record_schema(record) == "'labels' is not a list"


def test_validate_label_keeps_well_formed_label():
    cleaned, dropped = validate_label([0, 11, "DRUG"], text_len=20)

    assert cleaned == [0, 11, "DRUG"]
    assert dropped is None


def test_validate_label_rejects_corrupted_label_name():
    cleaned, dropped = validate_label([0, 11, "***"], text_len=20)

    assert cleaned is None
    assert dropped["reason"] == "corrupted label name"
    assert dropped["label_name"] == "***"


def test_validate_label_rejects_out_of_bounds_span():
    cleaned, dropped = validate_label([10, 50, "DRUG"], text_len=20)

    assert cleaned is None
    assert dropped["reason"] == "out-of-bounds span"
    assert dropped["label_name"] == "DRUG"


def test_validate_label_rejects_non_integer_span():
    cleaned, dropped = validate_label(["a", 11, "DRUG"], text_len=20)

    assert cleaned is None
    assert dropped["reason"] == "non-integer span"


def test_validate_label_rejects_unrecognized_label_name():
    cleaned, dropped = validate_label([0, 5, "NOT A REAL LABEL"], text_len=20)

    assert cleaned is None
    assert dropped["reason"] == "unrecognized label name"


def test_validate_labels_drops_only_the_bad_entry_and_keeps_the_rest():
    text = "Latanoprost qhs OU."
    raw_labels = [[0, 11, "DRUG"], [12, 15, "***"]]

    kept, dropped = validate_labels(text, raw_labels)

    assert kept == [[0, 11, "DRUG"]]
    assert len(dropped) == 1
    assert dropped[0]["reason"] == "corrupted label name"


def test_process_lines_counts_repaired_and_rejected_lines():
    lines = [
        '{"id": 1, "text": "Clean line.", "labels": [[0, 5, "DRUG"]]}',
        '{"id": *****, "text": "Repaired line.", "labels": []}',
        '{"id": 3, "text": "Broken beyond repair',
        '{"id": 4, "text": "Has a corrupted label.", "labels": [[0, 3, "***"]]}',
        '{"id": 5, "text": "Has an out of bounds label.", "labels": [[0, 500, "DRUG"]]}',
    ]

    result = process_lines(lines)

    assert result.total_non_blank_lines == 5
    assert result.parsed_without_repair == 3
    assert result.repaired_asterisk_id == 1
    assert len(result.rejected_records) == 1
    assert result.rejected_records[0]["reason"] == "unparseable JSON"
    assert len(result.valid_records) == 4
    assert len(result.dropped_labels) == 2
    assert {d["reason"] for d in result.dropped_labels} == {
        "corrupted label name",
        "out-of-bounds span",
    }


def test_process_lines_skips_blank_lines():
    lines = ['{"id": 1, "text": "x", "labels": []}', "", "   "]

    result = process_lines(lines)

    assert result.total_non_blank_lines == 1


def test_group_by_text_only_returns_groups_with_more_than_one_member():
    records = [
        {"source_line": 1, "text": "Unique.", "labels": []},
        {"source_line": 2, "text": "Repeated.", "labels": []},
        {"source_line": 3, "text": "Repeated.", "labels": []},
    ]

    groups = group_by_text(records)

    assert set(groups) == {"Repeated."}
    assert len(groups["Repeated."]) == 2


def test_classify_duplicate_group_distinguishes_exact_from_conflicting():
    same_labels = [
        {"source_line": 1, "text": "x", "labels": [[0, 1, "DRUG"]]},
        {"source_line": 2, "text": "x", "labels": [[0, 1, "DRUG"]]},
    ]
    different_labels = [
        {"source_line": 1, "text": "x", "labels": [[0, 1, "DRUG"]]},
        {"source_line": 2, "text": "x", "labels": [[0, 1, "ROUTE"]]},
    ]

    assert classify_duplicate_group(same_labels) == "exact_duplicate"
    assert classify_duplicate_group(different_labels) == "conflicting_duplicate"


def test_build_views_dedupes_exact_duplicate_text_and_labels():
    records = [
        {"source_line": 1, "text": "Repeated.", "labels": [[0, 1, "DRUG"]], "was_repaired": False},
        {"source_line": 5, "text": "Repeated.", "labels": [[0, 1, "DRUG"]], "was_repaired": False},
    ]

    original, deduplicated, stats = build_views(records)

    assert original == records
    assert len(deduplicated) == 1
    assert deduplicated[0]["source_line"] == 1
    assert deduplicated[0]["duplicate_of_lines"] == [5]
    assert stats["exact_duplicate_groups"] == 1
    assert stats["records_collapsed"] == 1
    assert stats["conflicting_duplicate_groups"] == 0


def test_build_views_preserves_both_variants_of_a_conflicting_duplicate():
    records = [
        {"source_line": 1, "text": "Repeated.", "labels": [[0, 1, "DRUG"]], "was_repaired": False},
        {"source_line": 5, "text": "Repeated.", "labels": [[0, 1, "ROUTE"]], "was_repaired": False},
    ]

    _original, deduplicated, stats = build_views(records)

    assert len(deduplicated) == 2
    assert all(r["conflict_group_size"] == 2 for r in deduplicated)
    assert {r["conflict_variant_index"] for r in deduplicated} == {0, 1}
    assert stats["conflicting_duplicate_groups"] == 1
    assert stats["records_kept_as_conflict_variants"] == 2


def test_build_views_passes_unique_record_through_unchanged():
    records = [{"source_line": 1, "text": "Alone.", "labels": [], "was_repaired": False}]

    _original, deduplicated, stats = build_views(records)

    assert deduplicated == records
    assert stats["exact_duplicate_groups"] == 0
    assert stats["conflicting_duplicate_groups"] == 0


def test_compute_label_mapping_report_flags_drug_use_adherence_drug_stop_as_unused():
    label_counts = {"DRUG": 5, "DRUG USE": 2, "ADHERENCE": 1, "DRUG STOP": 1}

    report = compute_label_mapping_report(label_counts)

    assert report["DRUG"]["maps_to"] == "drug"
    assert "status" not in report["DRUG"]
    for unused in ("DRUG USE", "ADHERENCE", "DRUG STOP"):
        assert report[unused]["maps_to"] is None
        assert report[unused]["status"] == "unused"


def test_compute_matching_coverage_counts_a_matched_and_an_unmatched_sentence():
    notes = ["Patient is taking latanoprost nightly for glaucoma."]
    records = [
        {"source_line": 1, "text": "Patient is taking latanoprost nightly for glaucoma."},
        {"source_line": 2, "text": "This sentence appears nowhere in any note at all."},
    ]

    coverage = compute_matching_coverage(records, notes, min_chars=15)

    assert coverage["eligible_sentences"] == 2
    assert coverage["matched_sentences"] == 1
    assert coverage["coverage_fraction"] == 0.5


def test_compute_matching_coverage_excludes_sentences_below_min_chars():
    notes = ["Short."]
    records = [{"source_line": 1, "text": "Short."}]

    coverage = compute_matching_coverage(records, notes, min_chars=15)

    assert coverage["eligible_sentences"] == 0
    assert coverage["matched_sentences"] == 0
    assert coverage["coverage_fraction"] == 0.0


def test_git_blob_sha1_matches_a_known_value():
    # Independently verified: the canonical `git hash-object` value for a file
    # containing "hello world\n" is 3b18e512dba79e4c8300dd08aeb37f8e728b8dad.
    assert git_blob_sha1(b"hello world\n") == "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"


def test_verify_blob_sha1_passes_on_match():
    content = b"hello world\n"
    verify_blob_sha1(content, "3b18e512dba79e4c8300dd08aeb37f8e728b8dad")


def test_verify_blob_sha1_raises_on_mismatch():
    with pytest.raises(GlaucomaDataError):
        verify_blob_sha1(b"hello world\n", "0000000000000000000000000000000000000000")
