import json

from lablens.data_quality import (
    _run_suite,
    build_ade_frame,
    build_ade_suite,
    build_glaucoma_frame,
    build_glaucoma_label_frame,
    build_glaucoma_label_suite,
    build_glaucoma_suite,
    build_synthetic_frame,
    build_synthetic_suite,
    build_t5_frame,
    build_t5_suite,
    compare_synthetic_stats,
    compare_t5_stats,
    compute_ade_quality_stats,
    compute_synthetic_quality_stats,
    compute_t5_quality_stats,
)
from lablens.glaucoma_data import LABEL_FIELD_MAP


def _write_lines(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


T5_THRESHOLDS = {
    "input_length_min": 1,
    "input_length_max": 1000,
    "target_length_min": 1,
    "target_length_max": 1000,
    "n_medications_min": 0,
    "n_medications_max": 10,
}
ADE_THRESHOLDS = {
    "text_length_min": 1,
    "text_length_max": 1000,
    "n_drugs_max": 10,
    "n_dosages_max": 10,
}
GLAUCOMA_THRESHOLDS = {
    "text_length_min": 1,
    "text_length_max": 1000,
    "n_labels_max": 5,
    "max_span_length": 100,
}
SYNTHETIC_THRESHOLDS = {
    "text_length_min": 1,
    "text_length_max": 1000,
    "n_medications_max": 10,
    "n_non_prescriptions_max": 10,
    "n_distinct_drugs_max": 10,
}


# --- passing case ---------------------------------------------------------------


def test_synthetic_suite_passes_for_well_formed_documents(tmp_path):
    path = tmp_path / "documents_train.jsonl"
    _write_lines(
        path,
        [
            {
                "doc_id": "synth-train-0000",
                "family": "discharge_numbered_list",
                "text": "Discharge Medications:\n1. Lisinopril 10 mg PO daily\n",
                "medications": [{"drug": "Lisinopril"}],
                "non_prescriptions": [],
            },
            {
                "doc_id": "synth-train-0001",
                "family": "narrative_plan",
                "text": "The patient will continue atorvastatin 40 mg PO daily.\n",
                "medications": [{"drug": "atorvastatin"}],
                "non_prescriptions": [],
            },
        ],
    )
    empty_test_path = tmp_path / "documents_test.jsonl"
    empty_test_path.write_text("", encoding="utf-8")

    df = build_synthetic_frame(path, empty_test_path)
    result = _run_suite(
        df, build_synthetic_suite(SYNTHETIC_THRESHOLDS), asset_name="synthetic_pass_test"
    )

    assert result.success is True


def test_t5_suite_passes_for_well_formed_examples(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_lines(
        train,
        [
            {"input": "note text about metformin", "target": "drug: metformin | strength: 500 mg"},
            {"input": "note text with no medications", "target": "none"},
        ],
    )
    _write_lines(val, [{"input": "another note", "target": "drug: aspirin"}])

    df = build_t5_frame(train, val)
    result = _run_suite(df, build_t5_suite(T5_THRESHOLDS), asset_name="t5_pass_test")

    assert result.success is True


# --- missing-value case ---------------------------------------------------------


def test_ade_suite_fails_when_drugs_field_is_missing(tmp_path):
    path = tmp_path / "sentences.jsonl"
    _write_lines(
        path,
        [
            {"id": 0, "text": "A reaction occurred.", "drugs": ["aspirin"], "dosages": []},
            {"id": 1, "text": "Another reaction.", "dosages": []},  # drugs missing -> NaN
        ],
    )

    df = build_ade_frame(path)
    result = _run_suite(df, build_ade_suite(ADE_THRESHOLDS), asset_name="ade_missing_test")

    assert result.success is False
    # result_format=BASIC must never leak sentence text into the result.
    result_text = json.dumps(result.to_json_dict())
    assert "A reaction occurred." not in result_text
    assert "Another reaction." not in result_text


# --- outlier case ----------------------------------------------------------------


def test_glaucoma_suite_fails_for_abnormally_many_labels(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    many_labels = [[0, 1, "DRUG"]] * 50
    _write_lines(
        path, [{"source_line": 1, "text": "x" * 60, "labels": many_labels, "was_repaired": False}]
    )

    df = build_glaucoma_frame(path)
    result = _run_suite(
        df, build_glaucoma_suite(GLAUCOMA_THRESHOLDS), asset_name="glaucoma_outlier_test"
    )

    assert result.success is False


def test_glaucoma_label_suite_fails_for_unrecognized_label_name(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    _write_lines(
        path,
        [
            {
                "source_line": 1,
                "text": "Latanoprost qhs OU.",
                "labels": [[0, 11, "FOO"]],
                "was_repaired": False,
            }
        ],
    )

    label_df = build_glaucoma_label_frame(path)
    result = _run_suite(
        label_df,
        build_glaucoma_label_suite(GLAUCOMA_THRESHOLDS),
        asset_name="glaucoma_label_fail_test",
    )

    assert result.success is False
    # RESULT_FORMAT (partial_unexpected_count=0) must suppress sample values even for
    # this, the one column with real string values -- "FOO" must never appear in the
    # result, only its count. Pins the exact GX behavior found during implementation:
    # result_format="BASIC" alone still populates partial_unexpected_list in GX Core
    # 1.25.0; only passing it via ValidationDefinition.run(result_format=...) with
    # partial_unexpected_count=0 empties it.
    failed = next(r for r in result.results if not r.success)
    assert failed.result.get("partial_unexpected_list") == []
    assert failed.result.get("unexpected_count") == 1
    assert "FOO" not in json.dumps(result.to_json_dict())


def test_glaucoma_label_suite_passes_for_known_label_names(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    _write_lines(
        path,
        [
            {
                "source_line": 1,
                "text": "Latanoprost qhs OU.",
                "labels": [[0, 11, "DRUG"]],
                "was_repaired": False,
            }
        ],
    )

    label_df = build_glaucoma_label_frame(path)
    result = _run_suite(
        label_df,
        build_glaucoma_label_suite(GLAUCOMA_THRESHOLDS),
        asset_name="glaucoma_label_pass_test",
    )

    assert result.success is True
    assert "DRUG" in LABEL_FIELD_MAP  # sanity: reusing the real vocabulary, not a copy


# --- drift case ------------------------------------------------------------------


def test_compare_t5_stats_flags_count_and_share_drift_beyond_tolerance():
    baseline = {
        "count": 100,
        "length": {
            "input_length": {"p50": 200.0, "p90": 400.0},
            "target_length": {"p50": 50.0, "p90": 90.0},
        },
        "share_with_medications": 0.9,
    }
    current = {
        "count": 60,  # 40% drop
        "length": {
            "input_length": {"p50": 202.0, "p90": 405.0},
            "target_length": {"p50": 50.0, "p90": 90.0},
        },
        "share_with_medications": 0.5,  # 40-point drop
    }
    tolerances = {"count_rel_tol": 0.2, "length_quantile_abs_tol": 10, "share_abs_tol": 0.05}

    violations = compare_t5_stats(current, baseline, tolerances)

    assert any("t5.count" in v for v in violations)
    assert any("t5.share_with_medications" in v for v in violations)
    assert not any("input_length" in v for v in violations)  # within tolerance


def test_compare_synthetic_stats_flags_count_drift_beyond_tolerance():
    baseline = {"count": 200, "length": {"text_length": {"p50": 100.0}}}
    current = {"count": 100, "length": {"text_length": {"p50": 100.0}}}  # 50% drop
    tolerances = {"count_rel_tol": 0.1, "length_quantile_abs_tol": 5}

    violations = compare_synthetic_stats(current, baseline, tolerances)

    assert any("synthetic.count" in v for v in violations)


def test_compare_synthetic_stats_passes_within_tolerance():
    baseline = {"count": 200, "length": {"text_length": {"p50": 100.0}}}
    current = dict(baseline)
    tolerances = {"count_rel_tol": 0.1, "length_quantile_abs_tol": 5}

    assert compare_synthetic_stats(current, baseline, tolerances) == []


def test_compare_t5_stats_passes_within_tolerance():
    baseline = {
        "count": 100,
        "length": {
            "input_length": {"p50": 200.0, "p90": 400.0},
            "target_length": {"p50": 50.0, "p90": 90.0},
        },
        "share_with_medications": 0.9,
    }
    current = dict(baseline)  # identical -- no drift
    tolerances = {"count_rel_tol": 0.2, "length_quantile_abs_tol": 10, "share_abs_tol": 0.05}

    assert compare_t5_stats(current, baseline, tolerances) == []


# --- stats never contain record text ----------------------------------------------


def test_compute_ade_quality_stats_never_contains_sentence_text(tmp_path):
    path = tmp_path / "sentences.jsonl"
    marker = "UNIQUE_MARKER_TOKEN_DO_NOT_LEAK"
    _write_lines(path, [{"id": 0, "text": marker, "drugs": ["aspirin"], "dosages": []}])

    df = build_ade_frame(path)
    stats = compute_ade_quality_stats(df)

    assert marker not in json.dumps(stats)


def test_compute_synthetic_quality_stats_never_contains_document_text(tmp_path):
    path = tmp_path / "documents_train.jsonl"
    marker = "UNIQUE_MARKER_TOKEN_DO_NOT_LEAK"
    _write_lines(
        path,
        [
            {
                "doc_id": "synth-train-0000",
                "family": "discharge_numbered_list",
                "text": marker,
                "medications": [{"drug": "aspirin"}],
                "non_prescriptions": [],
            }
        ],
    )
    empty_test_path = tmp_path / "documents_test.jsonl"
    empty_test_path.write_text("", encoding="utf-8")

    df = build_synthetic_frame(path, empty_test_path)
    stats = compute_synthetic_quality_stats(df)

    assert marker not in json.dumps(stats)


def test_compute_t5_quality_stats_counts_and_null_rate(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_lines(
        train,
        [
            {"input": "note text", "target": "drug: metformin"},
            {"input": "note text", "target": "none"},
        ],
    )
    _write_lines(val, [{"input": "note text"}])  # missing target -> NaN

    df = build_t5_frame(train, val)
    stats = compute_t5_quality_stats(df)

    assert stats["count"] == 3
    assert stats["null_rate"]["target_length"] == 1 / 3
    assert stats["share_with_medications"] == 0.5  # 1 of 2 parseable examples has a medication
