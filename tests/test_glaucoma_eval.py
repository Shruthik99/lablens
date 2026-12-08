from lablens.glaucoma_eval import (
    build_run_data,
    classify_span_match,
    evaluate_view,
    locate_all_spans,
    locate_span,
    score_drug_sentence,
    score_field_span_extraction,
    score_linking_sentence,
    single_drug_records,
    span_overlap,
    unmapped_label_counts,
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


def make_record(source_line=1, text="text", labels=(), dup_group_key=None):
    record = {"source_line": source_line, "text": text, "labels": list(labels)}
    if dup_group_key is not None:
        record["_dup_group_key"] = dup_group_key
    return record


# --- locate_span / locate_all_spans ---


def test_locate_span_finds_whole_word_match():
    assert locate_span("Patient on latanoprost qhs OU.", "latanoprost") == (11, 22)


def test_locate_span_none_when_not_found():
    assert locate_span("Patient on latanoprost qhs OU.", "timolol") is None


def test_locate_span_numeric_boundary_guards_against_substring():
    # "5" must not match inside "25 mg"
    assert locate_span("Dose is 25 mg daily.", "5 mg", numeric=True) is None


def test_locate_span_numeric_matches_exact_number_and_unit():
    assert locate_span("Dose is 5 mg daily.", "5 mg", numeric=True) == (8, 12)


def test_locate_all_spans_finds_every_occurrence():
    spans = locate_all_spans("timolol then more timolol.", "timolol")
    assert spans == [(0, 7), (18, 25)]


# --- classify_span_match ---


def test_classify_span_match_exact():
    assert classify_span_match((0, 7), (0, 7)) == "exact"


def test_classify_span_match_partial_on_overlap():
    assert classify_span_match((0, 7), (3, 10)) == "partial"


def test_classify_span_match_miss_on_no_overlap():
    assert classify_span_match((0, 7), (10, 15)) == "miss"


def test_classify_span_match_miss_when_predicted_none():
    assert classify_span_match((0, 7), None) == "miss"


def test_span_overlap_true_and_false():
    assert span_overlap((0, 7), (5, 10))
    assert not span_overlap((0, 7), (7, 10))


# --- score_drug_sentence ---


def test_score_drug_sentence_recall_and_precision():
    text = "Patient started on latanoprost and timolol."
    record = make_record(text=text, labels=[[19, 30, "DRUG"], [35, 42, "DRUG"]])
    predicted = [make_med("latanoprost", start=19, end=30), make_med("aspirin", start=0, end=7)]

    result = score_drug_sentence(record, predicted)

    assert result["recall_hits"] == 1
    assert result["recall_total"] == 2
    assert result["precision_hits"] == 1
    assert result["precision_total"] == 2
    assert result["unmatched_predictions"] == 1


def test_score_drug_sentence_exact_span_credit():
    text = "Patient started on latanoprost daily."
    record = make_record(text=text, labels=[[19, 30, "DRUG"]])
    predicted = [make_med("latanoprost")]

    result = score_drug_sentence(record, predicted)

    assert result["exact_span_hits"] == 1
    assert result["partial_span_hits"] == 1
    assert result["span_total"] == 1


# --- score_field_span_extraction (drug-independent) ---


def test_score_field_span_extraction_hits_regardless_of_which_drug():
    text = "Timolol and latanoprost 0.005% daily."
    record = make_record(text=text, labels=[[24, 30, "STRENGTH"]])
    # predicted strength attached to a different Medication object than the gold drug --
    # span extraction doesn't care, only span extraction cares where it belongs.
    predicted = [make_med("timolol"), make_med("latanoprost", strength="0.005%")]

    result = score_field_span_extraction(record, predicted, "STRENGTH")

    assert result["exact_hits"] == 1
    assert result["gold_total"] == 1


def test_score_field_span_extraction_misses_when_absent():
    text = "Timolol daily."
    record = make_record(text=text, labels=[])
    result = score_field_span_extraction(record, [make_med("timolol")], "ROUTE")
    assert result["gold_total"] == 0
    assert result["exact_hits"] == 0


# --- single_drug_records / score_linking_sentence ---


def test_single_drug_records_filters_to_exactly_one_drug_label():
    one_drug = make_record(source_line=1, text="t", labels=[[0, 1, "DRUG"]])
    two_drugs = make_record(source_line=2, text="tt", labels=[[0, 1, "DRUG"], [1, 2, "DRUG"]])
    no_drugs = make_record(source_line=3, text="n", labels=[])

    result = single_drug_records([one_drug, two_drugs, no_drugs])

    assert [r["source_line"] for r in result] == [1]


def test_score_linking_sentence_only_credits_the_matched_drugs_own_field():
    text = "Latanoprost 0.005% daily."
    record = make_record(text=text, labels=[[0, 11, "DRUG"], [12, 18, "STRENGTH"]])
    # The identity-matched drug (latanoprost) carries the right strength -- should hit.
    predicted = [make_med("latanoprost", strength="0.005%")]

    result = score_linking_sentence(record, predicted, "STRENGTH")

    assert result["exact_hits"] == 1
    assert result["gold_total"] == 1


def test_score_linking_sentence_misses_when_matched_drug_lacks_field():
    text = "Latanoprost 0.005% daily."
    record = make_record(text=text, labels=[[0, 11, "DRUG"], [12, 18, "STRENGTH"]])
    predicted = [make_med("latanoprost")]  # no strength set

    result = score_linking_sentence(record, predicted, "STRENGTH")

    assert result["exact_hits"] == 0
    assert result["gold_total"] == 1


# --- unmapped_label_counts ---


def test_unmapped_label_counts_reports_drug_use_adherence_drug_stop_only():
    records = [
        make_record(
            source_line=1,
            text="t",
            labels=[[0, 1, "DRUG USE"], [0, 1, "ADHERENCE"], [0, 1, "DRUG"]],
        )
    ]
    counts = unmapped_label_counts(records)
    assert counts == {"DRUG USE": 1, "ADHERENCE": 1, "DRUG STOP": 0}


# --- evaluate_view end-to-end (stub extractor) ---


def test_evaluate_view_end_to_end_with_stub_extractor():
    records = [
        make_record(
            source_line=1,
            text="Latanoprost 0.005% daily.",
            labels=[[0, 11, "DRUG"], [12, 18, "STRENGTH"]],
            dup_group_key="1",
        ),
        make_record(
            source_line=2,
            text="Timolol BID OU.",
            labels=[[0, 7, "DRUG"]],
            dup_group_key="2",
        ),
    ]

    def stub_extract(text):
        if "Latanoprost" in text:
            return [make_med("latanoprost", strength="0.005%", start=0, end=len(text))]
        return []

    metrics = evaluate_view(records, stub_extract)

    assert metrics["n_sentences"] == 2
    assert metrics["drug"]["n_gold_drugs"] == 2
    assert metrics["drug"]["recall"] == 0.5
    assert metrics["fields"]["STRENGTH"]["n_gold"] == 1
    assert metrics["fields"]["STRENGTH"]["exact_hits"] == 1
    assert metrics["n_single_drug_sentences"] == 2
    assert len(metrics["per_sentence"]) == 2
    assert all("id" in r for r in metrics["per_sentence"])


# --- build_run_data key shapes ---


def test_build_run_data_includes_exclusion_and_ci_keys():
    records = [
        make_record(
            source_line=1,
            text="Latanoprost daily.",
            labels=[[0, 11, "DRUG"]],
            dup_group_key="1",
        )
    ]
    metrics = evaluate_view(records, lambda text: [make_med("latanoprost")])
    exclusion_stats = {"conflicting_groups_excluded": 0, "original_records_excluded": 0}

    run_data = build_run_data(
        "rules",
        "deduplicated",
        "full",
        metrics,
        exclusion_stats,
        sentences_sha256="abc123",
        git_commit=None,
    )

    assert run_data["params"]["dataset"] == "glaucoma_med_dataset"
    assert run_data["params"]["conflicting_groups_excluded"] == 0
    assert "drug_recall" in run_data["metrics"]
    assert "n_unmapped_drug_use" in run_data["metrics"]


# --- run_label / grounding plumbing (shared with ade_eval.py via build_extract_fn) ---


def test_save_run_record_defaults_run_label_and_grounding_to_none(tmp_path):
    from lablens.glaucoma_eval import load_run_record, save_run_record

    records = [make_record(source_line=1, text="t", labels=[[0, 1, "DRUG"]], dup_group_key="1")]
    metrics = evaluate_view(records, lambda text: [make_med("t")])
    path = tmp_path / "rules_deduplicated_full_abc.json"

    save_run_record(
        path,
        extractor="rules",
        view="deduplicated",
        sample_label="full",
        fingerprint="abc",
        metrics=metrics,
    )
    loaded = load_run_record(path)

    assert loaded["run_label"] is None
    assert loaded["grounding"] is None


def test_save_run_record_stores_run_label_and_grounding(tmp_path):
    from lablens.glaucoma_eval import load_run_record, save_run_record

    records = [make_record(source_line=1, text="t", labels=[[0, 1, "DRUG"]], dup_group_key="1")]
    metrics = evaluate_view(records, lambda text: [make_med("t")])
    path = tmp_path / "t5_v2_deduplicated_full_abc.json"
    grounding = {
        "ungrounded_drugs": 1,
        "ungrounded_values": 0,
        "rescued_drugs": 0,
        "parse_failures": 0,
        "duplicates_removed": 0,
    }

    save_run_record(
        path,
        extractor="t5",
        view="deduplicated",
        sample_label="full",
        fingerprint="abc",
        metrics=metrics,
        run_label="v2",
        grounding=grounding,
    )
    loaded = load_run_record(path)

    assert loaded["run_label"] == "v2"
    assert loaded["grounding"] == grounding


def test_build_run_data_includes_run_label_and_flattened_grounding_metrics():
    records = [
        make_record(
            source_line=1, text="Latanoprost daily.", labels=[[0, 11, "DRUG"]], dup_group_key="1"
        )
    ]
    metrics = evaluate_view(records, lambda text: [make_med("latanoprost")])
    exclusion_stats = {"conflicting_groups_excluded": 0, "original_records_excluded": 0}
    grounding = {
        "ungrounded_drugs": 1,
        "ungrounded_values": 2,
        "rescued_drugs": 0,
        "parse_failures": 0,
        "duplicates_removed": 0,
    }

    run_data = build_run_data(
        "t5",
        "deduplicated",
        "full",
        metrics,
        exclusion_stats,
        sentences_sha256="abc",
        git_commit=None,
        run_label="v2",
        grounding=grounding,
    )

    assert run_data["params"]["run_label"] == "v2"
    assert run_data["metrics"]["grounding_ungrounded_drugs"] == 1
    assert run_data["metrics"]["grounding_ungrounded_values"] == 2


def test_format_report_includes_grounding_line_when_given():
    from lablens.glaucoma_eval import format_report

    records = [make_record(source_line=1, text="t", labels=[[0, 1, "DRUG"]], dup_group_key="1")]
    metrics = evaluate_view(records, lambda text: [make_med("t")])
    exclusion_stats = {"conflicting_groups_excluded": 0, "original_records_excluded": 0}
    grounding = {
        "ungrounded_drugs": 3,
        "ungrounded_values": 0,
        "rescued_drugs": 0,
        "parse_failures": 0,
        "duplicates_removed": 0,
    }

    report = format_report("deduplicated", metrics, exclusion_stats, grounding)

    assert "ungrounded_drugs=3" in report


def test_format_report_omits_grounding_line_by_default():
    from lablens.glaucoma_eval import format_report

    records = [make_record(source_line=1, text="t", labels=[[0, 1, "DRUG"]], dup_group_key="1")]
    metrics = evaluate_view(records, lambda text: [make_med("t")])
    exclusion_stats = {"conflicting_groups_excluded": 0, "original_records_excluded": 0}

    report = format_report("deduplicated", metrics, exclusion_stats)

    assert "Grounding" not in report
