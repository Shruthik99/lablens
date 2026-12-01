from lablens.ade_dose_eval import (
    _exact_dose_match,
    _find_reconstruction,
    _parse_dose,
    _partial_dose_match,
    _reconstructs_gold,
    _wrong_field_reason,
    aggregate_outcome_counts,
    build_run_data,
    classify_pair,
    evaluate_dose_breakdown,
    format_breakdown_report,
    format_case_details,
    is_qualitative,
    pair_gold_with_predicted,
    score_dose_sentence,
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


def gold(drug: str, dosage: str, drug_start: int = 0) -> dict:
    return {"drug": drug, "dosage": dosage, "drug_start": drug_start}


def make_record(drugs=(), dosages=()) -> dict:
    return {"id": 0, "text": "text", "drugs": list(drugs), "dosages": list(dosages)}


# --- _parse_dose / is_qualitative -------------------------------------------------


def test_parse_dose_splits_number_and_unit():
    assert _parse_dose("5 mg") == ("5", "mg")
    assert _parse_dose("1500 mg/m2") == ("1500", "mg/m2")


def test_parse_dose_handles_a_range():
    assert _parse_dose("40-60 mg/day") == ("40-60", "mg/day")


def test_parse_dose_handles_comma_grouped_numbers():
    assert _parse_dose("1,500 mg") == ("1500", "mg")


def test_parse_dose_returns_none_for_a_qualitative_string():
    assert _parse_dose("high-dose") is None


def test_is_qualitative_true_for_text_with_no_number():
    assert is_qualitative("high-dose") is True
    assert is_qualitative("OD") is True


def test_is_qualitative_false_for_a_numeric_dose():
    assert is_qualitative("5 mg") is False


# --- strict numeric matching (requirement 3) --------------------------------------


def test_exact_dose_match_requires_the_same_number_and_unit():
    assert _exact_dose_match("5 mg", "5 mg") is True


def test_exact_dose_match_rejects_a_different_number():
    assert _exact_dose_match("5 mg", "25 mg") is False


def test_exact_dose_match_rejects_a_different_unit():
    assert _exact_dose_match("5 mg", "5 mg/kg") is False


def test_partial_dose_match_is_same_number_different_unit():
    assert _partial_dose_match("5 mg", "5 mg/kg") is True


def test_partial_dose_match_is_false_when_numbers_differ():
    assert _partial_dose_match("5 mg", "25 mg") is False


def test_partial_dose_match_is_false_for_an_exact_match():
    """An exact match is "correct", not "partial" -- the two are mutually exclusive in
    classify_pair's priority order, but _partial_dose_match alone should still say False."""
    assert _partial_dose_match("5 mg", "5 mg") is False


# --- pair_gold_with_predicted ------------------------------------------------------


def test_pair_gold_with_predicted_matches_by_drug_name():
    pairs = pair_gold_with_predicted(
        [gold("aspirin", "81 mg")], [make_med("aspirin", strength="81 mg")]
    )

    assert len(pairs) == 1
    assert pairs[0][0]["drug"] == "aspirin"
    assert pairs[0][1].drug == "aspirin"


def test_pair_gold_with_predicted_is_none_when_drug_not_predicted():
    pairs = pair_gold_with_predicted([gold("aspirin", "81 mg")], [])

    assert pairs[0][1] is None


def test_pair_gold_with_predicted_orders_by_span_for_repeated_drug():
    """Two gold facts about the same drug, distinct spans, two predicted mentions in text
    order -- paired positionally, not by whichever order the gold rows happened to list."""
    gold_entries = [
        gold("carbamazepine", "4 g", drug_start=200),
        gold("carbamazepine", "10 g", drug_start=50),
    ]
    predicted = [
        make_med("carbamazepine", strength="10 g"),
        make_med("carbamazepine", strength="4 g"),
    ]

    pairs = pair_gold_with_predicted(gold_entries, predicted)

    # sorted by span: 10 g (span 50) first, 4 g (span 200) second
    assert pairs[0][0]["dosage"] == "10 g"
    assert pairs[0][1].strength == "10 g"
    assert pairs[1][0]["dosage"] == "4 g"
    assert pairs[1][1].strength == "4 g"


def test_pair_gold_with_predicted_clamps_extra_gold_facts_to_the_last_mention():
    """ADE sometimes attaches two facts (e.g. a qualitative one alongside a numeric one) to
    the very same drug mention -- only one predicted medication exists for it."""
    gold_entries = [gold("ara-c", "2 g/m2", drug_start=56), gold("ara-c", "high", drug_start=56)]
    predicted = [make_med("ara-c", strength="2 g/m2")]

    pairs = pair_gold_with_predicted(gold_entries, predicted)

    assert len(pairs) == 2
    assert pairs[0][1] is pairs[1][1] is predicted[0]


def test_pair_gold_with_predicted_matches_mitomycin_to_mitomycin_c():
    """Fuzzy drug identity (qualifier-stripped), not bare string equality: the real ADE
    case where the extractor finds "mitomycin" but gold says "mitomycin C"."""
    gold_entries = [gold("mitomycin C", "144 mg/m2")]
    predicted = [make_med("mitomycin", strength="144 mg/m2")]

    pairs = pair_gold_with_predicted(gold_entries, predicted)

    assert len(pairs) == 1
    assert pairs[0][1] is predicted[0]


def test_pair_gold_with_predicted_does_not_match_iron_to_iron_deficiency():
    gold_entries = [gold("iron deficiency", "high")]
    predicted = [make_med("iron")]

    pairs = pair_gold_with_predicted(gold_entries, predicted)

    assert pairs[0][1] is None


# --- classify_pair -----------------------------------------------------------------


def test_classify_pair_qualitative_gold_is_excluded_regardless_of_prediction():
    assert (
        classify_pair("high-dose", make_med("aspirin", strength="81 mg"), []) == "qualitative_gold"
    )


def test_classify_pair_correct_when_matched_drugs_field_has_the_exact_dose():
    assert classify_pair("81 mg", make_med("aspirin", strength="81 mg"), []) == "correct"


def test_classify_pair_missing_when_matched_drug_has_no_dose_fields():
    assert classify_pair("81 mg", make_med("aspirin"), []) == "missing"


def test_classify_pair_wrong_value_when_number_disagrees():
    assert classify_pair("81 mg", make_med("aspirin", strength="325 mg"), []) == "wrong_value"


def test_classify_pair_partial_when_number_matches_but_unit_does_not():
    assert classify_pair("5 mg/kg", make_med("gentamicin", strength="5 mg"), []) == "partial"


def test_classify_pair_drug_missed_when_no_match_and_dose_nowhere_else():
    assert classify_pair("81 mg", None, [make_med("metformin", strength="500 mg")]) == "drug_missed"


def test_classify_pair_attached_to_wrong_drug_when_dose_found_on_another_medication():
    other = [make_med("ibuprofen", strength="81 mg")]
    assert classify_pair("81 mg", None, other) == "attached_to_wrong_drug"


def test_classify_pair_attached_to_wrong_drug_even_when_matched_drug_was_found():
    """The matched drug exists but doesn't carry the dose; some other drug does."""
    matched = make_med("aspirin")
    other = [make_med("ibuprofen", strength="81 mg")]
    assert classify_pair("81 mg", matched, other) == "attached_to_wrong_drug"


# --- score_dose_sentence / evaluate_dose_breakdown ----------------------------------


def test_score_dose_sentence_counts_hits_and_excludes_qualitative_from_totals():
    record = make_record(dosages=[gold("aspirin", "81 mg"), gold("aspirin", "high-dose")])
    predicted = [make_med("aspirin", strength="81 mg")]

    result = score_dose_sentence(record, predicted)

    assert result["numeric_total"] == 1
    assert result["span_hits"] == 1
    assert result["pair_hits"] == 1
    assert result["outcome_counts"]["correct"] == 1
    assert result["outcome_counts"]["qualitative_gold"] == 1


def test_aggregate_outcome_counts_sums_across_sentences():
    results = [
        {"outcome_counts": {"correct": 1, "missing": 1}},
        {"outcome_counts": {"correct": 2}},
    ]

    assert aggregate_outcome_counts(results) == {"correct": 3, "missing": 1}


def test_evaluate_dose_breakdown_reports_both_new_metrics_and_the_supplementary_one():
    records = [make_record(dosages=[gold("aspirin", "81 mg")])]

    metrics = evaluate_dose_breakdown(records, lambda text: [make_med("aspirin", strength="81 mg")])

    assert metrics["drug_dose_pair_recall"] == 1.0
    assert metrics["dose_span_recall"] == 1.0
    assert metrics["relaxed_dose_accuracy"] == 1.0
    assert metrics["n_numeric_pairs"] == 1
    assert metrics["n_qualitative_pairs"] == 0


def test_evaluate_dose_breakdown_partial_does_not_count_as_a_pair_hit():
    records = [make_record(dosages=[gold("gentamicin", "5 mg/kg")])]

    metrics = evaluate_dose_breakdown(
        records, lambda text: [make_med("gentamicin", strength="5 mg")]
    )

    assert metrics["drug_dose_pair_recall"] == 0.0
    assert metrics["dose_span_recall"] == 0.0
    assert metrics["outcome_counts"]["partial"] == 1


def test_build_run_data_includes_dev_split_and_outcome_counts():
    metrics = evaluate_dose_breakdown(
        [make_record(dosages=[gold("aspirin", "81 mg")])],
        lambda text: [make_med("aspirin", strength="81 mg")],
    )

    run_data = build_run_data(
        "rules",
        metrics,
        sentences_sha256="deadbeef",
        split_file_sha256="cafef00d",
        git_commit="abc123",
    )

    assert run_data["params"]["split"] == "dev"
    assert run_data["params"]["analysis"] == "dose_breakdown"
    assert run_data["metrics"]["outcome_correct"] == 1
    assert run_data["metrics"]["drug_dose_pair_recall"] == 1.0


# --- _reconstructs_gold / wrong_field (requirement 2) -----------------------------


def test_reconstructs_gold_true_when_two_own_fields_concatenate_to_gold():
    med = make_med("azathioprine", strength="10 mg", frequency="/day")

    assert _reconstructs_gold("10 mg/day", med) is True


def test_reconstructs_gold_false_when_no_combination_matches():
    med = make_med("gentamicin", strength="5 mg")

    assert _reconstructs_gold("5 mg/kg", med) is False


def test_find_reconstruction_names_the_two_fields_used():
    med = make_med("azathioprine", strength="10 mg", frequency="/day")

    assert _find_reconstruction("10 mg/day", med) == ("strength", "frequency")


def test_find_reconstruction_none_when_not_reconstructible():
    med = make_med("gentamicin", strength="5 mg")

    assert _find_reconstruction("5 mg/kg", med) is None


def test_find_reconstruction_requires_the_full_gold_text_not_just_the_number():
    """A coincidentally-matching number is not enough: "25 mg" + "once daily" must not be
    read as reconstructing an unrelated gold value that merely starts with 25."""
    med = make_med("drugx", strength="25 mg", frequency="once daily")

    assert _find_reconstruction("250 mg", med) is None


def test_wrong_field_reason_verbatim_in_secondary_field():
    """The dose is found whole in frequency alone -- not a split, a straight misplacement."""
    med = make_med("insulin", frequency="4 times per day")

    assert (
        _wrong_field_reason("4 times per day", med)
        == "found verbatim in frequency (not strength/dosage)"
    )


def test_wrong_field_reason_reconstructed_from_two_fields():
    med = make_med("azathioprine", strength="10 mg", frequency="/day")

    assert (
        _wrong_field_reason("10 mg/day", med) == "exactly reconstructed from strength + frequency"
    )


def test_classify_pair_wrong_field_when_dose_split_across_strength_and_frequency():
    """The motivating example: gold "10 mg/day" vs strength "10 mg" + frequency "/day" --
    not "correct" (neither field alone has it), not "partial" (the combination reconstructs
    gold exactly)."""
    med = make_med("azathioprine", strength="10 mg", frequency="/day")

    assert classify_pair("10 mg/day", med, []) == "wrong_field"


def test_classify_pair_wrong_field_when_dose_is_in_frequency_instead_of_strength():
    med = make_med("aspirin", frequency="5 mg")

    assert classify_pair("5 mg", med, []) == "wrong_field"


def test_classify_pair_still_partial_when_nothing_reconstructs_gold():
    """Regression: a genuine unit mismatch with no reconstruction available stays
    "partial", not "wrong_field"."""
    med = make_med("gentamicin", strength="5 mg")

    assert classify_pair("5 mg/kg", med, []) == "partial"


def test_classify_pair_correct_still_wins_over_wrong_field():
    """If the dose is in strength directly, it's "correct" even if some other field also
    happens to be present."""
    med = make_med("aspirin", strength="81 mg", frequency="daily")

    assert classify_pair("81 mg", med, []) == "correct"


# --- conditional dose accuracy (requirement 1) ------------------------------------


def test_score_dose_sentence_tracks_drug_found_for_conditional_accuracy():
    record = make_record(dosages=[gold("aspirin", "81 mg"), gold("metformin", "500 mg")])
    predicted = [make_med("aspirin", strength="81 mg")]  # metformin not predicted at all

    result = score_dose_sentence(record, predicted)

    assert result["drug_found_total"] == 1
    assert result["drug_found_hits"] == 1


def test_score_dose_sentence_drug_found_but_wrong_is_not_a_hit():
    record = make_record(dosages=[gold("aspirin", "81 mg")])
    predicted = [make_med("aspirin", strength="325 mg")]

    result = score_dose_sentence(record, predicted)

    assert result["drug_found_total"] == 1
    assert result["drug_found_hits"] == 0


def test_evaluate_dose_breakdown_conditional_accuracy_excludes_drug_missed():
    """One pair is drug_missed (excluded from the conditional denominator entirely), one
    pair is correct -- conditional accuracy is 1.0, not 0.5."""
    records = [
        {"id": 0, "text": "aspirin sentence", "drugs": [], "dosages": [gold("aspirin", "81 mg")]},
        {
            "id": 1,
            "text": "metformin sentence",
            "drugs": [],
            "dosages": [gold("metformin", "500 mg")],
        },
    ]

    def extract_fn(text):
        # aspirin found correctly in the first sentence; metformin never predicted
        return [make_med("aspirin", strength="81 mg")] if text == "aspirin sentence" else []

    metrics = evaluate_dose_breakdown(records, extract_fn)

    assert metrics["n_drug_found_pairs"] == 1
    assert metrics["conditional_dose_accuracy"] == 1.0
    assert metrics["drug_dose_pair_recall"] == 0.5


def test_attached_to_wrong_drug_with_no_match_is_not_counted_as_drug_found():
    """Regression for the real carboplatin/CBDCA case: one gold drug (ibuprofen) is never
    predicted at all, but its exact dose is found on a different predicted drug (aspirin).
    That's attached_to_wrong_drug, and -- because the gold drug's own mention was never
    predicted -- it must NOT count toward n_drug_found_pairs (29 - drug_missed is not
    always the right denominator; attached_to_wrong_drug can also mean "not found")."""
    record = make_record(dosages=[gold("ibuprofen", "60 mg")])
    predicted = [make_med("aspirin", strength="60 mg")]

    result = score_dose_sentence(record, predicted)

    assert result["outcome_counts"] == {"attached_to_wrong_drug": 1}
    assert result["drug_found_total"] == 0
    assert result["attached_drug_not_found"] == 1


def test_evaluate_dose_breakdown_drug_found_pairs_excludes_unmatched_attached_to_wrong_drug():
    records = [
        {"id": 0, "text": "aspirin sentence", "drugs": [], "dosages": [gold("aspirin", "81 mg")]},
        {
            "id": 1,
            "text": "ibuprofen sentence",
            "drugs": [],
            "dosages": [gold("ibuprofen", "60 mg")],
        },
    ]

    def extract_fn(text):
        # ibuprofen is never predicted in its own sentence; aspirin (a different drug) is
        # predicted there instead, with exactly ibuprofen's gold dose -- so ibuprofen's
        # pair is attached_to_wrong_drug, with its own drug mention never found either.
        return [make_med("aspirin", strength="81 mg" if text == "aspirin sentence" else "60 mg")]

    metrics = evaluate_dose_breakdown(records, extract_fn)

    assert metrics["n_numeric_pairs"] == 2
    assert metrics["outcome_counts"]["correct"] == 1  # aspirin
    assert metrics["outcome_counts"]["attached_to_wrong_drug"] == 1  # ibuprofen's 60 mg, on aspirin
    assert metrics["n_drug_found_pairs"] == 1  # only aspirin's own pair counts
    assert metrics["n_attached_drug_not_found"] == 1  # ibuprofen itself was never found


def test_format_breakdown_report_shows_the_drug_found_reconciliation():
    record = make_record(dosages=[gold("ibuprofen", "60 mg")])
    metrics = evaluate_dose_breakdown(
        [record], lambda text: [make_med("aspirin", strength="60 mg")]
    )

    report = format_breakdown_report("dev", metrics)

    assert "0 of 1 numeric pairs" in report
    assert "1 of the attached_to_wrong_drug pairs" in report


# --- format_case_details (requirement 4) ------------------------------------------


def test_format_case_details_includes_only_the_requested_outcomes():
    cases = [
        {
            "text": "sentence a",
            "gold_drug": "aspirin",
            "gold_dosage": "325 mg",
            "outcome": "wrong_value",
            "predicted_drug": "aspirin",
            "predicted_fields": {
                "strength": "81 mg",
                "dosage": None,
                "frequency": None,
                "duration": None,
            },
            "wrong_field_reason": None,
        },
        {
            "text": "sentence b",
            "gold_drug": "metformin",
            "gold_dosage": "500 mg",
            "outcome": "correct",
            "predicted_drug": "metformin",
            "predicted_fields": {
                "strength": "500 mg",
                "dosage": None,
                "frequency": None,
                "duration": None,
            },
            "wrong_field_reason": None,
        },
    ]

    report = format_case_details(cases, outcomes=("wrong_value",))

    assert "sentence a" in report
    assert "sentence b" not in report
    assert "wrong_value (1)" in report


def test_format_case_details_shows_drug_not_found_when_unmatched():
    cases = [
        {
            "text": "sentence a",
            "gold_drug": "metformin",
            "gold_dosage": "500 mg",
            "outcome": "drug_missed",
            "predicted_drug": None,
            "predicted_fields": None,
            "wrong_field_reason": None,
        }
    ]

    report = format_case_details(cases, outcomes=("drug_missed",))

    assert "drug not found" in report


def test_format_case_details_shows_the_wrong_field_reason():
    cases = [
        {
            "text": "sentence a",
            "gold_drug": "azathioprine",
            "gold_dosage": "10 mg/day",
            "outcome": "wrong_field",
            "predicted_drug": "azathioprine",
            "predicted_fields": {
                "strength": "10 mg",
                "dosage": None,
                "frequency": "/day",
                "duration": None,
            },
            "wrong_field_reason": "exactly reconstructed from strength + frequency",
        }
    ]

    report = format_case_details(cases, outcomes=("wrong_field",))

    assert "exactly reconstructed from strength + frequency" in report


def test_evaluate_dose_breakdown_includes_cases_for_every_pair():
    records = [make_record(dosages=[gold("aspirin", "81 mg"), gold("aspirin", "high-dose")])]

    metrics = evaluate_dose_breakdown(records, lambda text: [make_med("aspirin", strength="81 mg")])

    assert len(metrics["cases"]) == 2
