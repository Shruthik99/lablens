import json

from lablens.t5_format import parse_medications
from lablens.t5_mix import (
    SOURCE_REAL,
    SOURCE_SYNTHETIC_ABBREV,
    SOURCE_SYNTHETIC_LAYOUT,
    abbreviation_budget,
    build_mix_report,
    count_tokens,
    document_to_example,
    load_jsonl,
    take_fitting_examples,
    target_synthetic_count,
    write_jsonl,
)


def _document(doc_id, text, medications):
    return {"doc_id": doc_id, "text": text, "medications": medications}


def _med(drug, **fields):
    base = {
        "drug": drug,
        "strength": None,
        "dosage": None,
        "route": None,
        "frequency": None,
        "duration": None,
        # Fields the target format must drop:
        "generic": "ignored",
        "evidence": "ignored",
        "start": 0,
        "end": 1,
    }
    base.update(fields)
    return base


# --- document_to_example ---


def test_document_becomes_a_prefixed_input_and_a_parseable_target():
    doc = _document("d1", "HCTZ 25 mg PO daily", [_med("HCTZ", strength="25 mg", route="PO")])

    example = document_to_example(doc)

    assert example["input"] == "extract medications: HCTZ 25 mg PO daily"
    parsed = parse_medications(example["target"])
    assert parsed == [
        {
            "drug": "HCTZ",
            "strength": "25 mg",
            "dosage": None,
            "route": "PO",
            "frequency": None,
            "duration": None,
        }
    ]


def test_abbreviated_drug_values_reach_the_target_unexpanded():
    """ "Drug values stay as written": the target must carry the abbreviation, never the
    `generic` expansion that travels beside it."""
    doc = _document("d1", "FeSO4 325 mg PO daily", [_med("FeSO4", generic="ferrous sulfate")])

    target = document_to_example(doc)["target"]

    assert "FeSO4" in target
    assert "ferrous sulfate" not in target


def test_a_document_with_no_medications_becomes_the_none_target():
    assert document_to_example(_document("d1", "No medications.", []))["target"] == "none"


def test_truncation_is_applied_to_the_input_when_given():
    doc = _document("d1", "x" * 100, [_med("HCTZ")])

    example = document_to_example(doc, truncate=lambda text: text[:20])

    assert example["input"] == ("extract medications: " + "x" * 100)[:20]


# --- selection ---


def test_target_synthetic_count_is_one_per_four_real():
    assert target_synthetic_count(450, 0.25) == 113
    assert target_synthetic_count(0, 0.25) == 0


def test_target_synthetic_count_rounds_halves_up_not_to_even():
    """round() would send 112.5 to 112 but 113.5 to 114; a count that depends on the
    parity of a number nobody chose is a confusing thing to find in a data report."""
    assert target_synthetic_count(450, 0.25) == 113  # 112.5
    assert target_synthetic_count(454, 0.25) == 114  # 113.5


def test_abbreviation_budget_is_capped_by_its_own_limit():
    assert abbreviation_budget(50, n_target=113, n_abbrev_train=30) == 30


def test_abbreviation_budget_is_also_capped_by_the_overall_budget():
    """A small --synthetic-to-real must never swallow the whole abbreviation corpus and
    leave nothing held out."""
    assert abbreviation_budget(50, n_target=10, n_abbrev_train=30) == 10


def test_abbreviation_budget_is_capped_by_what_exists():
    assert abbreviation_budget(1, n_target=113, n_abbrev_train=30) == 1
    assert abbreviation_budget(0, n_target=113, n_abbrev_train=30) == 0


# --- oversized-target filtering ---


def _fits_under(limit):
    return lambda example: len(example["target"]) <= limit


def test_take_fitting_examples_stops_at_the_budget():
    docs = [_document(f"d{i}", "t", [_med("A")]) for i in range(10)]

    examples, skipped = take_fitting_examples(docs, 3, document_to_example, lambda e: True)

    assert len(examples) == 3
    assert skipped == 0


def test_take_fitting_examples_drops_oversized_targets_and_counts_them():
    """A target longer than train_t5's --max-target would be truncated into a malformed
    label, so the document is dropped instead."""
    docs = [
        _document("short", "t", [_med("A")]),
        _document("long", "t", [_med("B" * 500)]),
        _document("short2", "t", [_med("C")]),
    ]

    examples, skipped = take_fitting_examples(docs, 3, document_to_example, _fits_under(50))

    assert [e["target"] for e in examples] == ["drug: A", "drug: C"]
    assert skipped == 1


def test_take_fitting_examples_reads_further_down_to_fill_its_budget():
    docs = [
        _document("long", "t", [_med("B" * 500)]),
        _document("a", "t", [_med("A")]),
        _document("c", "t", [_med("C")]),
    ]

    examples, skipped = take_fitting_examples(docs, 2, document_to_example, _fits_under(50))

    assert len(examples) == 2
    assert skipped == 1


def test_take_fitting_examples_handles_an_empty_budget():
    docs = [_document("a", "t", [_med("A")])]

    assert take_fitting_examples(docs, 0, document_to_example, lambda e: True) == ([], 0)


# --- report ---


def _by_source(real=400, abbrev=30, layout=70):
    return {
        SOURCE_REAL: {"examples": real, "input_tokens": 10 * real, "target_tokens": real},
        SOURCE_SYNTHETIC_ABBREV: {
            "examples": abbrev,
            "input_tokens": 5 * abbrev,
            "target_tokens": abbrev,
        },
        SOURCE_SYNTHETIC_LAYOUT: {
            "examples": layout,
            "input_tokens": 5 * layout,
            "target_tokens": layout,
        },
    }


def _report(**kwargs):
    defaults = {
        "n_val": 50,
        "synthetic_to_real": 0.25,
        "n_abbrev_train": 30,
        "n_abbrev_held_out": 20,
        "batch_size": 4,
        "grad_accum": 4,
        "epochs": 3,
        "max_target_tokens": 256,
        "n_skipped_oversized": {"abbrev": 0, "layout": 7},
    }
    defaults.update(kwargs)
    return build_mix_report(_by_source(), **defaults)


def test_report_counts_examples_and_tokens_by_source():
    report = _report()

    assert report["totals"] == {
        "train_examples": 500,
        "real_examples": 400,
        "synthetic_examples": 100,
        "val_examples": 50,
    }
    assert report["by_source"][SOURCE_SYNTHETIC_ABBREV]["input_tokens"] == 150


def test_report_states_the_actual_ratio_achieved():
    report = _report()

    assert report["ratio"]["requested_synthetic_to_real"] == 0.25
    assert report["ratio"]["actual_synthetic_to_real"] == 0.25


def test_report_carries_both_step_counts_and_names_the_confound():
    """V2 and V3 run the same epochs over different-sized sets, so V3 takes more steps.
    The report must say so, or a V3 win reads as "synthetic data helped" when "more steps
    helped" fits equally well."""
    report = _report()

    # ceil(400/16)=25 and ceil(500/16)=32 steps per epoch, times 3 epochs
    assert report["training"]["v2_optimizer_steps"] == 75
    assert report["training"]["v3_optimizer_steps"] == 96
    assert "confound" in report["training"]


def test_report_records_the_held_out_abbreviation_split():
    report = _report()

    assert report["abbreviation_corpus"]["trained_on"] == 30
    assert report["abbreviation_corpus"]["held_out"] == 20


def test_report_contains_no_example_text():
    report = _report()

    assert "extract medications:" not in json.dumps(report)


# --- io ---


def test_jsonl_round_trips_and_is_written_lf_only(tmp_path):
    path = tmp_path / "train.jsonl"
    records = [{"input": "a", "target": "none"}, {"input": "b", "target": "none"}]

    write_jsonl(path, records)

    assert load_jsonl(path) == records
    assert b"\r\n" not in path.read_bytes()


def test_count_tokens_sums_inputs_and_targets():
    examples = [{"input": "a b", "target": "c"}, {"input": "d", "target": "e f"}]

    counts = count_tokens(examples, encode=lambda text: text.split())

    assert counts == {"examples": 2, "input_tokens": 3, "target_tokens": 3}


def test_report_records_dropped_oversized_documents():
    report = _report()

    assert report["oversized_targets"]["max_target_tokens"] == 256
    assert report["oversized_targets"]["skipped"] == {"abbrev": 0, "layout": 7}
