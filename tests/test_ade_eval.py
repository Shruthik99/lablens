from lablens.ade_eval import (
    bootstrap_ci,
    build_run_data,
    compute_sample_fingerprint,
    drugs_match,
    evaluate_sentences,
    find_recall_improvements,
    format_report,
    load_run_record,
    micro_rate,
    resolve_sample_size,
    save_run_record,
    score_sentence,
    select_records,
)
from lablens.extract_rules import LexiconEntry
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


def make_record(text="text", drugs=(), dosages=()) -> dict:
    return {"id": 0, "text": text, "drugs": list(drugs), "dosages": list(dosages)}


def test_score_sentence_counts_recall_and_precision_hits():
    record = make_record(drugs=["aspirin", "metformin"])
    predicted = [make_med("aspirin"), make_med("ibuprofen")]

    result = score_sentence(record, predicted)

    assert result["recall_hits"] == 1
    assert result["recall_total"] == 2
    assert result["precision_hits"] == 1
    assert result["precision_total"] == 2


def test_score_sentence_drug_name_matching_is_case_insensitive():
    record = make_record(drugs=["Aspirin"])
    predicted = [make_med("aspirin")]

    result = score_sentence(record, predicted)

    assert result["recall_hits"] == 1


# --- drugs_match (fuzzy drug identity) ---------------------------------------------


def test_drugs_match_mitomycin_matches_mitomycin_c():
    """A trailing single-letter qualifier (a chemical-variant letter, not a real word) is
    stripped: "mitomycin" and "mitomycin C" are the same drug."""
    assert drugs_match("mitomycin", "mitomycin C") is True
    assert drugs_match("mitomycin C", "mitomycin") is True


def test_drugs_match_iron_does_not_match_iron_deficiency():
    """ "deficiency" is a real word describing a condition, not a qualifier -- stripping it
    would conflate a drug with an unrelated diagnosis."""
    assert drugs_match("iron", "iron deficiency") is False
    assert drugs_match("iron deficiency", "iron") is False


def test_drugs_match_exact_name_regardless_of_case_or_whitespace():
    assert drugs_match("Aspirin", "aspirin") is True


def test_drugs_match_false_for_unrelated_drugs():
    assert drugs_match("aspirin", "metformin") is False


def test_drugs_match_shares_rxcui_even_when_names_are_unrelated(monkeypatch):
    """Two differently-spelled names that neither exact-match nor qualifier-strip to the
    same thing still match if lookup resolves them to the same RxCUI (e.g. a brand name
    and its ingredient, when the lexicon links them that way)."""
    entries = {
        "brandx": LexiconEntry("brandx", "161", "BN", False),
        "acetaminophen": LexiconEntry("acetaminophen", "161", "IN", False),
    }
    monkeypatch.setattr(
        "lablens.extract_rules.lookup", lambda name, mode=None: entries.get(name.lower())
    )

    assert drugs_match("BrandX", "acetaminophen") is True


def test_drugs_match_does_not_fire_when_rxcuis_differ(monkeypatch):
    entries = {
        "brandx": LexiconEntry("brandx", "161", "BN", False),
        "brandy": LexiconEntry("brandy", "999", "BN", False),
    }
    monkeypatch.setattr(
        "lablens.extract_rules.lookup", lambda name, mode=None: entries.get(name.lower())
    )

    assert drugs_match("BrandX", "BrandY") is False


def test_score_sentence_recall_hit_via_qualifier_stripping():
    record = make_record(drugs=["mitomycin C"])
    predicted = [make_med("mitomycin")]

    result = score_sentence(record, predicted)

    assert result["recall_hits"] == 1
    assert result["recall_total"] == 1


def test_score_sentence_does_not_credit_iron_deficiency_as_iron():
    record = make_record(drugs=["iron deficiency"])
    predicted = [make_med("iron")]

    result = score_sentence(record, predicted)

    assert result["recall_hits"] == 0


# --- find_recall_improvements -------------------------------------------------------


def test_find_recall_improvements_reports_a_qualifier_stripped_flip():
    records = [make_record(text="a", drugs=["mitomycin C"])]

    improvements = find_recall_improvements(records, lambda text: [make_med("mitomycin")])

    assert len(improvements) == 1
    assert improvements[0]["gold_drug"] == "mitomycin C"
    assert improvements[0]["predicted_drug"] == "mitomycin"


def test_find_recall_improvements_skips_gold_already_matched_exactly():
    records = [make_record(text="a", drugs=["aspirin"])]

    improvements = find_recall_improvements(records, lambda text: [make_med("aspirin")])

    assert improvements == []


def test_find_recall_improvements_skips_gold_with_no_fuzzy_match_either():
    records = [make_record(text="a", drugs=["iron deficiency"])]

    improvements = find_recall_improvements(records, lambda text: [make_med("iron")])

    assert improvements == []


def test_score_sentence_dose_hit_when_gold_dosage_overlaps_strength():
    record = make_record(
        drugs=["methotrexate"],
        dosages=[{"drug": "methotrexate", "dosage": "1500 mg/m2"}],
    )
    predicted = [make_med("methotrexate", strength="1500 mg/m2")]

    result = score_sentence(record, predicted)

    assert result["dose_hits"] == 1
    assert result["dose_total"] == 1


def test_score_sentence_dose_hit_checks_dosage_and_frequency_fields_too():
    record = make_record(drugs=["aspirin"], dosages=[{"drug": "aspirin", "dosage": "2 tablets"}])
    predicted = [make_med("aspirin", dosage="2 tablets")]

    assert score_sentence(record, predicted)["dose_hits"] == 1


def test_score_sentence_dose_miss_when_drug_not_predicted():
    record = make_record(
        drugs=["methotrexate"],
        dosages=[{"drug": "methotrexate", "dosage": "1500 mg/m2"}],
    )

    result = score_sentence(record, [])

    assert result["dose_hits"] == 0
    assert result["dose_total"] == 1


def test_score_sentence_dose_miss_when_values_do_not_overlap():
    record = make_record(
        drugs=["methotrexate"],
        dosages=[{"drug": "methotrexate", "dosage": "1500 mg/m2"}],
    )
    predicted = [make_med("methotrexate", strength="500 mg")]

    assert score_sentence(record, predicted)["dose_hits"] == 0


def test_score_sentence_dose_does_not_match_a_digit_substring_of_a_larger_number():
    """ "500 mg" must not count as overlapping "1500 mg/m2" just because it's a substring."""
    record = make_record(
        drugs=["methotrexate"],
        dosages=[{"drug": "methotrexate", "dosage": "1500 mg/m2"}],
    )
    predicted = [make_med("methotrexate", strength="500 mg")]

    assert score_sentence(record, predicted)["dose_hits"] == 0


def test_score_sentence_dose_hit_when_predicted_value_is_a_real_substring():
    """The predicted strength omitting a trailing route is still a genuine overlap."""
    record = make_record(
        drugs=["methotrexate"],
        dosages=[{"drug": "methotrexate", "dosage": "1500 mg/m2 iv"}],
    )
    predicted = [make_med("methotrexate", strength="1500 mg/m2")]

    assert score_sentence(record, predicted)["dose_hits"] == 1


def test_score_sentence_no_dosages_gives_zero_dose_total():
    record = make_record(drugs=["aspirin"])

    result = score_sentence(record, [make_med("aspirin")])

    assert result["dose_total"] == 0
    assert result["dose_hits"] == 0


def test_micro_rate_aggregates_across_sentences():
    results = [
        {"recall_hits": 1, "recall_total": 2},
        {"recall_hits": 2, "recall_total": 2},
    ]

    assert micro_rate(results, "recall_hits", "recall_total") == 0.75


def test_micro_rate_is_zero_when_nothing_to_score():
    assert micro_rate([], "recall_hits", "recall_total") == 0.0


def test_bootstrap_ci_returns_none_for_empty_results():
    assert bootstrap_ci([], "recall_hits", "recall_total") is None


def test_bootstrap_ci_brackets_the_point_estimate():
    results = [{"recall_hits": 1, "recall_total": 1}] * 8 + [
        {"recall_hits": 0, "recall_total": 1}
    ] * 2

    ci = bootstrap_ci(results, "recall_hits", "recall_total", seed=1, n_resamples=500)

    assert ci is not None
    lo, hi = ci
    assert 0.0 <= lo <= 0.8 <= hi <= 1.0


def test_bootstrap_ci_is_deterministic_for_the_same_seed():
    results = [{"recall_hits": i % 2, "recall_total": 1} for i in range(20)]

    ci1 = bootstrap_ci(results, "recall_hits", "recall_total", seed=42)
    ci2 = bootstrap_ci(results, "recall_hits", "recall_total", seed=42)

    assert ci1 == ci2


def test_bootstrap_ci_default_group_key_matches_previous_behavior():
    # Backward-compatibility guard: omitting group_key must resample individual results,
    # byte-for-byte identical to the pre-group_key implementation.
    results = [{"recall_hits": i % 3 == 0, "recall_total": 1} for i in range(15)]

    without_group_key = bootstrap_ci(results, "recall_hits", "recall_total", seed=7)
    with_explicit_none = bootstrap_ci(
        results, "recall_hits", "recall_total", seed=7, group_key=None
    )

    assert without_group_key == with_explicit_none


def test_bootstrap_ci_with_group_key_resamples_whole_groups_together():
    # Three duplicate sentences (same group) that always hit, plus one singleton that always
    # misses. Group-aware resampling should draw the duplicate trio as one unit, so the CI
    # should sometimes reflect "all duplicates missing" (via the singleton) and never treat
    # the three duplicates as three independent, always-hitting draws that swamp the result.
    results = [
        {"recall_hits": 1, "recall_total": 1, "group": "dup"},
        {"recall_hits": 1, "recall_total": 1, "group": "dup"},
        {"recall_hits": 1, "recall_total": 1, "group": "dup"},
        {"recall_hits": 0, "recall_total": 1, "group": "singleton"},
    ]

    grouped_ci = bootstrap_ci(
        results, "recall_hits", "recall_total", seed=3, n_resamples=500, group_key="group"
    )
    ungrouped_ci = bootstrap_ci(results, "recall_hits", "recall_total", seed=3, n_resamples=500)

    assert grouped_ci is not None
    # With only 2 groups to resample from, the grouped CI should be able to reach a rate of
    # 0.0 (both resampled draws land on "singleton") -- the ungrouped CI, resampling 4
    # individual rows with a 3:1 hit ratio, cannot reach that low.
    assert grouped_ci[0] < ungrouped_ci[0]


def test_evaluate_sentences_runs_extract_fn_and_aggregates_dose_accuracy():
    records = [
        make_record(text="a", drugs=["aspirin"], dosages=[{"drug": "aspirin", "dosage": "81 mg"}]),
        make_record(text="b", drugs=["metformin"]),
    ]

    def fake_extract(text):
        if text == "a":
            return [make_med("aspirin", strength="81 mg")]
        return [make_med("metformin")]

    metrics = evaluate_sentences(records, fake_extract)

    assert metrics["n_sentences"] == 2
    assert metrics["recall"] == 1.0
    assert metrics["n_dose_sentences"] == 1
    assert metrics["dose_accuracy"] == 1.0


def test_evaluate_sentences_dose_accuracy_is_none_without_dosage_sentences():
    records = [make_record(text="a", drugs=["metformin"])]

    metrics = evaluate_sentences(records, lambda text: [make_med("metformin")])

    assert metrics["dose_accuracy"] is None
    assert metrics["n_dose_sentences"] == 0


def test_format_report_shows_na_for_dose_accuracy_when_absent():
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["metformin"])], lambda text: [make_med("metformin")]
    )

    report = format_report("rules", "test (full)", metrics)

    assert "Dose accuracy: n/a" in report
    assert "precision vs relation-limited ade annotations" in report.lower()


def test_format_report_shows_dose_accuracy_when_present():
    metrics = evaluate_sentences(
        [
            make_record(
                text="a",
                drugs=["aspirin"],
                dosages=[{"drug": "aspirin", "dosage": "81 mg"}],
            )
        ],
        lambda text: [make_med("aspirin", strength="81 mg")],
    )

    report = format_report("rules", "test (full)", metrics)

    assert "Dose accuracy (1 dosage-annotated sentences, 1 gold dose pairs)" in report


def test_select_records_gives_every_test_sentence_when_sample_size_is_none():
    all_records = [make_record(text=str(i)) for i in range(10)]
    for i, record in enumerate(all_records):
        record["id"] = i
    split_data = {"dev_ids": list(range(2)), "test_ids": list(range(2, 10))}

    records, label = select_records(all_records, split_data, None)

    assert len(records) == 8
    assert label == "test (full)"


def test_select_records_draws_a_fixed_size_sample():
    all_records = [make_record(text=str(i)) for i in range(500)]
    for i, record in enumerate(all_records):
        record["id"] = i
    split_data = {"dev_ids": [], "test_ids": list(range(500))}

    records, label = select_records(all_records, split_data, 300)

    assert len(records) == 300
    assert "300" in label


def test_select_records_same_sample_size_draws_the_identical_sentences_for_any_extractor():
    """select_records no longer takes an extractor name -- the draw depends only on the
    test ids, the seed, and the size, so rules/llm/t5 all see the same sample."""
    all_records = [make_record(text=str(i)) for i in range(500)]
    for i, record in enumerate(all_records):
        record["id"] = i
    split_data = {"dev_ids": [], "test_ids": list(range(500))}

    records_a, _ = select_records(all_records, split_data, 300)
    records_b, _ = select_records(all_records, split_data, 300)

    assert [r["id"] for r in records_a] == [r["id"] for r in records_b]


def test_select_records_samples_fewer_than_300_without_erroring():
    all_records = [make_record(text=str(i)) for i in range(10)]
    for i, record in enumerate(all_records):
        record["id"] = i
    split_data = {"dev_ids": [], "test_ids": list(range(10))}

    records, _label = select_records(all_records, split_data, 300)

    assert len(records) == 10


# --- resolve_sample_size / compute_sample_fingerprint (--sample option) -----------


def test_resolve_sample_size_defaults_to_full_for_rules_when_not_given():
    assert resolve_sample_size(None, "rules") is None


def test_resolve_sample_size_defaults_to_300_for_llm_and_t5_when_not_given():
    assert resolve_sample_size(None, "llm") == 300
    assert resolve_sample_size(None, "t5") == 300


def test_resolve_sample_size_full_means_none_for_any_extractor():
    assert resolve_sample_size("full", "rules") is None
    assert resolve_sample_size("full", "t5") is None


def test_resolve_sample_size_parses_a_number_for_any_extractor():
    assert resolve_sample_size("300", "rules") == 300
    assert resolve_sample_size("300", "llm") == 300


def test_compute_sample_fingerprint_is_order_independent():
    assert compute_sample_fingerprint([3, 1, 2]) == compute_sample_fingerprint([1, 2, 3])


def test_compute_sample_fingerprint_differs_for_different_samples():
    assert compute_sample_fingerprint([1, 2, 3]) != compute_sample_fingerprint([1, 2, 4])


def test_compute_sample_fingerprint_is_deterministic():
    assert compute_sample_fingerprint([5, 10, 15]) == compute_sample_fingerprint([5, 10, 15])


# --- save_run_record / load_run_record --------------------------------------------


def test_run_record_round_trips_through_disk(tmp_path):
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["aspirin"])], lambda text: [make_med("aspirin")]
    )
    path = tmp_path / "rules_abc123.json"

    save_run_record(
        path, extractor="rules", split_label="test (full)", fingerprint="abc123", metrics=metrics
    )
    loaded = load_run_record(path)

    assert loaded["extractor"] == "rules"
    assert loaded["fingerprint"] == "abc123"
    assert loaded["per_sentence"][0]["id"] == 0
    assert "per_sentence" not in loaded["metrics"]
    assert loaded["metrics"]["recall"] == 1.0


def test_format_report_shows_latency_percentiles():
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["aspirin"])], lambda text: [make_med("aspirin")]
    )

    report = format_report("rules", "test (full)", metrics)

    assert "median:" in report
    assert "p95:" in report


def test_build_run_data_includes_core_params_and_metrics():
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["aspirin"])], lambda text: [make_med("aspirin")]
    )

    run_data = build_run_data(
        "rules",
        "test (full)",
        metrics,
        sentences_sha256="deadbeef",
        split_file_sha256="cafef00d",
        git_commit="abc123",
    )

    assert run_data["params"]["dataset"] == "ade_corpus_v2"
    assert run_data["params"]["extractor"] == "rules"
    assert run_data["params"]["sentences_sha256"] == "deadbeef"
    assert run_data["params"]["git_commit"] == "abc123"
    assert run_data["metrics"]["drug_recall"] == 1.0
    assert "dose_accuracy" not in run_data["metrics"]


def test_build_run_data_includes_model_for_llm_extractor():
    metrics = evaluate_sentences([], lambda text: [])

    run_data = build_run_data(
        "llm",
        "test (random 300-sample)",
        metrics,
        sentences_sha256="x",
        split_file_sha256="y",
        git_commit=None,
        model="qwen3:4b",
    )

    assert run_data["params"]["model"] == "qwen3:4b"
    assert "git_commit" not in run_data["params"]


# --- build_extract_fn (shared extractor selection + grounding stats) ---------------


def test_build_extract_fn_rules_has_no_grounding_stats():
    from lablens.ade_eval import build_extract_fn

    extract_fn, stats = build_extract_fn("rules")

    assert stats is None
    assert extract_fn("Aspirin 81 mg PO daily.")  # callable, runs the real rules extractor


def test_build_extract_fn_t5_returns_a_shared_grounding_stats(monkeypatch):
    """The same GroundingStats instance must be the one extract_t5.extract mutates, so it
    accumulates across every call made through extract_fn."""
    from lablens import extract_t5
    from lablens.ade_eval import build_extract_fn
    from lablens.grounding import GroundingStats

    captured = {}

    def fake_extract(text, model_dir=None, stats=None):
        captured["stats"] = stats
        if stats is not None:
            stats.ungrounded_drugs += 1
        return []

    monkeypatch.setattr(extract_t5, "extract", fake_extract)

    extract_fn, stats = build_extract_fn("t5", model_dir="models/flan-t5")

    assert isinstance(stats, GroundingStats)
    extract_fn("some text")
    assert captured["stats"] is stats
    assert stats.ungrounded_drugs == 1


def test_build_extract_fn_llm_returns_a_shared_grounding_stats(monkeypatch):
    from lablens import extract_llm
    from lablens.ade_eval import build_extract_fn
    from lablens.grounding import GroundingStats

    captured = {}

    def fake_extract(text, model=None, stats=None):
        captured["stats"] = stats
        return []

    monkeypatch.setattr(extract_llm, "extract", fake_extract)

    extract_fn, stats = build_extract_fn("llm", model="qwen3:4b")

    assert isinstance(stats, GroundingStats)
    extract_fn("some text")
    assert captured["stats"] is stats


# --- format_grounding_line -----------------------------------------------------------


def test_format_grounding_line_is_none_for_rules():
    from lablens.ade_eval import format_grounding_line

    assert format_grounding_line(None) is None


def test_format_grounding_line_reports_every_field():
    from dataclasses import asdict

    from lablens.ade_eval import format_grounding_line
    from lablens.grounding import GroundingStats

    stats = GroundingStats(
        ungrounded_drugs=2,
        ungrounded_values=3,
        rescued_drugs=1,
        parse_failures=4,
        duplicates_removed=5,
    )

    line = format_grounding_line(asdict(stats))

    assert "parse_failures=4" in line
    assert "ungrounded_drugs=2" in line
    assert "ungrounded_values=3" in line
    assert "duplicates_removed=5" in line
    assert "rescued_drugs=1" in line


def test_format_report_includes_grounding_line_when_given():
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["metformin"])], lambda text: [make_med("metformin")]
    )
    grounding = {
        "ungrounded_drugs": 1,
        "ungrounded_values": 0,
        "rescued_drugs": 0,
        "parse_failures": 0,
        "duplicates_removed": 0,
    }

    report = format_report("t5", "test (full)", metrics, grounding)

    assert "Grounding" in report
    assert "ungrounded_drugs=1" in report


def test_format_report_omits_grounding_line_when_absent():
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["metformin"])], lambda text: [make_med("metformin")]
    )

    report = format_report("rules", "test (full)", metrics)

    assert "Grounding" not in report


# --- run_label / grounding plumbing through save_run_record / build_run_data -------


def test_save_run_record_defaults_run_label_and_grounding_to_none(tmp_path):
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["aspirin"])], lambda text: [make_med("aspirin")]
    )
    path = tmp_path / "rules_abc123.json"

    save_run_record(
        path, extractor="rules", split_label="test (full)", fingerprint="abc123", metrics=metrics
    )
    loaded = load_run_record(path)

    assert loaded["run_label"] is None
    assert loaded["grounding"] is None


def test_save_run_record_stores_run_label_and_grounding(tmp_path):
    metrics = evaluate_sentences(
        [make_record(text="a", drugs=["aspirin"])], lambda text: [make_med("aspirin")]
    )
    path = tmp_path / "t5_v2_abc123.json"
    grounding = {
        "ungrounded_drugs": 0,
        "ungrounded_values": 1,
        "rescued_drugs": 0,
        "parse_failures": 0,
        "duplicates_removed": 0,
    }

    save_run_record(
        path,
        extractor="t5",
        split_label="test (full)",
        fingerprint="abc123",
        metrics=metrics,
        run_label="v2",
        grounding=grounding,
    )
    loaded = load_run_record(path)

    assert loaded["run_label"] == "v2"
    assert loaded["grounding"] == grounding


def test_build_run_data_omits_run_label_and_grounding_by_default():
    metrics = evaluate_sentences([], lambda text: [])

    run_data = build_run_data(
        "rules",
        "test (full)",
        metrics,
        sentences_sha256="x",
        split_file_sha256="y",
        git_commit=None,
    )

    assert "run_label" not in run_data["params"]
    assert not any(key.startswith("grounding_") for key in run_data["metrics"])


def test_build_run_data_includes_run_label_and_flattened_grounding_metrics():
    metrics = evaluate_sentences([], lambda text: [])
    grounding = {
        "ungrounded_drugs": 2,
        "ungrounded_values": 0,
        "rescued_drugs": 0,
        "parse_failures": 1,
        "duplicates_removed": 0,
    }

    run_data = build_run_data(
        "t5",
        "test (full)",
        metrics,
        sentences_sha256="x",
        split_file_sha256="y",
        git_commit=None,
        run_label="v2",
        grounding=grounding,
    )

    assert run_data["params"]["run_label"] == "v2"
    assert run_data["metrics"]["grounding_ungrounded_drugs"] == 2
    assert run_data["metrics"]["grounding_parse_failures"] == 1
