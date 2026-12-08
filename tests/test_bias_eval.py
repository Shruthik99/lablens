import json

import pytest

from lablens import bias_slices
from lablens.bias_eval import (
    METRIC_NAMES,
    analyze_slice,
    bootstrap_slice_metrics,
    build_rows,
    build_run_data,
    build_slice_report,
    compute_metrics,
    discover_runs,
    format_slice_report,
    load_gold_index,
    verify_same_sample,
)


def row(
    slice_label,
    recall_hits=1,
    recall_total=1,
    precision_hits=1,
    precision_total=1,
    group="g",
    slice_name="drug_class",
    row_id=0,
):
    return {
        "id": row_id,
        "recall_hits": recall_hits,
        "recall_total": recall_total,
        "precision_hits": precision_hits,
        "precision_total": precision_total,
        "_dup_group_key": group,
        "slices": {slice_name: slice_label},
    }


def perfect(label, n, **kw):
    return [row(label, row_id=i, group=f"{label}{i}", **kw) for i in range(n)]


def missed(label, n, **kw):
    return [
        row(label, recall_hits=0, precision_hits=0, row_id=100 + i, group=f"{label}{i}", **kw)
        for i in range(n)
    ]


# --- compute_metrics ---


def test_compute_metrics_micro_averages_over_mentions_not_sentences():
    rows = [
        row("a", recall_hits=1, recall_total=1),
        row("a", recall_hits=1, recall_total=3),
    ]
    metrics = compute_metrics(rows)

    # micro: 2/4 = 0.5, not the macro mean of (1.0, 0.333)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["n_gold_mentions"] == 4


def test_compute_metrics_derives_tp_fp_fn_from_sums():
    rows = [row("a", recall_hits=1, recall_total=2, precision_hits=1, precision_total=3)]
    metrics = compute_metrics(rows)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 2
    assert metrics["fn"] == 1


def test_compute_metrics_returns_none_recall_for_a_zero_gold_slice():
    # Glaucoma's zero-gold-drug sentences: recall is undefined, not zero.
    rows = [row("zero", recall_hits=0, recall_total=0, precision_hits=0, precision_total=2)]
    metrics = compute_metrics(rows)

    assert metrics["recall"] is None
    assert metrics["f1_scope_limited"] is None
    assert metrics["fp"] == 2
    assert metrics["precision_scope_limited"] == pytest.approx(0.0)


def test_compute_metrics_returns_none_precision_when_nothing_was_predicted():
    rows = [row("a", recall_hits=0, recall_total=1, precision_hits=0, precision_total=0)]
    assert compute_metrics(rows)["precision_scope_limited"] is None


def test_compute_metrics_f1_combines_both_directions():
    rows = [row("a", recall_hits=1, recall_total=2, precision_hits=1, precision_total=2)]
    metrics = compute_metrics(rows)
    assert metrics["f1_scope_limited"] == pytest.approx(0.5)


def test_compute_metrics_on_no_rows_is_all_none_not_a_crash():
    metrics = compute_metrics([])
    assert metrics["support"] == 0
    assert metrics["recall"] is None


# --- build_rows / load_gold_index ---


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="\n")


def test_load_gold_index_reads_ade_shape(tmp_path):
    _write_jsonl(
        tmp_path / "sentences.jsonl",
        [{"id": 5, "text": "Aspirin daily.", "drugs": ["aspirin"], "dosages": []}],
    )
    index = load_gold_index("ade", tmp_path)

    assert index[5]["gold_drugs"] == ["aspirin"]
    assert index[5]["n_chars"] == len("Aspirin daily.")


def test_load_gold_index_reads_glaucoma_spans_and_ignores_non_drug_labels(tmp_path):
    _write_jsonl(
        tmp_path / "sentences_deduplicated.jsonl",
        [
            {
                "source_line": 2,
                "text": "Timolol BID OU.",
                "labels": [[0, 7, "DRUG"], [8, 11, "FREQUENCY"]],
            }
        ],
    )
    index = load_gold_index("glaucoma", tmp_path)

    assert index[2]["gold_drugs"] == ["Timolol"]


def test_build_rows_attaches_slice_labels_and_drops_text(tmp_path, monkeypatch):
    monkeypatch.setattr(bias_slices.extract_rules, "lookup", lambda name, mode=None: None)
    gold_index = {7: {"gold_drugs": ["weirdol"], "n_chars": 50}}
    run_record = {
        "per_sentence": [
            {
                "id": 7,
                "recall_hits": 1,
                "recall_total": 1,
                "precision_hits": 1,
                "precision_total": 1,
            }
        ]
    }

    rows = build_rows(run_record, gold_index, "ade")

    assert rows[0]["slices"]["drug_class"] == bias_slices.NOT_IN_LEXICON
    assert rows[0]["slices"]["length_bin"] == bias_slices.SHORT
    assert "weirdol" not in json.dumps(rows)


def test_build_rows_raises_a_clear_error_when_an_id_is_missing():
    run_record = {
        "per_sentence": [
            {
                "id": 99,
                "recall_hits": 0,
                "recall_total": 1,
                "precision_hits": 0,
                "precision_total": 0,
            }
        ]
    }
    with pytest.raises(KeyError, match="out of sync"):
        build_rows(run_record, {}, "ade")


# --- discover_runs / verify_same_sample ---


def _write_run(
    path, extractor, fingerprint, label_key="split_label", label="test (full)", extra=None
):
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "extractor": extractor,
        "fingerprint": fingerprint,
        label_key: label,
        "metrics": {},
        "per_sentence": [],
    }
    record.update(extra or {})
    path.write_text(json.dumps(record), encoding="utf-8")


def test_discover_runs_selects_the_requested_tier(tmp_path):
    runs = tmp_path / "runs"
    _write_run(runs / "rules_aaa.json", "rules", "aaa", label="test (full)")
    _write_run(runs / "t5_bbb.json", "t5", "bbb", label="test (random 300-sample)")

    assert set(discover_runs("ade", tmp_path, "full")) == {"rules"}
    assert set(discover_runs("ade", tmp_path, "sample300")) == {"t5"}


def test_discover_runs_ignores_the_glaucoma_original_view(tmp_path):
    runs = tmp_path / "runs"
    _write_run(
        runs / "rules_o.json",
        "rules",
        "o",
        label_key="sample_label",
        label="full",
        extra={"view": "original"},
    )
    _write_run(
        runs / "rules_d.json",
        "rules",
        "d",
        label_key="sample_label",
        label="full",
        extra={"view": "deduplicated"},
    )

    found = discover_runs("glaucoma", tmp_path, "full")
    assert set(found) == {"rules"}
    assert found["rules"].name == "rules_d.json"


def test_verify_same_sample_accepts_matching_fingerprints():
    assert verify_same_sample({"a": {"fingerprint": "x"}, "b": {"fingerprint": "x"}}) == "x"


def test_verify_same_sample_rejects_mismatched_samples():
    with pytest.raises(ValueError, match="different samples"):
        verify_same_sample({"a": {"fingerprint": "x"}, "b": {"fingerprint": "y"}})


# --- bootstrap ---


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    rows = perfect("generic", 20) + missed("brand", 20)
    a = bootstrap_slice_metrics(rows, "drug_class", seed=1, n_resamples=50)
    b = bootstrap_slice_metrics(rows, "drug_class", seed=1, n_resamples=50)
    assert a == b


def test_bootstrap_changes_with_the_seed():
    # Needs within-slice variation: if every row in a slice agrees, each resample returns the
    # same rate and the interval is seed-independent by construction.
    rows = perfect("generic", 20) + missed("generic", 20)
    rows += perfect("brand", 20) + missed("brand", 20)
    a = bootstrap_slice_metrics(rows, "drug_class", seed=1, n_resamples=50)
    b = bootstrap_slice_metrics(rows, "drug_class", seed=2, n_resamples=50)
    assert a != b


def test_bootstrap_interval_brackets_the_observed_rate():
    rows = perfect("generic", 30) + missed("generic", 10)  # observed recall 0.75
    result = bootstrap_slice_metrics(rows, "drug_class", seed=5, n_resamples=300)

    low, high = result["per_slice"]["generic"]["recall"]
    assert low < 0.75 < high


def test_bootstrap_produces_a_ci_per_slice_and_per_pair():
    rows = perfect("generic", 20) + missed("brand", 20)
    result = bootstrap_slice_metrics(rows, "drug_class", seed=1, n_resamples=100)

    assert set(result["per_slice"]) == {"generic", "brand"}
    assert "brand vs generic" in result["differences"]
    for metric in METRIC_NAMES:
        assert result["per_slice"]["generic"][metric] is not None


def test_bootstrap_difference_ci_reflects_a_real_gap():
    # generic always hits, brand always misses -> the difference CI must exclude 0.
    rows = perfect("generic", 40) + missed("brand", 40)
    result = bootstrap_slice_metrics(rows, "drug_class", seed=7, n_resamples=300)

    low, high = result["differences"]["brand vs generic"]["recall"]
    assert low > 0  # generic - brand, both bounds above zero
    assert high <= 1.0


def test_bootstrap_difference_ci_spans_zero_when_slices_behave_alike():
    rows = perfect("generic", 40) + perfect("brand", 40)
    result = bootstrap_slice_metrics(rows, "drug_class", seed=7, n_resamples=300)

    low, high = result["differences"]["brand vs generic"]["recall"]
    assert low <= 0 <= high


def test_bootstrap_groups_duplicates_together_when_a_group_key_is_given():
    # 20 rows but only 2 distinct groups: grouped resampling sees 2 units, so the interval
    # must be wider than treating all 20 as independent.
    rows = [row("a", row_id=i, group="A") for i in range(10)]
    rows += [row("a", recall_hits=0, precision_hits=0, row_id=10 + i, group="B") for i in range(10)]

    grouped = bootstrap_slice_metrics(
        rows, "drug_class", group_key="_dup_group_key", seed=3, n_resamples=300
    )
    ungrouped = bootstrap_slice_metrics(rows, "drug_class", seed=3, n_resamples=300)

    g_low, g_high = grouped["per_slice"]["a"]["recall"]
    u_low, u_high = ungrouped["per_slice"]["a"]["recall"]
    assert (g_high - g_low) > (u_high - u_low)


def test_bootstrap_skips_rows_whose_slice_label_is_unset():
    rows = perfect("generic", 10) + [row(None, row_id=999)]
    result = bootstrap_slice_metrics(rows, "drug_class", seed=1, n_resamples=20)
    assert set(result["per_slice"]) == {"generic"}


def test_bootstrap_on_an_unlabeled_slice_returns_empty_not_an_error():
    rows = [row(None, row_id=1)]
    assert bootstrap_slice_metrics(rows, "drug_class", seed=1, n_resamples=10) == {
        "per_slice": {},
        "differences": {},
    }


# --- analyze_slice (uses fairlearn) ---


def test_analyze_slice_flags_small_slices_as_exploratory():
    pytest.importorskip("fairlearn")
    rows = perfect("generic", 40) + missed("brand", 5)
    analysis = analyze_slice(rows, "drug_class", min_support=30, n_resamples=50)

    assert analysis["groups"]["brand"]["exploratory"] is True
    assert analysis["groups"]["generic"]["exploratory"] is False
    assert analysis["reportable_groups"] == ["generic"]
    assert analysis["exploratory_groups"] == ["brand"]


def test_analyze_slice_reports_per_group_metrics_and_cis():
    pytest.importorskip("fairlearn")
    rows = perfect("generic", 40) + missed("brand", 40)
    analysis = analyze_slice(rows, "drug_class", n_resamples=100)

    assert analysis["groups"]["generic"]["recall"] == pytest.approx(1.0)
    assert analysis["groups"]["brand"]["recall"] == pytest.approx(0.0)
    assert analysis["groups"]["generic"]["confidence_intervals"]["recall"] is not None
    assert analysis["fairlearn"]["recall_difference"] == pytest.approx(1.0)


def test_analyze_slice_handles_an_undefined_recall_group_without_crashing():
    pytest.importorskip("fairlearn")
    rows = perfect("single", 10) + [
        row(
            "zero",
            recall_hits=0,
            recall_total=0,
            precision_hits=0,
            precision_total=1,
            row_id=200 + i,
            group=f"z{i}",
        )
        for i in range(10)
    ]
    analysis = analyze_slice(rows, "drug_class", min_support=5, n_resamples=50)

    assert analysis["groups"]["zero"]["recall"] is None
    # fairlearn's aggregate can't combine a None, and must degrade to None rather than raise
    assert analysis["fairlearn"]["recall_difference"] is None


def test_analyze_slice_marks_a_slice_with_no_labels_inapplicable():
    pytest.importorskip("fairlearn")
    analysis = analyze_slice([row(None, row_id=1)], "drug_class", n_resamples=10)
    assert analysis["applicable"] is False


# --- report assembly ---


def _report(min_support=30):
    pytest.importorskip("fairlearn")
    rows = perfect("generic", 40) + missed("brand", 40)
    analysis = analyze_slice(rows, "drug_class", min_support=min_support, n_resamples=50)
    return build_slice_report(
        "glaucoma", "full", "abc123", {"rules": {"drug_class": analysis}}, min_support=min_support
    )


def test_slice_report_carries_provenance_without_a_timestamp():
    report = _report()
    flat = json.dumps(report)

    assert report["sample_fingerprint"] == "abc123"
    assert report["lexicon"]["rxnorm_version"]
    assert report["settings"]["duplicate_grouping"] is True
    for banned in ("generated_at", "timestamp", "git_sha"):
        assert banned not in flat


def test_slice_report_states_that_slices_are_not_about_patients():
    assert "not patients" in _report()["scope"]


def test_slice_report_contains_no_sentence_or_drug_text():
    report = _report()
    strings = [v for v in json.dumps(report).split('"') if len(v) > 60]
    # The only long strings allowed are the fixed scope/provenance notes.
    assert all("slices describe" in s or "never joined" in s or " " not in s for s in strings)


def test_format_slice_report_marks_exploratory_groups():
    pytest.importorskip("fairlearn")
    rows = perfect("generic", 40) + missed("brand", 5)
    analysis = analyze_slice(rows, "drug_class", min_support=30, n_resamples=50)
    report = build_slice_report("ade", "full", "f", {"rules": {"drug_class": analysis}})

    text = format_slice_report(report, "drug_class")
    assert "(exploratory)" in text
    assert "recall=" in text


def test_format_slice_report_prints_na_for_undefined_recall():
    pytest.importorskip("fairlearn")
    rows = [
        row(
            "zero",
            recall_hits=0,
            recall_total=0,
            precision_hits=0,
            precision_total=1,
            row_id=i,
            group=f"z{i}",
        )
        for i in range(10)
    ]
    analysis = analyze_slice(rows, "drug_class", min_support=1, n_resamples=20)
    report = build_slice_report("glaucoma", "full", "f", {"rules": {"drug_class": analysis}})

    assert "recall=n/a" in format_slice_report(report, "drug_class")


# --- build_run_data ---


def test_build_run_data_flattens_metrics_and_cis_for_mlflow():
    run_data = build_run_data(_report())

    assert run_data["params"]["dataset"] == "glaucoma"
    assert run_data["metrics"]["rules_drug_class_generic_support"] == 40
    assert run_data["metrics"]["rules_drug_class_generic_recall"] == pytest.approx(1.0)
    assert "rules_drug_class_generic_recall_ci_low" in run_data["metrics"]
    assert all(isinstance(v, (int, float)) for v in run_data["metrics"].values())


def test_build_run_data_omits_undefined_recall_rather_than_logging_zero():
    pytest.importorskip("fairlearn")
    rows = [
        row(
            "zero",
            recall_hits=0,
            recall_total=0,
            precision_hits=0,
            precision_total=1,
            row_id=i,
            group=f"z{i}",
        )
        for i in range(10)
    ]
    analysis = analyze_slice(rows, "drug_class", min_support=1, n_resamples=20)
    report = build_slice_report("glaucoma", "full", "f", {"rules": {"drug_class": analysis}})

    metrics = build_run_data(report)["metrics"]
    assert "rules_drug_class_zero_support" in metrics
    assert "rules_drug_class_zero_recall" not in metrics


# --- discover_runs / analyze_dataset_tier with run_label -----------------------------


def test_discover_runs_keys_by_run_label_when_present(tmp_path):
    runs = tmp_path / "runs"
    _write_run(
        runs / "t5_v2_aaa.json", "t5", "aaa", label="test (full)", extra={"run_label": "t5-v2"}
    )
    _write_run(
        runs / "t5_v3_bbb.json", "t5", "bbb", label="test (full)", extra={"run_label": "t5-v3"}
    )

    found = discover_runs("ade", tmp_path, "full")

    assert set(found) == {"t5-v2", "t5-v3"}
    assert found["t5-v2"].name == "t5_v2_aaa.json"
    assert found["t5-v3"].name == "t5_v3_bbb.json"


def test_discover_runs_falls_back_to_extractor_when_run_label_is_absent(tmp_path):
    """Backward compatibility: a record with no run_label key (the original shape) is still
    keyed by its extractor, exactly as before run_label existed."""
    runs = tmp_path / "runs"
    _write_run(runs / "rules_aaa.json", "rules", "aaa", label="test (full)")

    assert set(discover_runs("ade", tmp_path, "full")) == {"rules"}


def test_discover_runs_falls_back_to_extractor_when_run_label_is_explicitly_none(tmp_path):
    """save_run_record always writes a "run_label" key, defaulting to None when --run-label
    wasn't given -- that must fall back the same way an absent key does."""
    runs = tmp_path / "runs"
    _write_run(
        runs / "rules_aaa.json", "rules", "aaa", label="test (full)", extra={"run_label": None}
    )

    assert set(discover_runs("ade", tmp_path, "full")) == {"rules"}


def test_analyze_dataset_tier_handles_two_labeled_runs_of_the_same_extractor(tmp_path):
    """The scenario run_label exists for: two T5 checkpoints compared side by side, neither
    one overwriting the other's saved run record."""
    data_dir = tmp_path / "ade"
    sentences_path = data_dir / "sentences.jsonl"
    sentences_path.parent.mkdir(parents=True)
    sentences_path.write_text(
        json.dumps({"id": 0, "text": "Aspirin daily.", "drugs": ["aspirin"], "dosages": []}) + "\n",
        encoding="utf-8",
    )

    def _run_record(fingerprint, run_label, recall_hits):
        return {
            "extractor": "t5",
            "run_label": run_label,
            "fingerprint": fingerprint,
            "split_label": "test (full)",
            "metrics": {},
            "per_sentence": [
                {
                    "id": 0,
                    "recall_hits": recall_hits,
                    "recall_total": 1,
                    "precision_hits": recall_hits,
                    "precision_total": 1,
                }
            ],
        }

    runs_dir = data_dir / "runs"
    runs_dir.mkdir()
    (runs_dir / "t5_v2_fp.json").write_text(
        json.dumps(_run_record("fp", "t5-v2", 1)), encoding="utf-8"
    )
    (runs_dir / "t5_v3_fp.json").write_text(
        json.dumps(_run_record("fp", "t5-v3", 0)), encoding="utf-8"
    )

    from lablens.bias_eval import analyze_dataset_tier

    report = analyze_dataset_tier("ade", "full", data_dir)

    assert report is not None
    assert set(report["extractors"]) == {"t5-v2", "t5-v3"}
