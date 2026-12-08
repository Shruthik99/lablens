import itertools

import pytest

from lablens.ade_compare_runs import (
    align_by_id,
    compare_two_runs,
    compute_metric,
    paired_bootstrap_diff,
    verify_same_sample,
)


def make_run(extractor: str, fingerprint: str, per_sentence: list[dict]) -> dict:
    return {"extractor": extractor, "fingerprint": fingerprint, "per_sentence": per_sentence}


def sent(id_, recall_hits, recall_total, precision_hits, precision_total):
    return {
        "id": id_,
        "recall_hits": recall_hits,
        "recall_total": recall_total,
        "precision_hits": precision_hits,
        "precision_total": precision_total,
        "dose_hits": 0,
        "dose_total": 0,
    }


def test_compute_metric_recall_and_precision_are_micro_rates():
    sample = [sent(0, 1, 2, 1, 1), sent(1, 1, 2, 0, 1)]
    assert compute_metric(sample, "recall") == pytest.approx(0.5)
    assert compute_metric(sample, "precision") == pytest.approx(0.5)


def test_compute_metric_f1_is_harmonic_mean_of_micro_recall_and_precision():
    sample = [sent(0, 1, 1, 1, 1)]
    assert compute_metric(sample, "f1") == pytest.approx(1.0)


def test_compute_metric_f1_is_zero_when_no_opportunities():
    sample = [sent(0, 0, 0, 0, 0)]
    assert compute_metric(sample, "f1") == 0.0


def test_compute_metric_rejects_unknown_metric():
    with pytest.raises(ValueError):
        compute_metric([sent(0, 1, 1, 1, 1)], "accuracy")


def test_align_by_id_sorts_regardless_of_input_order():
    run = make_run("rules", "fp", [sent(2, 0, 1, 0, 1), sent(0, 1, 1, 1, 1), sent(1, 0, 1, 0, 1)])
    aligned = align_by_id(run)
    assert [r["id"] for r in aligned] == [0, 1, 2]


def test_verify_same_sample_passes_when_fingerprints_match():
    run_a = make_run("rules", "fp1", [])
    run_b = make_run("t5", "fp1", [])
    verify_same_sample(run_a, run_b)


def test_verify_same_sample_raises_when_fingerprints_differ():
    run_a = make_run("rules", "fp1", [])
    run_b = make_run("t5", "fp2", [])
    with pytest.raises(ValueError, match="different sentence samples"):
        verify_same_sample(run_a, run_b)


def test_paired_bootstrap_diff_observed_values_match_compute_metric():
    sentences_a = [sent(0, 1, 2, 1, 1), sent(1, 1, 2, 1, 1)]
    sentences_b = [sent(0, 2, 2, 1, 1), sent(1, 2, 2, 1, 1)]

    result = paired_bootstrap_diff(sentences_a, sentences_b, "recall", n_resamples=50)

    assert result["a"] == pytest.approx(0.5)
    assert result["b"] == pytest.approx(1.0)
    assert result["diff"] == pytest.approx(0.5)


def test_paired_bootstrap_diff_ci_brackets_a_clear_improvement():
    sentences_a = [sent(i, 0, 1, 0, 1) for i in range(20)]
    sentences_b = [sent(i, 1, 1, 1, 1) for i in range(20)]

    result = paired_bootstrap_diff(sentences_a, sentences_b, "recall", n_resamples=200)

    ci_lo, ci_hi = result["ci"]
    assert ci_lo > 0.5
    assert ci_hi <= 1.0


def test_paired_bootstrap_diff_ci_is_tight_around_zero_when_runs_are_identical():
    sentences = [sent(i, 1, 2, 1, 2) for i in range(20)]

    result = paired_bootstrap_diff(sentences, sentences, "precision", n_resamples=200)

    ci_lo, ci_hi = result["ci"]
    assert ci_lo == pytest.approx(0.0)
    assert ci_hi == pytest.approx(0.0)


def test_compare_two_runs_raises_on_fingerprint_mismatch():
    run_a = make_run("rules", "fp1", [sent(0, 1, 1, 1, 1)])
    run_b = make_run("t5", "fp2", [sent(0, 1, 1, 1, 1)])
    with pytest.raises(ValueError):
        compare_two_runs(run_a, run_b)


def test_compare_two_runs_returns_all_three_metrics():
    run_a = make_run("rules", "fp1", [sent(0, 1, 2, 1, 1), sent(1, 0, 1, 1, 1)])
    run_b = make_run("t5", "fp1", [sent(0, 2, 2, 1, 1), sent(1, 1, 1, 1, 1)])

    comparison = compare_two_runs(run_a, run_b)

    assert set(comparison.keys()) == {"recall", "precision", "f1"}
    assert comparison["recall"]["b"] == pytest.approx(1.0)


# --- 2-4 run CLI validation ---


def _write_run_file(path, extractor, fingerprint, per_sentence):
    from lablens.ade_eval import save_run_record

    save_run_record(
        path,
        extractor=extractor,
        split_label="test (full)",
        fingerprint=fingerprint,
        metrics={"per_sentence": per_sentence},
    )


def test_main_accepts_and_compares_four_runs(tmp_path, monkeypatch, capsys):
    """4 run-record files (e.g. V1/V2/V3-candidate/V3-selected) must run all C(4,2)=6
    pairwise comparisons without the 2-3 cap raising."""
    from lablens.ade_compare_runs import main

    labels = ("v1", "v2", "v3", "v4")
    paths = []
    for i, label in enumerate(labels):
        path = tmp_path / f"{label}.json"
        _write_run_file(path, label, "fp", [sent(0, i, 2, 1, 1)])
        paths.append(str(path))

    monkeypatch.setattr("sys.argv", ["ade_compare_runs", *paths])
    main()

    output = capsys.readouterr().out
    for a, b in itertools.combinations(labels, 2):
        assert f"{a}  vs  {b}" in output


def test_main_rejects_a_single_run(tmp_path, monkeypatch, capsys):
    from lablens.ade_compare_runs import main

    path = tmp_path / "v1.json"
    _write_run_file(path, "v1", "fp", [sent(0, 1, 1, 1, 1)])

    monkeypatch.setattr("sys.argv", ["ade_compare_runs", str(path)])
    with pytest.raises(SystemExit):
        main()
    assert "2 to 4" in capsys.readouterr().err


def test_main_rejects_five_runs(tmp_path, monkeypatch, capsys):
    from lablens.ade_compare_runs import main

    paths = []
    for i in range(5):
        path = tmp_path / f"v{i}.json"
        _write_run_file(path, f"v{i}", "fp", [sent(0, 1, 1, 1, 1)])
        paths.append(str(path))

    monkeypatch.setattr("sys.argv", ["ade_compare_runs", *paths])
    with pytest.raises(SystemExit):
        main()
    assert "2 to 4" in capsys.readouterr().err
