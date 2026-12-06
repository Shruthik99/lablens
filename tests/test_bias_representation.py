import json

import pytest

from lablens.bias_demographics import PoolStats, record_note
from lablens.bias_representation import (
    build_mitigation_report,
    build_representation_report,
    build_run_data,
    compare_distribution,
    format_mitigation_summary,
    format_representation_summary,
    load_manifest,
    manifest_counts,
    proportions,
    strata_categories,
    total_variation_distance,
)


def make_manifest(selected, dropped=None, strategy="random", seed=42, n_requested=4, visited=10):
    return {
        "strategy": strategy,
        "seed": seed,
        "n_requested": n_requested,
        "visited": visited,
        "selected": selected,
        "dropped_no_medications": dropped or {},
    }


def example(age_group="45-64", sex="female", n_medications=2, idx=1):
    return {"idx": idx, "age_group": age_group, "sex": sex, "n_medications": n_medications}


def pool_with(pairs):
    """PoolStats built from (age, sex) summary pairs, via the real recording path."""
    stats = PoolStats()
    for age, sex in pairs:
        record_note(stats, {"patient information": {"age": age, "sex": sex}})
    stats.total_notes = len(pairs)
    return stats


# --- proportions ---


def test_proportions_sum_to_one_and_keep_zero_categories():
    result = proportions({"a": 3, "b": 1}, ("a", "b", "c"))

    assert result == {"a": 0.75, "b": 0.25, "c": 0.0}
    assert sum(result.values()) == pytest.approx(1.0)


def test_proportions_of_empty_counts_are_all_zero_not_an_error():
    assert proportions({}, ("a", "b")) == {"a": 0.0, "b": 0.0}


def test_proportions_ignore_categories_outside_the_fixed_list():
    assert proportions({"a": 1, "zzz": 99}, ("a",)) == {"a": 1.0}


# --- total_variation_distance ---


def test_tvd_is_zero_for_identical_distributions():
    assert total_variation_distance({"a": 5, "b": 5}, {"a": 50, "b": 50}) == pytest.approx(0.0)


def test_tvd_is_one_for_disjoint_distributions():
    assert total_variation_distance({"a": 10}, {"b": 10}, ("a", "b")) == pytest.approx(1.0)


def test_tvd_matches_a_hand_computed_value():
    # sample 0.75/0.25 vs pool 0.50/0.50 -> 0.5 * (0.25 + 0.25) = 0.25
    assert total_variation_distance({"a": 3, "b": 1}, {"a": 1, "b": 1}) == pytest.approx(0.25)


def test_tvd_accounts_for_a_category_missing_from_the_sample():
    # sample 1.0/0.0 vs pool 0.5/0.5 -> 0.5 * (0.5 + 0.5) = 0.5
    assert total_variation_distance({"a": 4}, {"a": 5, "b": 5}, ("a", "b")) == pytest.approx(0.5)


# --- compare_distribution ---


def test_compare_distribution_reports_counts_proportions_and_tvd():
    result = compare_distribution({"f": 3, "m": 1}, {"f": 10, "m": 10}, ("f", "m"))

    assert result["sample_counts"] == {"f": 3, "m": 1}
    assert result["pool_counts"] == {"f": 10, "m": 10}
    assert result["sample_proportions"]["f"] == pytest.approx(0.75)
    assert result["total_variation_distance"] == pytest.approx(0.25)


def test_compare_distribution_keeps_a_category_absent_from_both_sides():
    result = compare_distribution({"f": 1}, {"f": 1}, ("f", "m", "unknown"))
    assert result["sample_counts"]["unknown"] == 0
    assert result["pool_counts"]["m"] == 0


# --- manifest ---


def test_manifest_counts_tallies_every_dimension():
    manifest = make_manifest(
        [
            example(age_group="18-44", sex="female", n_medications=1, idx=1),
            example(age_group="18-44", sex="male", n_medications=3, idx=2),
            example(age_group="18-44", sex="female", n_medications=1, idx=3),
        ]
    )
    age, sex, strata, labels = manifest_counts(manifest)

    assert age["18-44"] == 3
    assert sex["female"] == 2
    assert strata["18-44|female"] == 2
    assert labels["1"] == 2 and labels["3"] == 1


def test_strata_categories_is_the_sorted_union():
    assert strata_categories({"b": 1}, {"a": 1, "c": 1}) == ("a", "b", "c")


def test_load_manifest_round_trips(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest([example()])
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert load_manifest(path)["selected"][0]["idx"] == 1


# --- build_representation_report ---


def test_representation_report_compares_sample_against_pool():
    manifest = make_manifest(
        [
            example(age_group="18-44", sex="female", idx=1),
            example(age_group="18-44", sex="female", idx=2),
        ]
    )
    pool = pool_with([("30", "F"), ("30", "M")])

    report = build_representation_report(manifest, pool, "rev")

    assert report["sex"]["sample_counts"]["female"] == 2
    assert report["sex"]["pool_counts"]["male"] == 1
    # sample is all-female, pool is half -> TVD 0.5
    assert report["sex"]["total_variation_distance"] == pytest.approx(0.5)
    assert report["sampling"]["n_selected"] == 2


def test_representation_report_keeps_unknown_as_its_own_category():
    manifest = make_manifest([example(age_group="unknown", sex="unknown", idx=1)])
    pool = pool_with([("adult", "n/a")])

    report = build_representation_report(manifest, pool, "rev")

    assert report["age_group"]["sample_counts"]["unknown"] == 1
    assert report["sex"]["sample_counts"]["unknown"] == 1
    assert report["age_group"]["total_variation_distance"] == pytest.approx(0.0)


def test_representation_report_separates_attrition_from_the_pool_denominator():
    manifest = make_manifest([example(idx=1)], dropped={"18-44|female": 7, "65-79|male": 2})
    pool = pool_with([("30", "F")])

    report = build_representation_report(manifest, pool, "rev")

    assert report["weak_label_attrition"]["total_dropped"] == 9
    assert report["weak_label_attrition"]["dropped_by_stratum"]["18-44|female"] == 7
    # the dropped notes must not have been subtracted from the pool
    assert report["pool"]["eligible"] == 1


def test_representation_report_records_the_label_distribution():
    manifest = make_manifest(
        [
            example(n_medications=1, idx=1),
            example(n_medications=1, idx=2),
            example(n_medications=4, idx=3),
        ]
    )
    report = build_representation_report(manifest, pool_with([("30", "F")]), "rev")

    assert report["label_distribution"]["medications_per_example"] == {"1": 2, "4": 1}


def test_representation_report_has_no_timestamp_and_no_text():
    manifest = make_manifest([example()])
    report = build_representation_report(manifest, pool_with([("30", "F")]), "rev")
    flat = json.dumps(report)

    for banned in ("generated_at", "timestamp", "git_sha"):
        assert banned not in flat
    assert "never joined to evaluation-set results" in report["source"]["scope"]


def test_format_representation_summary_prints_tvd_and_counts():
    manifest = make_manifest([example()])
    text = format_representation_summary(
        build_representation_report(manifest, pool_with([("50", "F")]), "rev")
    )

    assert "TVD=" in text
    assert "strategy=random" in text


# --- build_run_data ---


# --- build_mitigation_report ---


def _before_after():
    pool = pool_with([("30", "F"), ("30", "M")])
    before = build_representation_report(
        make_manifest(
            [
                example(age_group="18-44", sex="female", idx=1),
                example(age_group="18-44", sex="female", idx=2),
            ],
            strategy="random",
        ),
        pool,
        "rev",
    )
    after = build_representation_report(
        make_manifest(
            [
                example(age_group="18-44", sex="female", idx=1),
                example(age_group="18-44", sex="male", idx=3),
            ],
            strategy="proportional",
        ),
        pool,
        "rev",
    )
    return before, after


def test_mitigation_report_shows_tvd_improving_toward_the_pool():
    before, after = _before_after()
    report = build_mitigation_report(before, after)

    sex = report["representation"]["sex"]
    assert sex["tvd_before"] == pytest.approx(0.5)  # all-female sample vs 50/50 pool
    assert sex["tvd_after"] == pytest.approx(0.0)  # balanced sample matches the pool
    assert sex["tvd_change"] == pytest.approx(-0.5)  # negative = closer to pool


def test_mitigation_report_names_both_strategies():
    before, after = _before_after()
    report = build_mitigation_report(before, after)

    assert report["before"]["strategy"] == "random"
    assert report["after"]["strategy"] == "proportional"


def test_mitigation_report_keeps_the_label_distribution_on_both_sides():
    before, after = _before_after()
    report = build_mitigation_report(before, after)

    assert report["label_distribution"]["before"] == {"2": 2}
    assert report["label_distribution"]["after"] == {"2": 2}


def test_mitigation_report_makes_no_fairness_claim():
    before, after = _before_after()
    report = build_mitigation_report(before, after)

    assert "no demographic fairness claim" in report["scope"]
    assert "no model was retrained" in report["scope"]


def test_format_mitigation_summary_states_the_direction_of_change():
    before, after = _before_after()
    text = format_mitigation_summary(build_mitigation_report(before, after))

    assert "closer to pool" in text
    assert "No demographic fairness claim" in text


def test_format_mitigation_summary_flags_a_regression_as_further_from_pool():
    before, after = _before_after()
    # Swap the two sides: the "after" is now the skewed one.
    text = format_mitigation_summary(build_mitigation_report(after, before))

    assert "further from pool" in text


# --- build_run_data ---


def test_build_run_data_exposes_tvd_as_metrics_and_strategy_as_a_param():
    manifest = make_manifest([example(age_group="18-44", sex="female")], strategy="proportional")
    report = build_representation_report(manifest, pool_with([("30", "M")]), "rev")

    run_data = build_run_data(report)

    assert run_data["params"]["sampling_strategy"] == "proportional"
    assert run_data["metrics"]["tvd_sex"] == pytest.approx(1.0)
    assert run_data["metrics"]["sample_sex_female"] == 1
    assert all(isinstance(v, (int, float)) for v in run_data["metrics"].values())
