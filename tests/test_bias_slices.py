from lablens import bias_slices, extract_rules
from lablens.bias_slices import (
    ABBREV,
    BRAND,
    FULL_NAME,
    GENERIC,
    LONG,
    MEDIUM,
    MULTIPLE,
    NOT_IN_LEXICON,
    SHORT,
    SINGLE,
    ZERO,
    abbreviation_class,
    build_slice_labels,
    drug_class,
    gold_count_bin,
    length_bin,
    single_gold_drug_only,
)


def fake_entry(tty):
    return extract_rules.LexiconEntry(name="x", rxcui="1", tty=tty, ambiguous=False)


def stub_lookup(monkeypatch, mapping):
    """Replace the RxNorm lookup so these tests never load the 23k-term lexicon."""
    monkeypatch.setattr(
        bias_slices.extract_rules,
        "lookup",
        lambda name, mode=None: mapping.get(name),
    )


# --- drug_class ---


def test_drug_class_brand_name_from_bn_term_type(monkeypatch):
    stub_lookup(monkeypatch, {"xalatan": fake_entry("BN")})
    assert drug_class("xalatan") == BRAND


def test_drug_class_generic_from_ingredient_term_types(monkeypatch):
    stub_lookup(monkeypatch, {"latanoprost": fake_entry("IN"), "insulin human": fake_entry("PIN")})
    assert drug_class("latanoprost") == GENERIC
    assert drug_class("insulin human") == GENERIC


def test_drug_class_not_in_lexicon_when_lookup_misses(monkeypatch):
    stub_lookup(monkeypatch, {})
    assert drug_class("nonexistentol") == NOT_IN_LEXICON


def test_drug_class_not_in_lexicon_when_entry_has_no_term_type(monkeypatch):
    # The two hand-written names RxNorm doesn't know carry an empty tty in the TSV.
    stub_lookup(monkeypatch, {"oddname": fake_entry(None)})
    assert drug_class("oddname") == NOT_IN_LEXICON


def test_drug_class_unrecognized_term_type_is_not_silently_generic(monkeypatch):
    stub_lookup(monkeypatch, {"weird": fake_entry("SCD")})
    assert drug_class("weird") == NOT_IN_LEXICON


# --- abbreviation_class ---


def test_abbreviation_class_flags_short_all_caps_tokens():
    assert abbreviation_class("ASA") == ABBREV
    assert abbreviation_class("HCTZ") == ABBREV
    assert abbreviation_class("5FU") == ABBREV


def test_abbreviation_class_treats_ordinary_names_as_full_names():
    assert abbreviation_class("aspirin") == FULL_NAME
    assert abbreviation_class("Latanoprost") == FULL_NAME


def test_abbreviation_class_rejects_single_character_and_overlong_tokens():
    assert abbreviation_class("A") == FULL_NAME
    assert abbreviation_class("ABCDEFG") == FULL_NAME


def test_abbreviation_class_ignores_surrounding_whitespace():
    assert abbreviation_class("  ASA  ") == ABBREV


# --- length_bin (boundaries are the pre-registered ADE dev tertiles) ---


def test_length_bin_boundaries_are_inclusive():
    assert length_bin(100) == SHORT
    assert length_bin(101) == MEDIUM
    assert length_bin(152) == MEDIUM
    assert length_bin(153) == LONG


def test_length_bin_handles_extremes():
    assert length_bin(0) == SHORT
    assert length_bin(10_000) == LONG


def test_length_bin_accepts_custom_bins():
    assert length_bin(50, bins=(10, 20)) == LONG
    assert length_bin(10, bins=(10, 20)) == SHORT


# --- gold_count_bin ---


def test_gold_count_bin_separates_zero_single_and_multiple():
    assert gold_count_bin(0) == ZERO
    assert gold_count_bin(1) == SINGLE
    assert gold_count_bin(2) == MULTIPLE
    assert gold_count_bin(7) == MULTIPLE


# --- single_gold_drug_only ---


def test_only_drug_level_slices_require_a_single_gold_drug():
    assert single_gold_drug_only("drug_class")
    assert single_gold_drug_only("abbreviation")
    assert not single_gold_drug_only("length_bin")
    assert not single_gold_drug_only("gold_count")
    assert not single_gold_drug_only("dataset")


# --- build_slice_labels ---


def test_build_slice_labels_assigns_drug_level_slices_for_single_drug_sentences(monkeypatch):
    stub_lookup(monkeypatch, {"ASA": fake_entry("IN")})
    labels = build_slice_labels(["ASA"], n_chars=80, dataset="ade")

    assert labels["drug_class"] == GENERIC
    assert labels["abbreviation"] == ABBREV
    assert labels["gold_count"] == SINGLE
    assert labels["length_bin"] == SHORT
    assert labels["dataset"] == "ade"


def test_build_slice_labels_leaves_drug_level_slices_unset_for_multi_drug_sentences(monkeypatch):
    stub_lookup(monkeypatch, {"aspirin": fake_entry("IN"), "xalatan": fake_entry("BN")})
    labels = build_slice_labels(["aspirin", "xalatan"], n_chars=200, dataset="ade")

    # A two-drug sentence cannot attribute its single recall figure to either drug.
    assert labels["drug_class"] is None
    assert labels["abbreviation"] is None
    assert labels["gold_count"] == MULTIPLE
    assert labels["length_bin"] == LONG


def test_build_slice_labels_leaves_drug_level_slices_unset_for_zero_drug_sentences(monkeypatch):
    stub_lookup(monkeypatch, {})
    labels = build_slice_labels([], n_chars=40, dataset="glaucoma")

    assert labels["gold_count"] == ZERO
    assert labels["drug_class"] is None
    assert labels["abbreviation"] is None


def test_build_slice_labels_never_returns_the_drug_or_sentence_text(monkeypatch):
    stub_lookup(monkeypatch, {"latanoprost": fake_entry("IN")})
    labels = build_slice_labels(["latanoprost"], n_chars=64, dataset="glaucoma")

    values = [v for v in labels.values() if v is not None]
    assert "latanoprost" not in values
    assert all(
        v
        in bias_slices.DRUG_CLASSES
        + bias_slices.ABBREVIATION_CLASSES
        + bias_slices.LENGTH_BINS
        + bias_slices.GOLD_COUNT_BINS
        + ("ade", "glaucoma")
        for v in values
    )
