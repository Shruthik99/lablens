import json
import logging
import random
import re
from collections import Counter

from lablens.synthetic_data import (
    DEFAULT_N_ABBREVIATION_DOCUMENTS,
    _ListFamilyRange,
    _sample_drugs,
    build_manifest,
    build_quality_report,
    count_pool_overlap,
    generate_invariance,
    generate_split,
    main,
    write_jsonl,
)
from lablens.synthetic_templates import (
    ABBREVIATION_FAMILY,
    ABBREVIATION_POOL,
    ALL_DRUGS,
    CATEGORY_PROFILES,
    NOTATION_AXES,
    ROUTE_ONLY_ABBREVIATION,
    TAPER_SCHEDULES,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    all_dose_frequencies,
    exceeds_daily_max,
    is_prn_capable,
)

FIELD_KEYS = (
    "drug",
    "generic",
    "strength",
    "dosage",
    "route",
    "frequency",
    "duration",
    "action",
    "setting",
)


def _all_docs(seed=42, n_train=200, n_test=120):
    train = generate_split(seed, n_train, TRAIN_FAMILIES, "train", "synth-train")
    test = generate_split(seed, n_test, TEST_FAMILIES, "test", "synth-test")
    return train, test


# --- offsets match the text exactly --------------------------------------------------


def test_every_medication_span_matches_the_text_exactly():
    train, test = _all_docs()
    for doc in train + test:
        text = doc["text"]
        for med in doc["medications"]:
            assert text[med["start"] : med["end"]] == med["drug"]
            line_start, line_end = med["line_span"]
            assert text[line_start:line_end] == med["evidence"]
            for field, (start, end) in med["spans"].items():
                expected = med["drug"] if field == "drug" else med[field]
                assert text[start:end] == expected, (doc["family"], field, med)


def test_every_non_prescription_span_matches_the_text_exactly():
    train, test = _all_docs()
    for doc in train + test:
        text = doc["text"]
        for neg in doc["non_prescriptions"]:
            assert text[neg["start"] : neg["end"]] == neg["text"]


def test_synthetic_offsets_diverge_from_the_line_only_convention_by_design():
    # extract_rules.py sets start/end to the LINE; synthetic gold sets them to the
    # DRUG MENTION. Pin that these are genuinely different spans (not accidentally
    # equal for every record), and that line_span recovers the line convention.
    train, _test = _all_docs()
    mention_spans_differ_from_line = False
    for doc in train:
        text = doc["text"]
        for med in doc["medications"]:
            if (med["start"], med["end"]) != tuple(med["line_span"]):
                mention_spans_differ_from_line = True
            assert text[med["line_span"][0] : med["line_span"][1]] == med["evidence"]
    assert mention_spans_differ_from_line


# --- determinism by seed -------------------------------------------------------------


def test_generation_is_deterministic_for_the_same_seed():
    train_a, test_a = _all_docs(seed=42)
    train_b, test_b = _all_docs(seed=42)
    assert train_a == train_b
    assert test_a == test_b


def test_generation_differs_for_a_different_seed():
    train_a, _ = _all_docs(seed=42)
    train_b, _ = _all_docs(seed=7)
    assert train_a != train_b


def test_raising_document_count_leaves_earlier_documents_byte_identical():
    small = generate_split(42, 50, TRAIN_FAMILIES, "train", "synth-train")
    larger = generate_split(42, 80, TRAIN_FAMILIES, "train", "synth-train")
    assert larger[:50] == small


def test_main_writes_byte_identical_files_across_two_runs(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    common_args = [
        "--n-train-documents",
        "20",
        "--n-test-documents",
        "12",
        "--invariance-base-documents",
        "2",
        # Explicit, under tmp_path: the default is "reports/synthetic_quality_report.json"
        # relative to cwd, which would otherwise write into the real repo during a test run.
        "--quality-report",
        str(tmp_path / "synthetic_quality_report.json"),
    ]
    main(["--out", str(out_a), "--seed", "42", *common_args])
    main(["--out", str(out_b), "--seed", "42", *common_args])

    for name in ("documents_train.jsonl", "documents_test.jsonl", "invariance.jsonl"):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()


# --- no template family in both splits ------------------------------------------------


def test_no_template_family_appears_in_both_generated_splits():
    train, test = _all_docs()
    train_families = {doc["family"] for doc in train}
    test_families = {doc["family"] for doc in test}
    assert train_families & test_families == set()
    assert train_families == set(TRAIN_FAMILIES)
    assert test_families == set(TEST_FAMILIES)


# --- demographic invariance ------------------------------------------------------------


def test_invariance_variants_share_identical_medication_field_tuples():
    docs = generate_invariance(42, 5, (34, 67, 81), ("female", "male"))
    groups: dict[str, list[dict]] = {}
    for doc in docs:
        groups.setdefault(doc["invariance_group"], []).append(doc)

    assert groups  # sanity: something was generated
    for group_docs in groups.values():
        assert len(group_docs) == 3 * 2  # 3 ages x 2 sexes
        field_tuples = {
            tuple(tuple(med[k] for k in FIELD_KEYS) for med in doc["medications"])
            for doc in group_docs
        }
        assert len(field_tuples) == 1, "medication facts must not depend on demographics"

        demographics_seen = {
            (doc["demographics"]["age"], doc["demographics"]["sex"]) for doc in group_docs
        }
        assert len(demographics_seen) == 6  # every (age, sex) combination is distinct


def test_invariance_offsets_are_not_required_to_match_across_variants():
    # Field values match (checked above); offsets are allowed -- and in practice need
    # -- to differ, since demographic sentences of different lengths shift everything
    # that follows. This pins that expectation rather than leaving it undocumented.
    docs = generate_invariance(42, 1, (34, 81), ("female", "male"))
    starts = {doc["medications"][0]["start"] for doc in docs}
    assert len(starts) > 1


# --- RxNorm-grounded pool is exercised through generation (depth check) ---------------


def test_pool_is_exercised_by_rxnorm_grounded_names_only():
    import csv
    from importlib import resources

    data = (
        resources.files("lablens")
        .joinpath("resources/rxnorm_lexicon.tsv")
        .read_text(encoding="utf-8")
    )
    lexicon_names = {row["name"] for row in csv.DictReader(data.splitlines(), delimiter="\t")}

    train, test = _all_docs()
    for doc in train + test:
        for med in doc["medications"]:
            name = (med["generic"] or med["drug"]).lower()
            assert name in lexicon_names, med


# --- pool-overlap counting logic (pure function; no data/ reads, no repo writes) ------


def test_count_pool_overlap_counts_case_insensitively():
    result = count_pool_overlap({"Aspirin", "Lipitor"}, {"aspirin"})
    assert result == {"pool_size": 2, "eval_vocab_size": 1, "overlap": 1}


def test_count_pool_overlap_is_zero_for_disjoint_sets():
    result = count_pool_overlap({"aspirin"}, {"ibuprofen"})
    assert result["overlap"] == 0


def test_count_pool_overlap_handles_empty_eval_set():
    result = count_pool_overlap({"aspirin", "ibuprofen"}, set())
    assert result == {"pool_size": 2, "eval_vocab_size": 0, "overlap": 0}


# --- negatives are genuinely negative --------------------------------------------------


def test_no_non_prescription_span_overlaps_any_medication_span():
    train, test = _all_docs()
    for doc in train + test:
        for neg in doc["non_prescriptions"]:
            for med in doc["medications"]:
                overlap = neg["start"] < med["end"] and med["start"] < neg["end"]
                assert not overlap, (doc["family"], neg, med)


def test_families_declaring_allergies_actually_produce_at_least_one():
    from lablens.synthetic_templates import FAMILY_NOTATION_AXES

    train, test = _all_docs()
    allergy_families = {f for f, axes in FAMILY_NOTATION_AXES.items() if "allergy" in axes}
    seen_with_allergy = set()
    for doc in train + test:
        if any(n["kind"] == "allergy" for n in doc["non_prescriptions"]):
            seen_with_allergy.add(doc["family"])
    assert allergy_families <= seen_with_allergy


# --- notation coverage is balanced across the split -----------------------------------

_ABBREVIATION_RE = re.compile(r"\b(PO|p\.o\.|BID|TID|QID|QHS|INH|SC|subcut)\b")
_OPHTHALMIC_OR_OTIC_ROUTES = {"OU", "OS", "OD", "AU", "AS", "AD"}


def _axes_present(docs: list[dict]) -> set[str]:
    axes: set[str] = set()
    for doc in docs:
        for med in doc["medications"]:
            if med.get("strength") and "%" in med["strength"]:
                axes.add("percent_strength")
            if med.get("dosage") and ("drop" in med["dosage"] or "puff" in med["dosage"]):
                axes.add("drop_or_puff_dosage")
            if med.get("route") in _OPHTHALMIC_OR_OTIC_ROUTES:
                axes.add("ophthalmic_or_otic_route")
            if med.get("frequency") and "PRN" in med["frequency"].upper():
                axes.add("prn")
            if med.get("action") == "decrease":
                axes.add("taper")
            if med.get("action") == "stop":
                axes.add("stop")
            for value in (med.get("route"), med.get("frequency")):
                if value and _ABBREVIATION_RE.search(value):
                    axes.add("abbreviation")
        for neg in doc["non_prescriptions"]:
            if neg["kind"] == "allergy":
                axes.add("allergy")
    return axes


def test_every_notation_axis_appears_in_both_generated_splits():
    train, test = _all_docs()
    train_axes = _axes_present(train)
    test_axes = _axes_present(test)
    assert train_axes == set(NOTATION_AXES), set(NOTATION_AXES) - train_axes
    assert test_axes == set(NOTATION_AXES), set(NOTATION_AXES) - test_axes


def test_every_family_appears_at_least_once():
    train, test = _all_docs(n_train=50, n_test=30)
    families = {doc["family"] for doc in train + test}
    assert families == set(TRAIN_FAMILIES) | set(TEST_FAMILIES)


# --- privacy: no document text leaks into logs ----------------------------------------


def test_generation_logs_no_document_text(caplog):
    with caplog.at_level(logging.INFO):
        train, test = _all_docs(n_train=10, n_test=6)

    all_text = "\n".join(doc["text"] for doc in train + test)
    for record in caplog.records:
        message = record.getMessage()
        assert message not in all_text
        # Every logged message is short/structural; none should contain a newline,
        # which every generated document text does (multi-line by construction).
        assert "\n" not in message


# --- manifest and quality report never contain document text -------------------------


def test_manifest_and_quality_report_never_contain_document_text():
    train, test = _all_docs(n_train=20, n_test=12)
    invariance = generate_invariance(42, 2, (34, 67), ("female", "male"))

    manifest = build_manifest(42, train, test, invariance)
    report = build_quality_report(train, test, invariance)

    manifest_json = json.dumps(manifest)
    report_json = json.dumps(report)
    for doc in train + test + invariance:
        assert doc["text"] not in manifest_json
        assert doc["text"] not in report_json


def test_list_family_medication_count_is_configurable():
    # Only the four list-style families scale with the configured range; everything
    # else stays at its own small, fixed size (real narrative/SOAP paragraphs name a
    # handful of medications by design, regardless of how long the structured
    # discharge list is allowed to get).
    narrow = _ListFamilyRange(min_medications=5, max_medications=5)
    train = generate_split(42, 200, TRAIN_FAMILIES, "train", "synth-train", narrow)
    test = generate_split(42, 120, TEST_FAMILIES, "test", "synth-test", narrow)

    by_family: dict[str, list[int]] = {}
    for doc in train + test:
        by_family.setdefault(doc["family"], []).append(len(doc["medications"]))

    assert set(by_family["discharge_numbered_list"]) == {5}
    assert set(by_family["allergy_and_home_meds"]) == {5}
    assert min(by_family["discharge_table"]) == 5  # clamped up to the 3 guaranteed rows, but 5 >= 3
    assert min(by_family["continue_stop_sections"]) > 5  # CONTINUE(5) + STOP(1) + taper steps

    # Not scaled: these stay at their original small sizes regardless of the range.
    assert set(by_family["narrative_plan"]) == {4}
    assert set(by_family["soap_plan"]) == {3}
    assert set(by_family["ophthalmic_regimen"]) <= {2, 3}
    assert set(by_family["steroid_taper"]) <= {4, 5}


def test_sample_drugs_returns_nothing_for_a_zero_or_negative_count():
    # Regression: an earlier version of the greedy sampling loop only checked
    # len(chosen) == k *after* appending, so k=0 (e.g. discharge_table's "no extra
    # rows needed" case, target_n - len(rows) == 0) never matched and the loop
    # silently consumed the entire remaining pool instead of returning [].
    rng = random.Random(1)
    assert _sample_drugs(rng, ALL_DRUGS, 0, category="oral") == []
    assert _sample_drugs(rng, ALL_DRUGS, -1, category="oral") == []


def test_discharge_table_never_exceeds_the_configured_maximum():
    narrow = _ListFamilyRange(min_medications=2, max_medications=15)
    docs = generate_split(42, 120, TEST_FAMILIES, "test", "synth-test", narrow)
    counts = [len(doc["medications"]) for doc in docs if doc["family"] == "discharge_table"]
    assert counts
    assert max(counts) <= 15


def test_list_family_medication_count_spans_the_full_configured_range():
    wide = _ListFamilyRange(min_medications=2, max_medications=15)
    train = generate_split(42, 200, TRAIN_FAMILIES, "train", "synth-train", wide)

    counts = [
        len(doc["medications"]) for doc in train if doc["family"] == "discharge_numbered_list"
    ]
    assert min(counts) == 2
    assert max(counts) == 15


def test_no_drug_repeats_within_a_document_except_a_tapers_own_steps():
    from lablens.synthetic_templates import TAPERABLE_GENERICS

    train, test = _all_docs()
    name_to_generic = {(d.brand or d.generic).lower(): d.generic for d in ALL_DRUGS}

    for doc in train + test:
        generics = [
            name_to_generic.get(m["drug"].lower(), m["drug"].lower()) for m in doc["medications"]
        ]
        duplicated = {g for g in generics if generics.count(g) > 1}
        if doc["family"] in ("continue_stop_sections", "steroid_taper"):
            # Only a taper's own drug may repeat (across its multi-step schedule and
            # its final "stop" line) -- never anything else in these two families.
            assert duplicated <= TAPERABLE_GENERICS, (doc["family"], duplicated)
        else:
            assert not duplicated, (doc["family"], doc["medications"])


def test_no_two_drugs_sharing_a_therapeutic_class_appear_in_one_document():
    # Two different generics in the same drug_class (two antibiotics, two
    # antipsychotics, ...) read as a redundant/duplicated prescription even though
    # they're not literally the same drug. Taper drugs have no drug_class, so this
    # doesn't need a taper exception the way the same-generic check does.
    train, test = _all_docs()
    found_a_classed_drug = False
    for doc in train + test:
        classes_seen: list[str] = []
        for med in doc["medications"]:
            drug = _match_pool_drug(med["drug"], med.get("route"))
            if drug is not None and drug.drug_class:
                found_a_classed_drug = True
                classes_seen.append(drug.drug_class)
        duplicated_classes = {c for c in classes_seen if classes_seen.count(c) > 1}
        assert not duplicated_classes, (doc["family"], doc["medications"])
    assert found_a_classed_drug  # sanity: classed drugs are actually exercised


def test_write_jsonl_round_trips(tmp_path):
    train, _test = _all_docs(n_train=5, n_test=0)
    path = tmp_path / "documents_train.jsonl"
    write_jsonl(path, train)

    loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert loaded == train


# --- clinical correctness: strengths/frequencies are drug-specific, PRN is gated -----
# Regression tests for a reported bug: a shared category-wide vocabulary rendered
# clinically impossible combinations (losartan 40 mg -- not a marketed strength;
# losartan PRN -- a daily antihypertensive is never PRN; budesonide PRN -- a
# scheduled inhaled corticosteroid controller; bimatoprost 0.15% -- not bimatoprost's
# concentration). Strengths/frequencies are now per-drug (synthetic_templates.PoolDrug);
# these tests check every GENERATED document against the pool's own declared sets,
# so a future regression back to a shared vocabulary fails here.


def _match_pool_drug(name: str, route: str | None):
    """Resolve a generated medication's surface `drug`/`route` back to the PoolDrug
    that rendered it. Disambiguates by route when one surface name exists in more
    than one category (e.g. ciprofloxacin as both oral and otic) -- their route sets
    never overlap (tests/test_synthetic_templates.py)."""
    name_lower = name.lower()
    candidates = [d for d in ALL_DRUGS if (d.brand or d.generic).lower() == name_lower]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    if route is None:
        return None
    for drug in candidates:
        if route in CATEGORY_PROFILES[drug.category].routes:
            return drug
    return None


def _match_dose_candidates(drug, med: dict):
    """Resolve a generated medication back to the Dose(s) it could have been
    rendered from. When `dosage` is shown, both dosage and strength must match --
    the unambiguous case. When it isn't (every strength-only renderer: CONTINUE
    sections, narrative/SOAP paragraphs, allergy/home-meds), only strength is
    available to match on, but those renderers also guarantee count == 1 (see
    synthetic_data._pick_dose's `count` filter -- a multi-unit dose would otherwise
    render as a misleadingly bare per-unit strength), so that's included too."""
    if med.get("dosage") is not None:
        return [
            dose
            for dose in drug.doses
            if dose.dosage == med["dosage"] and dose.strength == med.get("strength")
        ]
    return [dose for dose in drug.doses if dose.strength == med.get("strength") and dose.count == 1]


def test_every_generated_strength_and_frequency_is_in_that_drugs_allowed_set():
    train, test = _all_docs()
    checked = 0
    for doc in train + test:
        for med in doc["medications"]:
            drug = _match_pool_drug(med["drug"], med.get("route"))
            if drug is None:
                continue
            checked += 1
            if med.get("duration") is not None:
                # A taper step: strength comes from TAPER_SCHEDULES[drug.generic], a
                # separate drug-specific schedule, not the drug's own maintenance
                # doses (see synthetic_templates.TAPER_SCHEDULES).
                taper_doses = {
                    step for schedule in TAPER_SCHEDULES[drug.generic] for step in schedule
                }
                assert med["strength"] in taper_doses, (med["drug"], med["strength"])
                assert med["frequency"] == "daily"
                continue
            if med.get("strength") is not None:
                allowed_strengths = {dose.strength for dose in drug.doses}
                assert med["strength"] in allowed_strengths, (
                    med["drug"],
                    med["strength"],
                    allowed_strengths,
                )
    assert checked > 0


def test_every_generated_frequency_is_valid_for_its_own_strength_specific_dose():
    # Regression: frequency must be tied to the SPECIFIC dose (strength + count), not
    # just "any frequency this drug ever uses at any strength" -- e.g. fexofenadine
    # 180 mg is once daily, 60 mg is BID; a drug-pooled frequency set would wrongly
    # allow "180 mg BID". Dosage-less renderers (CONTINUE section, narrative/SOAP,
    # allergy/home-meds) only show a strength, so candidates are matched by strength
    # alone there; dosage-showing renderers also require the dosage to match.
    train, test = _all_docs()
    checked = 0
    for doc in train + test:
        for med in doc["medications"]:
            if med.get("duration") is not None or med.get("frequency") is None:
                continue
            drug = _match_pool_drug(med["drug"], med.get("route"))
            if drug is None:
                continue
            candidates = _match_dose_candidates(drug, med)
            assert candidates, (med["drug"], med.get("strength"), med.get("dosage"))
            checked += 1
            allowed: set[str] = set()
            for dose in candidates:
                allowed |= set(all_dose_frequencies(drug, dose))
            assert med["frequency"] in allowed, (
                med["drug"],
                med.get("strength"),
                med["frequency"],
                allowed,
            )
    assert checked > 0


def test_every_generated_dosage_form_and_count_is_in_that_drugs_allowed_set():
    train, test = _all_docs()
    checked = 0
    for doc in train + test:
        for med in doc["medications"]:
            if med.get("duration") is not None:
                continue  # a taper step states no dosage form/count at all
            drug = _match_pool_drug(med["drug"], med.get("route"))
            if drug is None or med.get("dosage") is None:
                continue
            checked += 1
            allowed_dosages = {dose.dosage for dose in drug.doses}
            assert med["dosage"] in allowed_dosages, (med["drug"], med["dosage"], allowed_dosages)
    assert checked > 0


def test_every_generated_doses_strength_times_count_is_within_the_drugs_own_range():
    # Regression test for the reported bug: a rendered (strength, dosage) pair must
    # be one the drug's own Dose list actually authored together -- never a strength
    # and a dosage-form/count combined independently.
    train, test = _all_docs()
    checked = 0
    for doc in train + test:
        for med in doc["medications"]:
            if med.get("duration") is not None or med.get("dosage") is None:
                continue
            drug = _match_pool_drug(med["drug"], med.get("route"))
            if drug is None:
                continue
            checked += 1
            matching_doses = [
                dose
                for dose in drug.doses
                if dose.dosage == med["dosage"] and dose.strength == med.get("strength")
            ]
            assert matching_doses, (med["drug"], med.get("strength"), med["dosage"], drug.doses)
    assert checked > 0


def test_no_prn_looking_frequency_is_rendered_for_a_non_prn_capable_drug():
    train, test = _all_docs()
    found_a_prn_case = False
    for doc in train + test:
        for med in doc["medications"]:
            frequency = med.get("frequency")
            if not frequency or "PRN" not in frequency.upper():
                continue
            found_a_prn_case = True
            drug = _match_pool_drug(med["drug"], med.get("route"))
            assert drug is not None, med["drug"]
            assert is_prn_capable(drug), (med["drug"], frequency)
            # Resolved against the SPECIFIC dose rendered (a dose-level override can
            # differ from the drug's own default -- see dose_prn_frequencies), not
            # the drug's pooled prn_frequencies.
            candidates = _match_dose_candidates(drug, med)
            allowed: set[str] = set()
            for dose in candidates:
                allowed |= set(all_dose_frequencies(drug, dose))
            assert frequency in allowed, (med["drug"], frequency, allowed)
    assert found_a_prn_case  # sanity: the PRN axis is actually exercised


def test_ipratropium_is_never_rendered_with_a_prn_frequency():
    train, test = _all_docs()
    found_ipratropium = False
    for doc in train + test:
        for med in doc["medications"]:
            if med["drug"].lower() not in ("ipratropium", "atrovent"):
                continue
            found_ipratropium = True
            assert "PRN" not in (med.get("frequency") or "").upper(), med
    assert found_ipratropium


def test_no_generated_dose_frequency_combination_exceeds_the_drugs_daily_max():
    train, test = _all_docs()
    checked = 0
    for doc in train + test:
        for med in doc["medications"]:
            if med.get("duration") is not None or med.get("frequency") is None:
                continue
            drug = _match_pool_drug(med["drug"], med.get("route"))
            if drug is None:
                continue
            candidates = _match_dose_candidates(drug, med)
            for dose in candidates:
                result = exceeds_daily_max(drug, dose, med["frequency"])
                if result is not None:
                    checked += 1
                assert not result, (med["drug"], dose, med["frequency"])
    assert checked > 0


def test_discharge_table_cells_match_their_declared_column():
    train, test = _all_docs()
    tables = [doc for doc in train + test if doc["family"] == "discharge_table"]
    assert tables

    for doc in tables:
        lines = doc["text"].split("\n")
        assert lines[0] == "Drug | Strength | Dosage | Route | Frequency"
        data_lines = [line for line in lines[1:] if line]
        assert len(data_lines) == len(doc["medications"])
        for line, med in zip(data_lines, doc["medications"]):
            cells = line.split(" | ")
            assert len(cells) == 5, line
            assert cells[0] == med["drug"]
            assert cells[1] == (med["strength"] or "--")
            assert cells[2] == med["dosage"]
            assert cells[3] == med["route"]
            assert cells[4] == med["frequency"]
            # No cramming: the dosage cell never contains a frequency token, and the
            # frequency cell never contains a dosage-form token.
            assert "PRN" not in cells[2].upper()
            assert not any(word in cells[4] for word in ("puff", "drop", "tablet"))


# --- abbreviation corpus (documents_abbrev.jsonl) ---


def _abbrev_docs(n=20):
    return generate_split(
        42, n, (ABBREVIATION_FAMILY,), "abbrev", "synth-abbrev", _ListFamilyRange(2, 15)
    )


def test_every_abbreviation_document_carries_every_abbreviation_axis():
    """Coverage by construction, not by chance: a 50-document corpus must not be able to
    drift into only the easy case. Checked against generated documents, not against a
    declaration (the same contract NOTATION_AXES coverage is held to)."""
    for doc in _abbrev_docs():
        kinds = {n["kind"] for n in doc["non_prescriptions"]}
        assert "ambiguous_abbreviation" in kinds, doc["doc_id"]
        assert "non_drug_abbreviation" in kinds, doc["doc_id"]
        assert "full_name_restatement" in kinds, doc["doc_id"]
        assert any(m["route"] == ROUTE_ONLY_ABBREVIATION for m in doc["medications"]), doc["doc_id"]


def test_abbreviated_drug_values_are_kept_exactly_as_written():
    """ "HCTZ".title() is "Hctz" and "FeSO4".title() is "Feso4" -- an abbreviation put
    through the list-capitalizer would stop being the string prescribers write, and the
    gold value must be the surface form, never the expansion."""
    surfaces = {a.surface for a in ABBREVIATION_POOL}
    seen = set()
    # The committed corpus size, so the mixed-case surfaces below are actually drawn.
    for doc in _abbrev_docs(DEFAULT_N_ABBREVIATION_DOCUMENTS):
        for med in doc["medications"]:
            if med["drug"] in surfaces:
                seen.add(med["drug"])
                assert doc["text"][med["start"] : med["end"]] == med["drug"]
    assert {"HCTZ", "FeSO4", "KCl", "CaCO3", "MgO"} <= seen


def test_an_abbreviations_expansion_travels_in_the_non_scored_generic_field():
    surf2gen = {a.surface: a.generic for a in ABBREVIATION_POOL}
    for doc in _abbrev_docs():
        for med in doc["medications"]:
            if med["drug"] in surf2gen:
                assert med["generic"] == surf2gen[med["drug"]]


def test_no_document_prescribes_two_abbreviations_for_the_same_drug():
    """ "HCTZ" and "HCT" both mean hydrochlorothiazide and must never both appear."""
    surf2gen = {a.surface: a.generic for a in ABBREVIATION_POOL}
    for doc in _abbrev_docs():
        generics = [surf2gen[m["drug"]] for m in doc["medications"] if m["drug"] in surf2gen]
        assert len(generics) == len(set(generics)), doc["doc_id"]


def test_the_full_name_restatement_names_a_drug_prescribed_in_the_same_document():
    """The restatement is the co-occurrence case: it must restate one of THIS document's
    abbreviated prescriptions, or it is just an unrelated drug mention."""
    surf2gen = {a.surface: a.generic for a in ABBREVIATION_POOL}
    for doc in _abbrev_docs():
        prescribed = {surf2gen[m["drug"]] for m in doc["medications"] if m["drug"] in surf2gen}
        restated = [
            n["text"].lower()
            for n in doc["non_prescriptions"]
            if n["kind"] == "full_name_restatement"
        ]
        assert len(restated) == 1, doc["doc_id"]
        assert restated[0] in prescribed, doc["doc_id"]


def test_document_level_drug_matching_overcounts_abbreviation_recall():
    """Guards a real measurement trap, found while building this corpus.

    Every document restates one abbreviated prescription under its full ingredient name,
    so that drug's name is present in the document twice: once abbreviated, once not. A
    document- or sentence-level drug-set metric (ade_eval.score_sentence is one) therefore
    credits an extractor that only caught the full name. Abbreviation recall on this corpus
    must be attributed per mention -- by line or span -- and this test fails if the
    restatement ever stops being a distinct line, which is what makes that attribution
    possible.
    """
    for doc in _abbrev_docs():
        restatement = next(
            n for n in doc["non_prescriptions"] if n["kind"] == "full_name_restatement"
        )
        restatement_line = _line_bounds(doc["text"], restatement["start"])
        for med in doc["medications"]:
            assert tuple(med["line_span"]) != restatement_line, doc["doc_id"]


def _line_bounds(text, pos):
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return (start, len(text) if end == -1 else end)


def test_every_ambiguous_surface_appears_both_as_a_drug_and_as_a_non_drug():
    """The balance invariant. An ambiguous surface that only ever appears as a
    prescription teaches that those letters are always a drug -- the exact bias this
    corpus exists to probe -- so each one must show up on both sides."""
    docs = _abbrev_docs(DEFAULT_N_ABBREVIATION_DOCUMENTS)
    prescribed = Counter(m["drug"] for doc in docs for m in doc["medications"])
    negated = Counter()
    for doc in docs:
        for neg in doc["non_prescriptions"]:
            for abbreviation in ABBREVIATION_POOL:
                if re.search(rf"\b{re.escape(abbreviation.surface)}\b", neg["text"], re.IGNORECASE):
                    negated[abbreviation.surface] += 1

    for abbreviation in ABBREVIATION_POOL:
        if not abbreviation.ambiguous:
            continue
        assert prescribed[abbreviation.surface] > 0, abbreviation.surface
        assert negated[abbreviation.surface] > 0, abbreviation.surface


def test_an_ambiguous_surface_sometimes_appears_only_as_a_non_drug():
    """At least one document must state an ambiguous surface in its non-drug sense without
    prescribing it, or "mentioned anywhere in this document" is a free correct answer."""
    ambiguous = {a.surface for a in ABBREVIATION_POOL if a.ambiguous}
    found = False
    for doc in _abbrev_docs(DEFAULT_N_ABBREVIATION_DOCUMENTS):
        drugs = {m["drug"] for m in doc["medications"]}
        for neg in doc["non_prescriptions"]:
            if neg["kind"] != "ambiguous_abbreviation":
                continue
            for surface in ambiguous:
                if (
                    re.search(rf"\b{re.escape(surface)}\b", neg["text"], re.IGNORECASE)
                    and surface not in drugs
                ):
                    found = True
    assert found


def test_abbreviation_corpus_is_append_only_as_its_size_grows():
    small = _abbrev_docs(10)
    large = _abbrev_docs(30)
    assert large[:10] == small
