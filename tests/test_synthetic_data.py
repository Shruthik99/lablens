import json
import logging
import re

from lablens.synthetic_data import (
    build_manifest,
    build_quality_report,
    count_pool_overlap,
    generate_invariance,
    generate_split,
    main,
    write_jsonl,
)
from lablens.synthetic_templates import (
    ALL_DRUGS,
    CATEGORY_PROFILES,
    NOTATION_AXES,
    TAPER_SCHEDULES,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    all_frequencies,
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
                # `strengths` (see synthetic_templates.TAPER_SCHEDULES).
                taper_doses = {
                    step for schedule in TAPER_SCHEDULES[drug.generic] for step in schedule
                }
                assert med["strength"] in taper_doses, (med["drug"], med["strength"])
                assert med["frequency"] == "daily"
                continue
            if med.get("strength") is not None:
                assert med["strength"] in drug.strengths, (
                    med["drug"],
                    med["strength"],
                    drug.strengths,
                )
            if med.get("frequency") is not None:
                assert med["frequency"] in all_frequencies(drug), (
                    med["drug"],
                    med["frequency"],
                    all_frequencies(drug),
                )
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
            assert frequency in drug.prn_frequencies, (med["drug"], frequency, drug.prn_frequencies)
    assert found_a_prn_case  # sanity: the PRN axis is actually exercised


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
