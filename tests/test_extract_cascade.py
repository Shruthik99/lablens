from lablens import ade_eval, extract_cascade, extract_rules, extract_t5
from lablens.extract_cascade import _ACTION_BY_SECTION, _SETTING_BY_SECTION, _chunk_has_context
from lablens.schema import Action, Medication, Setting
from lablens.sectioning import Chunk, Kind, Section, chunk_document
from lablens.synthetic_data import generate_split
from lablens.synthetic_templates import TRAIN_FAMILIES


def _make_chunk(text, section=Section.OTHER, kind=Kind.SENTENCE):
    return Chunk(
        text=text, start=0, end=len(text), section=section, kind=kind, line_start=1, line_end=1
    )


def _multi_section_document():
    return (
        "Discharge Medications:\n"
        "1. aspirin 81 mg PO daily\n"
        "2. metformin 500 mg PO BID\n"
        "\n"
        "CONTINUE:\n"
        "- lisinopril 10 mg PO daily\n"
        "\n"
        "STOP TAKING:\n"
        "- ibuprofen 400 mg\n"
        "\n"
        "Allergies: penicillin\n"
    )


def _no_op_t5(text, model_dir=None, stats=None):
    return []


# --- gate -------------------------------------------------------------------------------


def test_gate_fires_on_dose_mention_alone():
    assert _chunk_has_context(_make_chunk("Patient was given 500 mg of something."))


def test_gate_fires_on_route_mention_alone():
    assert _chunk_has_context(_make_chunk("Medication given by mouth this morning."))


def test_gate_fires_on_frequency_mention_alone():
    assert _chunk_has_context(_make_chunk("The medication is taken twice daily."))


def test_gate_fires_on_med_verb_alone():
    assert _chunk_has_context(_make_chunk("The patient was started on a new regimen."))


def test_gate_does_not_fire_on_plain_prose():
    assert not _chunk_has_context(_make_chunk("The patient tolerated the procedure well."))


# --- cascade control flow ------------------------------------------------------------


def test_t5_not_called_when_rules_found_a_medication(monkeypatch):
    calls = []

    def fake_t5(text, model_dir=None, stats=None):
        calls.append(text)
        return []

    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    meds = extract_cascade.extract("Aspirin 81 mg PO daily.", mode="cascade")

    assert len(meds) == 1
    assert meds[0].drug.lower() == "aspirin"
    assert calls == []


def test_t5_not_called_when_rules_empty_and_gate_fails(monkeypatch):
    calls = []

    def fake_t5(text, model_dir=None, stats=None):
        calls.append(text)
        return []

    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    meds = extract_cascade.extract("The patient enjoyed a quiet afternoon.", mode="cascade")

    assert meds == []
    assert calls == []


def test_t5_called_and_result_kept_when_gate_passes_and_grounded(monkeypatch):
    text = "Patient given zzzimaginary 500 mg daily."

    def fake_t5(t, model_dir=None, stats=None):
        start = t.index("zzzimaginary")
        end = start + len("zzzimaginary")
        return [
            Medication(
                drug="zzzimaginary", strength="500 mg", evidence=t[start:end], start=start, end=end
            )
        ]

    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    meds = extract_cascade.extract(text, mode="cascade")

    assert len(meds) == 1
    assert meds[0].drug == "zzzimaginary"
    assert meds[0].confidence == "low"
    assert text[meds[0].start : meds[0].end] == "zzzimaginary"


def test_t5_result_dropped_when_ungrounded(monkeypatch):
    """extract_t5.extract never returns an ungrounded entry in the first place (it grounds
    internally); a mock returning [] simulates that rejection, and nothing should appear."""
    text = "Patient given zzzimaginary 500 mg daily."
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)

    meds = extract_cascade.extract(text, mode="cascade")

    assert meds == []


# --- offset remapping ------------------------------------------------------------------


def test_chunk_offsets_remapped_to_document_offsets(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    text = _multi_section_document()

    meds = extract_cascade.extract(text, mode="cascade")

    assert meds
    for med in meds:
        assert text[med.start : med.end] == med.evidence


def test_rules_offsets_and_t5_offsets_both_shifted_consistently(monkeypatch):
    text = (
        "Discharge Medications:\n"
        "1. aspirin 81 mg PO daily\n"
        "\n"
        "Patient given zzzimaginary 500 mg daily.\n"
    )

    def fake_t5(t, model_dir=None, stats=None):
        start = t.index("zzzimaginary")
        end = start + len("zzzimaginary")
        return [Medication(drug="zzzimaginary", evidence=t[start:end], start=start, end=end)]

    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    meds = extract_cascade.extract(text, mode="cascade")
    by_drug = {m.drug.lower(): m for m in meds}

    assert "aspirin" in by_drug
    assert "zzzimaginary" in by_drug
    for med in meds:
        assert text[med.start : med.end] == med.evidence
    # the two hits came from different chunks, so their document-relative spans differ
    assert by_drug["aspirin"].start != by_drug["zzzimaginary"].start


# --- status mapping ----------------------------------------------------------------------


def test_status_start_section_maps_to_action_start_and_setting_at_discharge(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    meds = extract_cascade.extract("Start:\n- amoxicillin 500 mg PO TID\n", mode="cascade")
    assert len(meds) == 1
    assert meds[0].action == Action.START
    assert meds[0].setting == Setting.AT_DISCHARGE


def test_status_stop_section_maps_to_action_stop_and_setting_at_discharge(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    meds = extract_cascade.extract("STOP TAKING:\n- ibuprofen 400 mg\n", mode="cascade")
    assert len(meds) == 1
    assert meds[0].action == Action.STOP
    assert meds[0].setting == Setting.AT_DISCHARGE


def test_status_continue_section_maps_to_action_no_change_and_setting_at_discharge(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    meds = extract_cascade.extract("CONTINUE:\n- aspirin 81 mg PO daily\n", mode="cascade")
    assert len(meds) == 1
    assert meds[0].action == Action.NO_CHANGE
    assert meds[0].setting == Setting.AT_DISCHARGE


def test_status_home_medications_maps_to_setting_before_admission(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    meds = extract_cascade.extract("Home Medications:\n- aspirin 81 mg PO daily\n", mode="cascade")
    assert len(meds) == 1
    assert meds[0].action == Action.UNKNOWN
    assert meds[0].setting == Setting.BEFORE_ADMISSION


def test_status_discharge_medications_maps_to_setting_at_discharge_action_unknown(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    meds = extract_cascade.extract(
        "Discharge Medications:\n1. metformin 500 mg PO BID\n", mode="cascade"
    )
    assert len(meds) == 1
    assert meds[0].action == Action.UNKNOWN
    assert meds[0].setting == Setting.AT_DISCHARGE


def test_status_plan_and_other_sections_leave_action_setting_unknown(monkeypatch):
    """PLAN/OTHER get no header-driven claim either way -- a real document can mention an
    inpatient-only medication under neither a discharge nor a home-medications header, and
    guessing AT_DISCHARGE there would be wrong, not just unproven."""
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    meds = extract_cascade.extract(
        "Patient was prescribed ibuprofen 400 mg for pain.\n", mode="cascade"
    )
    assert len(meds) == 1
    assert meds[0].action == Action.UNKNOWN
    assert meds[0].setting == Setting.UNKNOWN


# --- allergy exclusion -------------------------------------------------------------------


def test_allergy_chunk_never_produces_a_medication(monkeypatch):
    rules_calls = []
    t5_calls = []
    real_rules_extract = extract_rules.extract

    def spy_rules(text, **kwargs):
        rules_calls.append(text)
        return real_rules_extract(text, **kwargs)

    def fake_t5(text, model_dir=None, stats=None):
        t5_calls.append(text)
        return []

    monkeypatch.setattr(extract_rules, "extract", spy_rules)
    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    meds = extract_cascade.extract("Allergies: penicillin 500 mg\n", mode="cascade")

    assert meds == []
    assert rules_calls == []
    assert t5_calls == []


# --- union mode ----------------------------------------------------------------------------


def test_union_mode_calls_t5_even_when_rules_found_something(monkeypatch):
    calls = []

    def fake_t5(t, model_dir=None, stats=None):
        calls.append(t)
        return []

    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    extract_cascade.extract("Aspirin 81 mg PO daily.", mode="union")

    assert calls


def test_union_mode_drops_t5_duplicate_and_marks_remaining_low_confidence(monkeypatch):
    text = "Aspirin 81 mg PO daily and zzzimaginary 50 mg PO daily."

    def fake_t5(t, model_dir=None, stats=None):
        zz_start = t.index("zzzimaginary")
        zz_end = zz_start + len("zzzimaginary")
        return [
            Medication(drug="Aspirin", evidence=t[0:7], start=0, end=7),
            Medication(
                drug="zzzimaginary", evidence=t[zz_start:zz_end], start=zz_start, end=zz_end
            ),
        ]

    monkeypatch.setattr(extract_t5, "extract", fake_t5)

    meds = extract_cascade.extract(text, mode="union")
    by_drug = {m.drug.lower(): m for m in meds}

    assert sum(1 for m in meds if m.drug.lower() == "aspirin") == 1
    assert by_drug["aspirin"].confidence == "normal"
    assert by_drug["zzzimaginary"].confidence == "low"


# --- determinism ---------------------------------------------------------------------------


def test_cascade_is_deterministic(monkeypatch):
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    text = _multi_section_document()
    assert extract_cascade.extract(text, mode="cascade") == extract_cascade.extract(
        text, mode="cascade"
    )


# --- cross-check against synthetic gold data (TRAIN_FAMILIES only; TEST_FAMILIES are held
# out and must never be used to develop or tune this module) ----------------------------


def test_train_family_cascade_status_mapping_matches_gold_action_setting(monkeypatch):
    """Checks the section -> action/setting mapping in isolation: not rules' recall (a
    separate, already-measured property), and not sections the mapping never claims to set
    (e.g. gold "at_discharge" on a DISCHARGE_MEDICATIONS line -- setting stays UNKNOWN there
    by design, see the Section/Action/Setting table in extract_cascade.py and
    docs/architecture.md's Limitations). Expected values come from _ACTION_BY_SECTION/
    _SETTING_BY_SECTION themselves, not a re-guessed table, so this can't drift from the
    actual mapping. Only gold mentions rules actually found (an overlapping span, matching
    drug identity) are checked -- a mention rules misses entirely says nothing about
    whether the mapping itself is correct."""
    monkeypatch.setattr(extract_t5, "extract", _no_op_t5)
    docs = generate_split(42, 60, TRAIN_FAMILIES, "train", "synth-train")

    checked = 0
    for doc in docs:
        text = doc["text"]
        chunks = chunk_document(text)
        predicted = extract_cascade.extract(text, mode="cascade")
        for gold in doc["medications"]:
            line_start, line_end = gold["line_span"]
            containing = [c for c in chunks if c.start <= line_start and line_end <= c.end]
            if not containing:
                continue
            section = containing[0].section
            expects_action = section in _ACTION_BY_SECTION
            expects_setting = section in _SETTING_BY_SECTION
            if not expects_action and not expects_setting:
                continue
            match = next(
                (
                    p
                    for p in predicted
                    if p.start < line_end
                    and line_start < p.end
                    and ade_eval.drugs_match(p.drug, gold["drug"])
                ),
                None,
            )
            if match is None:
                continue
            checked += 1
            if expects_action:
                assert match.action == _ACTION_BY_SECTION[section], (doc["family"], gold)
            if expects_setting:
                assert match.setting == _SETTING_BY_SECTION[section], (doc["family"], gold)

    assert checked > 0  # the TRAIN_FAMILIES set does exercise at least one status section
