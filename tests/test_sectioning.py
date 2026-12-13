import itertools

from lablens.sectioning import Kind, Section, chunk_document
from lablens.synthetic_data import generate_split
from lablens.synthetic_templates import TRAIN_FAMILIES


def _sample_document():
    return (
        "Discharge Medications:\n"
        "1. lisinopril 10 mg PO daily\n"
        "2. metformin 500 mg PO BID\n"
        "\n"
        "CONTINUE:\n"
        "- aspirin 81 mg PO daily\n"
        "\n"
        "STOP TAKING:\n"
        "- ibuprofen 400 mg\n"
        "\n"
        "TAPER:\n"
        "- prednisone 40 mg PO daily for 3 days,\n"
        "Then stop prednisone.\n"
        "\n"
        "Allergies: penicillin, latex\n"
        "\n"
        "The patient will continue warfarin 5 mg PO daily. Please follow up in one week.\n"
    )


# --- section detection ----------------------------------------------------------------


def test_discharge_medications_header_detected():
    text = "Discharge Medications:\n1. lisinopril 10 mg PO daily\n2. metformin 500 mg PO BID\n"
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert all(c.section == Section.DISCHARGE_MEDICATIONS for c in chunks)
    assert all(c.kind == Kind.LIST_ITEM for c in chunks)
    assert chunks[0].text == "1. lisinopril 10 mg PO daily"


def test_allergy_and_home_meds_sections():
    text = (
        "Allergies: penicillin, latex\n"
        "\n"
        "Home Medications (reviewed, not prescribed this admission):\n"
        "- aspirin 81 mg PO daily\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 2
    allergy_chunk, home_chunk = chunks
    assert allergy_chunk.section == Section.ALLERGIES
    assert allergy_chunk.kind == Kind.SENTENCE
    assert allergy_chunk.text == "Allergies: penicillin, latex"
    assert home_chunk.section == Section.HOME_MEDICATIONS
    assert home_chunk.kind == Kind.LIST_ITEM
    assert home_chunk.text == "- aspirin 81 mg PO daily"


def test_continue_and_stop_headers_detected():
    text = (
        "CONTINUE:\n" "- lisinopril 10 mg PO daily\n" "\n" "STOP TAKING:\n" "- ibuprofen 400 mg\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert chunks[0].section == Section.CONTINUE
    assert chunks[1].section == Section.STOP


def test_eye_drops_header_falls_back_to_other():
    text = (
        "Eye Drops:\n"
        "1. latanoprost 0.005% 1 drop ophthalmic nightly\n"
        "2. timolol 0.5% 1 drop ophthalmic BID\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert all(c.section == Section.OTHER for c in chunks)
    assert all(c.kind == Kind.LIST_ITEM for c in chunks)


def test_taper_header_falls_back_to_other():
    text = "TAPER:\n- prednisone 40 mg PO daily for 3 days,\nThen stop prednisone.\n"
    chunks = chunk_document(text)

    assert len(chunks) == 1
    assert chunks[0].section == Section.OTHER
    assert chunks[0].kind == Kind.LIST_ITEM


def test_inline_plan_header_resolves_to_plan():
    text = (
        "Plan: Continue aspirin 81 mg PO daily. Stop ibuprofen. "
        "Start loperamide 2 mg PO PRN for symptom control.\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 3
    assert all(c.section == Section.PLAN for c in chunks)
    assert all(c.kind == Kind.SENTENCE for c in chunks)
    assert chunks[0].text == "Plan: Continue aspirin 81 mg PO daily."
    assert chunks[1].text == "Stop ibuprofen."
    assert chunks[2].text == "Start loperamide 2 mg PO PRN for symptom control."


def test_table_header_row_falls_back_to_other_section():
    text = (
        "Drug | Strength | Dosage | Route | Frequency\n"
        "lisinopril | 10 mg | 1 tablet | PO | daily\n"
        "metformin | 500 mg | 1 tablet | PO | BID\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert all(c.section == Section.OTHER for c in chunks)
    assert all(c.kind == Kind.TABLE_ROW for c in chunks)
    assert chunks[0].text == "lisinopril | 10 mg | 1 tablet | PO | daily"


def test_header_less_document_gets_other_section():
    text = "Patient was prescribed ibuprofen 400 mg for pain.\n"
    chunks = chunk_document(text)

    assert len(chunks) == 1
    assert chunks[0].section == Section.OTHER
    assert chunks[0].kind == Kind.SENTENCE
    assert chunks[0].text == "Patient was prescribed ibuprofen 400 mg for pain."


def test_narrative_plan_has_no_section_headers():
    text = (
        "The patient will continue lisinopril 10 mg PO daily and metformin 500 mg PO BID.\n"
        "Please also take ibuprofen 400 mg PO PRN, and stop aspirin.\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert all(c.section == Section.OTHER for c in chunks)
    assert all(c.kind == Kind.SENTENCE for c in chunks)


# --- status-section keyword phrasings (START/STOP/CONTINUE, general wording) ----------


def test_stop_section_matches_common_phrasings():
    for header in ("STOP TAKING:", "Medications to Stop:", "Discontinued Medications:"):
        text = f"{header}\n- ibuprofen 400 mg\n"
        chunks = chunk_document(text)
        assert chunks[0].section == Section.STOP, header


def test_continue_section_matches_common_phrasings():
    for header in ("CONTINUE:", "Continue Taking:", "Medications to Continue:"):
        text = f"{header}\n- aspirin 81 mg PO daily\n"
        chunks = chunk_document(text)
        assert chunks[0].section == Section.CONTINUE, header


def test_start_section_matches_common_phrasings():
    for header in ("New Medications:", "Start:", "Begin New Therapy:"):
        text = f"{header}\n- amoxicillin 500 mg PO TID\n"
        chunks = chunk_document(text)
        assert chunks[0].section == Section.START, header


def test_start_keyword_does_not_fire_inside_ordinary_prose():
    # "stop"/"continue"/"start" only drive section detection from a header line (text
    # ending in a colon); the same words inside ordinary prose must not retroactively
    # change the section, since there is no header there at all.
    text = "The patient was told to start physical therapy and continue a soft diet.\n"
    chunks = chunk_document(text)

    assert len(chunks) == 1
    assert chunks[0].section == Section.OTHER


# --- chunk kind / structure -------------------------------------------------------------


def test_bulleted_list_items_become_one_chunk_each():
    text = (
        "Home Medications (reviewed, not prescribed this admission):\n"
        "- aspirin 81 mg PO daily\n"
        "- lisinopril 10 mg PO daily\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert all(c.kind == Kind.LIST_ITEM for c in chunks)
    assert all(c.section == Section.HOME_MEDICATIONS for c in chunks)


def test_taper_continuation_lines_merge_into_one_chunk():
    text = (
        "- prednisone 40 mg PO daily for 3 days,\n"
        "Then prednisone 20 mg PO daily for 3 days\n"
        "Then stop prednisone.\n"
    )
    chunks = chunk_document(text)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.kind == Kind.LIST_ITEM
    assert chunk.text == text.rstrip("\n")
    assert chunk.line_start == 1
    assert chunk.line_end == 3
    assert text[chunk.start : chunk.end] == chunk.text


def test_decimal_dose_not_split_mid_chunk():
    text = "The patient will take amlodipine 0.5 mg PO daily. Continue metoprolol 25 mg PO BID.\n"
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert chunks[0].text == "The patient will take amlodipine 0.5 mg PO daily."
    assert chunks[1].text == "Continue metoprolol 25 mg PO BID."


def test_long_paragraph_exceeding_max_length_falls_back_to_paragraph_kind():
    long_sentence = ("word " * 1000).strip()
    text = long_sentence + "\n"
    chunks = chunk_document(text)

    assert len(chunks) > 1
    assert all(c.kind == Kind.PARAGRAPH for c in chunks)
    assert all(len(c.text) <= 2400 for c in chunks)
    assert " ".join(c.text for c in chunks) == long_sentence


def test_blank_line_closes_continuation_merge():
    text = "- aspirin 81 mg PO daily\n\nPatient tolerated well.\n"
    chunks = chunk_document(text)

    assert len(chunks) == 2
    assert chunks[0].kind == Kind.LIST_ITEM
    assert chunks[0].text == "- aspirin 81 mg PO daily"
    assert chunks[1].kind == Kind.SENTENCE
    assert chunks[1].text == "Patient tolerated well."


# --- offset invariants --------------------------------------------------------------------


def test_chunk_text_matches_original_text_slice():
    text = _sample_document()
    chunks = chunk_document(text)

    assert chunks
    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]


def test_chunks_do_not_overlap():
    text = _sample_document()
    chunks = sorted(chunk_document(text), key=lambda c: c.start)

    for earlier, later in itertools.pairwise(chunks):
        assert earlier.end <= later.start


def test_every_chunk_is_non_empty():
    text = _sample_document()

    for chunk in chunk_document(text):
        assert chunk.start < chunk.end
        assert chunk.text != ""


def test_crlf_line_endings_keep_chunk_offsets_correct():
    text = _sample_document().replace("\n", "\r\n")
    chunks = chunk_document(text)

    assert chunks
    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]
    assert any(c.section == Section.DISCHARGE_MEDICATIONS for c in chunks)


def test_multiline_taper_chunk_has_contiguous_offsets():
    text = _sample_document()
    chunks = chunk_document(text)
    taper_chunks = [c for c in chunks if c.kind == Kind.LIST_ITEM and "prednisone" in c.text]

    assert len(taper_chunks) == 1
    chunk = taper_chunks[0]
    assert chunk.line_end - chunk.line_start == 1
    assert text[chunk.start : chunk.end] == chunk.text
    assert "\n" in chunk.text


def test_multi_section_document_tracks_each_sections_chunks():
    text = _sample_document()
    sections_seen = {c.section for c in chunk_document(text)}

    assert Section.DISCHARGE_MEDICATIONS in sections_seen
    assert Section.CONTINUE in sections_seen
    assert Section.STOP in sections_seen
    assert Section.ALLERGIES in sections_seen
    assert Section.OTHER in sections_seen  # TAPER: header and the trailing prose


def test_chunking_is_deterministic():
    text = _sample_document()
    assert chunk_document(text) == chunk_document(text)


# --- cross-check against synthetic gold spans (TRAIN_FAMILIES only; TEST_FAMILIES are
# held out and must never be used to develop or tune this module) ----------------------


def test_train_family_gold_medication_spans_fall_within_one_chunk():
    docs = generate_split(42, 60, TRAIN_FAMILIES, "train", "synth-train")

    for doc in docs:
        text = doc["text"]
        chunks = chunk_document(text)
        for med in doc["medications"]:
            med_start, med_end = med["start"], med["end"]
            containing = [c for c in chunks if c.start <= med_start and med_end <= c.end]
            assert len(containing) == 1, (doc["family"], med)
