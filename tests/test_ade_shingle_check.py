import json

from lablens.ade_shingle_check import (
    build_shingle_index,
    containment,
    find_shingle_near_duplicates,
    load_training_notes,
    shingles,
)


def test_shingles_of_identical_text_are_identical():
    text = "the patient was started on aspirin 81 mg daily"
    assert shingles(text) == shingles(text)


def test_shingles_are_normalized_case_and_whitespace_insensitive():
    a = shingles("The Patient Was Started On Aspirin")
    b = shingles("the   patient was started on aspirin")
    assert a == b


def test_shingles_of_short_text_is_one_shingle_of_everything():
    assert shingles("short text here", size=5) == {("short", "text", "here")}


def test_shingles_of_empty_text_is_empty_set():
    assert shingles("") == set()


def test_containment_identical_sets_is_one():
    s = shingles("a common clinical sentence about a drug")
    assert containment(s, s) == 1.0


def test_containment_disjoint_sets_is_zero():
    a = shingles("a sentence about aspirin dosing today")
    b = shingles("a completely unrelated line about surgery")
    assert containment(a, b) == 0.0


def test_containment_empty_sentence_is_zero():
    assert containment(set(), {("a", "b")}) == 0.0


def test_containment_sentence_fully_inside_a_much_bigger_note_is_one():
    sentence_shingles = shingles("the patient developed a rash after penicillin")
    note_shingles = sentence_shingles | shingles(
        "many unrelated extra words padding out a much longer clinical note that "
        "otherwise has nothing to do with the sentence above at all whatsoever"
    )
    assert containment(sentence_shingles, note_shingles) == 1.0


def test_build_shingle_index_maps_shingle_to_note_indexes():
    notes = ["the patient received aspirin for pain relief", "a totally different note here"]
    note_shingles, index = build_shingle_index(notes, shingle_size=3)

    assert len(note_shingles) == 2
    some_shingle = next(iter(note_shingles[0]))
    assert 0 in index[some_shingle]


def test_find_shingle_near_duplicates_flags_a_near_identical_sentence():
    sentence = (
        "A 45-year-old woman with a history of ovarian cancer was admitted to the "
        "hospital after developing severe nausea and vomiting following administration "
        "of high-dose cisplatin chemotherapy as part of her treatment regimen for "
        "advanced metastatic disease today"
    )
    # Only the trailing two words changed -- still near-duplicate at word-shingle level.
    note = sentence.replace("disease today", "illness lately")

    ade_records = [{"id": 0, "text": sentence}]
    matches = find_shingle_near_duplicates(ade_records, [note], shingle_size=5, threshold=0.8)

    assert len(matches) == 1
    assert matches[0]["sentence_id"] == 0
    assert matches[0]["note_index"] == 0
    assert matches[0]["containment"] >= 0.8


def test_find_shingle_near_duplicates_flags_a_sentence_copied_verbatim_into_a_long_note():
    sentence = "The patient developed severe nausea after receiving high-dose cisplatin."
    # The sentence appears verbatim, but buried inside a note with far more surrounding
    # text -- Jaccard would score this low (the note's own shingles inflate the union);
    # containment should still flag it, since every one of the sentence's shingles is
    # present in the note.
    note = (
        "Admission note. Past medical history notable for hypertension and prior renal "
        "calculi, managed conservatively over several years without intervention. "
        "The patient developed severe nausea after receiving high-dose cisplatin. "
        "Labs were notable for an elevated creatinine from baseline, and the renal "
        "service was consulted regarding possible cisplatin-induced nephrotoxicity. "
        "The patient was started on aggressive intravenous hydration and antiemetics, "
        "with close monitoring of renal function and electrolytes over the following days."
    )

    ade_records = [{"id": 0, "text": sentence}]
    matches = find_shingle_near_duplicates(ade_records, [note], shingle_size=5, threshold=0.8)

    assert len(matches) == 1
    assert matches[0]["sentence_id"] == 0
    assert matches[0]["containment"] == 1.0


def test_find_shingle_near_duplicates_ignores_unrelated_sentences():
    sentence = "A patient developed a rash after taking penicillin."
    note = (
        "An entirely different clinical note about a knee replacement surgery recovery, "
        "covering physical therapy progress, pain management, and discharge planning over "
        "the following several weeks of the patient's post-operative course."
    )

    ade_records = [{"id": 0, "text": sentence}]
    matches = find_shingle_near_duplicates(ade_records, [note], threshold=0.8)

    assert matches == []


def test_find_shingle_near_duplicates_respects_threshold():
    sentence = "The patient was treated with metformin for type 2 diabetes management."
    # Many words changed -- similar topic, not a near-duplicate.
    note = "A patient was later switched to insulin for type 2 diabetes control issues."

    ade_records = [{"id": 0, "text": sentence}]
    matches = find_shingle_near_duplicates(ade_records, [note], threshold=0.8)

    assert matches == []


def test_load_training_notes_strips_the_task_prefix(tmp_path):
    path = tmp_path / "train.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"input": "extract medications: some note text", "target": ""}) + "\n")
        f.write(json.dumps({"input": "no prefix here", "target": ""}) + "\n")

    notes = load_training_notes(path)

    assert notes == ["some note text", "no prefix here"]
