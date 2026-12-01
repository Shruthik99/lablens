import json

from lablens.ade_data import (
    _write_jsonl,
    assign_ids,
    find_leaked_sentences,
    group_by_sentence,
    load_sentences,
    load_split,
    make_split,
    split_into_sentences,
)


def test_group_by_sentence_unions_drugs_across_both_configs():
    ade_rows = [
        {"text": "Patient developed rash after azithromycin.", "drug": "azithromycin"},
        {"text": "Patient developed rash after azithromycin.", "drug": "ibuprofen"},
    ]
    dosage_rows = [
        {
            "text": "Patient developed rash after azithromycin.",
            "drug": "azithromycin",
            "dosage": "500 mg",
        }
    ]

    grouped = group_by_sentence(ade_rows, dosage_rows)

    assert set(grouped) == {"Patient developed rash after azithromycin."}
    entry = grouped["Patient developed rash after azithromycin."]
    assert entry["drugs"] == {"azithromycin", "ibuprofen"}
    assert entry["dosages"] == [{"drug": "azithromycin", "dosage": "500 mg", "drug_start": 0}]


def test_group_by_sentence_keeps_dosages_linked_to_their_own_drug():
    dosage_rows = [
        {
            "text": "Methotrexate and leucovorin were given.",
            "drug": "methotrexate",
            "dosage": "1500 mg/m2",
        },
        {
            "text": "Methotrexate and leucovorin were given.",
            "drug": "leucovorin",
            "dosage": "15 mg",
        },
    ]

    grouped = group_by_sentence([], dosage_rows)

    entry = grouped["Methotrexate and leucovorin were given."]
    assert {"drug": "methotrexate", "dosage": "1500 mg/m2", "drug_start": 0} in entry["dosages"]
    assert {"drug": "leucovorin", "dosage": "15 mg", "drug_start": 0} in entry["dosages"]


def test_group_by_sentence_with_no_dosage_rows_has_empty_dosages():
    ade_rows = [{"text": "A reaction occurred.", "drug": "aspirin"}]

    grouped = group_by_sentence(ade_rows, [])

    assert grouped["A reaction occurred."]["dosages"] == []


def test_group_by_sentence_captures_the_drug_mention_span():
    dosage_rows = [
        {
            "text": "A high dose of ARA-C caused toxicity.",
            "drug": "ARA-C",
            "dosage": "2 g/m2",
            "indexes": {"drug": {"start_char": [15]}},
        }
    ]

    grouped = group_by_sentence([], dosage_rows)

    assert grouped["A high dose of ARA-C caused toxicity."]["dosages"] == [
        {"drug": "ARA-C", "dosage": "2 g/m2", "drug_start": 15}
    ]


def test_group_by_sentence_dedupes_exact_duplicate_dosage_rows():
    """ADE itself repeats some dosage annotations verbatim (same drug, dosage, and span);
    they collapse to one gold pair rather than being double-counted."""
    row = {
        "text": "Gemcitabine doses were counted.",
        "drug": "gemcitabine",
        "dosage": "21.9 +/- 10.9",
        "indexes": {"drug": {"start_char": [32, 119]}},
    }

    grouped = group_by_sentence([], [row, dict(row)])

    assert grouped["Gemcitabine doses were counted."]["dosages"] == [
        {"drug": "gemcitabine", "dosage": "21.9 +/- 10.9", "drug_start": 32}
    ]


def test_group_by_sentence_keeps_distinct_dosage_facts_for_the_same_mention():
    """ADE sometimes attaches more than one dosage fact to the same drug span (e.g. a
    qualitative "high dose" alongside the explicit numeric one) -- both must survive."""
    rows = [
        {
            "text": "A high dose of ARA-C caused toxicity.",
            "drug": "ARA-C",
            "dosage": "2 g/m2 intravenously every 12 hours",
            "indexes": {"drug": {"start_char": [15]}},
        },
        {
            "text": "A high dose of ARA-C caused toxicity.",
            "drug": "ARA-C",
            "dosage": "high",
            "indexes": {"drug": {"start_char": [15]}},
        },
    ]

    grouped = group_by_sentence([], rows)

    assert len(grouped["A high dose of ARA-C caused toxicity."]["dosages"]) == 2


def test_assign_ids_is_stable_and_sorted_by_text_not_load_order():
    sentences = {
        "Zebra sentence.": {"drugs": {"x"}, "dosages": []},
        "Alpha sentence.": {"drugs": {"y"}, "dosages": []},
    }

    records = assign_ids(sentences)

    assert [r["text"] for r in records] == ["Alpha sentence.", "Zebra sentence."]
    assert [r["id"] for r in records] == [0, 1]
    assert records[0]["drugs"] == ["y"]


def test_split_into_sentences_does_not_split_a_decimal_dose():
    text = "Dose was 0.5 mg daily. Patient tolerated it well."

    sentences = split_into_sentences(text)

    assert sentences == ["Dose was 0.5 mg daily.", "Patient tolerated it well."]


def test_split_into_sentences_drops_empty_fragments():
    text = "One sentence.   Another sentence."

    assert split_into_sentences(text) == ["One sentence.", "Another sentence."]


def test_find_leaked_sentences_detects_an_exact_match():
    ade_texts = ["The patient was given azithromycin 500 mg."]
    training_sentences = ["Unrelated note text.", "The patient was given azithromycin 500 mg."]

    leaks = find_leaked_sentences(ade_texts, training_sentences)

    assert leaks["The patient was given azithromycin 500 mg."]["kind"] == "exact"


def test_find_leaked_sentences_detects_a_near_duplicate():
    ade_texts = ["The patient was given azithromycin 500 mg dailly."]
    training_sentences = ["The patient was given azithromycin 500 mg daily."]

    leaks = find_leaked_sentences(ade_texts, training_sentences)

    assert leaks["The patient was given azithromycin 500 mg dailly."]["kind"] == "near"


def test_find_leaked_sentences_reports_no_match_for_unrelated_text():
    ade_texts = ["Hepatotoxicity was observed following isoniazid therapy."]
    training_sentences = ["Patient presented with chest pain and shortness of breath."]

    leaks = find_leaked_sentences(ade_texts, training_sentences)

    assert leaks == {}


def test_make_split_is_deterministic_for_the_same_seed():
    ids = list(range(100))

    dev1, test1 = make_split(ids, seed=42)
    dev2, test2 = make_split(ids, seed=42)

    assert dev1 == dev2
    assert test1 == test2


def test_make_split_covers_every_id_exactly_once():
    ids = list(range(97))

    dev, test = make_split(ids, seed=7)

    assert sorted(dev + test) == ids
    assert set(dev).isdisjoint(test)


def test_make_split_respects_dev_fraction():
    ids = list(range(1000))

    dev, test = make_split(ids, seed=42, dev_frac=0.2)

    assert abs(len(dev) - 200) <= 1
    assert len(dev) + len(test) == 1000


def test_sentences_round_trip_through_jsonl(tmp_path):
    records = [
        {"id": 0, "text": "a", "drugs": ["x"], "dosages": []},
        {"id": 1, "text": "b", "drugs": ["y"], "dosages": [{"drug": "y", "dosage": "5 mg"}]},
    ]
    path = tmp_path / "sentences.jsonl"

    _write_jsonl(path, records)
    loaded = load_sentences(path)

    assert loaded == records


def test_load_split_reads_back_the_saved_split(tmp_path):
    path = tmp_path / "split.json"
    data = {"seed": 42, "dev_frac": 0.2, "dev_ids": [0, 1], "test_ids": [2, 3]}
    path.write_text(json.dumps(data), encoding="utf-8")

    assert load_split(path) == data
