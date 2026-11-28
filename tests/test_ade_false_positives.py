from lablens.ade_false_positives import collect_false_positives
from lablens.schema import Medication


def make_med(drug: str) -> Medication:
    return Medication(drug=drug, evidence=drug, start=0, end=len(drug))


def make_record(text: str, drugs: list[str]) -> dict:
    return {"id": 0, "text": text, "drugs": drugs, "dosages": []}


def test_collect_false_positives_skips_drugs_in_gold():
    records = [make_record("Patient took aspirin.", ["aspirin"])]

    result = collect_false_positives(records, lambda text: [make_med("aspirin")])

    assert result == []


def test_collect_false_positives_keeps_drugs_not_in_gold():
    records = [make_record("Patient took aspirin and ibuprofen.", ["aspirin"])]

    result = collect_false_positives(
        records, lambda text: [make_med("aspirin"), make_med("ibuprofen")]
    )

    assert result == [{"drug": "ibuprofen", "text": "Patient took aspirin and ibuprofen."}]


def test_collect_false_positives_is_case_insensitive_against_gold():
    records = [make_record("Patient took Aspirin.", ["aspirin"])]

    result = collect_false_positives(records, lambda text: [make_med("Aspirin")])

    assert result == []


def test_collect_false_positives_accumulates_across_sentences():
    records = [
        make_record("a", ["aspirin"]),
        make_record("b", ["metformin"]),
    ]

    def fake_extract(text):
        return [make_med("aspirin"), make_med("extra")] if text == "a" else [make_med("extra2")]

    result = collect_false_positives(records, fake_extract)

    assert [fp["drug"] for fp in result] == ["extra", "extra2"]
