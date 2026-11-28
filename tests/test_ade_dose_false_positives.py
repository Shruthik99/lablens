from lablens.ade_dose_false_positives import collect_unmatched_doses
from lablens.schema import Medication


def make_med(drug: str, **overrides) -> Medication:
    defaults = {
        "strength": None,
        "dosage": None,
        "route": None,
        "frequency": None,
        "duration": None,
        "evidence": drug,
        "start": 0,
        "end": len(drug),
    }
    defaults.update(overrides)
    return Medication(drug=drug, **defaults)


def make_record(text: str, dosages=()) -> dict:
    return {"id": 0, "text": text, "drugs": [], "dosages": list(dosages)}


def test_collect_unmatched_doses_skips_a_value_matching_a_gold_pair():
    record = make_record("a", dosages=[{"drug": "aspirin", "dosage": "81 mg"}])

    result = collect_unmatched_doses([record], lambda text: [make_med("aspirin", strength="81 mg")])

    assert result == []


def test_collect_unmatched_doses_keeps_a_value_not_in_any_gold_pair():
    record = make_record("a", dosages=[{"drug": "aspirin", "dosage": "81 mg"}])

    result = collect_unmatched_doses(
        [record], lambda text: [make_med("ibuprofen", strength="400 mg")]
    )

    assert result == [{"drug": "ibuprofen", "field": "strength", "value": "400 mg", "text": "a"}]


def test_collect_unmatched_doses_keeps_everything_when_sentence_has_no_dosage_annotations():
    record = make_record("a", dosages=[])

    result = collect_unmatched_doses([record], lambda text: [make_med("aspirin", strength="81 mg")])

    assert len(result) == 1
    assert result[0]["value"] == "81 mg"


def test_collect_unmatched_doses_uses_strict_matching_not_substring():
    """ "500 mg" must not be excused as matching gold "1500 mg/m2" just because it's a
    digit substring of it."""
    record = make_record("a", dosages=[{"drug": "methotrexate", "dosage": "1500 mg/m2"}])

    result = collect_unmatched_doses(
        [record], lambda text: [make_med("methotrexate", strength="500 mg")]
    )

    assert len(result) == 1
    assert result[0]["value"] == "500 mg"


def test_collect_unmatched_doses_checks_every_dose_bearing_field():
    record = make_record("a", dosages=[{"drug": "aspirin", "dosage": "81 mg"}])

    result = collect_unmatched_doses(
        [record],
        lambda text: [
            make_med("aspirin", strength="81 mg", frequency="daily", duration="for 7 days")
        ],
    )

    fields = {item["field"] for item in result}
    assert fields == {"frequency", "duration"}


def test_collect_unmatched_doses_accumulates_across_sentences():
    records = [
        make_record("a", dosages=[{"drug": "aspirin", "dosage": "81 mg"}]),
        make_record("b", dosages=[]),
    ]

    def extract_fn(text):
        if text == "a":
            return [make_med("aspirin", strength="81 mg")]
        return [make_med("metformin", strength="500 mg")]

    result = collect_unmatched_doses(records, extract_fn)

    assert len(result) == 1
    assert result[0]["text"] == "b"
