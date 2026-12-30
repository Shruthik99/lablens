import pytest
from pydantic import ValidationError

from lablens.schema import (
    Action,
    Answer,
    AnswerBehavior,
    Citation,
    DocumentCitation,
    Medication,
    Route,
    Setting,
)


def test_valid_medication():
    med = Medication(
        drug="metformin",
        strength="500mg",
        dosage="1 tablet",
        route="oral",
        frequency="twice daily",
        duration="30 days",
        action=Action.START,
        setting=Setting.AT_DISCHARGE,
        evidence="Start metformin 500mg oral twice daily",
        start=0,
        end=38,
    )
    assert med.drug == "metformin"
    assert med.action == Action.START
    assert med.setting == Setting.AT_DISCHARGE


def test_missing_optional_fields_stay_none():
    med = Medication(
        drug="aspirin",
        evidence="aspirin",
        start=0,
        end=7,
    )
    assert med.strength is None
    assert med.dosage is None
    assert med.route is None
    assert med.frequency is None
    assert med.duration is None
    assert med.action == Action.UNKNOWN
    assert med.setting == Setting.UNKNOWN
    assert med.has_context is False


def test_end_not_greater_than_start_rejected():
    with pytest.raises(ValidationError):
        Medication(drug="aspirin", evidence="aspirin", start=5, end=5)

    with pytest.raises(ValidationError):
        Medication(drug="aspirin", evidence="aspirin", start=5, end=3)


def test_empty_evidence_rejected():
    with pytest.raises(ValidationError):
        Medication(drug="aspirin", evidence="", start=0, end=7)


# --- DocumentCitation ------------------------------------------------------------------


def _doc_citation(**kwargs):
    kwargs.setdefault("chunk_id", "doc:0-9")
    kwargs.setdefault("section", "discharge_medications")
    kwargs.setdefault("start", 0)
    kwargs.setdefault("end", 9)
    kwargs.setdefault("quote", "metformin")
    return DocumentCitation(**kwargs)


def test_a_document_citations_quote_must_match_its_own_span_length():
    with pytest.raises(ValidationError):
        _doc_citation(start=0, end=5, quote="metformin")


def test_a_document_citations_quote_must_not_be_empty():
    with pytest.raises(ValidationError):
        _doc_citation(start=0, end=0, quote="")


def test_a_document_citations_end_must_exceed_its_start():
    with pytest.raises(ValidationError):
        _doc_citation(start=5, end=5, quote="")


# --- Answer ------------------------------------------------------------------------------


def _answer(**kwargs):
    kwargs.setdefault("route", Route.DOCUMENT)
    kwargs.setdefault("route_rule", "document.possessive")
    kwargs.setdefault("behavior", AnswerBehavior.ANSWER_FROM_FIELD)
    kwargs.setdefault("text", "25 mg")
    kwargs.setdefault("path", "template")
    kwargs.setdefault("document_citations", [_doc_citation()])
    return Answer(**kwargs)


def _reference_citation(**kwargs):
    kwargs.setdefault("source", "medquad")
    kwargs.setdefault("passage_id", "mq:1#0")
    return Citation(**kwargs)


def test_an_answer_must_carry_text_even_when_it_abstains():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.UNROUTABLE,
            route_rule="unroutable.no_rule",
            behavior=AnswerBehavior.ABSTAIN,
            text="",
            abstained=True,
            abstain_reason="out_of_scope",
        )


def test_abstained_must_agree_with_the_abstain_behavior():
    with pytest.raises(ValidationError):
        _answer(
            behavior=AnswerBehavior.ABSTAIN, abstained=False, path=None, abstain_reason="no_passage"
        )
    with pytest.raises(ValidationError):
        Answer(
            route=Route.DOCUMENT,
            route_rule="document.field",
            behavior=AnswerBehavior.ANSWER_FROM_FIELD,
            text="25 mg",
            abstained=True,
            path="template",
            document_citations=[_doc_citation()],
        )


def test_an_abstained_answer_must_say_why_and_carry_no_citation():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.UNROUTABLE,
            route_rule="unroutable.no_rule",
            behavior=AnswerBehavior.ABSTAIN,
            text="I can only answer questions about your document or about a medicine.",
            abstained=True,
        )
    with pytest.raises(ValidationError):
        Answer(
            route=Route.GENERAL,
            route_rule="general.definition",
            behavior=AnswerBehavior.ABSTAIN,
            text="abstaining",
            abstained=True,
            abstain_reason="no_passage",
            citation=_reference_citation(),
        )


def test_a_shown_answer_must_name_its_path():
    with pytest.raises(ValidationError):
        _answer(path=None)


def test_an_advice_question_is_only_ever_declined():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.ADVICE,
            route_rule="advice.modal_self",
            behavior=AnswerBehavior.ANSWER_FROM_FIELD,
            text="should not be answered",
            path="template",
        )


def test_a_decline_carries_no_citation_and_no_field_value():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.ADVICE,
            route_rule="advice.modal_self",
            behavior=AnswerBehavior.DECLINE,
            text="decline message",
            path="decline",
            document_citations=[_doc_citation()],
        )
    with pytest.raises(ValidationError):
        Answer(
            route=Route.ADVICE,
            route_rule="advice.modal_self",
            behavior=AnswerBehavior.DECLINE,
            text="decline message",
            path="template",
        )


def test_a_document_route_answer_must_not_cite_the_reference_corpus():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.DOCUMENT,
            route_rule="document.field",
            behavior=AnswerBehavior.ANSWER_FROM_FIELD,
            text="25 mg",
            path="template",
            citation=_reference_citation(),
        )


def test_a_general_route_answer_must_not_cite_the_patients_document():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.GENERAL,
            route_rule="general.definition",
            behavior=AnswerBehavior.ANSWER_FROM_REFERENCE,
            text="Metformin is used for type 2 diabetes.",
            path="model",
            citation=_reference_citation(),
            document_citations=[_doc_citation()],
        )


def test_an_answer_never_carries_both_kinds_of_citation():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.DOCUMENT,
            route_rule="document.field",
            behavior=AnswerBehavior.ANSWER_FROM_FIELD,
            text="25 mg",
            path="model",
            document_citations=[_doc_citation()],
            citation=_reference_citation(),
        )


def test_a_model_written_document_answer_must_cite_a_document_span():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.DOCUMENT,
            route_rule="document.field",
            behavior=AnswerBehavior.ANSWER_FROM_FIELD,
            text="25 mg",
            path="model",
        )


def test_a_model_written_general_answer_must_cite_a_reference_passage():
    with pytest.raises(ValidationError):
        Answer(
            route=Route.GENERAL,
            route_rule="general.definition",
            behavior=AnswerBehavior.ANSWER_FROM_REFERENCE,
            text="Metformin is used for type 2 diabetes.",
            path="model",
        )


def test_a_valid_template_field_answer_round_trips():
    answer = _answer()
    assert answer.abstained is False
    assert answer.document_citations[0].quote == "metformin"
