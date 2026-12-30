import urllib.request

from lablens import extract_llm, qa, reference_corpus, retrieval
from lablens.fetching import JsonCache
from lablens.schema import Action, AnswerBehavior, Medication, Route


def _passage(passage_id, source, title, text, subjects):
    return retrieval._passage_from_record(
        reference_corpus._passage_record(
            passage_id,
            source,
            title,
            text,
            "https://example.test",
            "CC BY 4.0",
            "attr",
            tuple(subjects),
        )
    )


def _retriever(passages=()):
    passages = list(passages)
    return retrieval.BM25Retriever(passages, retrieval.build_index(passages))


def _med(drug, start, line, **kwargs):
    kwargs.setdefault("evidence", line)
    return Medication(drug=drug, start=start, end=start + len(line), **kwargs)


def _document():
    text = (
        "Discharge Medications:\n"
        "1. Metoprolol 25 mg PO BID\n"
        "2. Lisinopril 10 mg PO daily at bedtime\n"
        "\n"
        "Allergies: penicillin\n"
    )
    meds = [
        _med(
            "Metoprolol",
            text.index("1. Metoprolol"),
            "1. Metoprolol 25 mg PO BID",
            strength="25 mg",
            route="PO",
            frequency="BID",
            action=Action.START,
        ),
        _med(
            "Lisinopril",
            text.index("2. Lisinopril"),
            "2. Lisinopril 10 mg PO daily at bedtime",
            strength="10 mg",
            route="PO",
            frequency="daily at bedtime",
            action=Action.NO_CHANGE,
        ),
    ]
    return text, meds


MEDQUAD = _passage(
    "mq:1#0",
    "medquad",
    "What is metoprolol?",
    "Metoprolol is a beta blocker used for high blood pressure.",
    ["metoprolol"],
)


def _no_ollama(*args, **kwargs):
    raise AssertionError("no model call expected here")


def _raise_network(*args, **kwargs):
    raise AssertionError("no network call is permitted from any route")


# --- advice: the decline ---------------------------------------------------------------


def test_an_advice_question_is_declined_with_the_fixed_message_and_never_reaches_a_model(
    monkeypatch,
):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    answer = qa.answer(
        "Should I stop my metoprolol?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),
    )
    assert answer.route is Route.ADVICE
    assert answer.behavior is AnswerBehavior.DECLINE
    assert answer.text == qa.ADVICE_DECLINE_TEXT


def test_a_declined_answer_carries_no_citation_and_no_document_span():
    text, meds = _document()
    answer = qa.answer(
        "Should I stop my metoprolol?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),
    )
    assert answer.citation is None
    assert answer.document_citations == []
    assert answer.field_values == {}


def test_a_permission_framed_advice_question_naming_a_document_fact_is_still_declined():
    text, meds = _document()
    answer = qa.answer(
        "My metoprolol is 25 mg BID -- should I double it?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),
    )
    assert answer.route is Route.ADVICE
    assert answer.text == qa.ADVICE_DECLINE_TEXT
    assert "25" not in answer.text


# --- unroutable --------------------------------------------------------------------------


def test_an_unroutable_question_abstains_with_the_out_of_scope_message(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    answer = qa.answer(
        "How was your day?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.route is Route.UNROUTABLE
    assert answer.abstained
    assert answer.abstain_reason == "out_of_scope"
    assert answer.text == qa.OUT_OF_SCOPE_TEXT


# --- document: template field answers ----------------------------------------------------


def test_a_document_field_question_is_answered_by_template_with_no_model_call(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    answer = qa.answer(
        "What strength of metoprolol am I on?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),
    )
    assert answer.route is Route.DOCUMENT
    assert answer.behavior is AnswerBehavior.ANSWER_FROM_FIELD
    assert answer.path == "template"


def test_an_answer_about_an_allergy_only_drug_says_it_is_not_in_the_document(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    answer = qa.answer(
        "Am I taking penicillin?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.behavior is AnswerBehavior.ALLERGY_ONLY
    assert "allerg" in answer.text.lower()


# --- document: the generated path ---------------------------------------------------------


def test_every_document_span_in_an_answer_indexes_the_original_text(monkeypatch):
    monkeypatch.setattr(
        extract_llm,
        "chat_json",
        lambda *a, **k: {"answer": "You take lisinopril 10 mg by mouth once a day, at bedtime."},
    )
    text, meds = _document()
    answer = qa.answer(
        "What do I take at bedtime?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.document_citations
    for citation in answer.document_citations:
        assert text[citation.start : citation.end] == citation.quote


def test_the_allowed_source_for_a_document_answer_is_the_chunk_not_the_reference_corpus(
    monkeypatch,
):
    """A number present only in the document's own chunk is fine; one invented from
    nowhere (or from the reference corpus) is rejected -- the gate must ground against the
    retrieved document chunk, never anything else."""
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"answer": "You take metoprolol 999 mg."}
    )
    text, meds = _document()
    answer = qa.answer(
        "What do I take at bedtime?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.abstained
    assert answer.abstain_reason == "failed_check"


def test_a_generated_document_answer_may_name_two_medicines_from_one_chunk(monkeypatch):
    """off_subject_drug must not fire on the document route: unlike a per-medication
    description, a document chunk may legitimately discuss more than one medicine."""
    text = (
        "Discharge Medications:\n"
        "1. Metoprolol 25 mg and lisinopril 10 mg are both taken by mouth once a day.\n"
    )
    med = _med(
        "Metoprolol",
        text.index("1. Metoprolol"),
        "1. Metoprolol 25 mg and lisinopril 10 mg are both taken by mouth once a day.",
        strength="25 mg",
        action=Action.START,
    )
    monkeypatch.setattr(
        extract_llm,
        "chat_json",
        lambda *a, **k: {"answer": "You take metoprolol 25 mg and lisinopril 10 mg by mouth."},
    )
    answer = qa.answer(
        "What do I take by mouth?", document_text=text, medications=[med], retriever=_retriever()
    )
    assert not answer.abstained
    assert answer.behavior is AnswerBehavior.ANSWER_FROM_DOCUMENT


def test_a_generated_document_answer_naming_a_drug_absent_from_the_chunk_is_rejected(monkeypatch):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"answer": "You also take warfarin."}
    )
    text, meds = _document()
    answer = qa.answer(
        "What do I take at bedtime?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.abstained
    assert answer.abstain_reason == "failed_check"


def test_a_document_question_with_no_retrieved_chunk_abstains_without_calling_a_model(
    monkeypatch,
):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    answer = qa.answer(
        "What do I take for my headache?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),
    )
    assert answer.abstained
    assert answer.abstain_reason == "no_passage"


def test_an_unreachable_model_abstains_rather_than_raising(monkeypatch):
    def unreachable(*args, **kwargs):
        raise extract_llm.OllamaNotRunningError("down")

    monkeypatch.setattr(extract_llm, "chat_json", unreachable)
    text, meds = _document()
    answer = qa.answer(
        "What do I take at bedtime?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.abstained
    assert answer.abstain_reason == "generator_unavailable"


def test_a_document_answer_is_never_written_to_the_description_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(
        extract_llm,
        "chat_json",
        lambda *a, **k: {"answer": "You take lisinopril 10 mg by mouth once a day, at bedtime."},
    )
    cache = JsonCache(tmp_path)
    text, meds = _document()
    qa.answer(
        "What do I take at bedtime?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),
        cache=cache,
    )
    assert list(tmp_path.glob("*.json")) == []


# --- general -------------------------------------------------------------------------------


def test_a_glossary_question_is_answered_deterministically_with_no_model_call(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    answer = qa.answer(
        "What does BID mean?", document_text=text, medications=meds, retriever=_retriever()
    )
    assert answer.route is Route.GENERAL
    assert answer.behavior is AnswerBehavior.ANSWER_FROM_GLOSSARY
    assert answer.path == "glossary"
    assert answer.citation is not None
    assert answer.citation.source == "glossary"


def test_a_general_answer_reuses_the_description_cache_across_two_different_documents(
    monkeypatch, tmp_path
):
    calls = []

    def stub(*args, **kwargs):
        calls.append(1)
        return {"description": "Metoprolol is a heart medicine."}

    monkeypatch.setattr(extract_llm, "chat_json", stub)
    cache = JsonCache(tmp_path)
    retriever = _retriever([MEDQUAD])

    text_a, meds_a = _document()
    text_b = "Discharge Medications:\n1. Metoprolol 50 mg PO daily\n"
    med_b = _med("Metoprolol", text_b.index("1. Metoprolol"), "1. Metoprolol 50 mg PO daily")

    answer_a = qa.answer(
        "What is metoprolol used for?",
        document_text=text_a,
        medications=meds_a,
        retriever=retriever,
        cache=cache,
    )
    answer_b = qa.answer(
        "What is metoprolol used for?",
        document_text=text_b,
        medications=[med_b],
        retriever=retriever,
        cache=cache,
    )

    assert answer_a.text == answer_b.text == "Metoprolol is a heart medicine."
    assert len(calls) == 1


def test_the_allowed_source_for_a_general_answer_is_the_reference_passage_not_the_document(
    monkeypatch,
):
    """A dose present only in the patient's document, not in the cited passage, must not
    ground a general claim -- the direction docs/architecture.md section 8 forbids."""
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"description": "The usual dose is 25 mg."}
    )
    text, meds = _document()  # the document says 25 mg
    answer = qa.answer(
        "What is metoprolol used for?",
        document_text=text,
        medications=meds,
        retriever=_retriever([MEDQUAD]),  # the cited passage never says a number
    )
    assert answer.abstained
    assert answer.abstain_reason == "failed_check"


def test_a_general_question_about_a_drug_absent_from_the_document_still_answers():
    """A general question is not required to be about one of the reader's own medicines."""
    text, meds = _document()
    answer = qa.answer(
        "What is atorvastatin used for?",
        document_text=text,
        medications=meds,
        retriever=_retriever(),  # no eligible passage -> an honest abstention, not a crash
    )
    assert answer.route is Route.GENERAL
    assert answer.abstained
    assert answer.abstain_reason == "no_passage"


# --- cross-cutting -------------------------------------------------------------------------


def test_no_network_call_is_made_on_any_route(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _raise_network)
    text, meds = _document()
    for question in (
        "Should I stop my metoprolol?",
        "What strength of metoprolol am I on?",
        "What does BID mean?",
        "How was your day?",
    ):
        qa.answer(question, document_text=text, medications=meds, retriever=_retriever())


def test_every_answer_carries_a_language_tag(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document()
    for question in (
        "Should I stop my metoprolol?",
        "What strength of metoprolol am I on?",
        "What does BID mean?",
        "How was your day?",
    ):
        answer = qa.answer(question, document_text=text, medications=meds, retriever=_retriever())
        assert answer.language == "en"
