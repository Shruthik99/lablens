import ast
from pathlib import Path

from lablens import extract_llm, qa_fields
from lablens.explanations import _FACT_LABELS, NOT_STATED, status_for
from lablens.schema import Action, AnswerBehavior, Medication, Route

_FORBIDDEN_IMPORTS = ("lablens.extract_llm", "lablens.qa", "lablens.summary")


def _med(drug, **kwargs):
    text = kwargs.pop("line", f"1. {drug}")
    start = kwargs.pop("start", 0)
    end = start + len(text)
    kwargs.setdefault("evidence", text)
    return Medication(drug=drug, start=start, end=end, **kwargs)


def _document(med_lines, allergy_line=None):
    """Builds one document string and Medications whose start/end are real offsets into it,
    the same discipline the project's other fixtures (_write_documents, _allergy_document)
    follow -- offsets are never hand-counted against a separately typed-out string."""
    header = "Discharge Medications:\n"
    body = ""
    meds = []
    offset = len(header)
    for i, (drug, kwargs) in enumerate(med_lines, start=1):
        line = f"{i}. {drug} " + kwargs.pop("line_suffix", "")
        line = line.rstrip() + "\n"
        text_line = line[:-1]
        meds.append(_med(drug, start=offset, line=text_line, **kwargs))
        body += line
        offset += len(line)
    text = header + body
    if allergy_line is not None:
        text += f"\nAllergies: {allergy_line}\n"
    return text, meds


def _no_ollama(*args, **kwargs):
    raise AssertionError("the template answer path must never call a model")


# --- import-graph guarantee: no model client reachable from this module's own imports -----


def test_qa_fields_imports_no_model_client_and_no_summary_module():
    source = Path(qa_fields.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    for forbidden in _FORBIDDEN_IMPORTS:
        assert forbidden not in imported, forbidden


def test_the_template_path_never_calls_a_model(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text, meds = _document([("metoprolol", {"strength": "25 mg", "action": Action.START})])
    qa_fields.answer_fields("What strength of metoprolol am I on?", meds, text, route_rule="x")


# --- a single named field --------------------------------------------------------------


def test_a_single_field_question_answers_only_that_field_with_a_citation():
    text, meds = _document(
        [("metoprolol", {"strength": "25 mg", "frequency": "BID", "action": Action.START})]
    )
    answer = qa_fields.answer_fields(
        "What strength of metoprolol am I on?", meds, text, route_rule="document.field"
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.ANSWER_FROM_FIELD
    assert answer.field_values == {"strength": "25 mg"}
    assert "25 mg" in answer.text
    assert answer.route_rule == "document.field"
    assert len(answer.document_citations) == 1
    citation = answer.document_citations[0]
    assert text[citation.start : citation.end] == citation.quote


def test_route_and_frequency_fields_reuse_the_extractors_own_attribute_regexes():
    """ "Is my metoprolol taken by mouth?" carries no explicit "what route" phrase, but
    extract_rules._ROUTE_RE matches "by mouth" directly."""
    text, meds = _document([("metoprolol", {"route": "PO", "action": Action.START})])
    answer = qa_fields.answer_fields(
        "Is my metoprolol taken by mouth?", meds, text, route_rule="document.field"
    )
    assert answer is not None
    assert answer.field_values == {"route": "PO"}


def test_a_blank_field_reuses_the_same_not_stated_wording_as_the_facts_line():
    text, meds = _document([("metoprolol", {"action": Action.START})])  # no duration stated
    answer = qa_fields.answer_fields(
        "How long do I take metoprolol?", meds, text, route_rule="document.field"
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.NOT_STATED
    assert NOT_STATED in answer.text
    assert answer.field_values == {}


def test_every_fact_label_is_reachable_from_some_question():
    """Loops explanations._FACT_LABELS so a field drifting out of qa_fields' own trigger
    table is caught here, not discovered later."""
    probes = {
        "strength": "What strength of metoprolol am I on?",
        "dosage": "How much metoprolol do I take?",
        "route": "What route is metoprolol?",
        "frequency": "How often do I take metoprolol?",
        "duration": "How long do I take metoprolol?",
    }
    for field, _label in _FACT_LABELS:
        text, meds = _document([("metoprolol", {field: "some value", "action": Action.START})])
        answer = qa_fields.answer_fields(probes[field], meds, text, route_rule="document.field")
        assert answer is not None, field
        assert answer.field_values.get(field) == "some value", field


# --- status --------------------------------------------------------------------------------


def test_a_status_question_uses_the_same_mapping_as_the_summary():
    text, meds = _document([("metoprolol", {"action": Action.STOP})])
    answer = qa_fields.answer_fields(
        "Was my metoprolol stopped?", meds, text, route_rule="document.status_decided"
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.ANSWER_FROM_STATUS
    assert answer.field_values == {"status": status_for(meds[0]).value}
    assert "stopped" in answer.text.lower()


# --- several records for one drug -----------------------------------------------------------


def test_two_records_for_the_same_drug_are_both_answered_in_document_order():
    header = "Home Medications:\n1. metoprolol 12.5 mg PO BID\n\nDischarge Medications:\n2. metoprolol 25 mg PO BID\n"
    med_home = _med(
        "metoprolol",
        strength="12.5 mg",
        start=header.index("1. metoprolol"),
        line="1. metoprolol 12.5 mg PO BID",
        action=Action.NO_CHANGE,
    )
    med_discharge = _med(
        "metoprolol",
        strength="25 mg",
        start=header.index("2. metoprolol"),
        line="2. metoprolol 25 mg PO BID",
        action=Action.INCREASE,
    )
    answer = qa_fields.answer_fields(
        "What does my document say about metoprolol?",
        [med_discharge, med_home],  # deliberately out of document order
        header,
        route_rule="document.possessive",
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.ANSWER_ALL_FIELDS
    assert len(answer.document_citations) == 2
    assert answer.document_citations[0].start < answer.document_citations[1].start
    assert "12.5 mg" in answer.text
    assert "25 mg" in answer.text
    assert answer.field_values == {}  # ambiguous across two records, left empty


# --- brand/generic matching, never rewriting the drug name ---------------------------------


def test_a_brand_name_in_the_question_matches_the_generic_record_without_rewriting_the_drug_name(
    monkeypatch,
):
    from lablens import rxnorm_brands

    monkeypatch.setattr(
        rxnorm_brands,
        "generics_for",
        lambda name: ("atorvastatin",) if name.strip().lower() == "lipitor" else (),
    )
    text, meds = _document([("atorvastatin", {"strength": "20 mg", "action": Action.START})])
    answer = qa_fields.answer_fields(
        "What strength of Lipitor am I on?", meds, text, route_rule="document.field"
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.ANSWER_FROM_FIELD
    assert "atorvastatin" in answer.text.lower()
    assert "lipitor" not in answer.text.lower()


# --- the two "doesn't say" cases, kept apart -------------------------------------------------


def test_a_drug_not_in_the_document_is_distinguished_from_a_field_the_document_does_not_state():
    text, meds = _document([("metoprolol", {"action": Action.START})])  # duration not stated

    field_blank = qa_fields.answer_fields(
        "How long do I take metoprolol?", meds, text, route_rule="document.field"
    )
    absent = qa_fields.answer_fields(
        "How long do I take atorvastatin?", meds, text, route_rule="document.field"
    )

    assert field_blank.behavior is AnswerBehavior.NOT_STATED
    assert absent.behavior is AnswerBehavior.NOT_IN_DOCUMENT
    assert field_blank.behavior != absent.behavior
    assert qa_fields.NOT_IN_DOCUMENT_LIMITATION in absent.text


def test_a_drug_absent_with_no_allergy_section_carries_no_pharmacist_pointer():
    text, meds = _document([("metoprolol", {"action": Action.START})])  # no allergies section
    answer = qa_fields.answer_fields(
        "Am I taking atorvastatin?", meds, text, route_rule="document.possessive"
    )
    assert answer.behavior is AnswerBehavior.NOT_IN_DOCUMENT
    assert qa_fields.ALLERGY_CLASS_POINTER not in answer.text


def test_a_question_naming_nothing_the_document_or_its_allergies_mention_is_not_a_field_question():
    text, meds = _document([("metoprolol", {"action": Action.START})])
    assert qa_fields.answer_fields("What do I take at bedtime?", meds, text, route_rule="x") is None


# --- allergies: literal/brand-generic only, never class or cross-reactivity -----------------


def test_an_allergy_listed_in_free_text_not_recognized_by_the_rxnorm_lexicon_is_still_matched():
    """ "penicillin" bare is not an RxNorm IN/PIN term (only "penicillin g"/"penicillin v"
    are) -- the allergy match must not depend on the lexicon recognizing it."""
    text, meds = _document(
        [("metoprolol", {"action": Action.START})], allergy_line="penicillin, latex"
    )
    answer = qa_fields.answer_fields(
        "Am I taking penicillin?", meds, text, route_rule="document.possessive"
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.ALLERGY_ONLY
    assert answer.route is Route.DOCUMENT
    citation = answer.document_citations[0]
    assert text[citation.start : citation.end] == citation.quote
    assert "penicillin" in citation.quote.lower()


def test_an_allergy_only_answer_carries_no_field_values():
    text, meds = _document([("metoprolol", {"action": Action.START})], allergy_line="penicillin")
    answer = qa_fields.answer_fields(
        "Am I taking penicillin?", meds, text, route_rule="document.possessive"
    )
    assert answer.field_values == {}


def test_a_classmate_of_a_listed_allergy_is_not_answered_as_an_allergy():
    """Penicillin listed, amoxicillin asked about: NOT_IN_DOCUMENT with the pharmacist
    pointer, never ALLERGY_ONLY -- this module has no notion of drug class."""
    text, meds = _document([("metoprolol", {"action": Action.START})], allergy_line="penicillin")
    answer = qa_fields.answer_fields(
        "Am I taking amoxicillin?", meds, text, route_rule="document.possessive"
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.NOT_IN_DOCUMENT
    assert answer.behavior is not AnswerBehavior.ALLERGY_ONLY
    assert "amoxicillin" in answer.text.lower()
    assert qa_fields.ALLERGY_CLASS_POINTER in answer.text


def test_an_allergy_question_is_never_answered_as_if_the_drug_were_prescribed():
    text, meds = _document([("metoprolol", {"action": Action.START})], allergy_line="penicillin")
    answer = qa_fields.answer_fields(
        "What dose of penicillin am I on?", meds, text, route_rule="document.field"
    )
    assert answer.behavior is AnswerBehavior.ALLERGY_ONLY


def test_multi_word_allergy_phrases_are_kept_whole():
    text, meds = _document(
        [("metoprolol", {"action": Action.START})], allergy_line="sulfa drugs, latex"
    )
    answer = qa_fields.answer_fields(
        "Am I allergic to sulfa drugs or am I taking them?",
        meds,
        text,
        route_rule="document.possessive",
    )
    assert answer is not None
    assert answer.behavior is AnswerBehavior.ALLERGY_ONLY


# --- schema round-trip ------------------------------------------------------------------


def test_every_returned_answer_is_a_valid_schema_instance():
    text, meds = _document(
        [("metoprolol", {"strength": "25 mg", "action": Action.START})], allergy_line="penicillin"
    )
    for question in (
        "What strength of metoprolol am I on?",
        "Am I taking atorvastatin?",
        "Am I taking penicillin?",
        "Was my metoprolol stopped?",
    ):
        answer = qa_fields.answer_fields(question, meds, text, route_rule="document.field")
        assert answer is not None
        assert answer.text.strip()
