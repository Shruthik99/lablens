import pytest

from lablens import document_index as di
from lablens.retrieval import BM25Retriever, Query, build_index
from lablens.sectioning import Section


def _document():
    return (
        "Discharge Medications:\n"
        "1. Metoprolol 25 mg PO BID\n"
        "2. Lisinopril 10 mg PO daily at bedtime\n"
        "\n"
        "Allergies: penicillin, latex\n"
    )


def _build(text=None):
    text = text if text is not None else _document()
    return text, di.build_document_index(text)


# --- the problem this module exists to solve -----------------------------------------------


def test_a_question_with_no_drug_name_still_retrieves():
    """The entire reason DocumentRetriever exists: a reference BM25Retriever would refuse
    an empty-subject-terms query before scoring ever runs."""
    _text, retriever = _build()
    query = di.build_document_query("what do I take at bedtime?")
    results = retriever.retrieve(query)
    assert results
    assert "bedtime" in results[0].passage.text.lower()


def test_the_reference_retriever_still_returns_nothing_for_an_empty_subject_query():
    """Pins that BM25Retriever itself was not weakened to make the above true."""
    passages = di.build_document_passages(_document())
    reference_style = BM25Retriever(passages, build_index(passages))
    query = Query(terms=("bedtime",), subject_terms=())
    assert reference_style.retrieve(query) == []


def test_a_document_passage_handed_to_the_reference_retriever_retrieves_nothing():
    """subject_terms is empty by construction, so a document passage can never be served as
    a general description through the reference retriever by mistake."""
    passages = di.build_document_passages(_document())
    reference_style = BM25Retriever(passages, build_index(passages))
    query = Query(terms=("metoprolol",), subject_terms=("metoprolol",))
    results = reference_style.retrieve(query)
    assert results == []


# --- the allergy-exclusion safety invariant --------------------------------------------------


def test_an_allergy_chunk_is_never_indexed():
    text = _document()
    passages = di.build_document_passages(text)
    assert all("penicillin" not in p.text.lower() for p in passages)
    assert all("latex" not in p.text.lower() for p in passages)


def test_a_question_naming_an_allergy_only_drug_retrieves_nothing_from_the_document_index():
    _text, retriever = _build()
    query = di.build_document_query("am I taking penicillin?")
    assert retriever.retrieve(query) == []


# --- Chunk -> Passage -------------------------------------------------------------------


def test_a_chunk_becomes_a_passage_whose_text_is_exactly_the_document_span():
    text = _document()
    for passage in di.build_document_passages(text):
        start, end = di.span_of(passage.id)
        assert text[start:end] == passage.text


def test_the_passage_id_round_trips_to_the_original_span():
    text, retriever = _build()
    query = di.build_document_query("metoprolol")
    results = retriever.retrieve(query)
    assert results
    start, end = di.span_of(results[0].passage.id)
    assert text[start:end] == results[0].passage.text


def test_an_invalid_passage_id_is_rejected():
    with pytest.raises(ValueError):
        di.span_of("mq:1#0")


def test_section_titles_are_total_over_section():
    for section in Section:
        assert section in di._SECTION_TITLES


def test_section_titles_are_each_distinct():
    titles = list(di._SECTION_TITLES.values())
    assert len(titles) == len(set(titles))


def test_a_discharge_medications_chunk_carries_that_title():
    passages = di.build_document_passages(_document())
    assert all(p.title == "Discharge medications" for p in passages)


# --- ranking determinism -----------------------------------------------------------------


def test_ranking_is_deterministic_and_ties_break_on_id():
    text, retriever_a = _build()
    retriever_b = di.build_document_index(text)
    query = di.build_document_query("metoprolol lisinopril")
    results_a = retriever_a.retrieve(query)
    results_b = retriever_b.retrieve(query)
    assert [r.passage.id for r in results_a] == [r.passage.id for r in results_b]


# --- query building ------------------------------------------------------------------------


def test_build_document_query_has_no_subject_terms():
    query = di.build_document_query("what do I take at bedtime?")
    assert query.subject_terms == ()
    assert query.subject_rxcui is None


def test_a_brand_name_in_the_question_retrieves_the_generic_line(monkeypatch):
    """rxnorm_brands.generics_for is the sanctioned retrieval-expansion use -- this never
    rewrites a Medication.drug, only widens what a question's own query ranks against."""
    from lablens import rxnorm_brands

    monkeypatch.setattr(rxnorm_brands, "generics_for", lambda name: ("metoprolol",))
    query = di.build_document_query("what dose of Lopressor am I on?")
    assert "metoprolol" in query.terms


# --- document_citation ---------------------------------------------------------------------


def test_document_citation_quotes_exactly_the_indexed_span():
    text, retriever = _build()
    query = di.build_document_query("metoprolol")
    results = retriever.retrieve(query)
    citation = di.document_citation(results[0].passage, text)
    assert citation.quote == text[citation.start : citation.end]
    assert citation.section == Section.DISCHARGE_MEDICATIONS.value


def test_document_citation_raises_if_the_span_has_drifted():
    text, retriever = _build()
    query = di.build_document_query("metoprolol")
    passage = retriever.retrieve(query)[0].passage
    drifted = passage.__class__(
        id=passage.id,
        source=passage.source,
        title=passage.title,
        text=passage.text + " extra",
        url=passage.url,
        license_=passage.license_,
        attribution=passage.attribution,
        subject_terms=passage.subject_terms,
    )
    with pytest.raises(ValueError):
        di.document_citation(drifted, text)


# --- no caching ----------------------------------------------------------------------------


def test_build_document_index_is_not_cached_across_calls():
    """Caching a document index would be request-scoped server state keyed on patient text
    -- docs/architecture.md sections 9 and 12 forbid it outright."""
    text = _document()
    first = di.build_document_index(text)
    second = di.build_document_index(text)
    assert first is not second


def test_an_empty_document_retrieves_nothing_without_raising():
    retriever = di.build_document_index("")
    assert retriever.retrieve(di.build_document_query("anything")) == []
