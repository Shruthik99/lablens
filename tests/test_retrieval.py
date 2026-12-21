import json

import pytest

from lablens import reference_corpus, retrieval, rxnorm_brands
from lablens.schema import Medication


def _passage(passage_id, title, text, subjects, source="medquad"):
    return retrieval._passage_from_record(
        reference_corpus._passage_record(
            passage_id, source, title, text, None, "CC BY 4.0", "attribution", tuple(subjects)
        )
    )


def _retriever(passages):
    return retrieval.BM25Retriever(passages, retrieval.build_index(passages))


def _med(drug, **kwargs):
    return Medication(drug=drug, evidence=f"{drug} 10 mg", start=0, end=len(drug), **kwargs)


def test_build_index_is_deterministic_for_the_same_passages():
    """The index is a DVC output; identical inputs must produce identical bytes on every
    platform, or the pipeline is not reproducible."""
    passages = [
        _passage("a:1#0", "metoprolol", "Metoprolol lowers blood pressure.", ["metoprolol"]),
        _passage("a:2#0", "latanoprost", "Latanoprost treats glaucoma.", ["latanoprost"]),
    ]
    first = json.dumps(retrieval.build_index(passages), sort_keys=True)
    second = json.dumps(retrieval.build_index(list(passages)), sort_keys=True)
    assert first == second


def test_a_passage_that_does_not_name_the_drug_is_never_retrieved():
    """Eligibility is the safety rule: everything a description says about drug X must come
    from a passage whose subject is drug X."""
    passages = [
        _passage("a:1#0", "latanoprost", "Latanoprost treats glaucoma.", ["latanoprost"]),
        _passage("a:2#0", "general", "Take your medicine as directed every day.", ["aspirin"]),
    ]
    assert retrieval.search(_med("metoprolol"), _retriever(passages)) == []


def test_retrieval_ranks_eligible_passages_and_excludes_others():
    passages = [
        _passage(
            "a:1#0",
            "metoprolol",
            "Metoprolol is a beta blocker for blood pressure.",
            ["metoprolol"],
        ),
        _passage("a:2#0", "metoprolol", "Metoprolol.", ["metoprolol"]),
        _passage("a:3#0", "warfarin", "Warfarin is a blood thinner.", ["warfarin"]),
    ]
    results = retrieval.search(_med("metoprolol"), _retriever(passages))
    returned = {r.passage.id for r in results}
    assert "a:3#0" not in returned
    assert returned <= {"a:1#0", "a:2#0"}
    assert [r.rank for r in results] == list(range(len(results)))


def test_ties_break_on_passage_id_not_dict_order():
    """Two identical passages must always come back in the same order."""
    passages = [
        _passage("b:2#0", "metoprolol", "Metoprolol lowers blood pressure.", ["metoprolol"]),
        _passage("b:1#0", "metoprolol", "Metoprolol lowers blood pressure.", ["metoprolol"]),
    ]
    results = retrieval.search(_med("metoprolol"), _retriever(passages))
    assert [r.passage.id for r in results] == ["b:1#0", "b:2#0"]


def test_relative_score_floor_drops_a_far_weaker_passage():
    """The floor is a ratio of the top score, so it transfers to a different retriever's
    score scale unchanged."""
    strong = _passage(
        "c:1#0",
        "metoprolol tartrate",
        "Metoprolol metoprolol metoprolol blood pressure.",
        ["metoprolol"],
    )
    weak = _passage(
        "c:2#0",
        "unrelated",
        "Metoprolol " + "filler words about many other unrelated topics " * 40,
        ["metoprolol"],
    )
    results = retrieval.search(_med("metoprolol"), _retriever([strong, weak]))
    top = results[0].score
    assert all(r.score >= retrieval.RELATIVE_SCORE_FLOOR * top for r in results)


def test_query_uses_the_expanded_ingredient_for_an_abbreviation():
    """ "mtx" is a useless query token; the lexicon's expansion is the real one."""
    query = retrieval.build_query(_med("mtx", expanded_ingredient="methotrexate"))
    assert "methotrexate" in query.terms
    assert "methotrexate" in query.subject_terms


def test_a_combination_brand_retrieves_for_every_one_of_its_ingredients(monkeypatch):
    """Lotrel is amlodipine *and* benazepril; silently picking one would drop half the
    medication's identity."""
    monkeypatch.setattr(
        rxnorm_brands,
        "generics_for",
        lambda name: ("amlodipine", "benazepril") if name == "lotrel" else (),
    )
    query = retrieval.build_query(_med("lotrel"))
    assert set(query.subject_terms) == {"lotrel", "amlodipine", "benazepril"}

    passages = [
        _passage("d:1#0", "amlodipine", "Amlodipine relaxes blood vessels.", ["amlodipine"]),
        _passage("d:2#0", "benazepril", "Benazepril is an ACE inhibitor.", ["benazepril"]),
        _passage("d:3#0", "warfarin", "Warfarin is a blood thinner.", ["warfarin"]),
    ]
    found = {r.passage.id for r in retrieval.search(_med("lotrel"), _retriever(passages), k=5)}
    assert found == {"d:1#0", "d:2#0"}


def test_a_medication_with_no_subject_terms_retrieves_nothing():
    retriever = _retriever([_passage("e:1#0", "x", "Some text.", ["x"])])
    assert retriever.retrieve(retrieval.Query(terms=(), subject_terms=()), k=3) == []


def test_load_index_rejects_a_stale_schema_version(tmp_path):
    (tmp_path / retrieval.INDEX_FILENAME).write_text(
        json.dumps({"schema_version": 0}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="schema_version"):
        retrieval.load_index(tmp_path)


def test_passages_and_index_round_trip_through_disk(tmp_path):
    records = [
        reference_corpus._passage_record(
            "f:1#0",
            "medquad",
            "metoprolol",
            "Metoprolol lowers blood pressure.",
            None,
            "L",
            "A",
            ("metoprolol",),
        )
    ]
    reference_corpus.write_passages(tmp_path / retrieval.PASSAGES_FILENAME, records)
    reference_corpus.write_index(tmp_path / retrieval.INDEX_FILENAME, records)

    retrieval.clear_retriever_cache()
    results = retrieval.search(_med("metoprolol"), retrieval.get_retriever(tmp_path))
    assert [r.passage.id for r in results] == ["f:1#0"]
    assert retrieval.reference_index_sha256(tmp_path)
    retrieval.clear_retriever_cache()


# --- select_excerpt: the ~150-word window sent to the generation model (explanations.py) ----


def _query(*terms):
    return retrieval.Query(terms=tuple(terms), subject_terms=tuple(terms))


def test_text_within_budget_is_returned_unchanged():
    text = "Metoprolol is a beta blocker used for high blood pressure."
    assert retrieval.select_excerpt(text, _query("metoprolol"), 150) == text


def test_excerpt_picks_the_relevant_sentence_not_the_first_one():
    """The whole point of scoring by term overlap instead of truncating from the start: a
    long passage's most relevant sentence is not reliably its opening one."""
    filler = " ".join(["Unrelated filler sentence about something else entirely."] * 15)
    anchor = "Metoprolol is a beta blocker used for blood pressure and heart rate control."
    text = f"{filler} {anchor} {filler}"

    excerpt = retrieval.select_excerpt(text, _query("metoprolol"), 20)

    assert anchor in excerpt
    assert len(excerpt.split()) <= 20


def test_excerpt_expands_around_the_anchor_while_the_budget_allows():
    anchor = "Metoprolol lowers blood pressure."
    before = "It is prescribed by a doctor."
    after = "It is taken once or twice a day."
    text = f"{before} {anchor} {after}"

    excerpt = retrieval.select_excerpt(text, _query("metoprolol"), 100)

    # Well within budget: the whole passage fits, so nothing should be dropped.
    assert excerpt == text


def test_a_single_sentence_longer_than_the_budget_is_hard_truncated():
    anchor_words = ["metoprolol"] + [f"word{i}" for i in range(40)]
    text = " ".join(anchor_words) + "."
    excerpt = retrieval.select_excerpt(text, _query("metoprolol"), 10)
    assert len(excerpt.split()) == 10
    assert excerpt.split()[0] == "metoprolol"


def test_no_query_terms_falls_back_to_the_start_of_the_text():
    """A query with no terms at all can't score anything above zero; the earliest-sentence
    tie-break then degrades this to 'start from the beginning', not an arbitrary pick."""
    sentences = [f"Sentence number {i} about nothing in particular." for i in range(20)]
    text = " ".join(sentences)
    excerpt = retrieval.select_excerpt(text, _query(), 10)
    assert text.startswith(excerpt.split(".")[0])


def test_excerpt_is_deterministic():
    text = " ".join(["Filler sentence here."] * 10 + ["Metoprolol is a beta blocker."] * 2)
    first = retrieval.select_excerpt(text, _query("metoprolol"), 15)
    second = retrieval.select_excerpt(text, _query("metoprolol"), 15)
    assert first == second


def test_empty_text_does_not_raise():
    assert retrieval.select_excerpt("", _query("metoprolol"), 150) == ""
