from lablens import extract_llm, reference_corpus, retrieval, summary
from lablens.faithfulness import FaithfulnessStats
from lablens.schema import Action, Medication, Status
from lablens.synthetic_data import generate_split


def _retriever(passages=()):
    passages = list(passages)
    return retrieval.BM25Retriever(passages, retrieval.build_index(passages))


def _med(drug, action=Action.UNKNOWN, **kwargs):
    kwargs.setdefault("evidence", f"{drug} 10 mg")
    kwargs.setdefault("start", 0)
    kwargs.setdefault("end", len(drug))
    return Medication(drug=drug, action=action, **kwargs)


def _no_ollama(*args, **kwargs):
    raise AssertionError("no model call expected here")


def _allergy_document():
    """A generated document from the one TRAIN_FAMILIES family that carries an allergy
    section, so offsets are never hand-counted."""
    documents = generate_split(42, 4, ("allergy_and_home_meds",), "train", "synth-train")
    return documents[0]


# --- allergies -----------------------------------------------------------------------------


def test_allergies_are_collected_verbatim_from_the_document():
    document = _allergy_document()
    mentions = summary.collect_allergies(document["text"])
    assert mentions
    for mention in mentions:
        assert document["text"][mention.start : mention.end] == mention.text


def test_an_allergy_is_never_reported_as_a_medication():
    """extract_cascade skips allergy chunks before any extractor runs; the summary must not
    reintroduce them through the medication list. Run against the real extractor, not an
    empty medication list, or the assertion proves nothing."""
    from lablens import extract_cascade

    document = _allergy_document()
    gold_allergies = [
        entry for entry in document["non_prescriptions"] if entry["kind"] == "allergy"
    ]
    assert gold_allergies, "this family should generate allergy negatives"

    medications = extract_cascade.extract(document["text"], mode="cascade")
    result = summary.summarize(document["text"], medications, _retriever(), with_intro=False)

    # No shown medication may occupy a span the gold data marks as an allergy mention.
    shown = [e.medication for items in result.groups.values() for e in items]
    for entry in gold_allergies:
        assert not any(
            med.start < entry["end"] and entry["start"] < med.end for med in shown
        ), "an allergy-section mention reached the medication list"

    # ...and the allergy list itself still shows them.
    assert result.allergies
    allergy_text = " ".join(m.text.lower() for m in result.allergies)
    for entry in gold_allergies:
        assert entry["text"].lower() in allergy_text


def test_a_document_with_no_allergy_section_yields_no_allergy_mentions():
    assert summary.collect_allergies("Discharge Medications:\n1. Metoprolol 25 mg daily") == []


# --- grouping --------------------------------------------------------------------------------


def test_grouping_is_total_over_every_action_value():
    """Every Action must land in a group; a new enum member should fail here loudly rather
    than silently becoming "not stated"."""
    meds = [_med(f"drug{i}", action=action) for i, action in enumerate(Action)]
    result = summary.summarize("", meds, _retriever(), with_intro=False)
    assert set(result.groups) == set(summary.GROUP_ORDER)
    assert sum(len(items) for items in result.groups.values()) == len(list(Action))


def test_empty_groups_are_present_not_omitted():
    """ "Nothing was stopped" and "we could not tell" must stay visibly different."""
    result = summary.summarize(
        "", [_med("metoprolol", action=Action.START)], _retriever(), with_intro=False
    )
    assert result.groups[Status.STOPPED] == []
    assert len(result.groups[Status.NEW]) == 1


def test_a_dose_change_groups_under_continued_because_the_reader_keeps_taking_it():
    result = summary.summarize(
        "", [_med("metoprolol", action=Action.DECREASE)], _retriever(), with_intro=False
    )
    assert len(result.groups[Status.CONTINUED]) == 1
    assert "reduced dose" in result.groups[Status.CONTINUED][0].facts


def test_every_group_has_a_reader_facing_heading():
    assert set(summary.GROUP_HEADINGS) == set(summary.GROUP_ORDER)


# --- the intro ---------------------------------------------------------------------------------


def test_the_intro_is_rejected_when_it_states_a_count_it_was_not_given(monkeypatch):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"intro": "You have 9 medicines listed."}
    )
    stats = FaithfulnessStats()
    result = summary.summarize(
        "", [_med("metoprolol", action=Action.START)], _retriever(), stats=stats
    )
    assert result.intro is None
    assert stats.generations_rejected >= 1


def test_a_truthful_intro_is_kept(monkeypatch):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"intro": "Your document lists 1 medicine."}
    )
    result = summary.summarize("", [_med("metoprolol", action=Action.START)], _retriever())
    assert result.intro == "Your document lists 1 medicine."


def test_an_unreachable_model_leaves_the_grouped_lists_intact(monkeypatch):
    def unreachable(*args, **kwargs):
        raise extract_llm.OllamaNotRunningError("down")

    monkeypatch.setattr(extract_llm, "chat_json", unreachable)
    result = summary.summarize("", [_med("metoprolol", action=Action.START)], _retriever())
    assert result.intro is None
    assert len(result.groups[Status.NEW]) == 1


def test_with_intro_false_makes_no_model_call(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    result = summary.summarize(
        "", [_med("metoprolol", action=Action.START)], _retriever(), with_intro=False
    )
    assert result.intro is None


# --- end to end ------------------------------------------------------------------------------


def test_every_patient_value_shown_appears_in_the_source_document(monkeypatch):
    """The whole point of the deterministic half: nothing patient-specific is displayed that
    is not literally in the document."""
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    from lablens import extract_cascade

    document = _allergy_document()
    medications = extract_cascade.extract(document["text"], mode="cascade")
    result = summary.summarize(document["text"], medications, _retriever(), with_intro=False)

    lowered = document["text"].lower()
    shown = [e for items in result.groups.values() for e in items]
    assert shown, "the generated document should yield at least one medication"
    for explanation in shown:
        med = explanation.medication
        for value in (med.drug, med.strength, med.dosage, med.route, med.frequency, med.duration):
            if value:
                assert value.lower() in lowered


def test_a_passage_backed_description_is_attached_when_the_corpus_covers_the_drug(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    passage = retrieval._passage_from_record(
        reference_corpus._passage_record(
            "rx:1#0",
            "rxclass",
            "metoprolol",
            "Metoprolol belongs to the beta-adrenergic blocker drug class.",
            None,
            "NLM",
            "NLM attribution",
            ("metoprolol",),
        )
    )
    result = summary.summarize(
        "", [_med("metoprolol", action=Action.START)], _retriever([passage]), with_intro=False
    )
    description = result.groups[Status.NEW][0].general
    assert description.path == "template"
    assert description.citation.attribution == "NLM attribution"
