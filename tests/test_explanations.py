import pytest

from lablens import explanations, extract_llm, reference_corpus, retrieval
from lablens.faithfulness import FaithfulnessStats
from lablens.schema import Action, Medication, Setting, Status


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


def _retriever(passages):
    return retrieval.BM25Retriever(passages, retrieval.build_index(passages))


def _med(drug="metoprolol", **kwargs):
    kwargs.setdefault("evidence", f"{drug} 25 mg")
    kwargs.setdefault("start", 0)
    kwargs.setdefault("end", len(drug))
    return Medication(drug=drug, **kwargs)


MEDQUAD = _passage(
    "mq:1#0",
    "medquad",
    "What is metoprolol?",
    "Metoprolol is a beta blocker used for high blood pressure.",
    ["metoprolol"],
)
RXCLASS = _passage(
    "rx:1#0",
    "rxclass",
    "metoprolol",
    "Metoprolol belongs to the beta-adrenergic blocker drug class.",
    ["metoprolol"],
)


def _no_ollama(*args, **kwargs):
    raise AssertionError("the deterministic path must not call a model")


# --- the deterministic half ----------------------------------------------------------------


def test_render_facts_never_calls_a_model(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    text = explanations.render_facts(_med(strength="25 mg", frequency="twice a day"))
    assert "25 mg" in text
    assert "twice a day" in text


def test_unstated_fields_are_named_as_unstated_not_omitted():
    """A reader must be able to tell "not prescribed" from "not written down"."""
    text = explanations.render_facts(_med(strength="25 mg"))
    assert "Not written in your document:" in text
    assert "for how long" in text


def test_low_confidence_asks_the_reader_to_verify():
    assert explanations.PLEASE_VERIFY in explanations.render_facts(_med(confidence="low"))
    assert explanations.PLEASE_VERIFY not in explanations.render_facts(_med())


def test_status_phrases_report_the_document_and_never_instruct():
    """ "Stop taking this" would be advice; "your document lists this as stopped" is what the
    system can support."""
    stopped = explanations.render_facts(_med(action=Action.STOP))
    assert "lists this as stopped" in stopped
    assert "Stop taking" not in stopped


def test_every_action_value_renders_and_maps_to_a_status():
    """Total over Action, so a new enum member is a failure here rather than a silent
    fall-through to "not stated"."""
    for action in Action:
        med = _med(action=action)
        assert explanations.render_facts(med)
        assert isinstance(explanations.status_for(med), Status)


def test_every_setting_value_renders():
    for setting in Setting:
        assert explanations.render_facts(_med(setting=setting))


# --- the two generation paths ----------------------------------------------------------------


def test_an_rxclass_only_fact_takes_the_template_path_with_no_model_call(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    description = explanations.describe(_med(), _retriever([RXCLASS]))
    assert description.path == "template"
    assert not description.abstained
    assert "beta-adrenergic blocker" in description.text
    assert description.citation.source == "rxclass"


def test_a_medquad_passage_takes_the_model_path(monkeypatch):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"description": "Metoprolol is a heart medicine."}
    )
    description = explanations.describe(_med(), _retriever([MEDQUAD, RXCLASS]))
    assert description.path == "model"
    assert description.text == "Metoprolol is a heart medicine."
    assert description.citation.passage_id == "mq:1#0"


def test_no_eligible_passage_abstains_without_calling_a_model(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    stats = FaithfulnessStats()
    description = explanations.describe(_med("warfarin"), _retriever([MEDQUAD]), stats=stats)
    assert description.abstained
    assert description.abstain_reason == "no_passage"
    assert description.text is None
    assert stats.no_passage_abstentions == 1


def test_a_generated_sentence_that_fails_the_gate_is_not_shown(monkeypatch):
    """An invented dose must never reach a reader, even with a valid citation."""
    monkeypatch.setattr(
        extract_llm,
        "chat_json",
        lambda *a, **k: {"description": "Metoprolol is usually 25 mg daily."},
    )
    stats = FaithfulnessStats()
    description = explanations.describe(_med(), _retriever([MEDQUAD]), stats=stats)
    assert description.abstained
    assert description.abstain_reason == "failed_check"
    assert stats.generations_rejected == 1


def test_a_failed_generation_falls_back_to_the_template_fact_when_one_exists(monkeypatch):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"description": "Metoprolol is usually 25 mg."}
    )
    description = explanations.describe(_med(), _retriever([MEDQUAD, RXCLASS]))
    assert not description.abstained
    assert description.path == "template"


def test_an_unreachable_model_degrades_instead_of_failing(monkeypatch):
    def unreachable(*args, **kwargs):
        raise extract_llm.OllamaNotRunningError("down")

    monkeypatch.setattr(extract_llm, "chat_json", unreachable)
    stats = FaithfulnessStats()
    description = explanations.describe(_med(), _retriever([MEDQUAD]), stats=stats)
    assert description.abstained
    assert description.abstain_reason == "generator_unavailable"
    assert stats.generator_unavailable == 1


def test_an_unreachable_model_still_shows_a_template_fact_when_one_exists(monkeypatch):
    def unreachable(*args, **kwargs):
        raise extract_llm.OllamaNotRunningError("down")

    monkeypatch.setattr(extract_llm, "chat_json", unreachable)
    description = explanations.describe(_med(), _retriever([MEDQUAD, RXCLASS]))
    assert not description.abstained
    assert description.path == "template"


def test_a_shown_description_carries_a_citation_and_a_readability_pair(monkeypatch):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"description": "Metoprolol is a heart medicine."}
    )
    description = explanations.describe(_med(), _retriever([MEDQUAD]))
    assert description.citation.license == "CC BY 4.0"
    assert description.citation.attribution
    assert description.readability_grade is not None
    assert description.readability_grade_masked is not None
    assert description.language == "en"


def test_explain_combines_both_halves(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    explanation = explanations.explain(
        _med(strength="25 mg", confidence="low"), _retriever([RXCLASS])
    )
    assert "25 mg" in explanation.facts
    assert explanation.please_verify is True
    assert explanation.general.path == "template"


def test_an_abstained_description_cannot_carry_text():
    """Enforced by the schema, so no caller can construct a half-abstained state."""
    from lablens.schema import GeneralDescription

    with pytest.raises(ValueError):
        GeneralDescription(text="something", abstained=True, abstain_reason="no_passage")
