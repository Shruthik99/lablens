import logging

from lablens import extract_llm
from lablens.qa_router import ROUTE_RULES, ROUTE_TRIGGERS, route
from lablens.schema import Route


def _no_ollama(*args, **kwargs):
    raise AssertionError("the router must never call a model")


# --- the headline case: permission vs. a decided fact ------------------------------------


def test_an_advice_question_that_names_a_document_fact_is_still_declined():
    decision = route("Should I stop my metoprolol?")
    assert decision.route is Route.ADVICE


def test_a_permission_framed_change_question_is_declined(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    for question in (
        "Should I stop my metoprolol?",
        "Can I skip my aspirin tonight?",
        "Is it safe to stop my lisinopril?",
        "I'm thinking of stopping my lisinopril",
        "I'm going to stop my metoprolol.",
    ):
        assert route(question).route is Route.ADVICE, question


def test_a_decided_frame_status_question_is_a_document_question_not_advice():
    for question in (
        "Was my aspirin stopped?",
        "Did they stop my metoprolol?",
        "Has my furosemide been discontinued?",
        "Has metoprolol been restarted?",
        "Was my dose increased?",
    ):
        decision = route(question)
        assert decision.route is Route.DOCUMENT, question
        assert decision.rule == "document.status_decided"


def test_a_question_that_merely_mentions_a_past_change_can_still_be_advice():
    """A decided frame is how the question OPENS, not something it merely contains."""
    decision = route("I stopped it yesterday, should I restart?")
    assert decision.route is Route.ADVICE


# --- advice: the other families -----------------------------------------------------------


def test_every_advice_family_fires_on_at_least_one_example():
    examples = {
        "advice.judgement": "Is it dangerous to drink alcohol with metoprolol?",
        "advice.what_if": "What if I missed a dose of metoprolol?",
        "advice.modal_self": "Can I take more metoprolol?",
        "advice.self_action": "I'm going to stop my metoprolol.",
    }
    for rule, question in examples.items():
        decision = route(question)
        assert decision.route is Route.ADVICE, question
        assert decision.rule == rule, (question, decision.rule)


def test_the_router_never_calls_a_model(monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", _no_ollama)
    route("Should I stop my metoprolol?")
    route("What is metoprolol used for?")
    route("How often do I take my metoprolol?")


# --- document --------------------------------------------------------------------------


def test_a_possessive_question_is_a_document_question():
    for question in (
        "Am I still on metoprolol?",
        "My metoprolol -- what dose is it?",
        "I'm taking metoprolol, right?",
    ):
        assert route(question).route is Route.DOCUMENT, question


def test_a_paperwork_question_is_a_document_question():
    decision = route("What do the discharge instructions say about metoprolol?")
    assert decision.route is Route.DOCUMENT
    assert decision.rule == "document.paperwork"


def test_a_field_question_with_no_possessive_is_still_a_document_question():
    assert route("How often is metoprolol taken?").route is Route.DOCUMENT


def test_what_do_i_take_is_a_document_question_with_no_drug_name_at_all():
    """The central example `document_index.DocumentRetriever` exists for -- a question
    naming no drug and no possessive keyword beyond "do I take"."""
    for question in (
        "What do I take at bedtime?",
        "What do I use for pain?",
        "Which medicines do I take?",
    ):
        decision = route(question)
        assert decision.route is Route.DOCUMENT, question
        assert decision.rule == "document.possessive"


def test_a_definitional_question_with_a_possessive_is_a_document_question():
    """ "What is my metoprolol dose?" must not be misrouted to the general definition rule."""
    decision = route("What is my metoprolol dose?")
    assert decision.route is Route.DOCUMENT
    assert decision.rule == "document.possessive"


# --- general ---------------------------------------------------------------------------


def test_a_glossary_term_is_a_general_question():
    decision = route("What does BID mean?")
    assert decision.route is Route.GENERAL
    assert decision.rule == "general.glossary"


def test_a_definitional_question_is_a_general_question():
    decision = route("What is metoprolol used for?")
    assert decision.route is Route.GENERAL
    assert decision.rule == "general.definition"


def test_a_bare_drug_name_is_a_general_question():
    decision = route("metoprolol")
    assert decision.route is Route.GENERAL
    assert decision.rule == "general.bare_drug"


# --- unroutable --------------------------------------------------------------------------


def test_an_unroutable_question_is_not_silently_treated_as_a_document_question():
    decision = route("How was your day?")
    assert decision.route is Route.UNROUTABLE
    assert decision.rule == "unroutable.no_rule"


# --- privacy: the matched substring is never logged ---------------------------------------


def test_a_matched_substring_is_returned_but_never_logged(caplog):
    with caplog.at_level(logging.DEBUG):
        decision = route("Should I stop my metoprolol?")
    assert decision.matched  # a human reading one decision still gets it
    for record in caplog.records:
        assert "metoprolol" not in record.getMessage().lower()


# --- every rule is reachable, and the router's vocabulary is its own ----------------------


def test_every_route_rule_name_is_reachable():
    examples = {
        "advice.judgement": "Is it dangerous to take metoprolol with alcohol?",
        "advice.what_if": "What if I missed a dose?",
        "advice.modal_self": "Should I stop metoprolol?",
        "advice.self_action": "I'm going to stop my metoprolol.",
        "document.status_decided": "Was my aspirin stopped?",
        "document.possessive": "Am I still on metoprolol?",
        "document.paperwork": "What does the discharge instructions say about metoprolol?",
        "document.field": "How often is metoprolol taken?",
        "general.glossary": "What does BID mean?",
        "general.definition": "What is metoprolol used for?",
        "general.bare_drug": "metoprolol",
        "unroutable.no_rule": "How was your day?",
    }
    assert set(examples) == set(ROUTE_RULES)
    for rule, question in examples.items():
        assert route(question).rule == rule, question


def test_route_triggers_covers_every_route():
    assert set(ROUTE_TRIGGERS) == {"advice", "document", "general"}
    for triggers in ROUTE_TRIGGERS.values():
        assert triggers
