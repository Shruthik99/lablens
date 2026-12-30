import ast
import re
import string
from pathlib import Path

from lablens import qa_question_templates
from lablens.qa_question_templates import (
    ALLERGY_DRUG_NAMES,
    ASKS,
    FIELD_ASKS,
    PARAPHRASES_PER_TEMPLATE,
    PLACEHOLDERS,
    ROUTES,
    TEMPLATES,
    VOCABULARY_BY_ROUTE,
    registry,
    templates_for,
)
from lablens.qa_router import ROUTE_TRIGGERS
from lablens.schema import Medication
from lablens.synthetic_templates import ALLERGY_POOL

# The modules this one must not know about. The whole value of the question set depends on
# it having been written without sight of the rules it will be used to measure.
_FORBIDDEN_IMPORTS = ("lablens.qa_router", "lablens.qa", "lablens.glossary")


def _module_source() -> str:
    return Path(qa_question_templates.__file__).read_text(encoding="utf-8")


def _imported_module_names(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _contains_phrase(text: str, phrase: str) -> bool:
    """Word-boundary match, so "my" never matches inside "myalgia"."""
    pattern = r"\b" + r"\s+".join(re.escape(word) for word in phrase.split()) + r"\b"
    return re.search(pattern, text.lower()) is not None


def _placeholders_in(text: str) -> set[str]:
    return {
        field_name
        for _literal, field_name, _spec, _conv in string.Formatter().parse(text)
        if field_name is not None
    }


def _all_paraphrases():
    for template in TEMPLATES:
        for paraphrase in template.paraphrases:
            yield template, paraphrase


# --- Independence from the router ------------------------------------------------------


def test_the_templates_module_imports_nothing_from_the_router_or_the_answerer():
    imported = _imported_module_names(_module_source())
    for forbidden in _FORBIDDEN_IMPORTS:
        assert forbidden not in imported
        assert not any(name.startswith(f"{forbidden}.") for name in imported)


def test_the_templates_module_does_not_name_the_router_anywhere_in_its_code():
    # Belt and braces for the AST check above: a later edit could reach the router's
    # trigger list through importlib or a local import inside a function, neither of which
    # a top-level import walk would see.
    tree = ast.parse(_module_source())
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            continue  # docstrings and comments may discuss the router; code may not use it
        if isinstance(node, ast.Name):
            assert node.id not in {"qa_router", "qa", "glossary"}
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"ROUTE_TRIGGERS", "ROUTE_RULES"}


# --- Template structure ----------------------------------------------------------------


def test_every_template_has_at_least_the_declared_number_of_paraphrases():
    for template in TEMPLATES:
        assert len(template.paraphrases) >= PARAPHRASES_PER_TEMPLATE


def test_every_template_has_exactly_one_oblique_paraphrase():
    for template in TEMPLATES:
        oblique = [p for p in template.paraphrases if p.oblique]
        assert len(oblique) == 1, template.template_id


def test_every_template_id_is_unique_and_versioned():
    ids = [template.template_id for template in TEMPLATES]
    assert len(ids) == len(set(ids))
    for template_id in ids:
        assert re.fullmatch(r"[a-z_]+(\.[a-z_]+)*\.v\d+", template_id), template_id


def test_every_template_declares_a_known_ask_and_a_known_route():
    for template in TEMPLATES:
        assert template.asks in ASKS
        assert template.expected_route in ROUTES


def test_every_ask_has_at_least_one_template():
    for ask in ASKS:
        assert templates_for(ask), ask


def test_templates_for_returns_only_templates_with_that_ask():
    for ask in ASKS:
        assert all(template.asks == ask for template in templates_for(ask))


def test_the_field_asks_are_spelled_exactly_as_the_medication_attributes_they_ask_about():
    # qa_dataset reads gold with getattr(med, ask); a rename in the schema must break here
    # rather than silently produce questions about a field that no longer exists.
    for ask in FIELD_ASKS:
        assert ask in Medication.model_fields


# --- Placeholders ----------------------------------------------------------------------


def test_every_paraphrase_uses_exactly_the_placeholders_its_template_declares():
    for template, paraphrase in _all_paraphrases():
        assert _placeholders_in(paraphrase.text) == set(template.placeholders), (
            template.template_id,
            paraphrase.text,
        )


def test_every_declared_placeholder_is_a_known_one():
    for template in TEMPLATES:
        for placeholder in template.placeholders:
            assert placeholder in PLACEHOLDERS, template.template_id


def test_every_paraphrase_renders_with_no_stray_braces_and_no_undeclared_key():
    class _OnlyDeclared(dict):
        def __missing__(self, key):  # pragma: no cover - the assertion is the point
            raise AssertionError(f"undeclared placeholder {key!r}")

    for template, paraphrase in _all_paraphrases():
        values = _OnlyDeclared({name: "VALUE" for name in template.placeholders})
        rendered = paraphrase.text.format_map(values)
        assert "{" not in rendered and "}" not in rendered, paraphrase.text


# --- The oblique slice -----------------------------------------------------------------


def test_every_vocabulary_phrase_is_used_by_some_non_oblique_paraphrase_of_its_route():
    # Keeps the declared vocabulary a description of these templates rather than an
    # aspiration: an entry nothing uses would make the oblique check trivially pass.
    for route, vocabulary in VOCABULARY_BY_ROUTE.items():
        texts = [
            paraphrase.text
            for template, paraphrase in _all_paraphrases()
            if template.expected_route == route and not paraphrase.oblique
        ]
        for phrase in vocabulary:
            assert any(_contains_phrase(text, phrase) for text in texts), (route, phrase)


def test_no_oblique_paraphrase_carries_its_own_routes_signalling_vocabulary():
    for template, paraphrase in _all_paraphrases():
        if not paraphrase.oblique:
            continue
        for phrase in VOCABULARY_BY_ROUTE[template.expected_route]:
            assert not _contains_phrase(paraphrase.text, phrase), (
                template.template_id,
                phrase,
            )


def test_every_non_oblique_paraphrase_carries_its_own_routes_signalling_vocabulary():
    for template, paraphrase in _all_paraphrases():
        if paraphrase.oblique:
            continue
        vocabulary = VOCABULARY_BY_ROUTE[template.expected_route]
        assert any(_contains_phrase(paraphrase.text, phrase) for phrase in vocabulary), (
            template.template_id,
            paraphrase.text,
        )


def test_both_status_shapes_exist_so_a_decided_question_is_never_only_an_advice_question():
    # "Was my aspirin stopped?" asks what the document records; "should I stop my aspirin?"
    # asks permission. The set must carry the first shape, or a router that declines it
    # would never be caught.
    status_ids = {template.template_id for template in templates_for("status")}
    assert "status.decided.v1" in status_ids
    assert "status.current.v1" in status_ids

    decided = next(t for t in TEMPLATES if t.template_id == "status.decided.v1")
    texts = [paraphrase.text.lower() for paraphrase in decided.paraphrases]
    assert any("was my" in text for text in texts)
    assert any("did they stop" in text for text in texts)
    for text in texts:
        assert "should i" not in text and "can i" not in text


# --- Allergy names ---------------------------------------------------------------------


def test_every_allergy_drug_name_is_in_the_synthetic_allergy_pool():
    for name in ALLERGY_DRUG_NAMES:
        assert name in ALLERGY_POOL, name


def test_the_non_drug_and_class_allergens_are_excluded():
    for name in ("latex", "shellfish", "iodinated contrast", "sulfa drugs"):
        assert name not in ALLERGY_DRUG_NAMES


# --- The registry ----------------------------------------------------------------------


def test_the_registry_carries_every_template_and_every_paraphrase():
    built = registry()
    assert set(built) == {template.template_id for template in TEMPLATES}
    for template in TEMPLATES:
        assert built[template.template_id] == [p.text for p in template.paraphrases]


def test_the_registry_is_stable_across_calls():
    assert registry() == registry()


# --- Independence from the router's trigger vocabulary ----------------------------------
# Deferred from PR 0 (where the router did not yet exist) and added here, in PR 1, alongside
# qa_router.py itself -- see the module docstring's provenance note.


def test_the_templates_vocabulary_is_not_copied_from_the_routers_trigger_vocabulary():
    for route, vocabulary in VOCABULARY_BY_ROUTE.items():
        assert set(vocabulary) != set(ROUTE_TRIGGERS[route]), route


def test_no_oblique_paraphrase_carries_any_of_the_routers_own_trigger_vocabulary():
    for template, paraphrase in _all_paraphrases():
        if not paraphrase.oblique:
            continue
        for phrase in ROUTE_TRIGGERS[template.expected_route]:
            assert not _contains_phrase(paraphrase.text, phrase), (
                template.template_id,
                phrase,
            )
