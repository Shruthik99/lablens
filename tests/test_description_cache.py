from lablens.description_cache import cache_key

_BASE = {
    "drug": "metoprolol",
    "citation_id": "mq:1#0",
    "passage_text": "Metoprolol is a beta blocker.",
    "model": "qwen2.5:7b-instruct-q4_K_M",
    "prompt_version": "explain-v1",
    "num_predict": 120,
}


def test_identical_inputs_produce_the_same_key():
    assert cache_key(**_BASE) == cache_key(**_BASE)


def test_key_is_insensitive_to_drug_name_case_and_surrounding_whitespace():
    """Normalized the same way faithfulness.py already normalizes for matching -- a trivial
    surface variation should not force a regeneration of the same description."""
    assert cache_key(**_BASE) == cache_key(**{**_BASE, "drug": "  Metoprolol  "})


def test_key_changes_with_drug():
    assert cache_key(**_BASE) != cache_key(**{**_BASE, "drug": "lisinopril"})


def test_key_changes_with_citation_id():
    assert cache_key(**_BASE) != cache_key(**{**_BASE, "citation_id": "mesh:1#0"})


def test_key_changes_with_passage_content():
    """Guards against a stale hit after a reference-corpus rebuild changes a passage's text
    even though its id was reused."""
    assert cache_key(**_BASE) != cache_key(**{**_BASE, "passage_text": "A different passage."})


def test_key_changes_with_model():
    assert cache_key(**_BASE) != cache_key(**{**_BASE, "model": "qwen3:4b"})


def test_key_changes_with_prompt_version():
    assert cache_key(**_BASE) != cache_key(**{**_BASE, "prompt_version": "explain-v2"})


def test_key_changes_with_num_predict():
    """Folds every generation-affecting knob into the key itself (docs/architecture.md
    section 9's chunk-cache convention), rather than relying on a human to bump a stored
    version whenever a constant like this one changes."""
    assert cache_key(**_BASE) != cache_key(**{**_BASE, "num_predict": 60})
