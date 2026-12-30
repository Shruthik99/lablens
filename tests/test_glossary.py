from lablens import extract_rules
from lablens.faithfulness import _SOURCE_EXPANSIONS, drug_claims
from lablens.glossary import ENTRIES, MAX_ENTRIES, PROHIBITED_PATTERN, lookup, term_in

_FREQUENCY_TERMS_MATCHED_BY_THE_EXTRACTOR = ("bid", "tid", "qid", "qhs", "daily", "prn")
_ROUTE_TERMS = tuple(entry.term for entry in ENTRIES if entry.family == "route")


# --- table shape -------------------------------------------------------------------------


def test_the_table_stays_small():
    assert len(ENTRIES) <= MAX_ENTRIES


def test_every_entry_is_notation_only_and_follows_the_fixed_third_person_template():
    for entry in ENTRIES:
        assert entry.plain.startswith(f"{entry.term.upper()} ") or entry.plain.startswith(
            f"{entry.term.upper()} (or"
        )
        assert " is prescription shorthand for " in entry.plain


def test_no_glossary_entry_gives_an_instruction_or_a_judgement():
    for entry in ENTRIES:
        assert not PROHIBITED_PATTERN.search(entry.plain), entry.term


def test_no_glossary_entry_names_a_drug():
    for entry in ENTRIES:
        assert drug_claims(entry.plain) == [], entry.term


def test_every_term_and_alias_is_unique_across_the_table():
    keys = []
    for entry in ENTRIES:
        keys.append(entry.term)
        keys.extend(entry.aliases)
    assert len(keys) == len(set(keys))


# --- reuse rather than re-enumeration ------------------------------------------------------


def test_every_source_expansion_key_has_a_glossary_entry():
    for key in _SOURCE_EXPANSIONS:
        assert lookup(key) is not None, key


def test_known_frequency_terms_are_matched_by_the_extractors_own_frequency_regex():
    for term in _FREQUENCY_TERMS_MATCHED_BY_THE_EXTRACTOR:
        assert extract_rules._FREQUENCY_RE.search(term), term


def test_every_glossary_route_term_is_matched_by_the_extractors_own_route_regex():
    for term in _ROUTE_TERMS:
        assert extract_rules._ROUTE_RE.search(term), term


def test_every_hourly_frequency_resolves_without_a_table_row():
    for hours in (4, 6, 8, 12):
        entry = lookup(f"q{hours}h")
        assert entry is not None
        assert f"every {hours} hours" in entry.plain


def test_an_unknown_hourly_frequency_is_not_matched_as_something_else():
    assert lookup("q99h") is not None  # the branch has no upper bound; still a definition
    assert lookup("q99h").plain == "Q99H is prescription shorthand for every 99 hours."


# --- lookup and term_in --------------------------------------------------------------------


def test_lookup_resolves_an_alias_to_its_canonical_entry():
    entry = lookup("sc")
    assert entry is not None
    assert entry.term == "subq"


def test_lookup_is_case_and_whitespace_insensitive():
    assert lookup("  BID  ") is lookup("bid")


def test_lookup_returns_none_for_an_unknown_term():
    assert lookup("xyz") is None


def test_term_in_fires_on_a_bare_term():
    assert term_in("bid") == "bid"


def test_term_in_fires_on_a_what_does_x_mean_question():
    assert term_in("What does BID mean?") == "bid"


def test_term_in_fires_on_a_what_is_x_question():
    assert term_in("What is PRN?") == "prn"


def test_term_in_does_not_fire_on_a_question_naming_the_readers_own_document():
    assert term_in("What does 1 tab PO BID mean on my list?") is None


def test_term_in_does_not_fire_on_an_ordinary_sentence_containing_a_term():
    assert term_in("I take it daily with breakfast.") is None


def test_term_in_returns_none_for_an_unknown_term():
    assert term_in("What does xyz mean?") is None
