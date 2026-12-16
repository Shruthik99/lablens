from lablens.faithfulness import (
    AllowedSource,
    FaithfulnessStats,
    check,
    drug_claims,
    flesch_kincaid_grade,
    mask_drug_names,
    numeric_claims,
    readability,
)

PASSAGE = "Metoprolol is a beta blocker used for high blood pressure. It is taken by mouth."


def _allowed(text=PASSAGE, **kwargs):
    defaults = {
        "drug_names": frozenset({"metoprolol"}),
        "subject_names": frozenset({"metoprolol"}),
        "passage_ids": frozenset({"p1"}),
    }
    defaults.update(kwargs)
    return AllowedSource(text=text, **defaults)


def test_a_faithful_sentence_passes():
    assert check("Metoprolol is a beta blocker.", _allowed(), citation_id="p1").passed


def test_a_fabricated_dose_is_rejected():
    result = check("Metoprolol is usually 25 mg.", _allowed(), citation_id="p1")
    assert not result.passed
    assert "ungrounded_number" in result.reasons


def test_five_mg_is_not_grounded_by_twenty_five_mg_in_the_source():
    """The property `grounding.ground_value` already guarantees for extraction, carried into
    generated text: a dose must match as a whole quantity, not as a substring."""
    result = check("Take 5 mg.", _allowed(text="The usual dose is 25 mg."), citation_id="p1")
    assert not result.passed
    assert "ungrounded_number" in result.reasons


def test_a_bare_number_is_not_grounded_by_a_decimal_that_starts_with_it():
    """This is the case `ground_value`'s `(?!\\d)` guard lets through, which is why
    `is_number_grounded` exists."""
    result = check("Take 5 tablets.", _allowed(text="Take 5.5 tablets."), citation_id="p1")
    assert not result.passed


def test_a_drug_the_source_never_names_is_rejected():
    result = check("Atenolol is a beta blocker.", _allowed(), citation_id="p1")
    assert not result.passed
    assert "off_subject_drug" in result.reasons


def test_a_description_may_not_name_a_second_drug_from_a_shared_passage():
    """A passage mentioning two drugs must not let the card for one describe the other."""
    shared = "Metoprolol and atenolol are both beta blockers."
    result = check("Atenolol is a beta blocker.", _allowed(text=shared), citation_id="p1")
    assert not result.passed
    assert "off_subject_drug" in result.reasons


def test_a_claim_free_sentence_without_a_citation_is_rejected():
    """Text with no numbers and no drug names would otherwise pass vacuously."""
    result = check("This medicine helps your heart.", _allowed(), citation_id=None)
    assert not result.passed
    assert "missing_or_unknown_citation" in result.reasons


def test_an_invented_citation_id_is_rejected():
    result = check("Metoprolol is a beta blocker.", _allowed(), citation_id="not-a-passage")
    assert not result.passed


def test_empty_generation_is_rejected():
    assert not check("   ", _allowed(), citation_id="p1").passed


def test_a_source_abbreviation_grounds_its_plain_english_reading():
    """A fact line saying BID must not reject an intro that says "twice a day"."""
    allowed = AllowedSource(text="metoprolol 25 mg BID", require_citation=False)
    assert check("Take it twice a day.", allowed).passed


def test_counts_handed_to_the_model_are_groundable_for_the_summary_intro():
    allowed = AllowedSource(text="7 medicines in total\n2 new\n1 stopped", require_citation=False)
    assert check("You have 7 medicines listed, 2 of them new.", allowed).passed
    assert not check("You have 9 medicines listed.", allowed).passed


def test_stats_record_every_cause_not_just_the_first():
    stats = FaithfulnessStats()
    check("Atenolol is usually 25 mg.", _allowed(), citation_id=None, stats=stats)
    assert stats.generations_checked == 1
    assert stats.generations_rejected == 1
    assert stats.ungrounded_numbers >= 1
    assert stats.off_subject_drugs == 1
    assert stats.missing_citations == 1


def test_numeric_claims_keep_their_unit_so_a_unit_swap_cannot_pass():
    assert "25 mg" in numeric_claims("Take 25 mg today.")
    allowed = AllowedSource(text="The dose is 25 mcg.", require_citation=False)
    assert not check("The dose is 25 mg.", allowed).passed


def test_a_range_is_one_claim_not_two():
    assert numeric_claims("Doses of 40-60 mg are typical.") == ["40-60 mg"]


def test_a_digit_inside_a_name_is_not_a_claim():
    assert numeric_claims("Vitamin B12 supports nerve health.") == []


def test_ordinary_prose_words_are_never_numeric_claims():
    """No word-numeral detector exists, deliberately: frequency phrases are matched by
    extract_rules._FREQUENCY_RE, so discourse words can never cause a spurious rejection."""
    assert numeric_claims("First, this medicine is one of your heart medicines.") == []


def test_drug_claims_find_lexicon_names_without_a_ner_model():
    found = drug_claims("Metoprolol and latanoprost are different medicines.")
    assert "metoprolol" in found
    assert "latanoprost" in found


def test_masking_drug_names_lowers_the_readability_grade():
    """Drug names are polysyllabic and unrewordable, so they inflate the raw grade for
    reasons unrelated to the prose -- which is why the target applies to the masked score."""
    text = "Hydrochlorothiazide is a medicine that helps your body remove extra salt."
    raw, masked = readability(text)
    assert raw is not None and masked is not None
    assert masked < raw
    assert "hydrochlorothiazide" not in mask_drug_names(text).lower()


def test_flesch_kincaid_returns_none_without_measurable_text():
    assert flesch_kincaid_grade("") is None


def test_a_simple_sentence_scores_below_the_grade_eight_target():
    assert flesch_kincaid_grade("This pill helps your heart. Take it with food.") < 8
