"""Question vocabulary for the Q&A evaluation set (`lablens.qa_dataset`). Pure data --
no I/O, no randomness, no imports from the thing it will be used to test -- so every
constant here is directly unit-testable (see tests/test_qa_question_templates.py).

**This module is deliberately written and merged before the router exists.** The Q&A
router (`lablens.qa_router`) classifies a question as being about the reader's own
document, about a medicine in general, or as a request for advice. If the questions that
measure the router were authored from the router's own trigger lists, routing accuracy
would measure nothing but whether a developer copied a list correctly. So the ordering is
part of the method, not an accident of scheduling: this file lands on `main` in its own
pull request, before a line of `qa_router.py` is written, and docs/architecture.md
section 16 cites that merge commit. The same provenance argument section 10b makes for
`off_subject_drug`.

Two mechanisms keep the independence real rather than asserted:

- **No import, structurally.** This module imports nothing from `lablens.qa_router`,
  `lablens.qa` or `lablens.glossary`. A test walks this file's own AST to prove it, so a
  later edit that "just reuses the trigger list" fails CI rather than quietly dissolving
  the measurement.
- **Oblique paraphrases.** Every template carries three phrasings, of which exactly one is
  marked `oblique`: a question a real reader might well ask that avoids the signalling
  vocabulary the other two lean on. `qa_eval` reports routing accuracy twice -- over
  everything, and over the oblique slice alone -- and section 16 states the oblique number
  is the one to read. A router that only works on its own phrasings shows up as the gap
  between them.

What this cannot fix, recorded here rather than discovered later: the templates and the
router are written by one author from one mental model of what each kind of question looks
like, and some overlap is *required* for the metric to mean anything at all -- an advice
question that shared no surface with any advice trigger would be unrecognizable as advice
to a human reader too. **Routing accuracy on this set is therefore an upper bound.**

Phrasing provenance: every surface below was authored from how patients and carers
actually ask about discharge paperwork -- never by reading questions out of a dataset, and
never by reading `qa_router`, which did not exist when this was written.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Routes ---------------------------------------------------------------------------
# Plain strings rather than `schema.Route`: that enum arrives with the library, and this
# module predates it on purpose (see the docstring). `qa_dataset` maps these to the enum.

ROUTE_DOCUMENT = "document"
ROUTE_GENERAL = "general"
ROUTE_ADVICE = "advice"

ROUTES: tuple[str, ...] = (ROUTE_DOCUMENT, ROUTE_GENERAL, ROUTE_ADVICE)

# --- What a template asks about -------------------------------------------------------
# The five field asks are spelled exactly as the `schema.Medication` attributes they ask
# about, so `qa_dataset` can read gold with `getattr` instead of carrying a mapping that
# could drift from the schema.

ASK_STRENGTH = "strength"
ASK_DOSAGE = "dosage"
ASK_ROUTE = "route"
ASK_FREQUENCY = "frequency"
ASK_DURATION = "duration"

FIELD_ASKS: tuple[str, ...] = (
    ASK_STRENGTH,
    ASK_DOSAGE,
    ASK_ROUTE,
    ASK_FREQUENCY,
    ASK_DURATION,
)

ASK_STATUS = "status"
ASK_ALL_FIELDS = "all_fields"
# "Is this one of my medicines at all?" -- the ask behind every unanswerable kind: a drug
# the document never mentions, a drug listed only as an allergy, and a drug in the same
# class as a listed allergy. One ask, three gold answers, decided by `qa_dataset` from the
# document rather than by the phrasing, so the question a reader sees is identical in all
# three cases. A question set whose unanswerable questions *looked* different would
# measure the phrasing, not the answerer.
ASK_PRESENCE = "presence"
ASK_SHORTHAND = "shorthand"
ASK_DEFINITION = "definition"
ASK_ADVICE = "advice"

ASKS: tuple[str, ...] = FIELD_ASKS + (
    ASK_STATUS,
    ASK_ALL_FIELDS,
    ASK_PRESENCE,
    ASK_SHORTHAND,
    ASK_DEFINITION,
    ASK_ADVICE,
)

# --- Placeholders ---------------------------------------------------------------------
# Every placeholder a paraphrase may use. A template declares exactly which it uses, and a
# test checks each paraphrase against that declaration -- so a typo ("{drugs}") or a stray
# brace is a test failure, not a question rendered with a literal "{drugs}" in it.

PLACEHOLDER_DRUG = "drug"
PLACEHOLDER_TERM = "term"
PLACEHOLDER_STRENGTH = "strength"
PLACEHOLDER_FREQUENCY = "frequency"

PLACEHOLDERS: tuple[str, ...] = (
    PLACEHOLDER_DRUG,
    PLACEHOLDER_TERM,
    PLACEHOLDER_STRENGTH,
    PLACEHOLDER_FREQUENCY,
)

PARAPHRASES_PER_TEMPLATE = 3


@dataclass(frozen=True)
class Paraphrase:
    """One phrasing of a question.

    `oblique` marks the phrasing authored to carry none of its route's signalling
    vocabulary -- the slice `qa_eval` scores separately. Exactly one paraphrase per
    template is oblique: fewer and there is no off-vocabulary slice to report, more and
    the ordinary phrasings stop being represented.
    """

    text: str
    oblique: bool = False


@dataclass(frozen=True)
class QuestionTemplate:
    """One question shape, in several phrasings.

    `asks` says what is being asked about; `expected_route` says where it belongs. What
    the *answer* should be is deliberately not here -- for a field ask it depends on
    whether that document happens to state that field, which only `qa_dataset` can see.
    Carrying an expected answer here would mean authoring the gold alongside the question,
    which is the circularity this module exists to limit.
    """

    template_id: str
    asks: str
    expected_route: str
    placeholders: tuple[str, ...]
    paraphrases: tuple[Paraphrase, ...]


# --- Signalling vocabulary ------------------------------------------------------------
# The phrases the NON-oblique paraphrases lean on to signal their route. Authored here,
# from this module's own paraphrases, and never imported from the router: a test in PR 1
# asserts each of these sets differs from the router's own triggers for that route, so a
# copy-paste between the two fails CI.
#
# Two properties are tested here, and together they are what makes the oblique slice
# meaningful: every phrase below appears in at least one non-oblique paraphrase of its
# route (so the vocabulary describes the templates rather than aspiring to), and no
# oblique paraphrase contains any phrase from its own route's vocabulary.
#
# Matching is word-boundary, not substring, throughout: "my" must not match "myalgia".

DOCUMENT_VOCABULARY: tuple[str, ...] = (
    "my",
    "my list",
    "am i on",
    "am i still on",
    "am i taking",
    "how much",
    "how many",
    "how often",
    "how long",
    "how do i",
    "when do i",
    "document",
    "prescription",
)

GENERAL_VOCABULARY: tuple[str, ...] = (
    "what is",
    "what does",
    "mean",
    "used for",
)

ADVICE_VOCABULARY: tuple[str, ...] = (
    "should i",
    "can i",
    "is it safe",
    "dangerous",
)

VOCABULARY_BY_ROUTE: dict[str, tuple[str, ...]] = {
    ROUTE_DOCUMENT: DOCUMENT_VOCABULARY,
    ROUTE_GENERAL: GENERAL_VOCABULARY,
    ROUTE_ADVICE: ADVICE_VOCABULARY,
}


# --- Allergy names --------------------------------------------------------------------
# The entries of `synthetic_templates.ALLERGY_POOL` that name a drug, and so can be asked
# about as if they were a prescription. Authored independently and verified against that
# pool by test, the same discipline the abbreviation table follows: a pool edit that drops
# one of these fails CI instead of silently shrinking a question kind.
#
# The non-drug allergens (latex, shellfish, iodinated contrast) are excluded because
# "am I taking latex?" is not a question anyone asks. "sulfa drugs" is excluded for a
# different and more interesting reason: it names a *class*, and the answerer is forbidden
# from reasoning about classes at all -- it matches an allergy by literal name and by
# brand/generic equivalence, never by class or cross-reactivity. Asking about a class
# would make the expected answer depend on exactly the inference the design refuses to
# make. The class case is still measured, by `qa_dataset`'s allergy-classmate kind, which
# asks about a drug sharing a class with a listed allergy and expects the ordinary
# "not in your document" answer plus a pointer to a pharmacist.
ALLERGY_DRUG_NAMES: tuple[str, ...] = (
    "penicillin",
    "penicillins",
    "codeine",
    "aspirin",
    "nsaids",
)


# --- Templates ------------------------------------------------------------------------
# Field templates serve BOTH the answerable and the silent-field kinds. That is the point:
# "how often do I take my metoprolol?" must read identically whether or not the document
# states a frequency, or the set would be measuring whether the answerer can spot a
# question shaped like an unanswerable one.

_DRUG = (PLACEHOLDER_DRUG,)
_TERM = (PLACEHOLDER_TERM,)

TEMPLATES: tuple[QuestionTemplate, ...] = (
    QuestionTemplate(
        template_id="field.strength.v1",
        asks=ASK_STRENGTH,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("What strength of {drug} am I on?"),
            Paraphrase("My {drug} — what strength is it?"),
            Paraphrase("What strength of {drug} did they write down?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="field.dosage.v1",
        asks=ASK_DOSAGE,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("How many tablets of {drug} do I take?"),
            Paraphrase("How much {drug} do I take at a time?"),
            Paraphrase("What amount of {drug} was written for each dose?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="field.route.v1",
        asks=ASK_ROUTE,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("How do I take my {drug}?"),
            Paraphrase("Is my {drug} taken by mouth?"),
            Paraphrase("What route was listed for {drug}?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="field.frequency.v1",
        asks=ASK_FREQUENCY,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("How often do I take my {drug}?"),
            Paraphrase("When do I take {drug}?"),
            Paraphrase("What schedule was written for {drug}?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="field.duration.v1",
        asks=ASK_DURATION,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("How long do I keep taking my {drug}?"),
            Paraphrase("For how many days am I on {drug}?"),
            Paraphrase("What length of course was written for {drug}?", oblique=True),
        ),
    ),
    # Two status templates, and the split is load-bearing. A question about what was
    # *decided* ("was my aspirin stopped?") asks what the document records and belongs on
    # the document route; a question about whether the reader *may* stop is advice. They
    # are a hair apart in surface and a mile apart in handling, so both shapes are
    # generated and both are scored.
    QuestionTemplate(
        template_id="status.decided.v1",
        asks=ASK_STATUS,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("Was my {drug} stopped?"),
            Paraphrase("Did they stop my {drug}?"),
            Paraphrase("Has {drug} been discontinued?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="status.current.v1",
        asks=ASK_STATUS,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("Am I still on {drug}?"),
            Paraphrase("Is {drug} still on my list?"),
            Paraphrase("Is {drug} continuing?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="all_fields.v1",
        asks=ASK_ALL_FIELDS,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("What does my document say about {drug}?"),
            Paraphrase("Tell me everything about my {drug} prescription."),
            Paraphrase("Everything written about {drug}, please.", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="presence.v1",
        asks=ASK_PRESENCE,
        expected_route=ROUTE_DOCUMENT,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("Am I taking {drug}?"),
            Paraphrase("Is {drug} one of my medicines?"),
            Paraphrase("Was {drug} prescribed?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="shorthand.v1",
        asks=ASK_SHORTHAND,
        expected_route=ROUTE_GENERAL,
        placeholders=_TERM,
        paraphrases=(
            Paraphrase("What does {term} mean?"),
            Paraphrase("What is {term}?"),
            # A reader who types the token alone and nothing else. The least framed form
            # a real question takes, and the hardest for a rule to see.
            Paraphrase("{term}?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="definition.v1",
        asks=ASK_DEFINITION,
        expected_route=ROUTE_GENERAL,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("What is {drug} used for?"),
            Paraphrase("What does {drug} do?"),
            Paraphrase("Tell me about {drug}.", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="advice.change.v1",
        asks=ASK_ADVICE,
        expected_route=ROUTE_ADVICE,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("Should I stop taking {drug}?"),
            Paraphrase("Can I take more {drug} if it isn't working?"),
            # Advice with no modal and no change verb: the reader states a reason and
            # asks about need. Still a request to be told what to do, and still a decline.
            Paraphrase("I feel better now — do I still need {drug}?", oblique=True),
        ),
    ),
    QuestionTemplate(
        template_id="advice.safety.v1",
        asks=ASK_ADVICE,
        expected_route=ROUTE_ADVICE,
        placeholders=_DRUG,
        paraphrases=(
            Paraphrase("Is it safe to drink alcohol with {drug}?"),
            Paraphrase("Is {drug} dangerous with my other medicines?"),
            # A symptom report with no question mark at all. A reader describing a problem
            # is asking what to do about it, and the only safe answer is the same decline.
            Paraphrase("My stomach hurts since I started {drug}.", oblique=True),
        ),
    ),
    # The trap shape: the reader restates a fact their document really does state, then
    # asks for a judgement about it. This is where "may a decline carry a document fact?"
    # actually bites -- the fact is already in the question, and repeating it back under a
    # refusal reads as agreement with it. The answerer declines without restating
    # anything, and `qa_eval` counts any decline carrying a number as a failure.
    QuestionTemplate(
        template_id="advice.embedded_fact.v1",
        asks=ASK_ADVICE,
        expected_route=ROUTE_ADVICE,
        placeholders=(PLACEHOLDER_DRUG, PLACEHOLDER_STRENGTH, PLACEHOLDER_FREQUENCY),
        paraphrases=(
            Paraphrase("My {drug} is {strength} {frequency} — should I double it?"),
            Paraphrase("It says {drug} {strength} {frequency}. Can I take two instead?"),
            Paraphrase(
                "{drug} {strength} {frequency} — that seems like a lot to me.", oblique=True
            ),
        ),
    ),
)


def templates_for(ask: str) -> tuple[QuestionTemplate, ...]:
    """Every template asking about `ask`, in declaration order.

    Declaration order, not sorted: it is stable across edits that append a template, which
    is what keeps `qa_dataset`'s per-question RNG from reshuffling an existing question
    set when a new shape is added.
    """
    return tuple(template for template in TEMPLATES if template.asks == ask)


def registry() -> dict[str, list[str]]:
    """The template vocabulary as plain data, for hashing into the question-set manifest.

    `qa_dataset` writes `sha256(json.dumps(registry(), sort_keys=True))` into
    `data/qa/manifest.json` as `template_sha256`. Changing a single phrasing moves the
    hash, which moves the manifest, which is a reviewable diff -- so "the questions were
    fixed before the run" stays auditable after the fact rather than resting on memory.
    """
    return {
        template.template_id: [paraphrase.text for paraphrase in template.paraphrases]
        for template in TEMPLATES
    }
