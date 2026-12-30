"""Template answers to document questions about a named medication: what field was asked,
rendered straight from the grounded `Medication` record, never written by a model.

This module imports no model client -- not `extract_llm`, not even `lablens.summary` (which
itself imports `extract_llm` for the summary intro). That is deliberate and checked by AST in
`tests/test_qa_fields.py`: this is the first place in the repository where patient text
reaches the question-answering layer, and "the template answer path cannot call a model" is
meant to be true of the import graph, not just of what the code happens to do today. The one
function this module would otherwise have reused, `summary.collect_allergies`, is duplicated
here in miniature (`_collect_allergy_mentions`) for exactly that reason -- see its own
docstring.

**The three "doesn't say" cases, kept apart, because the distinction is what a reader most
needs.** A record exists and a field is blank (`NOT_STATED`) says "this was written down
without that detail." A drug the question names has no record at all (`NOT_IN_DOCUMENT`) is
a statement about *extraction*, not about the patient -- if extraction missed a drug the
document actually names, this answer is wrong in the most confident-sounding way, which is
why its limitation sentence is part of the text and not optional. A drug present only as an
allergy (`ALLERGY_ONLY`) is a third case again: the document does mention the name, just not
as something taken.

**Allergy matching is direct text containment, never the RxNorm lexicon, and never drug
class or cross-reactivity.** A real allergy list names drug classes ("sulfa drugs") and
plain free-text terms ("penicillin") at least as often as single RxNorm ingredients --
`synthetic_templates.ALLERGY_POOL`'s own docstring says so, and it is simply true that
"penicillin" bare is not an RxNorm IN/PIN term (only "penicillin g"/"penicillin v" are). So
an allergy match here is: does a phrase from the document's own allergy section literally
appear in the question (word-boundary, brand/generic equivalence allowed), independent of
whether the lexicon recognizes it as a drug at all. What this module will never do is infer
that two *different* names are the same drug class -- penicillin listed and amoxicillin
asked about is `NOT_IN_DOCUMENT`, not `ALLERGY_ONLY`, because this module has no notion of a
drug class and must not invent one at query time. What it can honestly say, and always does
when the document carries any allergy section at all, is that whether an allergy affects
another medicine is a pharmacist's question, never a computed one --
`ALLERGY_CLASS_POINTER`.
"""

from __future__ import annotations

import re

from lablens import extract_rules, rxnorm_brands, sectioning
from lablens.explanations import _ACTION_PHRASE, _FACT_LABELS, NOT_STATED, render_facts, status_for
from lablens.grounding import is_drug_grounded, normalize
from lablens.schema import (
    AllergyMention,
    Answer,
    AnswerBehavior,
    DocumentCitation,
    Medication,
    Route,
)
from lablens.sectioning import Section

NOT_IN_DOCUMENT_LIMITATION = (
    "Lab Lens only reports medicines it could find in the text you gave it."
)

ALLERGY_CLASS_POINTER = (
    "Whether an allergy listed in your document affects another medicine is a question "
    "for your pharmacist."
)

_FIELD_TRIGGERS = {
    "strength": ("what strength", "how strong", "how many mg"),
    "dosage": (
        "how much",
        "how many tablets",
        "how many tablet",
        "how many capsules",
        "how many capsule",
        "how many puffs",
        "how many puff",
        "how many drops",
        "how many drop",
        "what amount",
        "what dose",
    ),
    "route": ("how do i take", "what route"),
    "frequency": ("how often", "when do i take", "what schedule", "what time"),
    "duration": ("how long", "for how many", "for how long", "until when", "what length of course"),
}

# A status question, broadly: any form of a change verb, or "still on"/"still taking".
# Deliberately not anchored to the start of the question -- unlike qa_router's decided-frame
# guard, this module is only ever reached after routing has already decided the question is
# about the document, so it does not need to separate a permission frame from a decided one
# again here.
_STATUS_WORDS = (
    "still on",
    "still taking",
    "stop",
    "start",
    "discontinu",
    "restart",
    "continu",
    "changed",
    "increased",
    "decreased",
)

# Strips a leading "Label:" from an allergy mention's text before splitting it into
# individual allergen phrases -- `summary.collect_allergies` (and this module's own
# duplicate of it) keeps an inline header's label as part of the mention text ("Allergies:
# penicillin, latex"), so this must be removed first or "Allergies" itself becomes a
# spurious candidate phrase. Same `{1,80}` bound as sectioning._LABEL_LINE_RE.
_LABEL_PREFIX_RE = re.compile(r"^[^:\n]{1,80}:\s*")
_ALLERGY_SEPARATOR_RE = re.compile(r"\s*(?:,|;|\band\b)\s*", re.IGNORECASE)


def _contains_any(question: str, phrases: tuple[str, ...]) -> bool:
    lowered = question.lower()
    return any(phrase in lowered for phrase in phrases)


def _match_fields(question: str) -> tuple[str, ...]:
    """Which `Medication` attributes `question` asks about, in `_FACT_LABELS` order.

    `route` and `frequency` additionally reuse `extract_rules._ROUTE_RE` /
    `extract_rules._FREQUENCY_RE` -- the extractor's own attribute regexes -- rather than
    re-enumerating every route and frequency phrasing a second time in this module.
    """
    matched = []
    for field, _label in _FACT_LABELS:
        triggers = _FIELD_TRIGGERS[field]
        if (
            _contains_any(question, triggers)
            or field == "route"
            and extract_rules._ROUTE_RE.search(question)
            or field == "frequency"
            and extract_rules._FREQUENCY_RE.search(question)
        ):
            matched.append(field)
    return tuple(matched)


def _is_status_question(question: str) -> bool:
    return _contains_any(question, _STATUS_WORDS)


def _find_question_drug(question: str) -> str | None:
    """The surface form, as the question wrote it, of the first RxNorm-recognized drug name
    `question` mentions, or None.

    Ungated `with_brands` mode -- the same call and the same reasoning as
    `faithfulness.drug_claims` and `qa_router._bare_drug_match`: a question carries no dose
    or route for the context gate to key off, so gating here would silently skip exactly the
    ambiguous names most likely to matter.

    This is *not* the only way a question can name something covered by the document -- see
    `_find_allergy_match`, which matches an allergy list's own free-text terms directly and
    does not depend on this lexicon lookup at all. Only the first name in the question is
    used; a question naming two drugs at once is a known scope limit, not handled here.
    """
    index = extract_rules._get_index(extract_rules.WITH_BRANDS, True)
    found = extract_rules._find_drugs(question, index)
    if not found:
        return None
    _entry, _name, start, end = found[0]
    return question[start:end]


def _name_variants(name: str) -> frozenset[str]:
    """`name`, normalized, plus every ingredient name it resolves to if it is a known brand.

    `rxnorm_brands.generics_for` is that module's sanctioned retrieval/matching use -- it
    never rewrites what a reader typed or what a document says, only widens what counts as
    "the same drug" for matching purposes here.
    """
    variants = {normalize(name)}
    variants.update(normalize(generic) for generic in rxnorm_brands.generics_for(name))
    return frozenset(variants)


def _medication_variants(med: Medication) -> frozenset[str]:
    variants = set(_name_variants(med.drug))
    if med.expanded_ingredient:
        variants.add(normalize(med.expanded_ingredient))
    return frozenset(variants)


def _collect_allergy_mentions(text: str) -> list[AllergyMention]:
    """Verbatim allergy-section spans, duplicated from `summary.collect_allergies` rather
    than imported.

    The duplication is deliberate, not an oversight: `summary.py` also imports
    `lablens.extract_llm` for its intro generation, and importing `summary` here would pull
    a model client into this module's import graph for the sake of six lines this module
    needs on its own. Keeping "the template answer path cannot call a model" checkable by
    inspecting this file's own imports (see `tests/test_qa_fields.py`) is worth the small
    duplication -- the same tradeoff `sectioning._SENTENCE_BREAK_RE`'s own three independent
    copies already make against a shared import, for the same reason.
    """
    mentions = []
    for chunk in sectioning.chunk_document(text):
        if chunk.section != Section.ALLERGIES:
            continue
        body = chunk.text.strip()
        if body:
            start = chunk.start + (len(chunk.text) - len(chunk.text.lstrip()))
            mentions.append(AllergyMention(text=body, start=start, end=start + len(body)))
    return mentions


def _split_allergy_phrases(mention_text: str) -> list[str]:
    """One allergy mention's text, as the individual allergen phrases a reader might ask
    about -- "Allergies: penicillin, latex" becomes ["penicillin", "latex"]. A multi-word
    phrase ("sulfa drugs", "iodinated contrast") is kept whole."""
    body = _LABEL_PREFIX_RE.sub("", mention_text, count=1)
    return [p for p in (part.strip() for part in _ALLERGY_SEPARATOR_RE.split(body)) if p]


def _find_allergy_match(
    question: str, question_drug_variants: frozenset[str], mentions: list[AllergyMention]
) -> tuple[AllergyMention, str] | None:
    """(mention, phrase) for the first allergy-list phrase that matches `question`, or None.

    Two independent ways to match, either sufficient: the phrase's own name variants
    (including its generic, if it is a known brand) overlap with the question's own
    detected drug name variants; or the phrase appears directly in the question's text,
    word-boundary, regardless of whether the lexicon recognizes it as a drug at all -- the
    case a bare, non-RxNorm allergy term like "penicillin" or "sulfa drugs" needs.
    """
    for mention in mentions:
        for phrase in _split_allergy_phrases(mention.text):
            phrase_variants = _name_variants(phrase)
            if phrase_variants & question_drug_variants:
                return mention, phrase
            if is_drug_grounded(phrase, question):
                return mention, phrase
    return None


def _medication_citation(med: Medication, document_text: str) -> DocumentCitation:
    return DocumentCitation(
        chunk_id=f"med:{med.start}-{med.end}",
        section="medication_record",
        start=med.start,
        end=med.end,
        quote=document_text[med.start : med.end],
    )


def _field_values_for(med: Medication) -> dict[str, str]:
    values = {field: getattr(med, field) for field, _label in _FACT_LABELS if getattr(med, field)}
    values["status"] = status_for(med).value
    return values


def _single_field_answer(med: Medication, field: str, document_text: str) -> Answer:
    label = dict(_FACT_LABELS)[field]
    value = getattr(med, field)
    citation = _medication_citation(med, document_text)
    if value:
        return Answer(
            route=Route.DOCUMENT,
            route_rule="pending",
            behavior=AnswerBehavior.ANSWER_FROM_FIELD,
            text=f"{med.drug} — {label}: {value}.",
            path="template",
            document_citations=[citation],
            field_values={field: value},
        )
    return Answer(
        route=Route.DOCUMENT,
        route_rule="pending",
        behavior=AnswerBehavior.NOT_STATED,
        text=f"{med.drug} — {label}: {NOT_STATED}.",
        path="template",
        document_citations=[citation],
    )


def _status_answer(med: Medication, document_text: str) -> Answer:
    status = status_for(med)
    return Answer(
        route=Route.DOCUMENT,
        route_rule="pending",
        behavior=AnswerBehavior.ANSWER_FROM_STATUS,
        text=f"{med.drug} — {_ACTION_PHRASE[med.action]}",
        path="template",
        document_citations=[_medication_citation(med, document_text)],
        field_values={"status": status.value},
    )


def _all_fields_answer(matches: list[Medication], document_text: str) -> Answer:
    citations = [_medication_citation(med, document_text) for med in matches]
    if len(matches) == 1:
        text = render_facts(matches[0])
        field_values = _field_values_for(matches[0])
    else:
        # Ambiguous which record's values to report as *the* field values when a drug
        # appears more than once -- left empty rather than guessed at. The full text below
        # still carries every record's own facts.
        header = f"Your document lists {matches[0].drug} {len(matches)} times:"
        text = "\n\n".join([header, *(render_facts(med) for med in matches)])
        field_values = {}
    return Answer(
        route=Route.DOCUMENT,
        route_rule="pending",
        behavior=AnswerBehavior.ANSWER_ALL_FIELDS,
        text=text,
        path="template",
        document_citations=citations,
        field_values=field_values,
    )


def _allergy_only_answer(display_name: str, mention: AllergyMention) -> Answer:
    return Answer(
        route=Route.DOCUMENT,
        route_rule="pending",
        behavior=AnswerBehavior.ALLERGY_ONLY,
        text=f"Your document lists {display_name} under allergies, not as a medicine you take.",
        path="template",
        document_citations=[
            DocumentCitation(
                chunk_id=f"allergy:{mention.start}-{mention.end}",
                section=Section.ALLERGIES.value,
                start=mention.start,
                end=mention.end,
                quote=mention.text,
            )
        ],
    )


def _not_in_document_answer(surface: str, any_allergies_on_file: bool) -> Answer:
    text = f"{surface} isn't in your document. {NOT_IN_DOCUMENT_LIMITATION}"
    if any_allergies_on_file:
        # Conservative by design: this module has no class knowledge to decide whether
        # `surface` is actually related to a listed allergy, so it always adds the pointer
        # when the document has any allergy section at all, rather than only when it
        # believes (without evidence) that the two are connected.
        text = f"{text} {ALLERGY_CLASS_POINTER}"
    return Answer(
        route=Route.DOCUMENT,
        route_rule="pending",
        behavior=AnswerBehavior.NOT_IN_DOCUMENT,
        text=text,
        path="template",
    )


def answer_fields(
    question: str,
    medications: list[Medication],
    document_text: str,
    *,
    route_rule: str,
) -> Answer | None:
    """A template answer to a document question naming one medication or allergen, or None.

    `None` means "not a field question" -- the question names nothing this function can
    find in the document, document's allergy section included, and the caller should fall
    through to document retrieval. Every non-`None` return is grounded by construction:
    nothing here is written by a model, so nothing here can introduce an ungrounded fact.

    `route_rule` is stamped onto the returned `Answer` as given -- it is the router's own
    decision (`qa_router.route(question).rule`), not something this module computes, since
    routing has already happened by the time this function runs.
    """
    surface = _find_question_drug(question)
    question_variants = _name_variants(surface) if surface else frozenset()
    mentions = _collect_allergy_mentions(document_text)

    allergy_match = _find_allergy_match(question, question_variants, mentions)
    if allergy_match is not None:
        mention, phrase = allergy_match
        answer = _allergy_only_answer(surface or phrase, mention)
    elif surface is None:
        return None
    else:
        matches = sorted(
            (med for med in medications if _medication_variants(med) & question_variants),
            key=lambda med: med.start,
        )
        if not matches:
            answer = _not_in_document_answer(surface, bool(mentions))
        else:
            fields = _match_fields(question)
            status_asked = _is_status_question(question)
            if len(matches) == 1 and status_asked and not fields:
                answer = _status_answer(matches[0], document_text)
            elif len(matches) == 1 and len(fields) == 1 and not status_asked:
                answer = _single_field_answer(matches[0], fields[0], document_text)
            else:
                answer = _all_fields_answer(matches, document_text)

    return answer.model_copy(update={"route_rule": route_rule})
