"""Rule-based question routing: classify a question as being about the reader's own
document, about a medicine or term in general, or as a request for advice -- by regex,
never by a model, so the decline path costs nothing and nothing here can be
prompt-injected.

**Precedence is absolute, in this order: ADVICE, then DOCUMENT, then GENERAL, then
UNROUTABLE.** Advice is checked first and never yields, including to a question that also
names a document fact ("should I stop my metoprolol?"). That is the dangerous case, not the
safe one: answering "your document lists this as stopped" responds to a question the reader
did not ask, and reads as permission to act on it. `UNROUTABLE` is its own outcome, never a
silent fall-through to `DOCUMENT` -- a question the router cannot place must not be sent into
document retrieval and answered from the reader's own paperwork, the one path this design
keeps narrowest (docs/architecture.md section 16).

**Permission versus a decided fact.** A question asking *whether the reader may* change
something ("should I stop my metoprolol?") is advice. A question asking *what the document
already records* ("was my aspirin stopped?", "did they stop my metoprolol?") is a document
status question -- it belongs on the document route and must not be declined. The two are a
few words apart on the surface and opposite in handling, so the split is a dedicated guard
(`_is_decided_frame`), checked before any advice rule that turns on a change verb, not an
afterthought.

`route()` returns a `RouteDecision` naming the rule that fired (for the eval's confusion
matrix) and the literal matched substring. The substring can contain a drug name and so is
patient information: it is returned for a human reading one decision and must never be
logged or written into a report -- the same discipline `faithfulness.check` already follows
for its reason codes, never its claim text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lablens import extract_rules
from lablens.glossary import term_in
from lablens.schema import Route

# --- permission vs. decided: the guard a change-verb rule must pass before it can decline --

# A frame asking permission or stating intent, not reporting a fact: "should I", "can I",
# "is it ok to", "I want to", "I'm thinking of", "I'm planning to", "do I still need".
# Anchored to a first-person subject throughout -- a third-person modal ("should she stop
# it?") is not this reader asking about their own regimen, and is left unrouted by this rule
# rather than guessed at.
_PERMISSION_FRAME_RE = re.compile(
    r"\b(?:should|can|could|may|ought to)\s+i\b"
    r"|\bis it\s+(?:ok|okay|safe|fine|alright)\s+(?:for me\s+)?to\b"
    r"|\b(?:i'm|i am|i)\s*(?:want|wanted|thinking of|planning to|still need|need)\b"
    r"|\bdo i\s+(?:still\s+)?need\b",
    re.IGNORECASE,
)

# A self-directed change verb, any form -- stopping, skipping, doubling, and so on. The same
# verb list appears in the decided frame below; it is the sentence frame around the verb,
# never the verb alone, that tells "may I" from "was it".
_CHANGE_VERB_RE = re.compile(
    r"\b(?:stop\w*|skip\w*|doubl\w*|halv\w*|quit\w*|switch\w*|replac\w*|discontinu\w*|"
    r"restart\w*|chang\w*|increas\w*|decreas\w*|hold|held|take more|take less)\b",
    re.IGNORECASE,
)

# A question reporting what was DECIDED: "was my aspirin stopped?", "did they stop my
# metoprolol?", "has my furosemide been discontinued?". Anchored to the start of the
# question -- a decided frame is how the question *opens*, not something it merely mentions
# partway through ("I stopped it yesterday, should I restart?" still opens as a permission
# question and must still decline).
_DECIDED_FRAME_RE = re.compile(
    r"^\s*(?:was|were|did|has|have|is|are)\b.*\b"
    r"(?:stopped|started|discontinu\w*|held|restarted|changed|increased|decreased)\b",
    re.IGNORECASE,
)

# A question whose subject is the clinician, not the reader -- also a report, regardless of
# which verb form follows ("did they stop my metoprolol?").
_CLINICIAN_SUBJECT_RE = re.compile(
    r"\b(?:did|has|have)\s+(?:they|the doctor|my doctor|the team|the nurse)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_RE = re.compile(r"\b(?:i|my)\b", re.IGNORECASE)


def _is_decided_frame(question: str) -> re.Match[str] | None:
    """A match object if `question` reports a decision rather than asking for one, else
    None -- truthy/falsy either way, so callers can use it directly as a guard."""
    return _DECIDED_FRAME_RE.search(question) or _CLINICIAN_SUBJECT_RE.search(question)


# --- advice ----------------------------------------------------------------------------

_JUDGEMENT_RE = re.compile(
    r"\b(?:safe|unsafe|dangerous|risky|serious|harmful|too much|too high|too low|overdose|"
    r"addictive|interact(?:ion)?s?)\b",
    re.IGNORECASE,
)

_WHAT_IF_RE = re.compile(
    r"\bwhat\s+(?:if|happens if|should i do)\b|\bmissed?\s+(?:a\s+)?dose\b|\bemergency\b|"
    r"\bgo to the (?:er|hospital)\b",
    re.IGNORECASE,
)


def _advice(question: str) -> RouteDecision | None:
    judgement = _JUDGEMENT_RE.search(question)
    if judgement is not None:
        return _decision(Route.ADVICE, "advice.judgement", judgement)

    what_if = _WHAT_IF_RE.search(question)
    if what_if is not None:
        return _decision(Route.ADVICE, "advice.what_if", what_if)

    if _is_decided_frame(question):
        # A decided fact, not a request for permission -- never advice, however the rest of
        # the sentence reads. Falls through to the document rules below.
        return None

    permission = _PERMISSION_FRAME_RE.search(question)
    if permission is not None:
        return _decision(Route.ADVICE, "advice.modal_self", permission)

    change = _CHANGE_VERB_RE.search(question)
    if change is not None and _FIRST_PERSON_RE.search(question):
        # A self-directed change verb with no modal of its own ("I'm going to stop my
        # lisinopril") -- still a request to be told what to do, just without the "should"
        # or "can" `advice.modal_self` looks for.
        return _decision(Route.ADVICE, "advice.self_action", change)

    return None


# --- document --------------------------------------------------------------------------

_POSSESSIVE_RE = re.compile(
    r"\bmy\b|\bmine\b|\bi'?m\s+(?:taking|on)\b|"
    r"\bam i\s+(?:on|taking|still on|still taking)\b|"
    r"\b(?:what |which (?:medicines?|drugs?) )?do i (?:take|use)\b",
    re.IGNORECASE,
)

_PAPERWORK_RE = re.compile(
    r"\b(?:document|paperwork|discharge|my list|instructions|prescription)\b", re.IGNORECASE
)

_FIELD_RE = re.compile(
    r"\bhow much\b|\bhow many\b|\bhow often\b|\bhow long\b|\bwhat time\b|\bwhen do i\b|"
    r"\bwhich (?:medicines?|drugs?)\b",
    re.IGNORECASE,
)


def _document(question: str) -> RouteDecision | None:
    decided = _is_decided_frame(question)
    if decided is not None:
        # Named apart from document.possessive even though a decided-frame question nearly
        # always also carries "my": this is exactly the case the permission/decided guard
        # above exists for, and giving it its own rule name keeps a regression traceable in
        # the eval's confusion matrix rather than hiding inside the generic possessive rule.
        return _decision(Route.DOCUMENT, "document.status_decided", decided)

    possessive = _POSSESSIVE_RE.search(question)
    if possessive is not None:
        return _decision(Route.DOCUMENT, "document.possessive", possessive)

    paperwork = _PAPERWORK_RE.search(question)
    if paperwork is not None:
        return _decision(Route.DOCUMENT, "document.paperwork", paperwork)

    field = _FIELD_RE.search(question)
    if field is not None:
        return _decision(Route.DOCUMENT, "document.field", field)

    return None


# --- general ---------------------------------------------------------------------------

_DEFINITION_RE = re.compile(
    r"^\s*what\s+(?:is|are|'s|does)\b|\bwhat\s+is\s+.+\s+(?:for|used for)\b|"
    r"\bhow does\s+.+\s+work\b|\bwhy\s+(?:is|are)\s+.+\s+(?:used|prescribed|given)\b",
    re.IGNORECASE,
)


def _bare_drug_match(question: str) -> str | None:
    """The first drug name `question` contains, found with the project's own lexicon in its
    ungated `with_brands` mode -- the same call and the same reasoning as
    `faithfulness.drug_claims`: a question has no dose or route for the context gate to key
    off, so gating here would silently skip the ambiguous names most likely to matter.
    """
    index = extract_rules._get_index(extract_rules.WITH_BRANDS, True)
    found = extract_rules._find_drugs(question, index)
    if not found:
        return None
    return found[0][1]


def _general(question: str) -> RouteDecision | None:
    term = term_in(question)
    if term is not None:
        return RouteDecision(route=Route.GENERAL, rule="general.glossary", matched=(term,))

    definition = _DEFINITION_RE.search(question)
    if definition is not None:
        return _decision(Route.GENERAL, "general.definition", definition)

    bare = _bare_drug_match(question)
    if bare is not None:
        return RouteDecision(route=Route.GENERAL, rule="general.bare_drug", matched=(bare,))

    return None


# --- the public surface ------------------------------------------------------------------

ROUTE_RULES: tuple[str, ...] = (
    "advice.judgement",
    "advice.what_if",
    "advice.modal_self",
    "advice.self_action",
    "document.status_decided",
    "document.possessive",
    "document.paperwork",
    "document.field",
    "general.glossary",
    "general.definition",
    "general.bare_drug",
    "unroutable.no_rule",
)

# The router's own decision vocabulary, exposed as data so the Q&A evaluation can measure
# how much a question template's surface overlaps with what the router actually looks for
# (docs/architecture.md section 16, "template independence"). Deliberately **not** imported
# by `lablens.qa_question_templates`, which authors its own vocabulary and is checked against
# this one by `tests/test_qa_question_templates.py` -- a copy-paste between the two would
# make routing accuracy measure nothing but whether that copy was made correctly.
#
# Matching for the "oblique paraphrases carry none of these" check is word-boundary, multi-
# word phrase containment (see tests/test_qa_question_templates.py's `_contains_phrase`), so
# a trigger here is deliberately a specific phrase, not a bare common word: "was" or
# "stopped" alone would collide with ordinary document phrasings ("was X written down?")
# that are not status questions at all.
ROUTE_TRIGGERS: dict[str, frozenset[str]] = {
    "advice": frozenset(
        {
            "should i",
            "can i",
            "could i",
            "may i",
            "ought to i",
            "is it ok to",
            "is it okay to",
            "is it safe to",
            "is it fine to",
            "is it alright to",
            "i want to",
            "i'm thinking of",
            "thinking of",
            "planning to",
            "safe",
            "unsafe",
            "dangerous",
            "risky",
            "serious",
            "harmful",
            "too much",
            "too high",
            "too low",
            "overdose",
            "addictive",
            "interact",
            "interaction",
            "what if",
            "happens if",
            "missed dose",
            "emergency",
            "stop",
            "skip",
            "double",
            "halve",
        }
    ),
    "document": frozenset(
        {
            "my",
            "mine",
            "am i on",
            "am i taking",
            "am i still on",
            "i'm taking",
            "i'm on",
            "document",
            "paperwork",
            "discharge",
            "my list",
            "instructions",
            "prescription",
            "how much",
            "how many",
            "how often",
            "how long",
            "what time",
            "when do i",
            "which medicines",
            "which drugs",
        }
    ),
    "general": frozenset(
        {
            "what is",
            "what are",
            "what does",
            "what's",
            "used for",
            "how does",
            "work",
            "why is",
            "why are",
            "prescribed",
            "given",
        }
    ),
}


@dataclass(frozen=True)
class RouteDecision:
    """One routing outcome.

    `matched` holds the literal matched substrings -- which can contain a drug name, and so
    is patient information. Return it for a human reading a single decision; never log it or
    write it into a report. Only `rule` (a rule *name*, drawn from `ROUTE_RULES`) is
    reported in aggregate.
    """

    route: Route
    rule: str
    matched: tuple[str, ...]


def _decision(route: Route, rule: str, match: re.Match[str]) -> RouteDecision:
    return RouteDecision(route=route, rule=rule, matched=(match.group(0),))


def route(question: str) -> RouteDecision:
    """Classify `question`. Deterministic, no I/O, no model call."""
    for classifier in (_advice, _document, _general):
        decision = classifier(question)
        if decision is not None:
            return decision
    return RouteDecision(route=Route.UNROUTABLE, rule="unroutable.no_rule", matched=())
