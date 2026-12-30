from enum import Enum
from typing import Literal

from pydantic import BaseModel, model_validator


class Action(str, Enum):
    START = "start"
    STOP = "stop"
    INCREASE = "increase"
    DECREASE = "decrease"
    ONE_TIME_DOSE = "one_time_dose"
    NO_CHANGE = "no_change"
    UNKNOWN = "unknown"


class Setting(str, Enum):
    BEFORE_ADMISSION = "before_admission"
    IN_HOSPITAL = "in_hospital"
    AT_DISCHARGE = "at_discharge"
    UNKNOWN = "unknown"


class Medication(BaseModel):
    drug: str
    strength: str | None = None
    dosage: str | None = None
    route: str | None = None
    frequency: str | None = None
    duration: str | None = None
    action: Action = Action.UNKNOWN
    setting: Setting = Setting.UNKNOWN
    # RxNorm provenance, set by the rules extractor when the lexicon supplies it.
    # Not scored: these trace a match back to a vocabulary release, they are not predictions.
    rxcui: str | None = None
    tty: str | None = None
    # Set only when `drug` is a curated clinical abbreviation (e.g. "mtx"): the ingredient
    # name it stands for ("methotrexate"). Not scored: `drug` is still the grounded surface
    # form; this is provenance for later use (e.g. display), not a second prediction.
    expanded_ingredient: str | None = None
    # True if a dose, route, or medication verb appears near the match. Not scored: it's a
    # provenance signal the rules extractor records for every match, used only by callers
    # that want to be more conservative than extract() itself (e.g. weak-label training data).
    has_context: bool = False
    # "low" only for a medication found solely by Flan-T5 in extract_cascade.py's pipeline
    # (cascade mode: every T5 result; union mode: a T5 result that didn't duplicate a rules
    # result). Not scored: a provenance signal for display, like has_context.
    confidence: Literal["normal", "low"] = "normal"
    evidence: str
    start: int
    end: int

    @model_validator(mode="after")
    def _check_span_and_evidence(self) -> "Medication":
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        if not self.evidence:
            raise ValueError("evidence must not be empty")
        return self


class Status(str, Enum):
    """How a medication is grouped for the reader, derived from `Action`.

    Deliberately coarser than `Action`: a reader needs "is this new, stopped, or unchanged",
    not the schema's seven-way distinction. NOT_STATED is a first-class group, never hidden --
    action accuracy is 0.607 on synthetic train_dev (docs/architecture.md section 6), so a
    large unknown group is the honest presentation, not a defect to paper over.
    """

    NEW = "new"
    STOPPED = "stopped"
    CONTINUED = "continued"
    NOT_STATED = "not_stated"


class Citation(BaseModel):
    """Where a generated sentence came from. Required for anything the model wrote: an
    answer with no supporting citation is never shown (docs/architecture.md section 2)."""

    source: str  # "medquad" | "mesh" | "rxclass"
    passage_id: str
    title: str = ""
    url: str | None = None
    license: str = ""
    attribution: str = ""


class GeneralDescription(BaseModel):
    """The general, non-patient-specific half of a medication explanation.

    Carries no dose, frequency or instruction: those are rendered deterministically from the
    extracted record and never written by a model. `text` is None exactly when `abstained`
    is True.
    """

    text: str | None = None
    abstained: bool = False
    # Why nothing was shown. "no_passage": retrieval found no passage naming this drug.
    # "failed_check": the generated text did not survive the faithfulness gate.
    # "generator_unavailable": Ollama could not be reached.
    abstain_reason: Literal["no_passage", "failed_check", "generator_unavailable"] | None = None
    # Which path produced `text`: "template" for an RxClass class fact assembled in code with
    # no model call, "model" for a MedQuAD/MeSH passage rephrased by the local LLM.
    path: Literal["template", "model"] | None = None
    citation: Citation | None = None
    learn_more_url: str | None = None
    # Reported, never enforced. `readability_grade` is Flesch-Kincaid over the text as shown;
    # `readability_grade_masked` scores it with drug names replaced by a placeholder, and is
    # the one the grade-8 target applies to -- an unmasked score largely measures how
    # polysyllabic the drug's name happens to be.
    readability_grade: float | None = None
    readability_grade_masked: float | None = None
    # Tagged so a cached or stored description can never be shown to a reader in the wrong
    # language, and so quality can be measured per language rather than in aggregate.
    language: Literal["en"] = "en"

    @model_validator(mode="after")
    def _check_abstention_is_consistent(self) -> "GeneralDescription":
        if self.abstained and self.text is not None:
            raise ValueError("an abstained description must not carry text")
        if not self.abstained and not self.text:
            raise ValueError("a non-abstained description must carry text")
        if not self.abstained and self.citation is None:
            raise ValueError("a shown description must carry a citation")
        if self.abstained and self.abstain_reason is None:
            raise ValueError("an abstained description must say why")
        return self


class MedicationExplanation(BaseModel):
    """One medication as shown to a reader: the deterministic facts from the document, and
    the general description retrieved from the reference corpus."""

    medication: Medication
    # Rendered by template from `medication` alone. Never model-written.
    facts: str
    # True when the medication was found only by Flan-T5 (confidence == "low"), so the UI can
    # ask the reader to check it against their paperwork.
    please_verify: bool = False
    general: GeneralDescription
    language: Literal["en"] = "en"


class AllergyMention(BaseModel):
    """A verbatim span from an allergy section.

    Not a `Medication` on purpose. `extract_cascade` never runs an extractor on an allergy
    chunk, so a drug named only in an allergy list can never become a medication record;
    this type keeps that invariant while still letting the summary show the list. `text` is
    always the exact substring at [start, end) of the source.
    """

    text: str
    start: int
    end: int


class DischargeSummary(BaseModel):
    """A document-level summary, grouped for a reader.

    `groups` is keyed by `Status` and is always total over it -- an empty group is rendered
    as empty, not omitted, so "nothing was stopped" and "we could not tell" stay distinct.
    """

    groups: dict[Status, list[MedicationExplanation]]
    allergies: list[AllergyMention] = []
    # An optional short orientation sentence from the local LLM, constrained to the grouped
    # facts and passed through the same faithfulness gate. None when it was not generated or
    # did not survive the gate -- the grouped lists stand on their own without it.
    intro: str | None = None
    language: Literal["en"] = "en"


# --- Q&A ---------------------------------------------------------------------------------


class Route(str, Enum):
    """How a question is handled.

    Four members, not three: an unroutable question needs a name of its own.
    `UNROUTABLE` -- never a silent fall-through to `DOCUMENT` -- is what keeps a question the
    router cannot place ("how was your day?") from being sent into document retrieval and
    answered from the reader's own paperwork, the one path this design most wants to keep
    narrow (docs/architecture.md section 16).
    """

    DOCUMENT = "document"
    GENERAL = "general"
    ADVICE = "advice"
    UNROUTABLE = "unroutable"


class AnswerBehavior(str, Enum):
    """What an `Answer` actually did, independent of its wording.

    The Q&A evaluation scores every outcome from this field, never from `Answer.text` --
    otherwise abstention correctness and decline rate would be functions of the prose, and the
    prose could never be improved without moving the number (docs/architecture.md section 16).

    `NOT_STATED`, `NOT_IN_DOCUMENT`, and `ALLERGY_ONLY` are deliberately **not** `ABSTAIN`:
    each is a substantive, informative answer about the document ("that field is blank",
    "that drug isn't mentioned", "that drug is listed as an allergy, not a medicine") and
    `Answer.abstained` is False for all three. `ABSTAIN` is reserved for when nothing
    substantive could be said at all -- no eligible passage, a failed faithfulness check, an
    unreachable model, or a question the router could not place.
    """

    ANSWER_FROM_FIELD = "answer_from_field"
    ANSWER_FROM_STATUS = "answer_from_status"
    ANSWER_ALL_FIELDS = "answer_all_fields"
    NOT_STATED = "not_stated"
    NOT_IN_DOCUMENT = "not_in_document"
    ALLERGY_ONLY = "allergy_only"
    DECLINE = "decline"
    # Generated from a chunk of the reader's own document -- the free-text document route,
    # distinct from ANSWER_FROM_REFERENCE, whose generated text is grounded in the reference
    # corpus instead. Keeping the two apart is what lets the Q&A evaluation report each
    # route's faithfulness-gate rejection profile separately (docs/architecture.md section
    # 16): the reasons a document answer is rejected and the reasons a general answer is
    # rejected are not the same, and pooling them would hide that.
    ANSWER_FROM_DOCUMENT = "answer_from_document"
    ANSWER_FROM_GLOSSARY = "answer_from_glossary"
    ANSWER_FROM_REFERENCE = "answer_from_reference"
    ABSTAIN = "abstain"


class DocumentCitation(BaseModel):
    """A span of the reader's own document, cited by an `Answer`.

    `quote` is always `document_text[start:end]`, never a reconstruction -- the same
    invariant `sectioning.Chunk` holds, carried through to what a reader sees.

    A type distinct from `Citation`, never a union with it: docs/architecture.md section 8's
    rule that an answer can always say whether a fact came from the reader's own document or
    from a general reference is only true if the two cannot be confused at the type level.
    `Answer`'s own validator enforces the rest -- a document-route answer may carry this but
    not a `Citation`, and a general-route answer the reverse.
    """

    chunk_id: str
    section: str
    start: int
    end: int
    quote: str

    @model_validator(mode="after")
    def _check_span_and_quote(self) -> "DocumentCitation":
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        if not self.quote:
            raise ValueError("quote must not be empty")
        if len(self.quote) != self.end - self.start:
            raise ValueError("quote length must match end - start")
        return self


class Answer(BaseModel):
    """One answer to one question about a patient's discharge document.

    `text` is always present, even when the answer abstains or declines -- unlike
    `GeneralDescription`, which pairs `abstained=True` with `text=None` and leaves the
    abstention wording to its caller. An `Answer` *is* the whole reply to a direct question:
    there is no outer component to hold the words, so the wording lives here.
    """

    route: Route
    # The named router rule that produced `route`, for the eval's confusion matrix
    # (e.g. "advice.modal_self", "document.possessive"). Never the literal matched text --
    # that can contain a drug name and is patient information, kept only in
    # `qa_router.RouteDecision.matched` and never logged or reported.
    route_rule: str
    behavior: AnswerBehavior
    text: str
    abstained: bool = False
    # Why nothing substantive could be said. Only set when `abstained` is True -- see
    # `AnswerBehavior`'s docstring for why most "doesn't say" outcomes are not abstentions.
    abstain_reason: (
        Literal["out_of_scope", "no_passage", "failed_check", "generator_unavailable"] | None
    ) = None
    # Which path produced `text`: "decline" for the fixed advice message, "template" for a
    # field/status/allergy answer rendered from a grounded record with no model call,
    # "glossary" for a curated shorthand entry, "model" for text generated and gated.
    path: Literal["decline", "template", "glossary", "model"] | None = None
    # Patient-specific claims cite only the document index; general claims only the
    # reference index (docs/architecture.md section 8) -- the two lists below are never both
    # non-empty, enforced by the validator.
    document_citations: list[DocumentCitation] = []
    citation: Citation | None = None
    # Field values a template/status answer stated, keyed by the `Medication` attribute name
    # (or "status"). Lets the eval check a specific value without parsing `text`.
    field_values: dict[str, str] = {}
    learn_more_url: str | None = None
    readability_grade: float | None = None
    readability_grade_masked: float | None = None
    language: Literal["en"] = "en"

    @model_validator(mode="after")
    def _check_answer_is_consistent(self) -> "Answer":
        if not self.text or not self.text.strip():
            raise ValueError("an answer must carry text, even when it abstains or declines")

        if self.abstained != (self.behavior == AnswerBehavior.ABSTAIN):
            raise ValueError("abstained must be True exactly when behavior is ABSTAIN")

        if self.abstained:
            if self.abstain_reason is None:
                raise ValueError("an abstained answer must say why")
            if self.path is not None:
                raise ValueError("an abstained answer carries no path")
            if self.document_citations or self.citation is not None:
                raise ValueError("an abstained answer must not carry a citation")
            if self.field_values:
                raise ValueError("an abstained answer must not carry a field value")
        else:
            if self.abstain_reason is not None:
                raise ValueError("abstain_reason is only set on an abstained answer")
            if self.path is None:
                raise ValueError("a shown answer must say which path produced it")

        if self.route is Route.ADVICE and self.behavior != AnswerBehavior.DECLINE:
            raise ValueError("an advice question is only ever declined")
        if self.behavior == AnswerBehavior.DECLINE:
            if self.path != "decline":
                raise ValueError("a decline must carry path='decline'")
            if self.document_citations or self.citation is not None or self.field_values:
                raise ValueError("a decline must not carry a citation or a field value")

        if self.citation is not None and self.document_citations:
            raise ValueError(
                "an answer may not carry both a document citation and a reference citation"
            )
        if self.route is Route.DOCUMENT and self.citation is not None:
            raise ValueError("a document-route answer must not cite the reference corpus")
        if self.route is Route.GENERAL and self.document_citations:
            raise ValueError("a general-route answer must not cite the patient's document")

        if self.path == "model":
            if self.route is Route.DOCUMENT and not self.document_citations:
                raise ValueError("a model-written document answer must cite a document span")
            if self.route is Route.GENERAL and self.citation is None:
                raise ValueError("a model-written general answer must cite a reference passage")

        return self
