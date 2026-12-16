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
