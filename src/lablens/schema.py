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
