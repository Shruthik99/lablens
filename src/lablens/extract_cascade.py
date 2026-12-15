"""Phase 4 chunked extraction pipeline: chunk a document via sectioning.chunk_document,
run extract_rules on every non-allergy chunk, and fill rules' gaps with extract_t5.

Two modes:
- "cascade" (default): T5 runs only on a chunk where rules found zero medications AND a
  chunk-level gate (dose, route, frequency, or a prescribing verb present in the chunk text)
  passes. Every accepted T5 result is marked confidence="low" -- it's the only source for
  that medication.
- "union": T5 runs on every chunk regardless of what rules found. Rules' version wins on any
  drug both extractors report for the same chunk (dropped as a T5 duplicate); only T5
  entries that don't duplicate a rules entry survive, and those are marked confidence="low"
  the same way cascade's gap-fill results are -- "low confidence" means the same thing in
  both modes: T5 is the only source for this medication.

Known limitation: neither mode re-checks a chunk where rules already found one medication
for a *second* one rules missed in that same chunk -- T5 only ever runs where rules found
nothing at all. Recorded in docs/architecture.md's Limitations section, not fixed here.

Chunk.section also maps to Medication.action/.setting: START/STOP/CONTINUE set action;
START/STOP/CONTINUE/DISCHARGE_MEDICATIONS/HOME_MEDICATIONS set setting (see
_ACTION_BY_SECTION/_SETTING_BY_SECTION below for the exact table and rationale). A chunk
whose section is ALLERGIES is skipped entirely -- no extractor ever sees it, so a drug
named only in an allergy list can never be reported as a medication.
"""

import logging
from typing import Literal

from lablens import extract_rules, extract_t5, sectioning
from lablens.extract_rules import _FREQUENCY_RE, _GATE_DOSE_RE, _MED_VERB_RE, _ROUTE_RE
from lablens.grounding import GroundingStats
from lablens.schema import Action, Medication, Setting
from lablens.sectioning import Chunk, Section

logger = logging.getLogger(__name__)

Mode = Literal["cascade", "union"]

# Continue -> no_change is lossy: there is no Action.CONTINUE. NO_CHANGE is the closest
# existing value ("continue the same regimen" reads as "no change"), and matches how
# synthetic_data.py already uses NO_CHANGE for continuation phrasing in its own gold data.
_ACTION_BY_SECTION: dict[Section, Action] = {
    Section.START: Action.START,
    Section.STOP: Action.STOP,
    Section.CONTINUE: Action.NO_CHANGE,
}
# START/STOP/CONTINUE/DISCHARGE_MEDICATIONS all set setting=AT_DISCHARGE: a header-driven
# claim, not a default -- every one of these is itself a discharge-instructions header, so
# the header is direct evidence the medication is part of this discharge's instructions.
# Deliberately NOT a fallback rule ("anything not home/allergies is at_discharge"): a real
# document can mention an inpatient-only medication with no discharge-instructions header at
# all, and guessing AT_DISCHARGE there would be wrong, not just unproven -- UNKNOWN is the
# honest answer absent a header. PLAN/OTHER therefore stay UNKNOWN, same as action.
#
# Known gaps, not fixed here (see docs/architecture.md Limitations): a dose-reduction
# ("decrease") step has no corresponding section at all -- Action.DECREASE exists in the
# schema but nothing here can reach it, since a taper is a dosing sequence within one block,
# not a separate header per step. And a stop/continue stated inline in running prose (no
# header of its own) keeps whatever section was already active, so it is never picked up by
# this table either -- sectioning.chunk_document's STOP/CONTINUE/START detection is
# header-only by design (see its own docstring), not a sentence-level scan.
_SETTING_BY_SECTION: dict[Section, Setting] = {
    Section.HOME_MEDICATIONS: Setting.BEFORE_ADMISSION,
    Section.DISCHARGE_MEDICATIONS: Setting.AT_DISCHARGE,
    Section.START: Setting.AT_DISCHARGE,
    Section.STOP: Setting.AT_DISCHARGE,
    Section.CONTINUE: Setting.AT_DISCHARGE,
}


def _chunk_has_context(chunk: Chunk) -> bool:
    """Plain regex search across the whole chunk text, reusing extract_rules' four context
    regexes directly (no new heuristic). extract_rules._has_clinical_context is anchored to
    one candidate-drug token position, which doesn't exist on a chunk where rules found
    nothing -- so the chunk-level gate is this whole-chunk search, not an approximation of
    that function."""
    text = chunk.text
    return bool(
        _GATE_DOSE_RE.search(text)
        or _ROUTE_RE.search(text)
        or _FREQUENCY_RE.search(text)
        or _MED_VERB_RE.search(text)
    )


def _shift(med: Medication, chunk: Chunk) -> Medication:
    """Chunk-relative offsets -> document-relative offsets. model_copy(update=...) does not
    re-run pydantic v2 validators (only direct construction does), so this is safe even
    though start/end change: the span was already validated once inside the sub-extractor,
    and adding the same constant to both start and end preserves end > start. evidence is
    left untouched -- it's already the exact substring at the chunk-relative offsets, and
    since chunk.text is itself original_text[chunk.start:chunk.end], that same string is
    also the exact substring at the shifted, document-relative offsets."""
    return med.model_copy(update={"start": med.start + chunk.start, "end": med.end + chunk.start})


def _apply_status(med: Medication, chunk: Chunk) -> Medication:
    updates = {}
    if chunk.section in _ACTION_BY_SECTION:
        updates["action"] = _ACTION_BY_SECTION[chunk.section]
    if chunk.section in _SETTING_BY_SECTION:
        updates["setting"] = _SETTING_BY_SECTION[chunk.section]
    return med.model_copy(update=updates) if updates else med


def _mark_low_confidence(med: Medication) -> Medication:
    return med.model_copy(update={"confidence": "low"})


def _dedupe_union(rules_meds: list[Medication], t5_meds: list[Medication]) -> list[Medication]:
    """Rules' version wins: drop any T5 entry whose drug name (casefolded) matches a rules
    entry from the same chunk -- both extractors saw the same chunk text, so a literal
    duplicate means the same mention, not two different drugs. T5 never sets rxcui (rxcui is
    set only by the rules extractor, when the lexicon supplies it), so a casefolded
    drug-string match is the only identity signal available here. This is intra-chunk,
    same-text dedup -- not the cross-vocabulary identity ade_eval.drugs_match needs for gold
    comparison, and reusing that function would create a circular import
    (ade_eval -> extract_cascade -> ade_eval), so a small local check is correct here."""
    rules_names = {m.drug.casefold() for m in rules_meds}
    return [m for m in t5_meds if m.drug.casefold() not in rules_names]


def _extract_chunk(
    chunk: Chunk,
    mode: Mode,
    model_dir: str,
    rules_mode: str,
    include_abbreviations: bool,
    stats: GroundingStats | None,
) -> list[Medication]:
    if chunk.section == Section.ALLERGIES:
        return []  # never run any extractor on an allergy chunk

    rules_meds = extract_rules.extract(
        chunk.text, mode=rules_mode, include_abbreviations=include_abbreviations
    )

    t5_meds: list[Medication] = []
    if mode == "union":
        t5_meds = extract_t5.extract(chunk.text, model_dir=model_dir, stats=stats)
        t5_meds = _dedupe_union(rules_meds, t5_meds)
        t5_meds = [_mark_low_confidence(m) for m in t5_meds]
    elif not rules_meds and _chunk_has_context(chunk):
        t5_meds = extract_t5.extract(chunk.text, model_dir=model_dir, stats=stats)
        t5_meds = [_mark_low_confidence(m) for m in t5_meds]

    combined = [_shift(m, chunk) for m in rules_meds] + [_shift(m, chunk) for m in t5_meds]
    return [_apply_status(m, chunk) for m in combined]


def extract(
    text: str,
    *,
    mode: Mode = "cascade",
    model_dir: str = extract_t5.DEFAULT_MODEL_DIR,
    rules_mode: str = extract_rules.DEFAULT_LEXICON_MODE,
    include_abbreviations: bool = True,
    stats: GroundingStats | None = None,
) -> list[Medication]:
    """Extract medications from a whole document, chunking first and recombining chunk
    results into document-relative Medication records. See the module docstring for the
    cascade/union distinction."""
    chunks = sectioning.chunk_document(text)
    medications: list[Medication] = []
    for chunk in chunks:
        medications.extend(
            _extract_chunk(chunk, mode, model_dir, rules_mode, include_abbreviations, stats)
        )
    return medications
