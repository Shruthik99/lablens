"""Seeded, template-based synthetic discharge-document generator.

Fills four gaps no other Lab Lens corpus covers: discharge-style document layout
(numbered medication lists, CONTINUE/STOP sections, tables, SOAP notes), notation
breadth extract_rules.py cannot parse (percent strengths, ophthalmic/otic routes,
drop/puff dosages, tapers), negatives (allergies, discussed-but-not-prescribed drugs),
and exact character-offset gold labels. See docs/data_card.md "Synthetic Discharge
Documents" for the data-card entry and src/lablens/synthetic_templates.py for the drug
pool and notation vocabulary this module renders from.

This is a gap-filling synthetic set, never a replacement for real data: per CLAUDE.md
it is never used in the frozen ADE/glaucoma evaluations, and no extractor is retrained
on it.

Offsets diverge from extract_rules.py's Medication convention, deliberately.
extract_rules.py sets Medication.start/end to the containing LINE's span
(evidence == text[start:end], see tests/test_extract_rules.py). Here,
SyntheticMedication.start/end is the DRUG MENTION's own span; the line is still
recoverable via the separate `line_span` field (evidence == text[line_span[0]:
line_span[1]]). Both invariants are asserted in tests/test_synthetic_data.py.

Construction order guarantees offsets: every renderer below appends one text fragment
at a time via a `_Builder`, which hands back that fragment's own span as it's written.
Offsets are never recovered by searching the finished string -- a locate-style
post-hoc search could silently mis-anchor a repeated drug name.

Determinism: every document gets its own `random.Random(f"{seed}:{family}:{index}")`
instance, independent of every other document's. Raising --n-train-documents/
--n-test-documents therefore only appends new documents; every previously generated
document stays byte-identical (tests/test_synthetic_data.py).

Privacy: this module never reads, downloads, or sends real document text anywhere --
every document is built entirely from the committed vocabulary in
synthetic_templates.py. Logging emits counts only, never generated text. The one
exception is --pool-overlap mode, which reads already-ingested data/ade and
data/glaucoma sentence files to count (never print or write) how many pool drug names
they share with the synthetic pool; see count_pool_overlap and the module docstring in
synthetic_templates.py.

Runnable as:
    python -m lablens.synthetic_data [--out data/synthetic] [--seed 42]
        [--n-train-documents 200] [--n-test-documents 120]
        [--invariance-base-documents 20]
        [--invariance-ages 34 67 81] [--invariance-sexes female male]
        [--params-path params.yaml]
        [--quality-report reports/synthetic_quality_report.json]
    python -m lablens.synthetic_data --pool-overlap reports/synthetic/pool_overlap.json
        [--ade-sentences data/ade/sentences.jsonl]
        [--glaucoma-sentences data/glaucoma/sentences_original.jsonl]

--invariance-ages/--invariance-sexes default to synthetic.invariance.ages/.sexes in
--params-path (see load_invariance_demographics) when omitted, falling back to a
built-in default only if that file doesn't exist -- this is how the DVC stage picks up
these two list-valued params without DVC's `${...}` list interpolation, which renders
as an unquoted "[34, 67, 81]" that an int-typed CLI flag can't parse (see dvc.yaml).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lablens.schema import Action, Medication, Setting
from lablens.synthetic_templates import (
    ALL_DRUGS,
    ALLERGY_POOL,
    BRAND_POOL,
    CATEGORY_PROFILES,
    GENERIC_POOL,
    TAPER_SCHEDULES,
    TAPER_STEP_DURATIONS,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    PoolDrug,
    all_frequencies,
    is_prn_capable,
)

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42
DEFAULT_N_TRAIN_DOCUMENTS = 200
DEFAULT_N_TEST_DOCUMENTS = 120
DEFAULT_INVARIANCE_BASE_DOCUMENTS = 20
DEFAULT_INVARIANCE_AGES = (34, 67, 81)
DEFAULT_INVARIANCE_SEXES = ("female", "male")


class SyntheticMedication(Medication):
    """Medication + exact per-mention offsets, for the synthetic gold set only.

    `generic` is set only for a brand-name mention (surface `drug` as written, `generic`
    the ingredient it maps to); a plain generic mention leaves it None -- there is
    nothing to disambiguate. `spans` gives every populated field's own character span
    (always including "drug"); `line_span` is the containing line's span, which is what
    extract_rules.py's Medication.start/end would have held (see module docstring).
    """

    generic: str | None = None
    spans: dict[str, tuple[int, int]]
    line_span: tuple[int, int]


@dataclass
class _MedSpec:
    """Raw per-mention data collected while a document's text is still being built.
    Converted to a SyntheticMedication only once the full document text is final (see
    _finalize_medications) -- a mention's own line isn't known until whatever follows
    it on that line has also been written."""

    drug_surface: str
    drug_span: tuple[int, int]
    generic: str | None = None
    strength: str | None = None
    strength_span: tuple[int, int] | None = None
    dosage: str | None = None
    dosage_span: tuple[int, int] | None = None
    route: str | None = None
    route_span: tuple[int, int] | None = None
    frequency: str | None = None
    frequency_span: tuple[int, int] | None = None
    duration: str | None = None
    duration_span: tuple[int, int] | None = None
    action: Action = Action.UNKNOWN
    setting: Setting = Setting.UNKNOWN


class _Builder:
    """Accumulates document text one fragment at a time, handing back each fragment's
    own span as it is appended. See module docstring: this is what guarantees exact
    offsets without ever searching the finished text."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0

    def add(self, fragment: str) -> tuple[int, int]:
        start = self._length
        self._parts.append(fragment)
        self._length += len(fragment)
        return start, self._length

    @property
    def text(self) -> str:
        return "".join(self._parts)


def _cap(surface: str) -> str:
    return surface[:1].upper() + surface[1:] if surface else surface


def _line_span(text: str, pos: int) -> tuple[int, int]:
    """Start/end of the line containing character index `pos`, LF-delimited (every
    renderer below writes "\\n" only, never "\\r\\n")."""
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    if end == -1:
        end = len(text)
    return start, end


def _surface(drug: PoolDrug) -> tuple[str, str | None]:
    """Return (surface_form, generic_field). A brand entry renders its brand name and
    carries its generic for the non-scored `generic` field; a generic-only entry
    renders its own name and carries no `generic` (nothing to disambiguate)."""
    if drug.brand:
        return drug.brand, drug.generic
    return drug.generic, None


def _pick_drug(
    rng: random.Random,
    pool: tuple[PoolDrug, ...] | list[PoolDrug],
    *,
    category: str | None = None,
    taperable: bool | None = None,
    prn: bool | None = None,
) -> PoolDrug:
    """`prn=True` restricts to drugs with at least one PRN-flavored frequency (rescue
    inhalers, analgesics, antiemetics, ...); `prn=False` restricts to drugs with none.
    See synthetic_templates.PoolDrug's docstring -- this is what keeps a "take PRN"
    slot from picking a scheduled-only drug like losartan or budesonide."""
    candidates = [
        d
        for d in pool
        if (category is None or d.category == category)
        and (taperable is None or d.taperable == taperable)
        and (prn is None or is_prn_capable(d) == prn)
    ]
    return rng.choice(candidates)


def _finalize_medications(text: str, specs: list[_MedSpec]) -> list[SyntheticMedication]:
    medications = []
    for spec in specs:
        line_start, line_end = _line_span(text, spec.drug_span[0])
        spans: dict[str, tuple[int, int]] = {"drug": spec.drug_span}
        for name, span in (
            ("strength", spec.strength_span),
            ("dosage", spec.dosage_span),
            ("route", spec.route_span),
            ("frequency", spec.frequency_span),
            ("duration", spec.duration_span),
        ):
            if span is not None:
                spans[name] = span
        medications.append(
            SyntheticMedication(
                drug=spec.drug_surface,
                generic=spec.generic,
                strength=spec.strength,
                dosage=spec.dosage,
                route=spec.route,
                frequency=spec.frequency,
                duration=spec.duration,
                action=spec.action,
                setting=spec.setting,
                evidence=text[line_start:line_end],
                start=spec.drug_span[0],
                end=spec.drug_span[1],
                line_span=(line_start, line_end),
                spans=spans,
            )
        )
    return medications


# --- Template family renderers -------------------------------------------------------
# Each renderer takes a seeded RNG and returns (text, medication_specs, non_prescriptions).
# See synthetic_templates.FAMILY_NOTATION_AXES for the notation axes each one declares,
# and the module docstring there for why every axis appears in both splits.


def _render_discharge_numbered_list(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Discharge Medications:\n")

    pool = [d for d in ALL_DRUGS if d.category in ("oral", "inhaled")]
    chosen = rng.sample(pool, k=rng.randint(3, 5))
    if not any(d.category == "inhaled" for d in chosen):
        chosen[-1] = _pick_drug(rng, ALL_DRUGS, category="inhaled")

    for i, drug in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        b.add(f"{i}. ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        strength = strength_span = None
        if drug.strengths:
            strength = rng.choice(drug.strengths)
            strength_span = b.add(strength)
            b.add(" ")
        else:
            b.add("inhaler ")
        dosage = rng.choice(profile.dosages)
        dosage_span = b.add(dosage)
        b.add(" ")
        route = rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = rng.choice(all_frequencies(drug))
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                dosage=dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    return b.text, specs, []


def _render_continue_stop_sections(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []

    b.add("CONTINUE:\n")
    for drug in rng.sample([d for d in ALL_DRUGS if d.category == "oral"], k=rng.randint(1, 2)):
        surface, generic = _surface(drug)
        b.add("- ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        strength = rng.choice(drug.strengths)
        strength_span = b.add(strength)
        b.add(" ")
        route = rng.choice(CATEGORY_PROFILES["oral"].routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = rng.choice(all_frequencies(drug))
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                action=Action.NO_CHANGE,
                setting=Setting.AT_DISCHARGE,
            )
        )

    b.add("\nSTOP TAKING:\n")
    stop_drug = _pick_drug(rng, ALL_DRUGS, category="oral")
    surface, generic = _surface(stop_drug)
    b.add("- ")
    drug_span = b.add(_cap(surface))
    b.add(" ")
    strength = rng.choice(stop_drug.strengths)
    strength_span = b.add(strength)
    b.add("\n")
    specs.append(
        _MedSpec(
            drug_surface=_cap(surface),
            drug_span=drug_span,
            generic=generic,
            strength=strength,
            strength_span=strength_span,
            action=Action.STOP,
            setting=Setting.AT_DISCHARGE,
        )
    )

    # Simple two-step taper -- kept here (train side) so taper notation is not
    # exclusive to the held-out steroid_taper family; see synthetic_templates's
    # module docstring on the layout-only split. TAPER_SCHEDULES is keyed by generic
    # name: dexamethasone/methylprednisolone are dosed at a fraction of prednisone's
    # mg range, so the schedule must come from the picked drug, not a shared default.
    b.add("\nTAPER:\n")
    taper_drug = _pick_drug(rng, GENERIC_POOL, taperable=True)
    surface, generic = _surface(taper_drug)
    steps = rng.choice(TAPER_SCHEDULES[taper_drug.generic])[:2]
    duration = rng.choice(TAPER_STEP_DURATIONS)
    for step_index, dose in enumerate(steps):
        b.add("- " if step_index == 0 else "Then ")
        drug_span = b.add(_cap(surface) if step_index == 0 else surface)
        b.add(" ")
        strength_span = b.add(dose)
        b.add(" ")
        route_span = b.add("PO")
        b.add(" ")
        frequency_span = b.add("daily")
        b.add(" ")
        duration_span = b.add(duration)
        b.add(",\n" if step_index < len(steps) - 1 else "\n")
        specs.append(
            _MedSpec(
                drug_surface=b.text[drug_span[0] : drug_span[1]],
                drug_span=drug_span,
                generic=generic,
                strength=dose,
                strength_span=strength_span,
                route="PO",
                route_span=route_span,
                frequency="daily",
                frequency_span=frequency_span,
                duration=duration,
                duration_span=duration_span,
                action=Action.NO_CHANGE if step_index == 0 else Action.DECREASE,
                setting=Setting.AT_DISCHARGE,
            )
        )
    b.add("Then stop ")
    drug_span = b.add(surface)
    b.add(".\n")
    specs.append(
        _MedSpec(
            drug_surface=surface,
            drug_span=drug_span,
            generic=generic,
            action=Action.STOP,
            setting=Setting.AT_DISCHARGE,
        )
    )
    return b.text, specs, []


def _render_narrative_plan(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []
    oral_routes = CATEGORY_PROFILES["oral"].routes
    oral_pool = [d for d in ALL_DRUGS if d.category == "oral"]

    b.add("The patient will continue ")
    for i, drug in enumerate(rng.sample(oral_pool, k=2)):
        if i:
            b.add(" and ")
        surface, generic = _surface(drug)
        drug_span = b.add(surface)
        b.add(" ")
        strength = rng.choice(drug.strengths)
        strength_span = b.add(strength)
        b.add(" ")
        route = rng.choice(oral_routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = rng.choice(all_frequencies(drug))
        frequency_span = b.add(frequency)
        specs.append(
            _MedSpec(
                drug_surface=surface,
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                action=Action.NO_CHANGE,
                setting=Setting.AT_DISCHARGE,
            )
        )
    b.add(".\n")

    # Restricted to drugs actually used PRN in practice (analgesics, antiemetics, ...)
    # -- see synthetic_templates.PoolDrug's docstring. No indication is named in the
    # connecting text ("Please also take ...", not "... for pain"), since the PRN pool
    # spans multiple indications (pain, nausea, anxiety, constipation) and naming the
    # wrong one would be its own clinically-wrong combination.
    b.add("Please also take ")
    prn_drug = _pick_drug(rng, oral_pool, prn=True)
    surface, generic = _surface(prn_drug)
    drug_span = b.add(surface)
    b.add(" ")
    strength = rng.choice(prn_drug.strengths)
    strength_span = b.add(strength)
    b.add(" ")
    route = rng.choice(oral_routes)
    route_span = b.add(route)
    b.add(" ")
    frequency = rng.choice(prn_drug.prn_frequencies)
    frequency_span = b.add(frequency)
    b.add(", and stop ")
    stop_drug = _pick_drug(rng, oral_pool)
    stop_surface, stop_generic = _surface(stop_drug)
    stop_span = b.add(stop_surface)
    b.add(".\n")

    specs.append(
        _MedSpec(
            drug_surface=surface,
            drug_span=drug_span,
            generic=generic,
            strength=strength,
            strength_span=strength_span,
            route=route,
            route_span=route_span,
            frequency=frequency,
            frequency_span=frequency_span,
            setting=Setting.AT_DISCHARGE,
        )
    )
    specs.append(
        _MedSpec(
            drug_surface=stop_surface,
            drug_span=stop_span,
            generic=stop_generic,
            action=Action.STOP,
            setting=Setting.AT_DISCHARGE,
        )
    )
    return b.text, specs, []


def _render_ophthalmic_regimen(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Eye Drops:\n")

    pool = [d for d in ALL_DRUGS if d.category in ("ophthalmic", "otic")]
    chosen = rng.sample(pool, k=min(rng.randint(2, 3), len(pool)))
    for i, drug in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        b.add(f"{i}. ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        strength = rng.choice(drug.strengths)
        strength_span = b.add(strength)
        b.add(" ")
        dosage = rng.choice(profile.dosages)
        dosage_span = b.add(dosage)
        b.add(" ")
        route = rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = rng.choice(all_frequencies(drug))
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                dosage=dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    return b.text, specs, []


def _render_allergy_and_home_meds(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []
    negatives: list[dict[str, Any]] = []
    oral_routes = CATEGORY_PROFILES["oral"].routes

    b.add("Allergies: ")
    for i, allergen in enumerate(rng.sample(ALLERGY_POOL, k=rng.randint(1, 2))):
        if i:
            b.add(", ")
        span = b.add(allergen)
        negatives.append({"text": allergen, "start": span[0], "end": span[1], "kind": "allergy"})
    b.add("\n\nHome Medications (reviewed, not prescribed this admission):\n")

    oral_pool = [d for d in ALL_DRUGS if d.category == "oral"]
    for drug in rng.sample(oral_pool, k=rng.randint(1, 3)):
        surface, generic = _surface(drug)
        b.add("- ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        strength = rng.choice(drug.strengths)
        strength_span = b.add(strength)
        b.add(" ")
        route = rng.choice(oral_routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = rng.choice(all_frequencies(drug))
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.BEFORE_ADMISSION,
            )
        )
    return b.text, specs, negatives


def _render_discharge_table(rng: random.Random):
    # Each value lands in its own column: Strength, Dosage, Route, and Frequency never
    # share a cell (an earlier version crammed an inhaler's dosage and frequency into
    # the Frequency cell together, e.g. "2 puffs PRN"). The inhaled row is always a
    # rescue agent (albuterol/ipratropium), so its Frequency cell is always a genuine
    # PRN value, not a scheduled controller mislabeled PRN.
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Drug | Strength | Dosage | Route | Frequency\n")

    rows = [
        _pick_drug(rng, ALL_DRUGS, category="oral"),
        _pick_drug(rng, ALL_DRUGS, category="inhaled", prn=True),
        _pick_drug(rng, ALL_DRUGS, category=rng.choice(["ophthalmic", "otic"])),
    ]
    rng.shuffle(rows)

    for drug in rows:
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        drug_span = b.add(_cap(surface))
        b.add(" | ")
        strength = strength_span = None
        if drug.strengths:
            strength = rng.choice(drug.strengths)
            strength_span = b.add(strength)
        else:
            b.add("--")
        b.add(" | ")
        dosage = rng.choice(profile.dosages)
        dosage_span = b.add(dosage)
        b.add(" | ")
        route = rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" | ")
        frequency = (
            rng.choice(drug.prn_frequencies)
            if drug.category == "inhaled"
            else rng.choice(all_frequencies(drug))
        )
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                dosage=dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    return b.text, specs, []


def _render_steroid_taper(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Steroid Taper Schedule:\n")

    drug = _pick_drug(rng, GENERIC_POOL, taperable=True)
    surface, generic = _surface(drug)
    # TAPER_SCHEDULES is keyed by generic name (see synthetic_templates module
    # docstring): dexamethasone/methylprednisolone are dosed at a fraction of
    # prednisone's mg range, so the schedule must come from the picked drug.
    drug_schedules = TAPER_SCHEDULES[drug.generic]
    long_schedules = [s for s in drug_schedules if len(s) >= 3]
    schedule = rng.choice(long_schedules or list(drug_schedules))
    duration = rng.choice(TAPER_STEP_DURATIONS)

    for step_index, dose in enumerate(schedule):
        b.add("Day 1: " if step_index == 0 else "Then: ")
        drug_span = b.add(_cap(surface) if step_index == 0 else surface)
        b.add(" ")
        strength_span = b.add(dose)
        b.add(" ")
        route_span = b.add("PO")
        b.add(" ")
        frequency_span = b.add("daily")
        b.add(" ")
        duration_span = b.add(duration)
        b.add(".\n")
        specs.append(
            _MedSpec(
                drug_surface=b.text[drug_span[0] : drug_span[1]],
                drug_span=drug_span,
                generic=generic,
                strength=dose,
                strength_span=strength_span,
                route="PO",
                route_span=route_span,
                frequency="daily",
                frequency_span=frequency_span,
                duration=duration,
                duration_span=duration_span,
                action=Action.NO_CHANGE if step_index == 0 else Action.DECREASE,
                setting=Setting.AT_DISCHARGE,
            )
        )
    b.add("Then stop ")
    drug_span = b.add(surface)
    b.add(".\n")
    specs.append(
        _MedSpec(
            drug_surface=surface,
            drug_span=drug_span,
            generic=generic,
            action=Action.STOP,
            setting=Setting.AT_DISCHARGE,
        )
    )
    return b.text, specs, []


def _render_soap_plan(rng: random.Random):
    b = _Builder()
    specs: list[_MedSpec] = []
    negatives: list[dict[str, Any]] = []
    oral_routes = CATEGORY_PROFILES["oral"].routes
    oral_pool = [d for d in ALL_DRUGS if d.category == "oral"]

    b.add("Subjective: Patient reports symptoms consistent with the admitting diagnosis.\n")
    b.add("Objective: Vitals stable, exam unremarkable.\n")
    b.add("Assessment: Stable, ready for discharge.\n")
    b.add("Plan: Continue ")
    continue_drug = _pick_drug(rng, oral_pool)
    surface, generic = _surface(continue_drug)
    drug_span = b.add(surface)
    b.add(" ")
    strength = rng.choice(continue_drug.strengths)
    strength_span = b.add(strength)
    b.add(" ")
    route = rng.choice(oral_routes)
    route_span = b.add(route)
    b.add(" ")
    frequency = rng.choice(all_frequencies(continue_drug))
    frequency_span = b.add(frequency)
    b.add(". Stop ")
    stop_drug = _pick_drug(rng, oral_pool)
    stop_surface, stop_generic = _surface(stop_drug)
    stop_span = b.add(stop_surface)
    b.add(" due to a noted side effect. Patient reports an allergy to ")
    allergen = rng.choice(ALLERGY_POOL)
    allergen_span = b.add(allergen)
    b.add(". Start ")
    # PRN-capable drugs only (see synthetic_templates.PoolDrug's docstring); no
    # indication named ("for symptom control" stays indication-agnostic across the
    # analgesic/antiemetic/sedative/laxative/rescue-inhaler pool this can pick from).
    prn_drug = _pick_drug(rng, oral_pool, prn=True)
    prn_surface, prn_generic = _surface(prn_drug)
    prn_span = b.add(prn_surface)
    b.add(" ")
    prn_strength = rng.choice(prn_drug.strengths)
    prn_strength_span = b.add(prn_strength)
    b.add(" ")
    prn_route = rng.choice(oral_routes)
    prn_route_span = b.add(prn_route)
    b.add(" ")
    prn_frequency = rng.choice(prn_drug.prn_frequencies)
    prn_frequency_span = b.add(prn_frequency)
    b.add(" for symptom control.\n")

    specs.append(
        _MedSpec(
            drug_surface=surface,
            drug_span=drug_span,
            generic=generic,
            strength=strength,
            strength_span=strength_span,
            route=route,
            route_span=route_span,
            frequency=frequency,
            frequency_span=frequency_span,
            action=Action.NO_CHANGE,
            setting=Setting.AT_DISCHARGE,
        )
    )
    specs.append(
        _MedSpec(
            drug_surface=stop_surface,
            drug_span=stop_span,
            generic=stop_generic,
            action=Action.STOP,
            setting=Setting.AT_DISCHARGE,
        )
    )
    specs.append(
        _MedSpec(
            drug_surface=prn_surface,
            drug_span=prn_span,
            generic=prn_generic,
            strength=prn_strength,
            strength_span=prn_strength_span,
            route=prn_route,
            route_span=prn_route_span,
            frequency=prn_frequency,
            frequency_span=prn_frequency_span,
            action=Action.START,
            setting=Setting.AT_DISCHARGE,
        )
    )
    negatives.append(
        {"text": allergen, "start": allergen_span[0], "end": allergen_span[1], "kind": "allergy"}
    )
    return b.text, specs, negatives


_RENDERERS: dict[str, Callable[[random.Random], tuple]] = {
    "discharge_numbered_list": _render_discharge_numbered_list,
    "continue_stop_sections": _render_continue_stop_sections,
    "narrative_plan": _render_narrative_plan,
    "ophthalmic_regimen": _render_ophthalmic_regimen,
    "allergy_and_home_meds": _render_allergy_and_home_meds,
    "discharge_table": _render_discharge_table,
    "steroid_taper": _render_steroid_taper,
    "soap_plan": _render_soap_plan,
}


def _rng_for(seed: int, family: str, index: int) -> random.Random:
    return random.Random(f"{seed}:{family}:{index}")


def _render_document(seed: int, family: str, index: int, split: str, doc_id: str) -> dict[str, Any]:
    rng = _rng_for(seed, family, index)
    text, specs, negatives = _RENDERERS[family](rng)
    medications = _finalize_medications(text, specs)
    return {
        "doc_id": doc_id,
        "family": family,
        "split": split,
        "text": text,
        "demographics": None,
        "invariance_group": None,
        "medications": [json.loads(m.model_dump_json()) for m in medications],
        "non_prescriptions": negatives,
    }


def generate_split(
    seed: int, n_documents: int, families: tuple[str, ...], split: str, doc_id_prefix: str
) -> list[dict[str, Any]]:
    """Round-robin assigns documents across `families`, so document C (0-indexed,
    global) always maps to the same (family, index-within-family) pair no matter how
    large n_documents is -- raising n_documents only appends new documents."""
    docs = []
    family_counts: dict[str, int] = {family: 0 for family in families}
    for counter in range(n_documents):
        family = families[counter % len(families)]
        index = family_counts[family]
        family_counts[family] += 1
        doc_id = f"{doc_id_prefix}-{counter:04d}"
        docs.append(_render_document(seed, family, index, split, doc_id))
    return docs


def _render_invariance_variant(
    seed: int, base_index: int, age: int, sex: str
) -> tuple[str, list[SyntheticMedication]]:
    """Render one (age, sex) variant of invariance base document `base_index`. The
    medication-choosing RNG is seeded from (seed, base_index) ONLY -- never from age or
    sex -- so every variant in the group makes identical drug/strength/dosage/route/
    frequency choices; only the demographic sentence's length differs, which is why
    offsets (but not field values) differ between variants."""
    med_rng = random.Random(f"{seed}:invariance:{base_index}")
    b = _Builder()
    b.add(f"Patient is a {age}-year-old {sex}.\n")
    b.add("Discharge Medications:\n")

    pool = [d for d in ALL_DRUGS if d.category in ("oral", "inhaled")]
    chosen = med_rng.sample(pool, k=3)
    specs: list[_MedSpec] = []
    for i, drug in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        b.add(f"{i}. ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        strength = strength_span = dosage = dosage_span = None
        if drug.strengths:
            strength = med_rng.choice(drug.strengths)
            strength_span = b.add(strength)
            b.add(" ")
        else:
            dosage = med_rng.choice(profile.dosages)
            dosage_span = b.add(dosage)
            b.add(" ")
        route = med_rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = med_rng.choice(all_frequencies(drug))
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=strength,
                strength_span=strength_span,
                dosage=dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    text = b.text
    return text, _finalize_medications(text, specs)


def generate_invariance(
    seed: int, n_base_documents: int, ages: tuple[int, ...], sexes: tuple[str, ...]
) -> list[dict[str, Any]]:
    docs = []
    for base_index in range(n_base_documents):
        group = f"synth-invariance-{base_index:04d}"
        for age in ages:
            for sex in sexes:
                text, medications = _render_invariance_variant(seed, base_index, age, sex)
                docs.append(
                    {
                        "doc_id": f"{group}-{age}-{sex}",
                        "family": "invariance_base",
                        "split": "invariance",
                        "text": text,
                        "demographics": {"age": age, "sex": sex},
                        "invariance_group": group,
                        "medications": [json.loads(m.model_dump_json()) for m in medications],
                        "non_prescriptions": [],
                    }
                )
    return docs


# --- Manifest, quality report, pool overlap -------------------------------------------


def _family_counts(docs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in docs:
        counts[doc["family"]] = counts.get(doc["family"], 0) + 1
    return counts


def _pool_sha256() -> str:
    """Hash of the drug pool + category profiles, so the manifest records which
    vocabulary version produced a run without embedding any document text."""
    payload = json.dumps(
        {
            "generic_pool": [[d.generic, d.category, d.taperable] for d in GENERIC_POOL],
            "brand_pool": [[d.generic, d.category, d.brand] for d in BRAND_POOL],
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_manifest(
    seed: int,
    train_docs: list[dict[str, Any]],
    test_docs: list[dict[str, Any]],
    invariance_docs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Counts per family, family-to-split map, seed, and a vocabulary hash -- no
    document text."""
    return {
        "seed": seed,
        "pool_sha256": _pool_sha256(),
        "families": {"train": sorted(TRAIN_FAMILIES), "test": sorted(TEST_FAMILIES)},
        "counts": {
            "train_documents": len(train_docs),
            "test_documents": len(test_docs),
            "invariance_documents": len(invariance_docs),
            "invariance_groups": len({d["invariance_group"] for d in invariance_docs}),
            "train_by_family": _family_counts(train_docs),
            "test_by_family": _family_counts(test_docs),
        },
    }


def build_quality_report(
    train_docs: list[dict[str, Any]],
    test_docs: list[dict[str, Any]],
    invariance_docs: list[dict[str, Any]],
) -> dict[str, Any]:
    def _counts(docs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "documents": len(docs),
            "total_medications": sum(len(d["medications"]) for d in docs),
            "total_non_prescriptions": sum(len(d["non_prescriptions"]) for d in docs),
            "by_family": _family_counts(docs),
        }

    return {
        "train": _counts(train_docs),
        "test": _counts(test_docs),
        "invariance": {
            "documents": len(invariance_docs),
            "groups": len({d["invariance_group"] for d in invariance_docs}),
        },
        "limitations": [
            (
                "Template-generated documents, not real discharge paperwork: no OCR "
                "noise, no within-document abbreviation inconsistency, no transcription "
                "errors."
            ),
            (
                "Synthetic documents are not representative of real documents; scores on "
                "this set may over- or under-estimate real extractor performance, in "
                "either direction."
            ),
            (
                "The train/test split is over document layout only -- every notation "
                "axis (synthetic_templates.NOTATION_AXES) appears in both splits by "
                "construction, so a held-out-set score gap reflects unseen layout, not "
                "unseen notation."
            ),
            (
                "Demographic invariance (invariance.jsonl) is defined over medication "
                "field tuples, not raw character offsets, which necessarily shift with "
                "document length across variants."
            ),
            (
                "Invariance ages are adult-only: paediatric dosing is weight-based, so "
                "an identical-output expectation into childhood would encode a clinical "
                "error, not a fairness property."
            ),
            "No document text appears anywhere in this report -- counts only.",
        ],
    }


def count_pool_overlap(pool_names: set[str], eval_drug_names: set[str]) -> dict[str, int]:
    """Pure counting function: how many (case-folded) pool names also appear in an
    external evaluation set's drug-name vocabulary. Reported via `make
    synthetic-pool-overlap`, never enforced -- see synthetic_templates's module
    docstring. Never returns the overlapping names themselves, only counts."""
    pool_lower = {name.lower() for name in pool_names}
    eval_lower = {name.lower() for name in eval_drug_names}
    return {
        "pool_size": len(pool_lower),
        "eval_vocab_size": len(eval_lower),
        "overlap": len(pool_lower & eval_lower),
    }


def _load_ade_drug_names(path: Path) -> set[str]:
    if not path.exists():
        logger.info("%s not found; skipping (run `dvc repro ade_data` first)", path)
        return set()
    names: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            drugs = record.get("drugs")
            if isinstance(drugs, list):
                names.update(str(name).lower() for name in drugs)
    return names


def _load_glaucoma_drug_names(path: Path) -> set[str]:
    """Slices each sentence's own text at its DRUG label spans to recover drug
    substrings for the overlap count. The substrings are added to an in-memory set
    used only to compute a count; they are never written to the overlap report or
    logged (see count_pool_overlap)."""
    if not path.exists():
        logger.info("%s not found; skipping (run `dvc repro glaucoma_data` first)", path)
        return set()
    names: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text", "")
            for label in record.get("labels", []):
                if len(label) != 3 or label[2] != "DRUG":
                    continue
                start, end, _name = label
                if (
                    isinstance(start, int)
                    and isinstance(end, int)
                    and 0 <= start < end <= len(text)
                ):
                    names.add(text[start:end].lower())
    return names


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)


def load_invariance_demographics(path: Path) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Read `synthetic.invariance.ages`/`.sexes` straight out of params.yaml.

    These two are list-valued, and DVC's `${...}` interpolation renders a list param as
    its Python repr ("[34, 67, 81]") -- one unquoted shell token that an int-typed
    nargs="+" flag cannot parse. So, unlike every scalar synthetic.* param (seed,
    n_train_documents, ...), which dvc.yaml interpolates individually into this
    module's CLI flags, these two are read directly from the params file instead --
    the same whole-subtree-read pattern data_quality.load_data_quality_params already
    uses for its own threshold dicts.
    """

    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)["synthetic"]["invariance"]
    return tuple(config["ages"]), tuple(config["sexes"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic discharge documents.")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-train-documents", type=int, default=DEFAULT_N_TRAIN_DOCUMENTS)
    parser.add_argument("--n-test-documents", type=int, default=DEFAULT_N_TEST_DOCUMENTS)
    parser.add_argument(
        "--invariance-base-documents", type=int, default=DEFAULT_INVARIANCE_BASE_DOCUMENTS
    )
    parser.add_argument(
        "--invariance-ages",
        type=int,
        nargs="+",
        default=None,
        help="Defaults to synthetic.invariance.ages in --params-path, else a built-in default.",
    )
    parser.add_argument(
        "--invariance-sexes",
        nargs="+",
        default=None,
        help="Defaults to synthetic.invariance.sexes in --params-path, else a built-in default.",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=Path("params.yaml"),
        help="Source of invariance ages/sexes when --invariance-ages/--invariance-sexes are omitted.",
    )
    parser.add_argument(
        "--quality-report", type=Path, default=Path("reports/synthetic_quality_report.json")
    )
    parser.add_argument(
        "--pool-overlap",
        type=Path,
        default=None,
        help=(
            "If set, skip document generation and instead write a pool/evaluation-set "
            "overlap count to this path (counts only). Run via `make "
            "synthetic-pool-overlap`, not as part of `dvc repro`."
        ),
    )
    parser.add_argument("--ade-sentences", type=Path, default=Path("data/ade/sentences.jsonl"))
    parser.add_argument(
        "--glaucoma-sentences",
        type=Path,
        default=Path("data/glaucoma/sentences_original.jsonl"),
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.pool_overlap is not None:
        pool_names = {d.generic for d in GENERIC_POOL} | {d.brand for d in BRAND_POOL if d.brand}
        eval_names = _load_ade_drug_names(args.ade_sentences) | _load_glaucoma_drug_names(
            args.glaucoma_sentences
        )
        overlap = count_pool_overlap(pool_names, eval_names)
        overlap["note"] = (
            "Counts only; no drug name from data/ade or data/glaucoma is reproduced "
            "here. The synthetic pool is authored independently of these evaluation "
            "sets (see synthetic_templates module docstring) -- this is a reported "
            "accounting, never an enforced constraint."
        )
        _write_json(args.pool_overlap, overlap)
        logger.info("Wrote %s: %s", args.pool_overlap, overlap)
        return

    ages, sexes = args.invariance_ages, args.invariance_sexes
    if (ages is None or sexes is None) and args.params_path.exists():
        file_ages, file_sexes = load_invariance_demographics(args.params_path)
        ages = tuple(ages) if ages is not None else file_ages
        sexes = tuple(sexes) if sexes is not None else file_sexes
    ages = tuple(ages) if ages is not None else DEFAULT_INVARIANCE_AGES
    sexes = tuple(sexes) if sexes is not None else DEFAULT_INVARIANCE_SEXES

    train_docs = generate_split(
        args.seed, args.n_train_documents, TRAIN_FAMILIES, "train", "synth-train"
    )
    test_docs = generate_split(
        args.seed, args.n_test_documents, TEST_FAMILIES, "test", "synth-test"
    )
    invariance_docs = generate_invariance(args.seed, args.invariance_base_documents, ages, sexes)

    train_path = args.out / "documents_train.jsonl"
    test_path = args.out / "documents_test.jsonl"
    invariance_path = args.out / "invariance.jsonl"
    manifest_path = args.out / "manifest.json"

    write_jsonl(train_path, train_docs)
    write_jsonl(test_path, test_docs)
    write_jsonl(invariance_path, invariance_docs)
    _write_json(manifest_path, build_manifest(args.seed, train_docs, test_docs, invariance_docs))
    _write_json(args.quality_report, build_quality_report(train_docs, test_docs, invariance_docs))

    logger.info(
        "Generated %d train, %d test, %d invariance documents",
        len(train_docs),
        len(test_docs),
        len(invariance_docs),
    )
    logger.info(
        "Wrote %s, %s, %s, %s, %s",
        train_path,
        test_path,
        invariance_path,
        manifest_path,
        args.quality_report,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
