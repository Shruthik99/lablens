"""Seeded, template-based synthetic discharge-document generator.

Fills four gaps no other Lab Lens corpus covers: discharge-style document layout
(numbered medication lists, CONTINUE/STOP sections, tables, SOAP notes), notation
breadth extract_rules.py cannot parse (percent strengths, ophthalmic/otic routes,
drop/puff dosages, tapers), negatives (allergies, discussed-but-not-prescribed drugs),
and exact character-offset gold labels. See docs/data_card.md "Synthetic Discharge
Documents" for the data-card entry and src/lablens/synthetic_templates.py for the drug
pool and notation vocabulary this module renders from.

This is a gap-filling synthetic set, never a replacement for real data: it is never used
in the frozen ADE/glaucoma evaluations. It MAY be used for training, but only in the V3
ablation (lablens.t5_mix builds data/t5-mixed from documents_train.jsonl and
documents_abbrev.jsonl). That is a deliberate reversal of this module's original "no
extractor is retrained on it" rule, approved 2026-12-07; the constraint that replaced it
is narrower but strict -- a model trained on this generator's output is still scored on
the synthetic sets, but those scores are REPORTED ONLY and never used to select a model,
since the training and evaluation text come from the same generator.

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
        [--list-min-medications 2] [--list-max-medications 15]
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
    ABBREVIATION_FAMILY,
    ABBREVIATION_POOL,
    ALL_DRUGS,
    ALLERGY_POOL,
    BRAND_POOL,
    CATEGORY_PROFILES,
    GENERIC_POOL,
    NON_DRUG_ABBREVIATION_PHRASES,
    ROUTE_ONLY_ABBREVIATION,
    ROUTE_ONLY_ABBREVIATION_CATEGORY,
    TAPER_SCHEDULES,
    TAPER_STEP_DURATIONS,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    Dose,
    DrugAbbreviation,
    PoolDrug,
    all_dose_frequencies,
    dedup_keys,
    dose_frequencies,
    dose_prn_frequencies,
    is_dose_prn_capable,
    is_prn_capable,
)

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42
DEFAULT_N_TRAIN_DOCUMENTS = 200
DEFAULT_N_TEST_DOCUMENTS = 120
DEFAULT_N_ABBREVIATION_DOCUMENTS = 50
DEFAULT_INVARIANCE_BASE_DOCUMENTS = 20
DEFAULT_INVARIANCE_AGES = (34, 67, 81)
DEFAULT_INVARIANCE_SEXES = ("female", "male")
DEFAULT_LIST_MIN_MEDICATIONS = 2
DEFAULT_LIST_MAX_MEDICATIONS = 15


@dataclass(frozen=True)
class _ListFamilyRange:
    """How many medications a "list-style" family's primary list carries, drawn from
    params.yaml's synthetic.list_family_medication_count. Only
    discharge_numbered_list, continue_stop_sections' CONTINUE section,
    discharge_table, and allergy_and_home_meds' home-meds section draw from this --
    narrative_plan/soap_plan/ophthalmic_regimen/steroid_taper stay at their own small,
    fixed sizes (a narrative or SOAP paragraph names a handful of medications by
    design; real discharge paperwork keeps those short even when the structured
    medication list runs long)."""

    min_medications: int
    max_medications: int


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
    """Capitalize a drug name for the start of a line/cell. Every word is
    capitalized, not just the first letter -- a multi-word generic like "vitamin d"
    or "potassium chloride" should read "Vitamin D"/"Potassium Chloride", not "Vitamin
    d"/"Potassium chloride". `str.title()` handles this correctly for every name in
    the pool (no apostrophes or mixed-case abbreviations to trip it up), including
    single-word names and brand names, where it's equivalent to the old
    first-letter-only behavior."""
    return surface.title() if surface else surface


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


def _candidates(
    pool: tuple[PoolDrug, ...] | list[PoolDrug],
    *,
    category: str | None,
    taperable: bool | None,
    prn: bool | None,
    excluded_keys: frozenset[str],
) -> list[PoolDrug]:
    return [
        d
        for d in pool
        if (category is None or d.category == category)
        and (taperable is None or d.taperable == taperable)
        and (prn is None or is_prn_capable(d) == prn)
        and dedup_keys(d).isdisjoint(excluded_keys)
    ]


def _pick_drug(
    rng: random.Random,
    pool: tuple[PoolDrug, ...] | list[PoolDrug],
    *,
    category: str | None = None,
    taperable: bool | None = None,
    prn: bool | None = None,
    excluded_keys: frozenset[str] = frozenset(),
) -> PoolDrug:
    """`prn=True` restricts to drugs with at least one PRN-flavored frequency (rescue
    inhalers, analgesics, antiemetics, ...); `prn=False` restricts to drugs with none.
    See synthetic_templates.PoolDrug's docstring -- this is what keeps a "take PRN"
    slot from picking a scheduled-only drug like losartan or budesonide.

    `excluded_keys` (synthetic_templates.dedup_keys values) keeps a drug already used
    elsewhere in the same document -- or a clinically interchangeable one sharing its
    `drug_class` (two antibiotics, two antipsychotics, ...) -- from being picked again.
    Every caller except a taper's own repeated steps passes the keys already used so
    far. Falls back to an unconstrained pick if the exclusion would leave no
    candidates at all (rare; better than crashing)."""
    candidates = _candidates(
        pool, category=category, taperable=taperable, prn=prn, excluded_keys=excluded_keys
    )
    if not candidates:
        candidates = _candidates(
            pool, category=category, taperable=taperable, prn=prn, excluded_keys=frozenset()
        )
    return rng.choice(candidates)


def _sample_drugs(
    rng: random.Random,
    pool: tuple[PoolDrug, ...] | list[PoolDrug],
    k: int,
    *,
    category: str | None = None,
    prn: bool | None = None,
    excluded_keys: frozenset[str] = frozenset(),
) -> list[PoolDrug]:
    """Up to k entries with no two sharing a dedup key (a brand and its own generic
    never both appear, nor do two drugs sharing a `drug_class`, nor does the same
    generic under a different category/class -- see synthetic_templates.dedup_keys),
    none already in excluded_keys. Clamped to however many non-overlapping entries
    are actually available -- callers get fewer than k rather than a repeat or a
    crash. This is what keeps "avoid duplicate/interchangeable drugs within a
    document" true even as list-style families draw a larger count."""
    if k <= 0:
        return []
    candidates = _candidates(
        pool, category=category, taperable=None, prn=prn, excluded_keys=excluded_keys
    )
    rng.shuffle(candidates)
    chosen: list[PoolDrug] = []
    used_keys: set[str] = set()
    for d in candidates:
        keys = dedup_keys(d)
        if keys & used_keys:
            continue
        chosen.append(d)
        used_keys |= keys
        if len(chosen) == k:
            break
    return chosen


def _pick_dose(
    rng: random.Random, drug: PoolDrug, *, prn: bool | None = None, count: int | None = None
) -> Dose:
    """One of this drug's own real (form, count, strength) combinations -- never a
    strength and a count chosen independently (see synthetic_templates.Dose).

    `prn=True` restricts to doses that are themselves PRN-capable -- not just "the
    drug has some PRN dose somewhere" (synthetic_templates.is_prn_capable, which only
    filters the drug pool, one step earlier). This is what keeps a forced-PRN slot
    from picking, say, acetaminophen's 1000 mg dose (scheduled q6h-or-less-frequent
    only) and then rendering it with a faster PRN interval than that dose allows.

    `count=1` restricts to single-unit doses -- required whenever a renderer shows
    strength without also showing the dosage/count text (CONTINUE sections,
    narrative/SOAP paragraphs, allergy/home-meds lists): a multi-unit dose like
    acetaminophen's 2x500 mg would otherwise render as the bare per-unit strength
    "500 mg", silently misstating the actual total. Full-display renderers
    (discharge_numbered_list, ophthalmic_regimen, discharge_table), which show
    dosage alongside strength, never pass this.

    Both filters fall back to an unconstrained pick if they would leave no doses at
    all (rare; better than crashing)."""
    candidates = drug.doses
    if prn is not None:
        filtered = [d for d in candidates if is_dose_prn_capable(drug, d) == prn]
        if filtered:
            candidates = filtered
    if count is not None:
        filtered = [d for d in candidates if d.count == count]
        if filtered:
            candidates = filtered
    return rng.choice(candidates)


def _pick_frequency(
    rng: random.Random, drug: PoolDrug, dose: Dose, *, prn: bool | None = None
) -> str:
    """A frequency valid for THIS specific dose (never the drug's pooled set across
    every strength -- see synthetic_templates.Dose's docstring). `prn=True` forces a
    PRN-flavored choice from this dose's own prn_frequencies (falling back to its
    full set if this dose turns out not to be PRN-capable, mirroring `_pick_dose`'s
    fallback); `prn=False` forces a scheduled choice; omitted picks from either."""
    if prn is True:
        options = dose_prn_frequencies(drug, dose) or all_dose_frequencies(drug, dose)
    elif prn is False:
        options = dose_frequencies(drug, dose) or all_dose_frequencies(drug, dose)
    else:
        options = all_dose_frequencies(drug, dose)
    return rng.choice(options)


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


def _render_discharge_numbered_list(rng: random.Random, list_range: _ListFamilyRange):
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Discharge Medications:\n")

    pool = [d for d in ALL_DRUGS if d.category in ("oral", "inhaled")]
    k = rng.randint(list_range.min_medications, list_range.max_medications)
    chosen = _sample_drugs(rng, pool, k)
    if not any(d.category == "inhaled" for d in chosen):
        excluded = frozenset().union(*(dedup_keys(d) for d in chosen[:-1]))
        chosen[-1] = _pick_drug(rng, ALL_DRUGS, category="inhaled", excluded_keys=excluded)

    for i, drug in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        b.add(f"{i}. ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        dose = _pick_dose(rng, drug)
        strength_span = None
        if dose.strength is not None:
            strength_span = b.add(dose.strength)
            b.add(" ")
        else:
            b.add("inhaler ")
        dosage_span = b.add(dose.dosage)
        b.add(" ")
        route = rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(rng, drug, dose)
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=dose.strength,
                strength_span=strength_span,
                dosage=dose.dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    return b.text, specs, []


def _render_continue_stop_sections(rng: random.Random, list_range: _ListFamilyRange):
    b = _Builder()
    specs: list[_MedSpec] = []
    used: set[str] = set()

    b.add("CONTINUE:\n")
    k = rng.randint(list_range.min_medications, list_range.max_medications)
    continue_drugs = _sample_drugs(rng, [d for d in ALL_DRUGS if d.category == "oral"], k)
    for drug in continue_drugs:
        used.update(dedup_keys(drug))
        surface, generic = _surface(drug)
        b.add("- ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        dose = _pick_dose(rng, drug, count=1)
        strength = dose.strength
        strength_span = b.add(strength)
        b.add(" ")
        route = rng.choice(CATEGORY_PROFILES["oral"].routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(rng, drug, dose)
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
    stop_drug = _pick_drug(rng, ALL_DRUGS, category="oral", excluded_keys=frozenset(used))
    used.update(dedup_keys(stop_drug))
    surface, generic = _surface(stop_drug)
    b.add("- ")
    drug_span = b.add(_cap(surface))
    b.add(" ")
    strength = _pick_dose(rng, stop_drug, count=1).strength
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
    # The taper drug itself is excluded from CONTINUE/STOP above, but its own steps
    # below deliberately repeat it -- that's the one case duplication is intended.
    b.add("\nTAPER:\n")
    taper_drug = _pick_drug(rng, GENERIC_POOL, taperable=True, excluded_keys=frozenset(used))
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


def _render_narrative_plan(rng: random.Random, list_range: _ListFamilyRange):
    # Not scaled (narrative families stay short by design) -- always 2 continued + 1
    # PRN + 1 stopped, but still mutually distinct (see `used`).
    b = _Builder()
    specs: list[_MedSpec] = []
    oral_routes = CATEGORY_PROFILES["oral"].routes
    oral_pool = [d for d in ALL_DRUGS if d.category == "oral"]
    used: set[str] = set()

    b.add("The patient will continue ")
    continue_drugs = _sample_drugs(rng, oral_pool, 2)
    for i, drug in enumerate(continue_drugs):
        used.update(dedup_keys(drug))
        if i:
            b.add(" and ")
        surface, generic = _surface(drug)
        drug_span = b.add(surface)
        b.add(" ")
        dose = _pick_dose(rng, drug, count=1)
        strength = dose.strength
        strength_span = b.add(strength)
        b.add(" ")
        route = rng.choice(oral_routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(rng, drug, dose)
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
    prn_drug = _pick_drug(rng, oral_pool, prn=True, excluded_keys=frozenset(used))
    used.update(dedup_keys(prn_drug))
    surface, generic = _surface(prn_drug)
    drug_span = b.add(surface)
    b.add(" ")
    prn_dose = _pick_dose(rng, prn_drug, prn=True, count=1)
    strength = prn_dose.strength
    strength_span = b.add(strength)
    b.add(" ")
    route = rng.choice(oral_routes)
    route_span = b.add(route)
    b.add(" ")
    frequency = _pick_frequency(rng, prn_drug, prn_dose, prn=True)
    frequency_span = b.add(frequency)
    b.add(", and stop ")
    stop_drug = _pick_drug(rng, oral_pool, excluded_keys=frozenset(used))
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


def _render_ophthalmic_regimen(rng: random.Random, list_range: _ListFamilyRange):
    # Not scaled (narrative/regimen-style families stay short by design).
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Eye Drops:\n")

    pool = [d for d in ALL_DRUGS if d.category in ("ophthalmic", "otic")]
    chosen = _sample_drugs(rng, pool, rng.randint(2, 3))
    for i, drug in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        b.add(f"{i}. ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        dose = _pick_dose(rng, drug)
        strength_span = b.add(dose.strength) if dose.strength is not None else None
        if dose.strength is not None:
            b.add(" ")
        dosage_span = b.add(dose.dosage)
        b.add(" ")
        route = rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(rng, drug, dose)
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=dose.strength,
                strength_span=strength_span,
                dosage=dose.dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    return b.text, specs, []


def _render_allergy_and_home_meds(rng: random.Random, list_range: _ListFamilyRange):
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
    k = rng.randint(list_range.min_medications, list_range.max_medications)
    for drug in _sample_drugs(rng, oral_pool, k):
        surface, generic = _surface(drug)
        b.add("- ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        dose = _pick_dose(rng, drug, count=1)
        strength = dose.strength
        strength_span = b.add(strength)
        b.add(" ")
        route = rng.choice(oral_routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(rng, drug, dose)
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


def _render_discharge_table(rng: random.Random, list_range: _ListFamilyRange):
    # Each value lands in its own column: Strength, Dosage, Route, and Frequency never
    # share a cell (an earlier version crammed an inhaler's dosage and frequency into
    # the Frequency cell together, e.g. "2 puffs PRN"). The inhaled row is always a
    # rescue agent (albuterol/ipratropium), so its Frequency cell is always a genuine
    # PRN value, not a scheduled controller mislabeled PRN.
    b = _Builder()
    specs: list[_MedSpec] = []
    b.add("Drug | Strength | Dosage | Route | Frequency\n")

    # Three guaranteed rows cover the family's notation axes (percent strength,
    # ophthalmic/otic route, PRN); any additional rows (up to list_range.max) are
    # extra oral medications, the most common real-world case for a longer table.
    used: set[str] = set()
    oral_row = _pick_drug(rng, ALL_DRUGS, category="oral")
    used.update(dedup_keys(oral_row))
    inhaled_row = _pick_drug(
        rng, ALL_DRUGS, category="inhaled", prn=True, excluded_keys=frozenset(used)
    )
    used.update(dedup_keys(inhaled_row))
    eye_or_ear_row = _pick_drug(
        rng,
        ALL_DRUGS,
        category=rng.choice(["ophthalmic", "otic"]),
        excluded_keys=frozenset(used),
    )
    used.update(dedup_keys(eye_or_ear_row))
    rows = [oral_row, inhaled_row, eye_or_ear_row]

    target_n = max(rng.randint(list_range.min_medications, list_range.max_medications), len(rows))
    extra_oral_pool = [d for d in ALL_DRUGS if d.category == "oral"]
    rows.extend(
        _sample_drugs(rng, extra_oral_pool, target_n - len(rows), excluded_keys=frozenset(used))
    )
    rng.shuffle(rows)

    for drug in rows:
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        drug_span = b.add(_cap(surface))
        b.add(" | ")
        is_rescue_inhaler = drug.category == "inhaled"
        dose = _pick_dose(rng, drug, prn=True) if is_rescue_inhaler else _pick_dose(rng, drug)
        strength_span = None
        if dose.strength is not None:
            strength_span = b.add(dose.strength)
        else:
            b.add("--")
        b.add(" | ")
        dosage_span = b.add(dose.dosage)
        b.add(" | ")
        route = rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" | ")
        frequency = _pick_frequency(rng, drug, dose, prn=True if is_rescue_inhaler else None)
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=_cap(surface),
                drug_span=drug_span,
                generic=generic,
                strength=dose.strength,
                strength_span=strength_span,
                dosage=dose.dosage,
                dosage_span=dosage_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                setting=Setting.AT_DISCHARGE,
            )
        )
    return b.text, specs, []


def _render_steroid_taper(rng: random.Random, list_range: _ListFamilyRange):
    # Not scaled -- a taper is always one drug, intentionally repeated across its
    # own steps.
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


def _render_soap_plan(rng: random.Random, list_range: _ListFamilyRange):
    # Not scaled (SOAP-style Plan paragraphs stay short by design), but the three
    # drugs named (continue/stop/PRN) are kept mutually distinct.
    b = _Builder()
    specs: list[_MedSpec] = []
    negatives: list[dict[str, Any]] = []
    oral_routes = CATEGORY_PROFILES["oral"].routes
    oral_pool = [d for d in ALL_DRUGS if d.category == "oral"]
    used: set[str] = set()

    b.add("Subjective: Patient reports symptoms consistent with the admitting diagnosis.\n")
    b.add("Objective: Vitals stable, exam unremarkable.\n")
    b.add("Assessment: Stable, ready for discharge.\n")
    b.add("Plan: Continue ")
    continue_drug = _pick_drug(rng, oral_pool)
    used.update(dedup_keys(continue_drug))
    surface, generic = _surface(continue_drug)
    drug_span = b.add(surface)
    b.add(" ")
    continue_dose = _pick_dose(rng, continue_drug, count=1)
    strength = continue_dose.strength
    strength_span = b.add(strength)
    b.add(" ")
    route = rng.choice(oral_routes)
    route_span = b.add(route)
    b.add(" ")
    frequency = _pick_frequency(rng, continue_drug, continue_dose)
    frequency_span = b.add(frequency)
    b.add(". Stop ")
    stop_drug = _pick_drug(rng, oral_pool, excluded_keys=frozenset(used))
    used.update(dedup_keys(stop_drug))
    stop_surface, stop_generic = _surface(stop_drug)
    stop_span = b.add(stop_surface)
    b.add(" due to a noted side effect. Patient reports an allergy to ")
    allergen = rng.choice(ALLERGY_POOL)
    allergen_span = b.add(allergen)
    b.add(". Start ")
    # PRN-capable drugs only (see synthetic_templates.PoolDrug's docstring); no
    # indication named ("for symptom control" stays indication-agnostic across the
    # analgesic/antiemetic/sedative/laxative/rescue-inhaler pool this can pick from).
    prn_drug = _pick_drug(rng, oral_pool, prn=True, excluded_keys=frozenset(used))
    prn_surface, prn_generic = _surface(prn_drug)
    prn_span = b.add(prn_surface)
    b.add(" ")
    prn_dose = _pick_dose(rng, prn_drug, prn=True, count=1)
    prn_strength = prn_dose.strength
    prn_strength_span = b.add(prn_strength)
    b.add(" ")
    prn_route = rng.choice(oral_routes)
    prn_route_span = b.add(prn_route)
    b.add(" ")
    prn_frequency = _pick_frequency(rng, prn_drug, prn_dose, prn=True)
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


def _generic_drug_index() -> dict[str, PoolDrug]:
    """generic name -> the GENERIC_POOL entry to render it from.

    First entry wins. Two generics appear twice under different categories (ciprofloxacin
    as an oral antibiotic and an otic drop), and GENERIC_POOL lists the oral form first,
    which is the one an abbreviated discharge-list prescription means. Asserted in
    tests/test_synthetic_templates.py rather than assumed.
    """
    index: dict[str, PoolDrug] = {}
    for drug in GENERIC_POOL:
        index.setdefault(drug.generic, drug)
    return index


def resolve_abbreviation(abbreviation: DrugAbbreviation) -> PoolDrug:
    """The pool drug an abbreviation stands for. Raises if the pool no longer holds it, so
    a drug removed from GENERIC_POOL fails loudly instead of silently emptying this
    corpus."""
    drug = _generic_drug_index().get(abbreviation.generic)
    if drug is None:
        raise KeyError(
            f"abbreviation {abbreviation.surface!r} expands to {abbreviation.generic!r}, "
            "which is not in GENERIC_POOL"
        )
    return drug


def _sample_abbreviations(
    rng: random.Random, pool: list[DrugAbbreviation], k: int
) -> list[DrugAbbreviation]:
    """Up to k abbreviations, no two standing for the same drug -- "HCTZ" and "HCT" both
    mean hydrochlorothiazide and must never both appear as prescriptions in one document
    (the same within-document rule _sample_drugs enforces for full names)."""
    candidates = list(pool)
    rng.shuffle(candidates)
    chosen: list[DrugAbbreviation] = []
    used_keys: set[str] = set()
    for abbreviation in candidates:
        keys = dedup_keys(resolve_abbreviation(abbreviation))
        if keys & used_keys:
            continue
        chosen.append(abbreviation)
        used_keys |= keys
        if len(chosen) == k:
            break
    return chosen


def _render_abbreviation_discharge_list(rng: random.Random, list_range: _ListFamilyRange):
    """Discharge list written with abbreviated drug names, plus the three things that make
    abbreviations hard: the same letters used in a non-drug sense, a short all-caps token
    that is never a drug, and the full ingredient name restating a prescription already
    written in abbreviated form.

    Every document carries all four axes in ABBREVIATION_AXES by construction rather than
    by chance, so a 50-document corpus cannot drift into covering only the easy case.
    """
    b = _Builder()
    specs: list[_MedSpec] = []
    negatives: list[dict[str, Any]] = []
    b.add("Discharge Medications:\n")

    unambiguous = [a for a in ABBREVIATION_POOL if not a.ambiguous]
    ambiguous = [a for a in ABBREVIATION_POOL if a.ambiguous]
    # At least one ambiguous surface form per document; the rest unambiguous.
    chosen = _sample_abbreviations(rng, unambiguous, rng.randint(1, 3))
    chosen += _sample_abbreviations(rng, ambiguous, 1)
    rng.shuffle(chosen)

    line_number = 0
    for abbreviation in chosen:
        drug = resolve_abbreviation(abbreviation)
        line_number += 1
        b.add(f"{line_number}. ")
        # Rendered verbatim, never _cap()'d: "HCTZ".title() is "Hctz", and an abbreviation
        # that a document capitalizes differently from how prescribers write it would make
        # this corpus measure the wrong thing.
        drug_span = b.add(abbreviation.surface)
        b.add(" ")
        # Strength shown without any dosage/count text, so single-unit doses only -- see
        # _pick_dose's `count` argument.
        dose = _pick_dose(rng, drug, count=1)
        strength = dose.strength
        strength_span = None
        if strength is not None:
            strength_span = b.add(strength)
            b.add(" ")
        route = rng.choice(CATEGORY_PROFILES[drug.category].routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(rng, drug, dose)
        frequency_span = b.add(frequency)
        b.add("\n")
        specs.append(
            _MedSpec(
                drug_surface=abbreviation.surface,
                drug_span=drug_span,
                generic=abbreviation.generic,
                strength=strength,
                strength_span=strength_span,
                route=route,
                route_span=route_span,
                frequency=frequency,
                frequency_span=frequency_span,
                action=Action.START,
                setting=Setting.AT_DISCHARGE,
            )
        )

    # One inhaled medication, routed "INH" -- the route/drug collision (see
    # ROUTE_ONLY_ABBREVIATION). Rendered by full name so the only INH in the document is
    # unambiguously a route.
    inhaled = _pick_drug(rng, GENERIC_POOL, category=ROUTE_ONLY_ABBREVIATION_CATEGORY)
    inhaled_dose = _pick_dose(rng, inhaled)
    line_number += 1
    b.add(f"{line_number}. ")
    inhaled_span = b.add(_cap(inhaled.generic))
    b.add(" ")
    inhaled_dosage_span = b.add(inhaled_dose.dosage)
    b.add(" ")
    inhaled_route_span = b.add(ROUTE_ONLY_ABBREVIATION)
    b.add(" ")
    inhaled_frequency = _pick_frequency(rng, inhaled, inhaled_dose)
    inhaled_frequency_span = b.add(inhaled_frequency)
    b.add("\n")
    specs.append(
        _MedSpec(
            drug_surface=_cap(inhaled.generic),
            drug_span=inhaled_span,
            dosage=inhaled_dose.dosage,
            dosage_span=inhaled_dosage_span,
            route=ROUTE_ONLY_ABBREVIATION,
            route_span=inhaled_route_span,
            frequency=inhaled_frequency,
            frequency_span=inhaled_frequency_span,
            action=Action.START,
            setting=Setting.AT_DISCHARGE,
        )
    )

    # Non-drug senses of the ambiguous abbreviations this document actually prescribed, so
    # the collision is inside one document rather than merely inside the corpus -- PLUS one
    # ambiguous surface this document does NOT prescribe. Without that second kind, every
    # ambiguous surface would appear as a drug in exactly the documents where it appears as
    # a non-drug term, and "these letters are a drug somewhere in this document" would be a
    # free, always-correct shortcut.
    unprescribed = [a for a in ambiguous if a not in chosen]
    senses = [a for a in chosen if a.ambiguous]
    if unprescribed:
        senses.append(rng.choice(unprescribed))

    b.add("History: ")
    for abbreviation in senses:
        sense_span = b.add(rng.choice(abbreviation.non_drug_senses))
        negatives.append(
            {
                "text": b.text[sense_span[0] : sense_span[1]],
                "start": sense_span[0],
                "end": sense_span[1],
                "kind": "ambiguous_abbreviation",
            }
        )
        b.add(". ")
    for phrase in rng.sample(NON_DRUG_ABBREVIATION_PHRASES, rng.randint(1, 2)):
        phrase_span = b.add(phrase)
        negatives.append(
            {
                "text": phrase,
                "start": phrase_span[0],
                "end": phrase_span[1],
                "kind": "non_drug_abbreviation",
            }
        )
        b.add(". ")
    b.add("\n")

    # The full ingredient name restating one of the abbreviated prescriptions above.
    restated = rng.choice(chosen)
    b.add("Note: ")
    restated_span = b.add(_cap(restated.generic))
    b.add(" was held on admission and restarted at discharge.\n")
    negatives.append(
        {
            "text": b.text[restated_span[0] : restated_span[1]],
            "start": restated_span[0],
            "end": restated_span[1],
            "kind": "full_name_restatement",
        }
    )

    return b.text, specs, negatives


_RENDERERS: dict[str, Callable[[random.Random, _ListFamilyRange], tuple]] = {
    "discharge_numbered_list": _render_discharge_numbered_list,
    "continue_stop_sections": _render_continue_stop_sections,
    "narrative_plan": _render_narrative_plan,
    "ophthalmic_regimen": _render_ophthalmic_regimen,
    "allergy_and_home_meds": _render_allergy_and_home_meds,
    "discharge_table": _render_discharge_table,
    "steroid_taper": _render_steroid_taper,
    "soap_plan": _render_soap_plan,
    ABBREVIATION_FAMILY: _render_abbreviation_discharge_list,
}


def _rng_for(seed: int, family: str, index: int) -> random.Random:
    return random.Random(f"{seed}:{family}:{index}")


def _render_document(
    seed: int, family: str, index: int, split: str, doc_id: str, list_range: _ListFamilyRange
) -> dict[str, Any]:
    rng = _rng_for(seed, family, index)
    text, specs, negatives = _RENDERERS[family](rng, list_range)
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
    seed: int,
    n_documents: int,
    families: tuple[str, ...],
    split: str,
    doc_id_prefix: str,
    list_range: _ListFamilyRange | None = None,
) -> list[dict[str, Any]]:
    """Round-robin assigns documents across `families`, so document C (0-indexed,
    global) always maps to the same (family, index-within-family) pair no matter how
    large n_documents is -- raising n_documents only appends new documents.
    `list_range` defaults to params.yaml's committed range when omitted."""
    if list_range is None:
        list_range = _ListFamilyRange(DEFAULT_LIST_MIN_MEDICATIONS, DEFAULT_LIST_MAX_MEDICATIONS)
    docs = []
    family_counts: dict[str, int] = {family: 0 for family in families}
    for counter in range(n_documents):
        family = families[counter % len(families)]
        index = family_counts[family]
        family_counts[family] += 1
        doc_id = f"{doc_id_prefix}-{counter:04d}"
        docs.append(_render_document(seed, family, index, split, doc_id, list_range))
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
    chosen = _sample_drugs(med_rng, pool, 3)
    specs: list[_MedSpec] = []
    for i, drug in enumerate(chosen, start=1):
        profile = CATEGORY_PROFILES[drug.category]
        surface, generic = _surface(drug)
        b.add(f"{i}. ")
        drug_span = b.add(_cap(surface))
        b.add(" ")
        # Oral doses render strength alone (no dosage/count text), so a multi-unit
        # dose must be excluded here the same way it is in every other strength-only
        # renderer; inhaled doses always render their own dosage/count text ("2
        # puffs"), so no restriction is needed there.
        dose = _pick_dose(med_rng, drug, count=1 if drug.category == "oral" else None)
        strength = dosage = strength_span = dosage_span = None
        if dose.strength is not None:
            strength = dose.strength
            strength_span = b.add(strength)
            b.add(" ")
        else:
            dosage = dose.dosage
            dosage_span = b.add(dosage)
            b.add(" ")
        route = med_rng.choice(profile.routes)
        route_span = b.add(route)
        b.add(" ")
        frequency = _pick_frequency(med_rng, drug, dose)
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
    abbrev_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Counts per family, family-to-split map, seed, and a vocabulary hash -- no
    document text."""
    abbrev_docs = abbrev_docs or []
    return {
        "seed": seed,
        "pool_sha256": _pool_sha256(),
        "families": {
            "train": sorted(TRAIN_FAMILIES),
            "test": sorted(TEST_FAMILIES),
            # Outside the layout split: see ABBREVIATION_AXES.
            "abbrev": [ABBREVIATION_FAMILY],
        },
        "counts": {
            "train_documents": len(train_docs),
            "test_documents": len(test_docs),
            "invariance_documents": len(invariance_docs),
            "invariance_groups": len({d["invariance_group"] for d in invariance_docs}),
            "abbrev_documents": len(abbrev_docs),
            "train_by_family": _family_counts(train_docs),
            "test_by_family": _family_counts(test_docs),
        },
    }


def build_quality_report(
    train_docs: list[dict[str, Any]],
    test_docs: list[dict[str, Any]],
    invariance_docs: list[dict[str, Any]],
    abbrev_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    abbrev_docs = abbrev_docs or []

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
        "abbrev": _counts(abbrev_docs),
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
            (
                "The abbreviation corpus (documents_abbrev.jsonl) sits outside the layout "
                "train/test split and carries all of synthetic_templates.ABBREVIATION_AXES "
                "in every document by construction. It is a probe for abbreviated drug "
                "names, not a representative sample of anything."
            ),
            (
                "Synthetic documents may be used to TRAIN only in the V3 ablation "
                "(data/t5-mixed), and are never part of the frozen ADE/glaucoma "
                "evaluations. A model trained on this generator's output cannot be "
                "scored against this generator's output as evidence of generalization -- "
                "synthetic scores for such a model are reported, never used for model "
                "selection."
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
        "--n-abbreviation-documents",
        type=int,
        default=DEFAULT_N_ABBREVIATION_DOCUMENTS,
        help=(
            "Documents in the abbreviated-drug-name corpus (documents_abbrev.jsonl). A "
            "small probe set, outside the layout train/test split."
        ),
    )
    parser.add_argument(
        "--invariance-base-documents", type=int, default=DEFAULT_INVARIANCE_BASE_DOCUMENTS
    )
    parser.add_argument(
        "--list-min-medications",
        type=int,
        default=DEFAULT_LIST_MIN_MEDICATIONS,
        help=(
            "Minimum medications in a list-style family's primary list "
            "(discharge_numbered_list, continue_stop_sections' CONTINUE section, "
            "discharge_table, allergy_and_home_meds' home-meds section)."
        ),
    )
    parser.add_argument(
        "--list-max-medications",
        type=int,
        default=DEFAULT_LIST_MAX_MEDICATIONS,
        help="Maximum medications in a list-style family's primary list.",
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

    list_range = _ListFamilyRange(args.list_min_medications, args.list_max_medications)
    train_docs = generate_split(
        args.seed, args.n_train_documents, TRAIN_FAMILIES, "train", "synth-train", list_range
    )
    test_docs = generate_split(
        args.seed, args.n_test_documents, TEST_FAMILIES, "test", "synth-test", list_range
    )
    invariance_docs = generate_invariance(args.seed, args.invariance_base_documents, ages, sexes)
    # Its own split, outside the layout train/test families: this corpus probes abbreviated
    # drug names, not layout generalization (see synthetic_templates.ABBREVIATION_AXES).
    abbrev_docs = generate_split(
        args.seed,
        args.n_abbreviation_documents,
        (ABBREVIATION_FAMILY,),
        "abbrev",
        "synth-abbrev",
        list_range,
    )

    train_path = args.out / "documents_train.jsonl"
    test_path = args.out / "documents_test.jsonl"
    invariance_path = args.out / "invariance.jsonl"
    abbrev_path = args.out / "documents_abbrev.jsonl"
    manifest_path = args.out / "manifest.json"

    write_jsonl(train_path, train_docs)
    write_jsonl(test_path, test_docs)
    write_jsonl(invariance_path, invariance_docs)
    write_jsonl(abbrev_path, abbrev_docs)
    _write_json(
        manifest_path,
        build_manifest(args.seed, train_docs, test_docs, invariance_docs, abbrev_docs),
    )
    _write_json(
        args.quality_report,
        build_quality_report(train_docs, test_docs, invariance_docs, abbrev_docs),
    )

    logger.info(
        "Generated %d train, %d test, %d invariance, %d abbreviation documents",
        len(train_docs),
        len(test_docs),
        len(invariance_docs),
        len(abbrev_docs),
    )
    logger.info(
        "Wrote %s, %s, %s, %s, %s, %s",
        train_path,
        test_path,
        invariance_path,
        abbrev_path,
        manifest_path,
        args.quality_report,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
