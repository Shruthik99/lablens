"""Notation and drug-pool vocabulary for the synthetic discharge-document generator
(`lablens.synthetic_data`). Pure data -- no I/O, no randomness -- so every constant here
is directly unit-testable (see tests/test_synthetic_templates.py).

Drug pool provenance: every name below was chosen from general knowledge of commonly
prescribed US medications, organized by route/category (oral, ophthalmic, otic,
topical, inhaled, subcutaneous/injectable) -- never by reading drug names out of
data/ade or data/glaucoma. tests/test_synthetic_templates.py verifies every `generic` in
GENERIC_POOL exists in src/lablens/resources/rxnorm_lexicon.tsv with tty IN or PIN,
every `generic` in BRAND_POOL exists with tty BN, and every BRAND_POOL entry's
`generic` field names a real GENERIC_POOL entry -- so a lexicon rebuild that drops one
of these names fails CI instead of silently degrading the data. How much these pool
names overlap the ADE/glaucoma evaluation sets is reported by `make
synthetic-pool-overlap` (lablens.synthetic_data.count_pool_overlap), never enforced here
or in any test.

Dosing is per-drug, not per-category, at every level -- strength, physical form, and
unit count are authored TOGETHER as one `Dose` per real/common way a drug is actually
taken, never combined independently. A category-wide vocabulary ("any oral drug may
render any of these strengths with any of these dosage forms") produces clinically
impossible combinations: losartan does not come in 40 mg, spironolactone is a tablet
not a capsule, and "2 tablets" of a drug's own highest strength is not how more of it is
normally given -- amlodipine is always exactly one tablet, while a drug like
acetaminophen is commonly two tablets specifically because its lower marketed strength
(325 mg) makes 2x325 mg a standard dose, not because any strength can be doubled.
`usual_max_single_dose()` gives the per-drug ceiling an authored Dose's strength*count
must respect (tests/test_synthetic_templates.py); it defaults to the highest strength
already listed for that drug (automatically correct whenever every dose uses count=1)
and is only overridden explicitly for the few drugs where a lower strength taken as
multiple units reaches a legitimately higher total (magnesium oxide, calcium
carbonate).

Drugs that are clinically interchangeable with each other (two antibiotics, two
antipsychotics, two statins, ...) share a `drug_class`; the generator excludes a whole
class once one of its members is used in a document, not just the one generic picked
(synthetic_data._dedup_key) -- so a document never carries two drugs that would read as
a redundant/duplicated prescription, except a taper's own repeated steps. A drug with no
declared class (`drug_class=None`) is only deduplicated against its own brand/generic
forms, not against an unrelated drug; classes are declared only for groups where two
members together would read as an obvious redundancy, not for every drug that happens to
share a broad therapeutic area (e.g. different diuretic classes, or aspirin +
clopidogrel, are real, commonly *intentional* combinations and are deliberately left
unclassified).

Frequencies are also per-drug: `frequencies` (scheduled, non-PRN) and `prn_frequencies`
(PRN-flavored, non-empty only for drugs genuinely used PRN in practice -- rescue
inhalers, analgesics, antiemetics, sedative/anxiolytics, laxatives, epinephrine for
anaphylaxis; never a scheduled controller like an inhaled corticosteroid or a
maintenance antihypertensive). A drug not included here was deliberately dropped rather
than guessed at: combination-only products (hydrocodone, the sulfa/trimethoprim pair,
triple-antibiotic otic neomycin), drugs whose dosing didn't fit this module's simple
one-route model with confidence (fentanyl's transdermal/buccal mcg dosing,
nitroglycerin's sublingual route, ranitidine post-recall), and dual-indication drugs
whose correct frequency depends on indication in a way this generator can't represent
(sildenafil/tadalafil's PRN-ED vs. scheduled-PAH/BPH use).

Routes are still category-level in CATEGORY_PROFILES -- unlike strength/form/count/
frequency, a route genuinely is shared across a whole category (every oral drug can be
"PO" or "by mouth").

Notation vocabulary (routes, frequencies, strengths, forms, tapers) is authored from
general US prescribing convention. It is deliberately NOT derived from
`extract_rules.py`'s regexes (_STRENGTH_RE, _ROUTE_RE, _FREQUENCY_RE, ...) -- doing that
would make this set solvable by construction and measure nothing -- and NOT derived from
the ADE Corpus v2 or Glaucoma_Med_Dataset gold labels. It is a deliberate *superset* of
what extract_rules.py parses today: `%` strengths, ophthalmic/otic routes, and tapers
are all notation extract_rules.py cannot handle, and that gap is the point of this
dataset.

The train/test split in TEMPLATE_FAMILIES is over document LAYOUT only. Every notation
axis in NOTATION_AXES appears in documents from both splits (see
tests/test_synthetic_data.py's coverage test) -- only the surrounding document structure
is unseen in the held-out split. That is what makes a score gap on the held-out set
attributable to layout generalization rather than to notation the generator simply
never produced on one side.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --- Drug pool -------------------------------------------------------------------

_NUMERIC_RE = re.compile(r"[-+]?\d*\.?\d+")


def _parse_numeric(value: str | None) -> float | None:
    """Leading numeric value of a strength string ("400 mg" -> 400.0), or None for a
    percent concentration (a drop/application count doesn't scale a `%` the way it
    scales an mg/mcg/mEq/IU dose) or no strength at all."""
    if value is None or "%" in value:
        return None
    match = _NUMERIC_RE.search(value)
    return float(match.group()) if match else None


@dataclass(frozen=True)
class Dose:
    """One real, specific way a drug is actually taken: a physical form, how many
    units make up one administration, and (when applicable) the per-UNIT strength --
    authored together as a single fact, never built by pairing an independently
    chosen strength with an independently chosen count. `dosage` is the fully
    rendered phrase ("2 tablets", "1 drop", "apply a thin layer"); `form`/`count` are
    the structured fields a consumer checks against the drug's allowed set.

    `frequencies`/`prn_frequencies` are an override for THIS dose specifically (e.g.
    fexofenadine 180 mg is once daily, but 60 mg is BID -- the same drug, two
    different strengths, two different correct frequencies). Leave both empty to
    fall back to the drug's own `frequencies`/`prn_frequencies` (the common case,
    where every strength of a drug is dosed the same way) -- use
    `dose_frequencies`/`dose_prn_frequencies`/`all_dose_frequencies` to resolve the
    effective set, never these fields directly."""

    dosage: str
    form: str
    count: int = 1
    strength: str | None = None
    frequencies: tuple[str, ...] = ()
    prn_frequencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoolDrug:
    """One prescribable pool entry, with its own real-world dosing.

    `generic` is the exact RxNorm lexicon name used both for rendering (generic-only
    entries) and for grounding a brand mention (`SyntheticMedication.generic`).
    `brand`, when set, is the exact RxNorm BN lexicon name rendered as the surface form
    instead of `generic`. `category` selects the routes in CATEGORY_PROFILES
    appropriate for this entry. `taperable` marks the three oral steroids the
    generator may render as a multi-step taper (see TAPER_SCHEDULES); their own
    `doses`/`frequencies` below are what they render as when picked *outside* a taper
    context (e.g. a plain maintenance dose in a numbered list).

    `doses`: every real/common (form, count, strength) combination for this drug (see
    the module docstring). `frequencies`/`prn_frequencies`: this drug's DEFAULT
    scheduled vs. PRN dosing patterns, used by any Dose that doesn't declare its own
    override -- see the module docstring for the PRN-eligibility rule and Dose's
    docstring for the per-strength override.
    `drug_class`: shared key for "clinically interchangeable, don't duplicate in one
    document" grouping; None means only this drug's own brand/generic forms count as
    a duplicate of each other. `max_single_dose_value` overrides the automatic
    strength*count ceiling (see `usual_max_single_dose`) only when a dose legitimately
    reaches a higher total than this drug's own highest single-count strength.
    `max_daily_dose_value` is the drug's well-established maximum total daily dose
    (same unit as its strengths), checked against strength*count*times-per-day for
    every dose/frequency combination (see `times_per_day`); None when no such ceiling
    is well established for this drug (most drugs are dosed once or twice daily well
    under any ceiling, or are titrated per-patient without one universal number).
    """

    generic: str
    category: str
    brand: str | None = None
    taperable: bool = False
    doses: tuple[Dose, ...] = ()
    frequencies: tuple[str, ...] = ()
    prn_frequencies: tuple[str, ...] = ()
    drug_class: str | None = None
    max_single_dose_value: float | None = None
    max_daily_dose_value: float | None = None


def dose_frequencies(drug: PoolDrug, dose: Dose) -> tuple[str, ...]:
    """Scheduled (non-PRN) frequencies valid for THIS specific dose: its own override
    if it declares one, else the drug's shared default. Never the drug's pooled set
    across every strength -- see Dose's docstring."""
    return dose.frequencies or drug.frequencies


def dose_prn_frequencies(drug: PoolDrug, dose: Dose) -> tuple[str, ...]:
    """PRN frequencies valid for THIS specific dose -- see `dose_frequencies`."""
    return dose.prn_frequencies or drug.prn_frequencies


def all_dose_frequencies(drug: PoolDrug, dose: Dose) -> tuple[str, ...]:
    """Every frequency pattern THIS dose may render with, scheduled and PRN combined."""
    return dose_frequencies(drug, dose) + dose_prn_frequencies(drug, dose)


def is_dose_prn_capable(drug: PoolDrug, dose: Dose) -> bool:
    return bool(dose_prn_frequencies(drug, dose))


def is_prn_capable(drug: PoolDrug) -> bool:
    """Whether at least one of this drug's doses is PRN-capable -- used to filter a
    drug pool down to PRN-appropriate drugs before a specific dose is picked (see
    lablens.synthetic_data._pick_drug's prn= filter). Picking the PRN-eligible dose
    itself is a separate, later step (`is_dose_prn_capable`) -- a drug can be
    PRN-capable at one strength and not another."""
    return any(is_dose_prn_capable(drug, dose) for dose in drug.doses)


# Doses-per-day implied by a frequency string, for the daily-max-dose check
# (`exceeds_daily_max`). A range like "q4-6h PRN" uses its most frequent end (q4h),
# per policy: the check is about what a patient *could* take, not what's typical.
# A bare "PRN"/indication-only phrase ("as needed for allergic reaction") states no
# interval and is deliberately absent -- `times_per_day` returns None for it, which
# excludes it from the check entirely rather than assuming a number.
_TIMES_PER_DAY: dict[str, int] = {
    "daily": 1,
    "QHS": 1,
    "QHS PRN": 1,
    "BID": 2,
    "TID": 3,
    "QID": 4,
    "q8h": 3,
    "q8h PRN": 3,
    "q6h": 4,
    "q6h PRN": 4,
    "q6-8h PRN": 4,
    "q4h": 6,
    "q4h PRN": 6,
    "q4-6h PRN": 6,
}


def times_per_day(frequency: str) -> int | None:
    return _TIMES_PER_DAY.get(frequency)


def exceeds_daily_max(drug: PoolDrug, dose: Dose, frequency: str) -> bool | None:
    """True if taking `dose` at `frequency` would exceed this drug's
    `max_daily_dose_value`. None (not checkable, not a violation) when the drug has
    no established daily max, the frequency's doses-per-day isn't known, or the dose
    has no numeric strength (e.g. a `%` concentration or a bare inhaler)."""
    if drug.max_daily_dose_value is None:
        return None
    per_day = times_per_day(frequency)
    if per_day is None:
        return None
    strength_value = _parse_numeric(dose.strength)
    if strength_value is None:
        return None
    return strength_value * dose.count * per_day > drug.max_daily_dose_value


def dedup_keys(drug: PoolDrug) -> frozenset[str]:
    """Every key that counts as "the same drug" as this one, for within-document
    deduplication: always its own generic name (so a brand and its own generic count
    as one, and so do the SAME generic appearing under two different categories --
    e.g. ciprofloxacin is both an oral antibiotic and an otic drop, with different
    `drug_class` values), plus its `drug_class` when set (so clinically
    interchangeable drugs count as one too -- two antibiotics, two antipsychotics).
    Two drugs are duplicates of each other if `dedup_keys` overlaps at all."""
    keys = {drug.generic}
    if drug.drug_class:
        keys.add(drug.drug_class)
    return frozenset(keys)


def usual_max_single_dose(drug: PoolDrug) -> float | None:
    """The per-drug ceiling any authored Dose's strength*count must respect (see the
    module docstring). None if the drug has no numeric-strength doses at all (e.g. a
    bare inhaler, or a drug whose doses are all percent concentrations)."""
    if drug.max_single_dose_value is not None:
        return drug.max_single_dose_value
    values = [v for dose in drug.doses if (v := _parse_numeric(dose.strength)) is not None]
    return max(values) if values else None


@dataclass(frozen=True)
class CategoryProfile:
    """Route notation shared across a drug category -- unlike strength/form/count,
    a route genuinely is category-level (every oral drug can be "PO" or "by mouth").
    See the module docstring for why strength/form/count/frequency are per-drug."""

    routes: tuple[str, ...]


CATEGORY_PROFILES: dict[str, CategoryProfile] = {
    "oral": CategoryProfile(routes=("PO", "by mouth", "p.o.")),
    # Eye drops: OU/OS/OD routes -- extract_rules.py has no pattern for them.
    "ophthalmic": CategoryProfile(routes=("OU", "OS", "OD")),
    # Ear drops: AU/AS/AD routes, also absent from extract_rules.py.
    "otic": CategoryProfile(routes=("AU", "AS", "AD")),
    "topical": CategoryProfile(routes=("topical", "apply to affected area")),
    "inhaled": CategoryProfile(routes=("INH", "inhaled")),
    "subcut": CategoryProfile(routes=("SC", "subcut", "subcutaneous")),
}

# Oral steroids the generator may render as a multi-step taper (steroid_taper and the
# simple taper inside continue_stop_sections -- see TEMPLATE_FAMILIES). Doses are
# drug-specific: dexamethasone and methylprednisolone are dosed at a fraction of
# prednisone's mg-for-mg range (they're more potent per mg), so a shared schedule
# across all three would be clinically wrong for two of them.
TAPERABLE_GENERICS = frozenset({"prednisone", "methylprednisolone", "dexamethasone"})

TAPER_SCHEDULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "prednisone": (
        ("40 mg", "20 mg"),
        ("40 mg", "20 mg", "10 mg"),
        ("60 mg", "40 mg", "20 mg", "10 mg"),
    ),
    "methylprednisolone": (
        ("16 mg", "8 mg"),
        ("24 mg", "16 mg", "8 mg"),
        ("32 mg", "16 mg", "8 mg", "4 mg"),
    ),
    "dexamethasone": (
        ("4 mg", "2 mg"),
        ("6 mg", "3 mg", "1.5 mg"),
        ("8 mg", "4 mg", "2 mg", "1 mg"),
    ),
}
TAPER_STEP_DURATIONS: tuple[str, ...] = ("x 3 days", "x 5 days", "x 7 days")


def _tab(
    *strengths: str, freq: tuple[str, ...] = (), prn: tuple[str, ...] = ()
) -> tuple[Dose, ...]:
    """One-tablet-each Dose for every listed strength -- the overwhelmingly common
    case: a drug taken as a single tablet of whichever strength was prescribed.
    `freq`/`prn` apply to every strength passed; call this once per strength (or use
    a bare `Dose(...)` literal) when different strengths need different frequencies
    -- see Dose's docstring."""
    return tuple(Dose("1 tablet", "tablet", 1, s, freq, prn) for s in strengths)


def _cap_dose(
    *strengths: str, freq: tuple[str, ...] = (), prn: tuple[str, ...] = ()
) -> tuple[Dose, ...]:
    """One-capsule-each Dose for every listed strength."""
    return tuple(Dose("1 capsule", "capsule", 1, s, freq, prn) for s in strengths)


def _drop(*strengths: str) -> tuple[Dose, ...]:
    """One-drop-each Dose for every listed strength -- real ophthalmic instructions
    are reliably "1 drop" per affected eye per dose; multi-drop dosing is not
    standard practice the way it legitimately is for otic drops."""
    return tuple(Dose("1 drop", "drop", 1, s) for s in strengths)


GENERIC_POOL: tuple[PoolDrug, ...] = (
    # --- oral: cardiovascular / renal / metabolic, scheduled only, 1 tablet -------
    PoolDrug(
        "lisinopril",
        "oral",
        doses=_tab("5 mg", "10 mg", "20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="renin_angiotensin",
    ),
    PoolDrug(
        "amlodipine",
        "oral",
        doses=_tab("2.5 mg", "5 mg", "10 mg"),
        frequencies=("daily",),
        drug_class="calcium_channel_blocker",
    ),
    PoolDrug(
        "losartan",
        "oral",
        doses=_tab("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
        drug_class="renin_angiotensin",
    ),
    PoolDrug(
        "metoprolol",
        "oral",
        doses=_tab("25 mg", "50 mg", "100 mg"),
        frequencies=("daily", "BID"),
        drug_class="beta_blocker",
    ),
    PoolDrug(
        "carvedilol",
        "oral",
        doses=_tab("3.125 mg", "6.25 mg", "12.5 mg", "25 mg"),
        frequencies=("BID",),
        drug_class="beta_blocker",
    ),
    PoolDrug(
        "hydrochlorothiazide",
        "oral",
        doses=_tab("12.5 mg", "25 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "furosemide",
        "oral",
        doses=_tab("20 mg", "40 mg", "80 mg"),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "spironolactone", "oral", doses=_tab("25 mg", "50 mg", "100 mg"), frequencies=("daily",)
    ),
    PoolDrug("digoxin", "oral", doses=_tab("0.125 mg", "0.25 mg"), frequencies=("daily",)),
    PoolDrug("amiodarone", "oral", doses=_tab("100 mg", "200 mg"), frequencies=("daily",)),
    PoolDrug(
        "diltiazem",
        "oral",
        doses=_tab("120 mg", "180 mg", "240 mg", "300 mg"),
        frequencies=("daily",),
        drug_class="calcium_channel_blocker",
    ),
    PoolDrug(
        "isosorbide mononitrate",
        "oral",
        doses=_tab("30 mg", "60 mg", "120 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "warfarin",
        "oral",
        doses=_tab("1 mg", "2 mg", "2.5 mg", "5 mg", "7.5 mg", "10 mg"),
        frequencies=("daily",),
    ),
    PoolDrug("clopidogrel", "oral", doses=_tab("75 mg"), frequencies=("daily",)),
    PoolDrug(
        "apixaban",
        "oral",
        doses=_tab("2.5 mg", "5 mg"),
        frequencies=("BID",),
        drug_class="doac",
    ),
    PoolDrug(
        "rivaroxaban",
        "oral",
        doses=_tab("10 mg", "15 mg", "20 mg"),
        frequencies=("daily",),
        drug_class="doac",
    ),
    PoolDrug("aspirin", "oral", doses=_tab("81 mg", "325 mg"), frequencies=("daily",)),
    PoolDrug(
        "atorvastatin",
        "oral",
        doses=_tab("10 mg", "20 mg", "40 mg", "80 mg"),
        frequencies=("QHS", "daily"),
        drug_class="statin",
    ),
    PoolDrug(
        "simvastatin",
        "oral",
        doses=_tab("10 mg", "20 mg", "40 mg"),
        frequencies=("QHS",),
        drug_class="statin",
    ),
    PoolDrug(
        "rosuvastatin",
        "oral",
        doses=_tab("5 mg", "10 mg", "20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="statin",
    ),
    PoolDrug(
        "pravastatin",
        "oral",
        doses=_tab("10 mg", "20 mg", "40 mg", "80 mg"),
        frequencies=("daily",),
        drug_class="statin",
    ),
    PoolDrug("sitagliptin", "oral", doses=_tab("25 mg", "50 mg", "100 mg"), frequencies=("daily",)),
    PoolDrug("empagliflozin", "oral", doses=_tab("10 mg", "25 mg"), frequencies=("daily",)),
    PoolDrug(
        "glipizide",
        "oral",
        doses=_tab("5 mg", "10 mg"),
        frequencies=("BID",),
        drug_class="sulfonylurea",
    ),
    PoolDrug(
        "glyburide",
        "oral",
        doses=_tab("2.5 mg", "5 mg"),
        frequencies=("daily",),
        drug_class="sulfonylurea",
    ),
    PoolDrug("metformin", "oral", doses=_tab("500 mg", "850 mg", "1000 mg"), frequencies=("BID",)),
    PoolDrug(
        "levothyroxine",
        "oral",
        doses=_tab("25 mcg", "50 mcg", "75 mcg", "88 mcg", "100 mcg", "125 mcg", "150 mcg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "omeprazole",
        "oral",
        doses=_cap_dose("20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="ppi",
    ),
    PoolDrug(
        "pantoprazole",
        "oral",
        doses=_tab("20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="ppi",
    ),
    PoolDrug(
        "esomeprazole",
        "oral",
        doses=_cap_dose("20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="ppi",
    ),
    PoolDrug(
        "lansoprazole",
        "oral",
        doses=_cap_dose("15 mg", "30 mg"),
        frequencies=("daily",),
        drug_class="ppi",
    ),
    PoolDrug("famotidine", "oral", doses=_tab("20 mg", "40 mg"), frequencies=("daily", "BID")),
    PoolDrug(
        "potassium chloride",
        "oral",
        doses=(
            Dose("1 tablet", "tablet", 1, "20 mEq"),
            Dose("2 tablets", "tablet", 2, "10 mEq"),
        ),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "magnesium oxide",
        "oral",
        doses=(
            Dose("1 tablet", "tablet", 1, "400 mg"),
            Dose("2 tablets", "tablet", 2, "400 mg"),
        ),
        frequencies=("daily",),
        max_single_dose_value=800,
    ),
    PoolDrug("ferrous sulfate", "oral", doses=_tab("325 mg"), frequencies=("daily",)),
    PoolDrug(
        "calcium carbonate",
        "oral",
        doses=(
            Dose("1 tablet", "tablet", 1, "500 mg"),
            Dose("1 tablet", "tablet", 1, "600 mg"),
            Dose("2 tablets", "tablet", 2, "500 mg"),
        ),
        frequencies=("BID", "TID"),
        max_single_dose_value=1200,
    ),
    PoolDrug("vitamin d", "oral", doses=_cap_dose("1000 IU", "2000 IU"), frequencies=("daily",)),
    PoolDrug("folic acid", "oral", doses=_tab("1 mg"), frequencies=("daily",)),
    # --- oral: analgesics / antiemetics / laxatives, mostly PRN-capable -----------
    PoolDrug(
        "acetaminophen",
        "oral",
        doses=(
            Dose("1 tablet", "tablet", 1, "500 mg"),
            Dose("1 tablet", "tablet", 1, "650 mg"),
            Dose("2 tablets", "tablet", 2, "325 mg"),
            # 1000 mg is not a single marketed tablet -- reached as 2 x 500 mg
            # instead. At this higher per-dose total, only q6h-or-less-frequent
            # dosing stays within the 4 g/day ceiling (4 x 1000 mg = 4000 mg,
            # exactly at the limit); q4-6h PRN's faster end would not.
            Dose(
                "2 tablets",
                "tablet",
                2,
                "500 mg",
                frequencies=("q6h",),
                prn_frequencies=("PRN", "q6h PRN"),
            ),
        ),
        prn_frequencies=("PRN", "q6h PRN", "q4-6h PRN"),
        # 1000 mg (2 x 500 mg) is itself a legitimate usual single dose ("extra
        # strength"), not a doubling of the drug's own highest single-tablet
        # strength (650 mg) -- same reasoning as magnesium oxide/calcium carbonate.
        max_single_dose_value=1000,
        max_daily_dose_value=4000,
    ),
    PoolDrug(
        "ibuprofen",
        "oral",
        doses=(
            *_tab("400 mg", "600 mg", "800 mg"),
            Dose("2 tablets", "tablet", 2, "200 mg"),
        ),
        prn_frequencies=("PRN", "q6h PRN", "q6-8h PRN"),
        drug_class="nsaid",
        max_daily_dose_value=3200,
    ),
    PoolDrug(
        "naproxen",
        "oral",
        doses=_tab("220 mg", "250 mg", "375 mg", "500 mg"),
        frequencies=("BID",),
        prn_frequencies=("PRN",),
        drug_class="nsaid",
        max_daily_dose_value=1500,
    ),
    PoolDrug(
        "meloxicam",
        "oral",
        doses=_tab("7.5 mg", "15 mg"),
        frequencies=("daily",),
        drug_class="nsaid",
    ),
    PoolDrug(
        "tramadol",
        "oral",
        doses=_tab("50 mg", "100 mg"),
        prn_frequencies=("PRN", "q4-6h PRN"),
        drug_class="opioid",
    ),
    PoolDrug(
        "oxycodone",
        "oral",
        doses=_tab("5 mg", "10 mg", "15 mg", "20 mg"),
        prn_frequencies=("PRN", "q4-6h PRN"),
        drug_class="opioid",
    ),
    PoolDrug(
        "morphine",
        "oral",
        doses=_tab("15 mg", "30 mg"),
        prn_frequencies=("PRN", "q4h PRN"),
        drug_class="opioid",
    ),
    PoolDrug(
        "diphenhydramine",
        "oral",
        doses=_cap_dose("25 mg", "50 mg"),
        frequencies=("QHS",),
        prn_frequencies=("PRN", "q6h PRN"),
        max_daily_dose_value=300,
    ),
    PoolDrug("docusate", "oral", doses=_cap_dose("100 mg"), frequencies=("BID",)),
    PoolDrug(
        "bisacodyl",
        "oral",
        doses=_tab("5 mg", "10 mg"),
        frequencies=("daily",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "polyethylene glycol 3350",
        "oral",
        doses=(Dose("1 packet", "packet", 1, "17 g"),),
        frequencies=("daily",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "ondansetron",
        "oral",
        doses=_tab("4 mg", "8 mg"),
        prn_frequencies=("PRN", "q8h PRN"),
    ),
    PoolDrug(
        "promethazine",
        "oral",
        doses=_tab("12.5 mg", "25 mg"),
        prn_frequencies=("PRN", "q6h PRN"),
    ),
    PoolDrug(
        "metoclopramide",
        "oral",
        doses=_tab("5 mg", "10 mg"),
        frequencies=("QID",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "cyclobenzaprine",
        "oral",
        doses=_tab("5 mg", "10 mg"),
        frequencies=("TID",),
        prn_frequencies=("PRN",),
    ),
    # --- oral: psych / sedative-hypnotic, some PRN-capable ------------------------
    PoolDrug(
        "trazodone",
        "oral",
        doses=_tab("50 mg", "100 mg", "150 mg"),
        frequencies=("QHS",),
    ),
    PoolDrug(
        "sertraline",
        "oral",
        doses=_tab("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
        drug_class="serotonergic_antidepressant",
    ),
    PoolDrug(
        "citalopram",
        "oral",
        doses=_tab("10 mg", "20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="serotonergic_antidepressant",
    ),
    PoolDrug(
        "escitalopram",
        "oral",
        doses=_tab("5 mg", "10 mg", "20 mg"),
        frequencies=("daily",),
        drug_class="serotonergic_antidepressant",
    ),
    PoolDrug(
        "duloxetine",
        "oral",
        doses=_cap_dose("20 mg", "30 mg", "60 mg"),
        frequencies=("daily",),
        drug_class="serotonergic_antidepressant",
    ),
    PoolDrug(
        "venlafaxine",
        "oral",
        doses=_cap_dose("37.5 mg", "75 mg", "150 mg"),
        frequencies=("daily",),
        drug_class="serotonergic_antidepressant",
    ),
    PoolDrug(
        "bupropion",
        "oral",
        # Immediate-release (100 mg) is BID/TID; sustained/extended-release (150 mg,
        # 300 mg) is daily or BID -- "100 mg daily" is not a real regimen.
        doses=(
            Dose("1 tablet", "tablet", 1, "100 mg", frequencies=("BID", "TID")),
            Dose("1 tablet", "tablet", 1, "150 mg", frequencies=("daily", "BID")),
            Dose("1 tablet", "tablet", 1, "300 mg", frequencies=("daily",)),
        ),
        max_daily_dose_value=450,
    ),
    PoolDrug(
        "quetiapine",
        "oral",
        doses=_tab("25 mg", "50 mg", "100 mg", "200 mg"),
        frequencies=("QHS",),
        drug_class="antipsychotic",
    ),
    PoolDrug(
        "risperidone",
        "oral",
        doses=_tab("0.5 mg", "1 mg", "2 mg"),
        frequencies=("daily",),
        drug_class="antipsychotic",
    ),
    PoolDrug(
        "olanzapine",
        "oral",
        doses=_tab("2.5 mg", "5 mg", "10 mg"),
        frequencies=("QHS",),
        drug_class="antipsychotic",
    ),
    PoolDrug("lithium", "oral", doses=_cap_dose("300 mg", "450 mg"), frequencies=("BID",)),
    PoolDrug("valproic acid", "oral", doses=_cap_dose("250 mg", "500 mg"), frequencies=("BID",)),
    PoolDrug(
        "levetiracetam",
        "oral",
        doses=_tab("250 mg", "500 mg", "750 mg", "1000 mg"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "lamotrigine",
        "oral",
        doses=_tab("25 mg", "50 mg", "100 mg", "200 mg"),
        frequencies=("BID",),
    ),
    PoolDrug("phenytoin", "oral", doses=_cap_dose("100 mg"), frequencies=("TID",)),
    PoolDrug(
        "alprazolam",
        "oral",
        doses=_tab("0.25 mg", "0.5 mg", "1 mg"),
        frequencies=("TID",),
        prn_frequencies=("PRN",),
        drug_class="benzodiazepine",
    ),
    PoolDrug(
        "lorazepam",
        "oral",
        doses=_tab("0.5 mg", "1 mg", "2 mg"),
        frequencies=("BID", "TID"),
        prn_frequencies=("PRN",),
        drug_class="benzodiazepine",
    ),
    PoolDrug(
        "clonazepam",
        "oral",
        doses=_tab("0.5 mg", "1 mg", "2 mg"),
        frequencies=("BID",),
        drug_class="benzodiazepine",
    ),
    PoolDrug(
        "diazepam",
        "oral",
        doses=_tab("2 mg", "5 mg", "10 mg"),
        frequencies=("BID", "TID"),
        prn_frequencies=("PRN",),
        drug_class="benzodiazepine",
    ),
    PoolDrug(
        "zolpidem",
        "oral",
        doses=_tab("5 mg", "10 mg"),
        prn_frequencies=("QHS PRN",),
    ),
    # --- oral: steroids outside a taper (plain maintenance dose) ------------------
    PoolDrug(
        "prednisone",
        "oral",
        taperable=True,
        doses=_tab("5 mg", "10 mg", "20 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "methylprednisolone",
        "oral",
        taperable=True,
        doses=_tab("4 mg", "8 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "dexamethasone",
        "oral",
        taperable=True,
        doses=_tab("0.5 mg", "1 mg", "2 mg"),
        frequencies=("daily",),
    ),
    # --- oral: allergy ------------------------------------------------------------
    PoolDrug("montelukast", "oral", doses=_tab("10 mg"), frequencies=("QHS",)),
    PoolDrug("loratadine", "oral", doses=_tab("10 mg"), frequencies=("daily",)),
    PoolDrug("cetirizine", "oral", doses=_tab("5 mg", "10 mg"), frequencies=("daily",)),
    PoolDrug(
        "fexofenadine",
        "oral",
        # 60 mg is BID; 180 mg is the once-daily strength -- not interchangeable.
        doses=(
            Dose("1 tablet", "tablet", 1, "60 mg", frequencies=("BID",)),
            Dose("1 tablet", "tablet", 1, "180 mg", frequencies=("daily",)),
        ),
    ),
    # --- oral: antibiotics / antivirals / antifungals, scheduled, short course ----
    PoolDrug(
        "amoxicillin",
        "oral",
        doses=_cap_dose("250 mg", "500 mg", "875 mg"),
        frequencies=("BID", "TID"),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "azithromycin",
        "oral",
        doses=_tab("250 mg", "500 mg"),
        frequencies=("daily",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "ciprofloxacin",
        "oral",
        doses=_tab("250 mg", "500 mg", "750 mg"),
        frequencies=("BID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "levofloxacin",
        "oral",
        doses=_tab("250 mg", "500 mg", "750 mg"),
        frequencies=("daily",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "doxycycline",
        "oral",
        doses=(
            Dose("1 capsule", "capsule", 1, "100 mg"),
            Dose("2 capsules", "capsule", 2, "50 mg"),
        ),
        frequencies=("BID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "cephalexin",
        "oral",
        doses=_cap_dose("250 mg", "500 mg"),
        frequencies=("QID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "clindamycin",
        "oral",
        doses=_cap_dose("150 mg", "300 mg", "450 mg"),
        frequencies=("QID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "metronidazole",
        "oral",
        doses=_tab("250 mg", "500 mg"),
        frequencies=("TID", "BID"),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "nitrofurantoin",
        "oral",
        doses=_cap_dose("50 mg", "100 mg"),
        frequencies=("BID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "fluconazole", "oral", doses=_tab("100 mg", "150 mg", "200 mg"), frequencies=("daily",)
    ),
    PoolDrug("valacyclovir", "oral", doses=_tab("500 mg", "1000 mg"), frequencies=("BID",)),
    PoolDrug("oseltamivir", "oral", doses=_cap_dose("75 mg"), frequencies=("BID",)),
    # --- oral: other chronic maintenance -------------------------------------------
    PoolDrug(
        "hydroxychloroquine",
        "oral",
        doses=_tab("200 mg"),
        frequencies=("daily", "BID"),
    ),
    PoolDrug("allopurinol", "oral", doses=_tab("100 mg", "300 mg"), frequencies=("daily",)),
    PoolDrug("finasteride", "oral", doses=_tab("5 mg"), frequencies=("daily",)),
    PoolDrug("tamsulosin", "oral", doses=_cap_dose("0.4 mg", "0.8 mg"), frequencies=("QHS",)),
    PoolDrug(
        "gabapentin",
        "oral",
        doses=(
            *_cap_dose("100 mg", "300 mg", "400 mg"),
            *_tab("600 mg", "800 mg"),
            Dose("2 capsules", "capsule", 2, "300 mg"),
        ),
        frequencies=("TID",),
    ),
    # --- ophthalmic: all scheduled, never PRN, always exactly 1 drop --------------
    PoolDrug(
        "latanoprost",
        "ophthalmic",
        doses=_drop("0.005%"),
        frequencies=("QHS",),
        drug_class="ophthalmic_prostaglandin",
    ),
    PoolDrug(
        "travoprost",
        "ophthalmic",
        doses=_drop("0.004%"),
        frequencies=("QHS",),
        drug_class="ophthalmic_prostaglandin",
    ),
    PoolDrug(
        "bimatoprost",
        "ophthalmic",
        doses=_drop("0.01%", "0.03%"),
        frequencies=("QHS",),
        drug_class="ophthalmic_prostaglandin",
    ),
    PoolDrug("timolol", "ophthalmic", doses=_drop("0.25%", "0.5%"), frequencies=("BID",)),
    PoolDrug(
        "brimonidine",
        "ophthalmic",
        doses=_drop("0.1%", "0.15%", "0.2%"),
        frequencies=("TID",),
    ),
    PoolDrug("dorzolamide", "ophthalmic", doses=_drop("2%"), frequencies=("TID",)),
    PoolDrug("pilocarpine", "ophthalmic", doses=_drop("1%", "2%", "4%"), frequencies=("QID",)),
    PoolDrug(
        "prednisolone acetate",
        "ophthalmic",
        doses=_drop("1%"),
        frequencies=("QID",),
    ),
    # Ophthalmic erythromycin is dispensed as an OINTMENT, not drops.
    PoolDrug(
        "erythromycin",
        "ophthalmic",
        doses=(Dose("apply a small ribbon", "apply", 1, "0.5%"),),
        frequencies=("BID",),
    ),
    PoolDrug("tobramycin", "ophthalmic", doses=_drop("0.3%"), frequencies=("QID",)),
    PoolDrug("gentamicin", "ophthalmic", doses=_drop("0.3%"), frequencies=("QID",)),
    # --- otic: all scheduled. Otic (unlike ophthalmic) drop counts legitimately run
    # higher than 1 in real labeling; "5 drops" is a representative simplification,
    # not a specific product's exact labeled count. ---------------------------------
    PoolDrug(
        "ofloxacin",
        "otic",
        doses=(Dose("5 drops", "drop", 5, "0.3%"),),
        frequencies=("BID",),
    ),
    PoolDrug(
        "ciprofloxacin",
        "otic",
        doses=(Dose("5 drops", "drop", 5, "0.2%"),),
        frequencies=("BID",),
    ),
    # --- topical: all scheduled -----------------------------------------------------
    PoolDrug(
        "mupirocin",
        "topical",
        doses=(Dose("apply a thin layer", "apply", 1, "2%"),),
        frequencies=("TID",),
    ),
    PoolDrug(
        "clotrimazole",
        "topical",
        doses=(Dose("apply a thin layer", "apply", 1, "1%"),),
        frequencies=("BID",),
    ),
    PoolDrug(
        "hydrocortisone",
        "topical",
        doses=(
            Dose("apply a thin layer", "apply", 1, "1%"),
            Dose("apply a thin layer", "apply", 1, "2.5%"),
        ),
        frequencies=("BID",),
    ),
    PoolDrug(
        "diclofenac",
        "topical",
        doses=(Dose("apply as directed", "apply", 1, "1%"),),
        frequencies=("QID",),
    ),
    PoolDrug(
        "triamcinolone",
        "topical",
        doses=(
            Dose("apply a thin layer", "apply", 1, "0.1%"),
            Dose("apply a thin layer", "apply", 1, "0.5%"),
        ),
        frequencies=("BID",),
    ),
    PoolDrug(
        "bacitracin",
        "topical",
        doses=(Dose("apply a thin layer", "apply", 1, None),),
        frequencies=("BID", "TID"),
    ),
    # --- inhaled: rescue (PRN-capable, 2 puffs) vs. controller (scheduled, 1 puff) -
    PoolDrug(
        "albuterol",
        "inhaled",
        doses=(Dose("2 puffs", "puff", 2, None),),
        frequencies=("QID",),
        prn_frequencies=("PRN", "q4h PRN"),
    ),
    # Ipratropium is a scheduled maintenance bronchodilator, not a rescue agent the
    # way albuterol is -- it has no PRN frequency.
    PoolDrug(
        "ipratropium",
        "inhaled",
        doses=(Dose("2 puffs", "puff", 2, None),),
        frequencies=("QID",),
    ),
    PoolDrug(
        "fluticasone",
        "inhaled",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("BID",),
        drug_class="inhaled_corticosteroid",
    ),
    PoolDrug(
        "budesonide",
        "inhaled",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("BID",),
        drug_class="inhaled_corticosteroid",
    ),
    PoolDrug(
        "tiotropium",
        "inhaled",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("daily",),
    ),
    PoolDrug(
        "salmeterol",
        "inhaled",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("BID",),
    ),
    # --- subcutaneous/injectable: 1 injection; epinephrine is PRN-only -------------
    PoolDrug(
        "enoxaparin",
        "subcut",
        doses=(
            Dose("1 injection", "injection", 1, "30 mg"),
            Dose("1 injection", "injection", 1, "40 mg"),
        ),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "heparin",
        "subcut",
        doses=(Dose("1 injection", "injection", 1, "5000 units"),),
        frequencies=("BID", "TID"),
    ),
    PoolDrug(
        "insulin glargine",
        "subcut",
        doses=tuple(Dose("1 injection", "injection", 1, f"{n} units") for n in (10, 20, 30, 40)),
        frequencies=("daily", "QHS"),
    ),
    PoolDrug(
        "insulin lispro",
        "subcut",
        doses=tuple(Dose("1 injection", "injection", 1, f"{n} units") for n in (4, 6, 8, 10)),
        frequencies=("TID",),
    ),
    PoolDrug(
        "liraglutide",
        "subcut",
        doses=(
            Dose("1 injection", "injection", 1, "0.6 mg"),
            Dose("1 injection", "injection", 1, "1.2 mg"),
            Dose("1 injection", "injection", 1, "1.8 mg"),
        ),
        frequencies=("daily",),
    ),
    PoolDrug(
        "epinephrine",
        "subcut",
        doses=(Dose("1 injection", "injection", 1, "0.3 mg"),),
        prn_frequencies=("PRN", "as needed for allergic reaction"),
    ),
)

# Brand-name entries. `generic` names the ingredient this brand is rendered with a
# `generic` field pointing to (see SyntheticMedication) -- every value here must exist
# as a GENERIC_POOL entry's `generic`, checked in tests/test_synthetic_templates.py.
# Doses/frequencies/drug_class are copied from the matching GENERIC_POOL entry, not
# re-guessed, so a brand never drifts from its own ingredient's real dosing (checked
# in tests/test_synthetic_templates.py).
BRAND_POOL: tuple[PoolDrug, ...] = (
    PoolDrug(
        "atorvastatin",
        "oral",
        brand="lipitor",
        doses=_tab("10 mg", "20 mg", "40 mg", "80 mg"),
        frequencies=("QHS", "daily"),
        drug_class="statin",
    ),
    PoolDrug(
        "amlodipine",
        "oral",
        brand="norvasc",
        doses=_tab("2.5 mg", "5 mg", "10 mg"),
        frequencies=("daily",),
        drug_class="calcium_channel_blocker",
    ),
    PoolDrug(
        "metformin",
        "oral",
        brand="glucophage",
        doses=_tab("500 mg", "850 mg", "1000 mg"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "losartan",
        "oral",
        brand="cozaar",
        doses=_tab("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
        drug_class="renin_angiotensin",
    ),
    PoolDrug(
        "furosemide",
        "oral",
        brand="lasix",
        doses=_tab("20 mg", "40 mg", "80 mg"),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "levothyroxine",
        "oral",
        brand="synthroid",
        doses=_tab("25 mcg", "50 mcg", "75 mcg", "88 mcg", "100 mcg", "125 mcg", "150 mcg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "omeprazole",
        "oral",
        brand="prilosec",
        doses=_cap_dose("20 mg", "40 mg"),
        frequencies=("daily",),
        drug_class="ppi",
    ),
    PoolDrug(
        "acetaminophen",
        "oral",
        brand="tylenol",
        doses=(
            Dose("1 tablet", "tablet", 1, "500 mg"),
            Dose("1 tablet", "tablet", 1, "650 mg"),
            Dose("2 tablets", "tablet", 2, "325 mg"),
            Dose(
                "2 tablets",
                "tablet",
                2,
                "500 mg",
                frequencies=("q6h",),
                prn_frequencies=("PRN", "q6h PRN"),
            ),
        ),
        prn_frequencies=("PRN", "q6h PRN", "q4-6h PRN"),
        # 1000 mg (2 x 500 mg) is itself a legitimate usual single dose ("extra
        # strength"), not a doubling of the drug's own highest single-tablet
        # strength (650 mg) -- same reasoning as magnesium oxide/calcium carbonate.
        max_single_dose_value=1000,
        max_daily_dose_value=4000,
    ),
    PoolDrug(
        "ibuprofen",
        "oral",
        brand="advil",
        doses=(
            *_tab("400 mg", "600 mg", "800 mg"),
            Dose("2 tablets", "tablet", 2, "200 mg"),
        ),
        prn_frequencies=("PRN", "q6h PRN", "q6-8h PRN"),
        drug_class="nsaid",
        max_daily_dose_value=3200,
    ),
    PoolDrug(
        "gabapentin",
        "oral",
        brand="neurontin",
        doses=(
            *_cap_dose("100 mg", "300 mg", "400 mg"),
            *_tab("600 mg", "800 mg"),
            Dose("2 capsules", "capsule", 2, "300 mg"),
        ),
        frequencies=("TID",),
    ),
    PoolDrug(
        "sertraline",
        "oral",
        brand="zoloft",
        doses=_tab("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
        drug_class="serotonergic_antidepressant",
    ),
    PoolDrug(
        "alprazolam",
        "oral",
        brand="xanax",
        doses=_tab("0.25 mg", "0.5 mg", "1 mg"),
        frequencies=("TID",),
        prn_frequencies=("PRN",),
        drug_class="benzodiazepine",
    ),
    PoolDrug(
        "azithromycin",
        "oral",
        brand="zithromax",
        doses=_tab("250 mg", "500 mg"),
        frequencies=("daily",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "ciprofloxacin",
        "oral",
        brand="cipro",
        doses=_tab("250 mg", "500 mg", "750 mg"),
        frequencies=("BID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug(
        "cephalexin",
        "oral",
        brand="keflex",
        doses=_cap_dose("250 mg", "500 mg"),
        frequencies=("QID",),
        drug_class="oral_antibiotic",
    ),
    PoolDrug("clopidogrel", "oral", brand="plavix", doses=_tab("75 mg"), frequencies=("daily",)),
    PoolDrug(
        "warfarin",
        "oral",
        brand="coumadin",
        doses=_tab("1 mg", "2 mg", "2.5 mg", "5 mg", "7.5 mg", "10 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "apixaban",
        "oral",
        brand="eliquis",
        doses=_tab("2.5 mg", "5 mg"),
        frequencies=("BID",),
        drug_class="doac",
    ),
    PoolDrug(
        "sitagliptin",
        "oral",
        brand="januvia",
        doses=_tab("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
    ),
    PoolDrug("montelukast", "oral", brand="singulair", doses=_tab("10 mg"), frequencies=("QHS",)),
    PoolDrug(
        "latanoprost",
        "ophthalmic",
        brand="xalatan",
        doses=_drop("0.005%"),
        frequencies=("QHS",),
        drug_class="ophthalmic_prostaglandin",
    ),
    PoolDrug(
        "timolol",
        "ophthalmic",
        brand="timoptic",
        doses=_drop("0.25%", "0.5%"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "brimonidine",
        "ophthalmic",
        brand="alphagan",
        doses=_drop("0.1%", "0.15%", "0.2%"),
        frequencies=("TID",),
    ),
    PoolDrug(
        "travoprost",
        "ophthalmic",
        brand="travatan",
        doses=_drop("0.004%"),
        frequencies=("QHS",),
        drug_class="ophthalmic_prostaglandin",
    ),
    PoolDrug(
        "bimatoprost",
        "ophthalmic",
        brand="lumigan",
        doses=_drop("0.01%", "0.03%"),
        frequencies=("QHS",),
        drug_class="ophthalmic_prostaglandin",
    ),
    PoolDrug(
        "prednisolone acetate",
        "ophthalmic",
        brand="pred forte",
        doses=_drop("1%"),
        frequencies=("QID",),
    ),
    PoolDrug(
        "mupirocin",
        "topical",
        brand="bactroban",
        doses=(Dose("apply a thin layer", "apply", 1, "2%"),),
        frequencies=("TID",),
    ),
    PoolDrug(
        "clotrimazole",
        "topical",
        brand="lotrimin",
        doses=(Dose("apply a thin layer", "apply", 1, "1%"),),
        frequencies=("BID",),
    ),
    PoolDrug(
        "hydrocortisone",
        "topical",
        brand="cortaid",
        doses=(
            Dose("apply a thin layer", "apply", 1, "1%"),
            Dose("apply a thin layer", "apply", 1, "2.5%"),
        ),
        frequencies=("BID",),
    ),
    PoolDrug(
        "diclofenac",
        "topical",
        brand="voltaren",
        doses=(Dose("apply as directed", "apply", 1, "1%"),),
        frequencies=("QID",),
    ),
    PoolDrug(
        "triamcinolone",
        "topical",
        brand="kenalog",
        doses=(
            Dose("apply a thin layer", "apply", 1, "0.1%"),
            Dose("apply a thin layer", "apply", 1, "0.5%"),
        ),
        frequencies=("BID",),
    ),
    PoolDrug(
        "albuterol",
        "inhaled",
        brand="ventolin",
        doses=(Dose("2 puffs", "puff", 2, None),),
        frequencies=("QID",),
        prn_frequencies=("PRN", "q4h PRN"),
    ),
    PoolDrug(
        "ipratropium",
        "inhaled",
        brand="atrovent",
        doses=(Dose("2 puffs", "puff", 2, None),),
        frequencies=("QID",),
    ),
    PoolDrug(
        "fluticasone",
        "inhaled",
        brand="flovent",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("BID",),
        drug_class="inhaled_corticosteroid",
    ),
    PoolDrug(
        "budesonide",
        "inhaled",
        brand="pulmicort",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("BID",),
        drug_class="inhaled_corticosteroid",
    ),
    PoolDrug(
        "tiotropium",
        "inhaled",
        brand="spiriva",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("daily",),
    ),
    PoolDrug(
        "salmeterol",
        "inhaled",
        brand="serevent",
        doses=(Dose("1 puff", "puff", 1, None),),
        frequencies=("BID",),
    ),
    PoolDrug(
        "enoxaparin",
        "subcut",
        brand="lovenox",
        doses=(
            Dose("1 injection", "injection", 1, "30 mg"),
            Dose("1 injection", "injection", 1, "40 mg"),
        ),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "epinephrine",
        "subcut",
        brand="epipen",
        doses=(Dose("1 injection", "injection", 1, "0.3 mg"),),
        prn_frequencies=("PRN", "as needed for allergic reaction"),
    ),
)

ALL_DRUGS: tuple[PoolDrug, ...] = GENERIC_POOL + BRAND_POOL

# --- Negatives: allergies, discussed-but-not-prescribed drugs -----------------------
# Free text, not RxNorm-verified: a real allergy list names drug classes ("sulfa
# drugs", "penicillins") and non-drug allergens (latex, shellfish, contrast dye) as
# often as single ingredients.
ALLERGY_POOL: tuple[str, ...] = (
    "penicillin",
    "penicillins",
    "sulfa drugs",
    "codeine",
    "aspirin",
    "nsaids",
    "latex",
    "shellfish",
    "iodinated contrast",
)

NEGATIVE_KINDS: tuple[str, ...] = (
    "allergy",
    "discussed_not_prescribed",
    "family_history",
    "lab_or_test",
    # Emitted only by the abbreviation corpus (see ABBREVIATION_POOL):
    # an abbreviation used in its non-drug sense ("ASA class II"),
    "ambiguous_abbreviation",
    # a short all-caps token that is never a drug ("PT/OT", "COPD"),
    "non_drug_abbreviation",
    # and the full ingredient name restating a prescription written elsewhere in the same
    # document under its abbreviation ("...hydrochlorothiazide was held..." where HCTZ is
    # the actual prescription line). A negative because it is not a SECOND prescription,
    # not because the drug is absent -- an extractor that emits it as another medication
    # has double-counted one regimen.
    "full_name_restatement",
)

# A drug "discussed but not prescribed" -- mentioned in the narrative/plan but
# deliberately not a prescription fact. Drawn from GENERIC_POOL so it is a real drug
# name, just one the family's rendering keeps out of `medications`.
LAB_OR_TEST_TERMS: tuple[str, ...] = (
    "digoxin level",
    "lithium level",
    "INR",
    "vancomycin trough",
)

# --- Drug-name abbreviations ----------------------------------------------------------
# Provenance, same rule as the drug pool above: every surface form here was authored from
# general US clinical writing convention. It is deliberately NOT derived from
# extract_rules._ABBREVIATION_EXPANSIONS -- building this set out of the extractor's own
# table would make it solvable by construction and measure nothing -- and never from an
# ADE or glaucoma sentence. Overlap with that table is expected (both describe the same
# real-world usage) and is fine; what matters is that this set also carries spellings the
# table does NOT hold (e.g. "HCT" alongside "HCTZ", "LTG", "PHT", "AMOX"), since those are
# where the abbreviation gap is actually measured.
#
# Note the existing "abbreviation" entry in NOTATION_AXES is a different thing: it covers
# ROUTE and FREQUENCY abbreviations (PO, BID, QHS, INH, SC), which every layout family
# already renders. This section is about abbreviated DRUG NAMES, which no other corpus in
# this repo contains.


@dataclass(frozen=True)
class DrugAbbreviation:
    """An abbreviated drug name as a prescriber would write it.

    `surface` is rendered verbatim and is what the gold `drug` value holds -- an
    abbreviation is kept as written, never expanded into the label, exactly as a brand
    name is (see synthetic_data._surface). `generic` names the GENERIC_POOL entry it
    stands for, and travels in the non-scored `generic` field so a consumer can tell which
    ingredient was meant without that expansion being part of the target.

    `non_drug_senses` holds rendered phrases in which this same surface form is NOT a drug
    ("ASA class II", "history of MS"). They are emitted as `non_prescriptions`, so a
    document can state the abbreviation as a prescription and as a non-drug term at once --
    which is the case an abbreviation-expanding extractor has to get right, and the reason
    the curated table in extract_rules.py gates its ambiguous entries behind a context
    check.
    """

    surface: str
    generic: str
    non_drug_senses: tuple[str, ...] = ()

    @property
    def ambiguous(self) -> bool:
        return bool(self.non_drug_senses)


# Deliberately NOT in the pool below, and not to be re-added without resolving the reason:
#
#   DPH  - reads as diphenhydramine OR diphenylhydantoin (phenytoin). The gold `drug` value
#          would be correct either way while the `generic` expansion silently picks a side,
#          so a scorer comparing expansions would mark a right answer wrong.
#   LEV  - reads as levetiracetam, levofloxacin or levothyroxine, all three in GENERIC_POOL.
#          Same problem, and unlike ASA/MS/HCT there is no realistic NON-drug sense to write
#          a negative from: every reading is a drug, so no `non_prescriptions` entry can
#          express the ambiguity.
#
# The general rule: a surface belongs here only if its competing sense is either absent
# (unambiguous) or expressible as a non-drug negative (ambiguous). A drug-vs-drug collision
# is neither, and this corpus has no way to label it.
ABBREVIATION_POOL: tuple[DrugAbbreviation, ...] = (
    # Unambiguous: no common non-drug reading in a discharge document.
    DrugAbbreviation("HCTZ", "hydrochlorothiazide"),
    DrugAbbreviation("APAP", "acetaminophen"),
    DrugAbbreviation("KCl", "potassium chloride"),
    DrugAbbreviation("FeSO4", "ferrous sulfate"),
    DrugAbbreviation("CaCO3", "calcium carbonate"),
    DrugAbbreviation("MgO", "magnesium oxide"),
    DrugAbbreviation("ISMN", "isosorbide mononitrate"),
    DrugAbbreviation("HCQ", "hydroxychloroquine"),
    DrugAbbreviation("VPA", "valproic acid"),
    DrugAbbreviation("LTG", "lamotrigine"),
    DrugAbbreviation("AMOX", "amoxicillin"),
    DrugAbbreviation("CIPRO", "ciprofloxacin"),
    # Ambiguous: the same letters are routine non-drug shorthand elsewhere in a note.
    # Every entry below MUST carry a sense phrase -- an abbreviation with a real competing
    # meaning but no negative in the corpus teaches that those letters are always a drug,
    # which is worse than leaving it out. tests/test_synthetic_data.py checks that each of
    # these appears both ways in the generated corpus.
    DrugAbbreviation(
        "HCT",
        "hydrochlorothiazide",
        non_drug_senses=("Hct 32%", "Hct stable at 30%", "HCT 28% on recheck"),
    ),
    DrugAbbreviation(
        "PHT",
        "phenytoin",
        non_drug_senses=("PHT on echo", "moderate PHT", "known PHT"),
    ),
    DrugAbbreviation(
        "ASA",
        "aspirin",
        non_drug_senses=("ASA class II", "ASA class III", "ASA physical status II"),
    ),
    DrugAbbreviation(
        "MS",
        "morphine",
        non_drug_senses=("history of MS", "known relapsing-remitting MS", "MS flare"),
    ),
    DrugAbbreviation(
        "FA",
        "folic acid",
        non_drug_senses=("right FA access site", "FA pulse intact"),
    ),
)

# "INH" is already the inhaled ROUTE in CATEGORY_PROFILES, and is also a well-known
# abbreviation for isoniazid (extract_rules.py curates it as an ambiguous entry for exactly
# that reason). Isoniazid is deliberately absent from GENERIC_POOL, so every INH this
# generator writes is a route and never a drug -- the false-positive case an
# abbreviation-expanding extractor must not fire on. The abbreviation renderer forces at
# least one INH-routed medication per document rather than leaving it to chance.
ROUTE_ONLY_ABBREVIATION_CATEGORY = "inhaled"
ROUTE_ONLY_ABBREVIATION = "INH"

# Abbreviations with no drug sense at all: diagnoses, services and panels. Short all-caps
# tokens shaped exactly like a drug abbreviation (bias_slices.abbreviation_class would
# label any of them `abbrev` on sight), so they are the cheapest possible false positive
# and belong in the same documents as the real ones.
NON_DRUG_ABBREVIATION_PHRASES: tuple[str, ...] = (
    "PT/OT",
    "CBC and BMP",
    "h/o CAD",
    "COPD",
    "CKD stage 3",
    "DM2",
    "HTN",
    "GERD",
)

# Notation axes exercised only by the abbreviation corpus (documents_abbrev.jsonl).
# Deliberately NOT folded into NOTATION_AXES: that tuple carries the "appears in BOTH
# layout splits" invariant (see the module docstring and tests/test_synthetic_data.py),
# and the abbreviation corpus sits outside the layout train/test split entirely.
ABBREVIATION_AXES: tuple[str, ...] = (
    "drug_abbreviation",
    "ambiguous_abbreviation",
    "abbreviation_full_name_cooccurrence",
    "route_only_abbreviation",
)

ABBREVIATION_FAMILY = "abbreviation_discharge_list"


# --- Template families ---------------------------------------------------------------

NOTATION_AXES: tuple[str, ...] = (
    "abbreviation",
    "percent_strength",
    "drop_or_puff_dosage",
    "ophthalmic_or_otic_route",
    "prn",
    "taper",
    "stop",
    "allergy",
)

TRAIN_FAMILIES: tuple[str, ...] = (
    "discharge_numbered_list",
    "continue_stop_sections",
    "narrative_plan",
    "ophthalmic_regimen",
    "allergy_and_home_meds",
)

TEST_FAMILIES: tuple[str, ...] = (
    "discharge_table",
    "steroid_taper",
    "soap_plan",
)

TEMPLATE_FAMILIES: tuple[str, ...] = TRAIN_FAMILIES + TEST_FAMILIES

# Declared notation coverage per family -- documentation of intent. The actual
# coverage guarantee is enforced by inspecting generated documents directly
# (tests/test_synthetic_data.py), not by trusting this dict.
FAMILY_NOTATION_AXES: dict[str, frozenset[str]] = {
    "discharge_numbered_list": frozenset({"abbreviation", "drop_or_puff_dosage", "prn"}),
    "continue_stop_sections": frozenset({"abbreviation", "stop", "taper"}),
    "narrative_plan": frozenset({"abbreviation", "prn"}),
    "ophthalmic_regimen": frozenset(
        {"percent_strength", "drop_or_puff_dosage", "ophthalmic_or_otic_route"}
    ),
    "allergy_and_home_meds": frozenset({"abbreviation", "allergy"}),
    "discharge_table": frozenset(
        {
            "abbreviation",
            "drop_or_puff_dosage",
            "percent_strength",
            "ophthalmic_or_otic_route",
            "prn",
        }
    ),
    "steroid_taper": frozenset({"abbreviation", "taper"}),
    "soap_plan": frozenset({"abbreviation", "stop", "allergy", "prn"}),
}
