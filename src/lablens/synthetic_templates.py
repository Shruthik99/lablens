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

Strengths and frequencies are per-drug, not per-category: a category-wide vocabulary
(e.g. "any oral drug may render any of these ten strengths") produces clinically
impossible combinations -- losartan does not come in 40 mg, bimatoprost is not 0.15%,
budesonide is never PRN. Each GENERIC_POOL/BRAND_POOL entry instead carries its own
`strengths` (real marketed strengths), `frequencies` (scheduled dosing patterns), and
`prn_frequencies` (PRN-flavored patterns, non-empty only for drugs actually used PRN in
practice -- rescue inhalers, analgesics, antiemetics, sedative/anxiolytics, laxatives,
epinephrine for anaphylaxis; never a scheduled controller like an inhaled corticosteroid
or a maintenance antihypertensive). A drug not included here was deliberately dropped
rather than guessed at: combination-only products (hydrocodone, the sulfa/trimethoprim
pair, triple-antibiotic otic neomycin), drugs whose dosing didn't fit this module's
simple one-route-one-unit model with confidence (fentanyl's transdermal/buccal mcg
dosing, nitroglycerin's sublingual route, ranitidine post-recall), and dual-indication
drugs whose correct frequency depends on indication in a way this generator can't
represent (sildenafil/tadalafil's PRN-ED vs. scheduled-PAH/BPH use).

Routes and dosage FORMS (how many tablets/puffs/drops) are still category-level in
CATEGORY_PROFILES -- these don't encode a drug-specific clinical fact the way a
strength or a PRN-vs-scheduled frequency does.

Notation vocabulary (routes, frequencies, strengths, dosages, tapers) is authored from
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

from dataclasses import dataclass

# --- Drug pool -------------------------------------------------------------------


@dataclass(frozen=True)
class PoolDrug:
    """One prescribable pool entry, with its own real-world dosing.

    `generic` is the exact RxNorm lexicon name used both for rendering (generic-only
    entries) and for grounding a brand mention (`SyntheticMedication.generic`).
    `brand`, when set, is the exact RxNorm BN lexicon name rendered as the surface form
    instead of `generic`. `category` selects the routes/dosage-forms in
    CATEGORY_PROFILES appropriate for this entry. `taperable` marks the three oral
    steroids the generator may render as a multi-step taper (see TAPER_SCHEDULES);
    their own `strengths`/`frequencies` below are what they render as when picked
    *outside* a taper context (e.g. a plain maintenance dose in a numbered list).

    `strengths`: real marketed strengths for this drug, empty only for drugs never
    described by a strength in ordinary text (bare inhalers, bacitracin ointment).
    `frequencies`: scheduled (non-PRN) dosing patterns. `prn_frequencies`: PRN-flavored
    patterns; empty means this drug is never rendered PRN. A drug may have both (e.g.
    naproxen, prescribed either scheduled or PRN) or only one of the two.
    """

    generic: str
    category: str
    brand: str | None = None
    taperable: bool = False
    strengths: tuple[str, ...] = ()
    frequencies: tuple[str, ...] = ()
    prn_frequencies: tuple[str, ...] = ()


def all_frequencies(drug: PoolDrug) -> tuple[str, ...]:
    """Every frequency pattern this drug may render with, scheduled and PRN combined."""
    return drug.frequencies + drug.prn_frequencies


def is_prn_capable(drug: PoolDrug) -> bool:
    return bool(drug.prn_frequencies)


@dataclass(frozen=True)
class CategoryProfile:
    """Route and dosage-form notation shared across a drug category -- unlike strength
    and frequency, these don't encode a drug-specific clinical fact, so they stay
    category-level. See the module docstring for why strength/frequency moved to
    per-drug."""

    routes: tuple[str, ...]
    dosages: tuple[str, ...]


CATEGORY_PROFILES: dict[str, CategoryProfile] = {
    "oral": CategoryProfile(
        routes=("PO", "by mouth", "p.o."),
        dosages=("1 tablet", "2 tablets", "1 capsule"),
    ),
    # Eye drops: OU/OS/OD routes -- extract_rules.py has no pattern for them.
    "ophthalmic": CategoryProfile(
        routes=("OU", "OS", "OD"),
        dosages=("1 drop", "2 drops"),
    ),
    # Ear drops: AU/AS/AD routes, also absent from extract_rules.py.
    "otic": CategoryProfile(
        routes=("AU", "AS", "AD"),
        dosages=("2 drops", "3-4 drops"),
    ),
    "topical": CategoryProfile(
        routes=("topical", "apply to affected area"),
        dosages=("apply a thin layer", "apply sparingly"),
    ),
    "inhaled": CategoryProfile(
        routes=("INH", "inhaled"),
        dosages=("1 puff", "2 puffs"),
    ),
    "subcut": CategoryProfile(
        routes=("SC", "subcut", "subcutaneous"),
        dosages=("1 injection", "0.5 mL"),
    ),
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

GENERIC_POOL: tuple[PoolDrug, ...] = (
    # --- oral: cardiovascular / renal / metabolic, scheduled only -----------------
    PoolDrug(
        "lisinopril", "oral", strengths=("5 mg", "10 mg", "20 mg", "40 mg"), frequencies=("daily",)
    ),
    PoolDrug("amlodipine", "oral", strengths=("2.5 mg", "5 mg", "10 mg"), frequencies=("daily",)),
    PoolDrug("losartan", "oral", strengths=("25 mg", "50 mg", "100 mg"), frequencies=("daily",)),
    PoolDrug(
        "metoprolol", "oral", strengths=("25 mg", "50 mg", "100 mg"), frequencies=("daily", "BID")
    ),
    PoolDrug(
        "carvedilol",
        "oral",
        strengths=("3.125 mg", "6.25 mg", "12.5 mg", "25 mg"),
        frequencies=("BID",),
    ),
    PoolDrug("hydrochlorothiazide", "oral", strengths=("12.5 mg", "25 mg"), frequencies=("daily",)),
    PoolDrug(
        "furosemide", "oral", strengths=("20 mg", "40 mg", "80 mg"), frequencies=("daily", "BID")
    ),
    PoolDrug(
        "spironolactone", "oral", strengths=("25 mg", "50 mg", "100 mg"), frequencies=("daily",)
    ),
    PoolDrug("digoxin", "oral", strengths=("0.125 mg", "0.25 mg"), frequencies=("daily",)),
    PoolDrug("amiodarone", "oral", strengths=("100 mg", "200 mg"), frequencies=("daily",)),
    PoolDrug(
        "diltiazem",
        "oral",
        strengths=("120 mg", "180 mg", "240 mg", "300 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "isosorbide mononitrate",
        "oral",
        strengths=("30 mg", "60 mg", "120 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "warfarin",
        "oral",
        strengths=("1 mg", "2 mg", "2.5 mg", "5 mg", "7.5 mg", "10 mg"),
        frequencies=("daily",),
    ),
    PoolDrug("clopidogrel", "oral", strengths=("75 mg",), frequencies=("daily",)),
    PoolDrug("apixaban", "oral", strengths=("2.5 mg", "5 mg"), frequencies=("BID",)),
    PoolDrug("rivaroxaban", "oral", strengths=("10 mg", "15 mg", "20 mg"), frequencies=("daily",)),
    PoolDrug("aspirin", "oral", strengths=("81 mg", "325 mg"), frequencies=("daily",)),
    PoolDrug(
        "atorvastatin",
        "oral",
        strengths=("10 mg", "20 mg", "40 mg", "80 mg"),
        frequencies=("QHS", "daily"),
    ),
    PoolDrug("simvastatin", "oral", strengths=("10 mg", "20 mg", "40 mg"), frequencies=("QHS",)),
    PoolDrug(
        "rosuvastatin",
        "oral",
        strengths=("5 mg", "10 mg", "20 mg", "40 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "pravastatin",
        "oral",
        strengths=("10 mg", "20 mg", "40 mg", "80 mg"),
        frequencies=("daily",),
    ),
    PoolDrug("sitagliptin", "oral", strengths=("25 mg", "50 mg", "100 mg"), frequencies=("daily",)),
    PoolDrug("empagliflozin", "oral", strengths=("10 mg", "25 mg"), frequencies=("daily",)),
    PoolDrug("glipizide", "oral", strengths=("5 mg", "10 mg"), frequencies=("BID",)),
    PoolDrug("glyburide", "oral", strengths=("2.5 mg", "5 mg"), frequencies=("daily",)),
    PoolDrug("metformin", "oral", strengths=("500 mg", "850 mg", "1000 mg"), frequencies=("BID",)),
    PoolDrug(
        "levothyroxine",
        "oral",
        strengths=("25 mcg", "50 mcg", "75 mcg", "88 mcg", "100 mcg", "125 mcg", "150 mcg"),
        frequencies=("daily",),
    ),
    PoolDrug("omeprazole", "oral", strengths=("20 mg", "40 mg"), frequencies=("daily",)),
    PoolDrug("pantoprazole", "oral", strengths=("20 mg", "40 mg"), frequencies=("daily",)),
    PoolDrug("esomeprazole", "oral", strengths=("20 mg", "40 mg"), frequencies=("daily",)),
    PoolDrug("lansoprazole", "oral", strengths=("15 mg", "30 mg"), frequencies=("daily",)),
    PoolDrug("famotidine", "oral", strengths=("20 mg", "40 mg"), frequencies=("daily", "BID")),
    PoolDrug(
        "potassium chloride", "oral", strengths=("10 mEq", "20 mEq"), frequencies=("daily", "BID")
    ),
    PoolDrug("magnesium oxide", "oral", strengths=("400 mg", "500 mg"), frequencies=("daily",)),
    PoolDrug("ferrous sulfate", "oral", strengths=("325 mg",), frequencies=("daily", "BID")),
    PoolDrug(
        "calcium carbonate", "oral", strengths=("500 mg", "600 mg"), frequencies=("BID", "TID")
    ),
    PoolDrug("vitamin d", "oral", strengths=("1000 IU", "2000 IU"), frequencies=("daily",)),
    PoolDrug("folic acid", "oral", strengths=("1 mg",), frequencies=("daily",)),
    # --- oral: analgesics / antiemetics / laxatives, mostly PRN-capable -----------
    PoolDrug(
        "acetaminophen",
        "oral",
        strengths=("325 mg", "500 mg", "650 mg", "1000 mg"),
        prn_frequencies=("PRN", "q6h PRN", "q4-6h PRN"),
    ),
    PoolDrug(
        "ibuprofen",
        "oral",
        strengths=("200 mg", "400 mg", "600 mg", "800 mg"),
        prn_frequencies=("PRN", "q6h PRN", "q6-8h PRN"),
    ),
    PoolDrug(
        "naproxen",
        "oral",
        strengths=("220 mg", "250 mg", "375 mg", "500 mg"),
        frequencies=("BID",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug("meloxicam", "oral", strengths=("7.5 mg", "15 mg"), frequencies=("daily",)),
    PoolDrug(
        "tramadol", "oral", strengths=("50 mg", "100 mg"), prn_frequencies=("PRN", "q4-6h PRN")
    ),
    PoolDrug(
        "oxycodone",
        "oral",
        strengths=("5 mg", "10 mg", "15 mg", "20 mg"),
        prn_frequencies=("PRN", "q4-6h PRN"),
    ),
    PoolDrug("morphine", "oral", strengths=("15 mg", "30 mg"), prn_frequencies=("PRN", "q4h PRN")),
    PoolDrug(
        "diphenhydramine",
        "oral",
        strengths=("25 mg", "50 mg"),
        frequencies=("QHS",),
        prn_frequencies=("PRN", "q6h PRN"),
    ),
    PoolDrug("docusate", "oral", strengths=("100 mg",), frequencies=("BID",)),
    PoolDrug(
        "bisacodyl",
        "oral",
        strengths=("5 mg", "10 mg"),
        frequencies=("daily",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "polyethylene glycol 3350",
        "oral",
        strengths=("17 g",),
        frequencies=("daily",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug("ondansetron", "oral", strengths=("4 mg", "8 mg"), prn_frequencies=("PRN", "q8h PRN")),
    PoolDrug(
        "promethazine", "oral", strengths=("12.5 mg", "25 mg"), prn_frequencies=("PRN", "q6h PRN")
    ),
    PoolDrug(
        "metoclopramide",
        "oral",
        strengths=("5 mg", "10 mg"),
        frequencies=("QID",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "cyclobenzaprine",
        "oral",
        strengths=("5 mg", "10 mg"),
        frequencies=("TID",),
        prn_frequencies=("PRN",),
    ),
    # --- oral: psych / sedative-hypnotic, some PRN-capable ------------------------
    PoolDrug("trazodone", "oral", strengths=("50 mg", "100 mg", "150 mg"), frequencies=("QHS",)),
    PoolDrug("sertraline", "oral", strengths=("25 mg", "50 mg", "100 mg"), frequencies=("daily",)),
    PoolDrug("citalopram", "oral", strengths=("10 mg", "20 mg", "40 mg"), frequencies=("daily",)),
    PoolDrug("escitalopram", "oral", strengths=("5 mg", "10 mg", "20 mg"), frequencies=("daily",)),
    PoolDrug("duloxetine", "oral", strengths=("20 mg", "30 mg", "60 mg"), frequencies=("daily",)),
    PoolDrug(
        "venlafaxine", "oral", strengths=("37.5 mg", "75 mg", "150 mg"), frequencies=("daily",)
    ),
    PoolDrug("bupropion", "oral", strengths=("100 mg", "150 mg", "300 mg"), frequencies=("daily",)),
    PoolDrug(
        "quetiapine", "oral", strengths=("25 mg", "50 mg", "100 mg", "200 mg"), frequencies=("QHS",)
    ),
    PoolDrug("risperidone", "oral", strengths=("0.5 mg", "1 mg", "2 mg"), frequencies=("daily",)),
    PoolDrug("olanzapine", "oral", strengths=("2.5 mg", "5 mg", "10 mg"), frequencies=("QHS",)),
    PoolDrug("lithium", "oral", strengths=("300 mg", "450 mg"), frequencies=("BID",)),
    PoolDrug("valproic acid", "oral", strengths=("250 mg", "500 mg"), frequencies=("BID",)),
    PoolDrug(
        "levetiracetam",
        "oral",
        strengths=("250 mg", "500 mg", "750 mg", "1000 mg"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "lamotrigine",
        "oral",
        strengths=("25 mg", "50 mg", "100 mg", "200 mg"),
        frequencies=("BID",),
    ),
    PoolDrug("phenytoin", "oral", strengths=("100 mg",), frequencies=("TID",)),
    PoolDrug(
        "alprazolam",
        "oral",
        strengths=("0.25 mg", "0.5 mg", "1 mg"),
        frequencies=("TID",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "lorazepam",
        "oral",
        strengths=("0.5 mg", "1 mg", "2 mg"),
        frequencies=("BID", "TID"),
        prn_frequencies=("PRN",),
    ),
    PoolDrug("clonazepam", "oral", strengths=("0.5 mg", "1 mg", "2 mg"), frequencies=("BID",)),
    PoolDrug(
        "diazepam",
        "oral",
        strengths=("2 mg", "5 mg", "10 mg"),
        frequencies=("BID", "TID"),
        prn_frequencies=("PRN",),
    ),
    PoolDrug("zolpidem", "oral", strengths=("5 mg", "10 mg"), prn_frequencies=("QHS PRN",)),
    # --- oral: steroids outside a taper (plain maintenance dose) ------------------
    PoolDrug(
        "prednisone",
        "oral",
        taperable=True,
        strengths=("5 mg", "10 mg", "20 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "methylprednisolone",
        "oral",
        taperable=True,
        strengths=("4 mg", "8 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "dexamethasone",
        "oral",
        taperable=True,
        strengths=("0.5 mg", "1 mg", "2 mg"),
        frequencies=("daily",),
    ),
    # --- oral: allergy ------------------------------------------------------------
    PoolDrug("montelukast", "oral", strengths=("10 mg",), frequencies=("QHS",)),
    PoolDrug("loratadine", "oral", strengths=("10 mg",), frequencies=("daily",)),
    PoolDrug("cetirizine", "oral", strengths=("5 mg", "10 mg"), frequencies=("daily",)),
    PoolDrug("fexofenadine", "oral", strengths=("60 mg", "180 mg"), frequencies=("daily", "BID")),
    # --- oral: antibiotics / antivirals / antifungals, scheduled, short course ----
    PoolDrug(
        "amoxicillin", "oral", strengths=("250 mg", "500 mg", "875 mg"), frequencies=("BID", "TID")
    ),
    PoolDrug("azithromycin", "oral", strengths=("250 mg", "500 mg"), frequencies=("daily",)),
    PoolDrug(
        "ciprofloxacin", "oral", strengths=("250 mg", "500 mg", "750 mg"), frequencies=("BID",)
    ),
    PoolDrug(
        "levofloxacin", "oral", strengths=("250 mg", "500 mg", "750 mg"), frequencies=("daily",)
    ),
    PoolDrug("doxycycline", "oral", strengths=("50 mg", "100 mg"), frequencies=("BID",)),
    PoolDrug("cephalexin", "oral", strengths=("250 mg", "500 mg"), frequencies=("QID",)),
    PoolDrug("clindamycin", "oral", strengths=("150 mg", "300 mg", "450 mg"), frequencies=("QID",)),
    PoolDrug("metronidazole", "oral", strengths=("250 mg", "500 mg"), frequencies=("TID", "BID")),
    PoolDrug("nitrofurantoin", "oral", strengths=("50 mg", "100 mg"), frequencies=("BID",)),
    PoolDrug(
        "fluconazole", "oral", strengths=("100 mg", "150 mg", "200 mg"), frequencies=("daily",)
    ),
    PoolDrug("valacyclovir", "oral", strengths=("500 mg", "1000 mg"), frequencies=("BID",)),
    PoolDrug("oseltamivir", "oral", strengths=("75 mg",), frequencies=("BID",)),
    # --- oral: other chronic maintenance -------------------------------------------
    PoolDrug("hydroxychloroquine", "oral", strengths=("200 mg",), frequencies=("daily", "BID")),
    PoolDrug("allopurinol", "oral", strengths=("100 mg", "300 mg"), frequencies=("daily",)),
    PoolDrug("finasteride", "oral", strengths=("5 mg",), frequencies=("daily",)),
    PoolDrug("tamsulosin", "oral", strengths=("0.4 mg", "0.8 mg"), frequencies=("QHS",)),
    PoolDrug(
        "gabapentin",
        "oral",
        strengths=("100 mg", "300 mg", "400 mg", "600 mg", "800 mg"),
        frequencies=("TID",),
    ),
    # --- ophthalmic: all scheduled, never PRN --------------------------------------
    PoolDrug("latanoprost", "ophthalmic", strengths=("0.005%",), frequencies=("QHS",)),
    PoolDrug("travoprost", "ophthalmic", strengths=("0.004%",), frequencies=("QHS",)),
    PoolDrug("bimatoprost", "ophthalmic", strengths=("0.01%", "0.03%"), frequencies=("QHS",)),
    PoolDrug("timolol", "ophthalmic", strengths=("0.25%", "0.5%"), frequencies=("BID",)),
    PoolDrug(
        "brimonidine", "ophthalmic", strengths=("0.1%", "0.15%", "0.2%"), frequencies=("TID",)
    ),
    PoolDrug("dorzolamide", "ophthalmic", strengths=("2%",), frequencies=("TID",)),
    PoolDrug("pilocarpine", "ophthalmic", strengths=("1%", "2%", "4%"), frequencies=("QID",)),
    PoolDrug("prednisolone acetate", "ophthalmic", strengths=("1%",), frequencies=("QID",)),
    PoolDrug("erythromycin", "ophthalmic", strengths=("0.5%",), frequencies=("BID",)),
    PoolDrug("tobramycin", "ophthalmic", strengths=("0.3%",), frequencies=("QID",)),
    PoolDrug("gentamicin", "ophthalmic", strengths=("0.3%",), frequencies=("QID",)),
    # --- otic: all scheduled ---------------------------------------------------------
    PoolDrug("ofloxacin", "otic", strengths=("0.3%",), frequencies=("BID",)),
    PoolDrug("ciprofloxacin", "otic", strengths=("0.2%",), frequencies=("BID",)),
    # --- topical: all scheduled -----------------------------------------------------
    PoolDrug("mupirocin", "topical", strengths=("2%",), frequencies=("TID",)),
    PoolDrug("clotrimazole", "topical", strengths=("1%",), frequencies=("BID",)),
    PoolDrug("hydrocortisone", "topical", strengths=("1%", "2.5%"), frequencies=("BID",)),
    PoolDrug("diclofenac", "topical", strengths=("1%",), frequencies=("QID",)),
    PoolDrug("triamcinolone", "topical", strengths=("0.1%", "0.5%"), frequencies=("BID",)),
    PoolDrug(
        "bacitracin", "topical", frequencies=("BID", "TID")
    ),  # no strength conventionally stated
    # --- inhaled: rescue (PRN-capable) vs. controller (scheduled only) -------------
    PoolDrug("albuterol", "inhaled", frequencies=("QID",), prn_frequencies=("PRN", "q4h PRN")),
    PoolDrug("ipratropium", "inhaled", frequencies=("QID",), prn_frequencies=("PRN", "q6h PRN")),
    PoolDrug("fluticasone", "inhaled", frequencies=("BID",)),
    PoolDrug("budesonide", "inhaled", frequencies=("BID",)),
    PoolDrug("tiotropium", "inhaled", frequencies=("daily",)),
    PoolDrug("salmeterol", "inhaled", frequencies=("BID",)),
    # --- subcutaneous/injectable: scheduled unless noted (epinephrine is PRN-only) --
    PoolDrug("enoxaparin", "subcut", strengths=("30 mg", "40 mg"), frequencies=("daily", "BID")),
    PoolDrug("heparin", "subcut", strengths=("5000 units",), frequencies=("BID", "TID")),
    PoolDrug(
        "insulin glargine",
        "subcut",
        strengths=("10 units", "20 units", "30 units", "40 units"),
        frequencies=("daily", "QHS"),
    ),
    PoolDrug(
        "insulin lispro",
        "subcut",
        strengths=("4 units", "6 units", "8 units", "10 units"),
        frequencies=("TID",),
    ),
    PoolDrug(
        "liraglutide", "subcut", strengths=("0.6 mg", "1.2 mg", "1.8 mg"), frequencies=("daily",)
    ),
    PoolDrug(
        "epinephrine",
        "subcut",
        strengths=("0.3 mg",),
        prn_frequencies=("PRN", "as needed for allergic reaction"),
    ),
)

# Brand-name entries. `generic` names the ingredient this brand is rendered with a
# `generic` field pointing to (see SyntheticMedication) -- every value here must exist
# as a GENERIC_POOL entry's `generic`, checked in tests/test_synthetic_templates.py.
# Strengths/frequencies are copied from the matching GENERIC_POOL entry, not
# re-guessed, so a brand never drifts from its own ingredient's real dosing (checked in
# tests/test_synthetic_templates.py).
BRAND_POOL: tuple[PoolDrug, ...] = (
    PoolDrug(
        "atorvastatin",
        "oral",
        brand="lipitor",
        strengths=("10 mg", "20 mg", "40 mg", "80 mg"),
        frequencies=("QHS", "daily"),
    ),
    PoolDrug(
        "amlodipine",
        "oral",
        brand="norvasc",
        strengths=("2.5 mg", "5 mg", "10 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "metformin",
        "oral",
        brand="glucophage",
        strengths=("500 mg", "850 mg", "1000 mg"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "losartan",
        "oral",
        brand="cozaar",
        strengths=("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "furosemide",
        "oral",
        brand="lasix",
        strengths=("20 mg", "40 mg", "80 mg"),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "levothyroxine",
        "oral",
        brand="synthroid",
        strengths=("25 mcg", "50 mcg", "75 mcg", "88 mcg", "100 mcg", "125 mcg", "150 mcg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "omeprazole", "oral", brand="prilosec", strengths=("20 mg", "40 mg"), frequencies=("daily",)
    ),
    PoolDrug(
        "acetaminophen",
        "oral",
        brand="tylenol",
        strengths=("325 mg", "500 mg", "650 mg", "1000 mg"),
        prn_frequencies=("PRN", "q6h PRN", "q4-6h PRN"),
    ),
    PoolDrug(
        "ibuprofen",
        "oral",
        brand="advil",
        strengths=("200 mg", "400 mg", "600 mg", "800 mg"),
        prn_frequencies=("PRN", "q6h PRN", "q6-8h PRN"),
    ),
    PoolDrug(
        "gabapentin",
        "oral",
        brand="neurontin",
        strengths=("100 mg", "300 mg", "400 mg", "600 mg", "800 mg"),
        frequencies=("TID",),
    ),
    PoolDrug(
        "sertraline",
        "oral",
        brand="zoloft",
        strengths=("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "alprazolam",
        "oral",
        brand="xanax",
        strengths=("0.25 mg", "0.5 mg", "1 mg"),
        frequencies=("TID",),
        prn_frequencies=("PRN",),
    ),
    PoolDrug(
        "azithromycin",
        "oral",
        brand="zithromax",
        strengths=("250 mg", "500 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "ciprofloxacin",
        "oral",
        brand="cipro",
        strengths=("250 mg", "500 mg", "750 mg"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "cephalexin", "oral", brand="keflex", strengths=("250 mg", "500 mg"), frequencies=("QID",)
    ),
    PoolDrug("clopidogrel", "oral", brand="plavix", strengths=("75 mg",), frequencies=("daily",)),
    PoolDrug(
        "warfarin",
        "oral",
        brand="coumadin",
        strengths=("1 mg", "2 mg", "2.5 mg", "5 mg", "7.5 mg", "10 mg"),
        frequencies=("daily",),
    ),
    PoolDrug(
        "apixaban", "oral", brand="eliquis", strengths=("2.5 mg", "5 mg"), frequencies=("BID",)
    ),
    PoolDrug(
        "sitagliptin",
        "oral",
        brand="januvia",
        strengths=("25 mg", "50 mg", "100 mg"),
        frequencies=("daily",),
    ),
    PoolDrug("montelukast", "oral", brand="singulair", strengths=("10 mg",), frequencies=("QHS",)),
    PoolDrug(
        "latanoprost", "ophthalmic", brand="xalatan", strengths=("0.005%",), frequencies=("QHS",)
    ),
    PoolDrug(
        "timolol", "ophthalmic", brand="timoptic", strengths=("0.25%", "0.5%"), frequencies=("BID",)
    ),
    PoolDrug(
        "brimonidine",
        "ophthalmic",
        brand="alphagan",
        strengths=("0.1%", "0.15%", "0.2%"),
        frequencies=("TID",),
    ),
    PoolDrug(
        "travoprost", "ophthalmic", brand="travatan", strengths=("0.004%",), frequencies=("QHS",)
    ),
    PoolDrug(
        "bimatoprost",
        "ophthalmic",
        brand="lumigan",
        strengths=("0.01%", "0.03%"),
        frequencies=("QHS",),
    ),
    PoolDrug(
        "prednisolone acetate",
        "ophthalmic",
        brand="pred forte",
        strengths=("1%",),
        frequencies=("QID",),
    ),
    PoolDrug("mupirocin", "topical", brand="bactroban", strengths=("2%",), frequencies=("TID",)),
    PoolDrug("clotrimazole", "topical", brand="lotrimin", strengths=("1%",), frequencies=("BID",)),
    PoolDrug(
        "hydrocortisone", "topical", brand="cortaid", strengths=("1%", "2.5%"), frequencies=("BID",)
    ),
    PoolDrug("diclofenac", "topical", brand="voltaren", strengths=("1%",), frequencies=("QID",)),
    PoolDrug(
        "triamcinolone",
        "topical",
        brand="kenalog",
        strengths=("0.1%", "0.5%"),
        frequencies=("BID",),
    ),
    PoolDrug(
        "albuterol",
        "inhaled",
        brand="ventolin",
        frequencies=("QID",),
        prn_frequencies=("PRN", "q4h PRN"),
    ),
    PoolDrug(
        "ipratropium",
        "inhaled",
        brand="atrovent",
        frequencies=("QID",),
        prn_frequencies=("PRN", "q6h PRN"),
    ),
    PoolDrug("fluticasone", "inhaled", brand="flovent", frequencies=("BID",)),
    PoolDrug("budesonide", "inhaled", brand="pulmicort", frequencies=("BID",)),
    PoolDrug("tiotropium", "inhaled", brand="spiriva", frequencies=("daily",)),
    PoolDrug("salmeterol", "inhaled", brand="serevent", frequencies=("BID",)),
    PoolDrug(
        "enoxaparin",
        "subcut",
        brand="lovenox",
        strengths=("30 mg", "40 mg"),
        frequencies=("daily", "BID"),
    ),
    PoolDrug(
        "epinephrine",
        "subcut",
        brand="epipen",
        strengths=("0.3 mg",),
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
