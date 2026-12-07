import csv
from importlib import resources

from lablens.synthetic_data import resolve_abbreviation
from lablens.synthetic_templates import (
    ABBREVIATION_AXES,
    ABBREVIATION_FAMILY,
    ABBREVIATION_POOL,
    ALL_DRUGS,
    BRAND_POOL,
    CATEGORY_PROFILES,
    FAMILY_NOTATION_AXES,
    GENERIC_POOL,
    NOTATION_AXES,
    ROUTE_ONLY_ABBREVIATION,
    ROUTE_ONLY_ABBREVIATION_CATEGORY,
    TAPER_SCHEDULES,
    TAPERABLE_GENERICS,
    TEMPLATE_FAMILIES,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    all_dose_frequencies,
    dedup_keys,
    dose_frequencies,
    dose_prn_frequencies,
    exceeds_daily_max,
    is_dose_prn_capable,
    is_prn_capable,
    times_per_day,
    usual_max_single_dose,
)


def _lexicon_rows() -> dict[str, list[str]]:
    data = (
        resources.files("lablens")
        .joinpath("resources/rxnorm_lexicon.tsv")
        .read_text(encoding="utf-8")
    )
    rows: dict[str, list[str]] = {}
    for row in csv.DictReader(data.splitlines(), delimiter="\t"):
        rows.setdefault(row["name"], []).append(row["tty"])
    return rows


def test_every_generic_pool_name_exists_in_the_rxnorm_lexicon_as_an_ingredient():
    rows = _lexicon_rows()
    for drug in GENERIC_POOL:
        ttys = rows.get(drug.generic)
        assert ttys is not None, f"{drug.generic!r} is not in rxnorm_lexicon.tsv"
        assert any(t in ("IN", "PIN") for t in ttys), (drug.generic, ttys)


def test_every_brand_pool_entry_has_a_real_brand_name_and_a_real_generic():
    rows = _lexicon_rows()
    generic_names = {d.generic for d in GENERIC_POOL}
    for drug in BRAND_POOL:
        assert drug.brand is not None
        ttys = rows.get(drug.brand)
        assert ttys is not None, f"{drug.brand!r} is not in rxnorm_lexicon.tsv"
        assert "BN" in ttys, (drug.brand, ttys)
        assert (
            drug.generic in generic_names
        ), f"brand {drug.brand!r}'s generic {drug.generic!r} is not in GENERIC_POOL"


def test_pool_entries_are_unique_within_each_pool():
    # A duplicate (generic, category) pair would silently double a drug's sampling
    # weight. The same generic appearing under two DIFFERENT categories (e.g.
    # ciprofloxacin as both "oral" and "otic") is deliberate -- one ingredient, two
    # real routes -- so uniqueness is checked on the pair, not the bare name.
    generic_keys = [(d.generic, d.category) for d in GENERIC_POOL]
    brand_keys = [(d.brand, d.category) for d in BRAND_POOL]
    assert len(generic_keys) == len(set(generic_keys))
    assert len(brand_keys) == len(set(brand_keys))


def test_only_oral_entries_are_marked_taperable():
    for drug in ALL_DRUGS:
        if drug.taperable:
            assert drug.category == "oral", drug
            assert drug.generic in TAPERABLE_GENERICS, drug


def test_taper_schedules_exist_for_every_taperable_generic_and_strictly_decrease():
    def _mg(value: str) -> float:
        return float(value.split()[0])

    assert set(TAPER_SCHEDULES) == TAPERABLE_GENERICS
    for generic, schedules in TAPER_SCHEDULES.items():
        for schedule in schedules:
            assert len(schedule) >= 2, (generic, schedule)
            doses = [_mg(step) for step in schedule]
            assert doses == sorted(doses, reverse=True), (generic, schedule)


def test_taper_schedules_are_drug_specific_not_a_shared_default():
    # dexamethasone/methylprednisolone are dosed at a fraction of prednisone's mg
    # range -- a shared schedule across all three would render a clinically wrong
    # dose for two of them (the original bug this pins against regressing).
    prednisone_doses = {step for sched in TAPER_SCHEDULES["prednisone"] for step in sched}
    dexamethasone_doses = {step for sched in TAPER_SCHEDULES["dexamethasone"] for step in sched}
    assert prednisone_doses.isdisjoint(dexamethasone_doses)
    assert max(float(d.split()[0]) for d in dexamethasone_doses) < min(
        float(d.split()[0]) for d in prednisone_doses
    )


def test_category_profiles_cover_every_category_used_by_the_pool():
    used_categories = {drug.category for drug in ALL_DRUGS}
    assert used_categories <= set(CATEGORY_PROFILES)
    for category, profile in CATEGORY_PROFILES.items():
        assert profile.routes, category


def test_every_pool_drug_has_at_least_one_dose():
    for drug in ALL_DRUGS:
        assert drug.doses, drug
        for dose in drug.doses:
            assert dose.dosage, (drug.generic, dose)
            assert dose.form, (drug.generic, dose)
            assert dose.count >= 1, (drug.generic, dose)


def test_every_doses_strength_times_count_respects_the_drugs_own_ceiling():
    # The regression this guards: a dose must never combine a strength and a count
    # that together exceed this drug's own usual single-dose ceiling (see
    # synthetic_templates.usual_max_single_dose) -- that was the "Doxycycline 100 mg
    # 2 tablets" (200 mg, double the usual single dose) class of bug.
    import re

    numeric_re = re.compile(r"[-+]?\d*\.?\d+")

    for drug in ALL_DRUGS:
        ceiling = usual_max_single_dose(drug)
        for dose in drug.doses:
            if dose.strength is None or "%" in dose.strength:
                continue  # no additive "total dose" concept for % concentrations
            match = numeric_re.search(dose.strength)
            assert match, (drug.generic, dose)
            total = float(match.group()) * dose.count
            assert ceiling is not None and total <= ceiling + 1e-9, (
                drug.generic,
                dose,
                total,
                ceiling,
            )


def test_no_dose_frequency_combination_exceeds_the_drugs_daily_max():
    # The regression this guards: a dose and a frequency it's allowed to render with
    # must never together exceed this drug's well-established max daily dose (e.g.
    # acetaminophen's 4 g/day) -- checked at the MOST FREQUENT end of a ranged
    # interval like "q4-6h PRN" (policy: the check is about what a patient *could*
    # take, not what's typical).
    checked_a_capped_drug = False
    for drug in ALL_DRUGS:
        for dose in drug.doses:
            for frequency in all_dose_frequencies(drug, dose):
                result = exceeds_daily_max(drug, dose, frequency)
                if result is None:
                    continue
                checked_a_capped_drug = True
                assert not result, (drug.generic, dose, frequency)
    assert checked_a_capped_drug  # sanity: at least one drug actually has a cap


def test_times_per_day_uses_the_most_frequent_end_of_a_ranged_interval():
    assert times_per_day("q4-6h PRN") == times_per_day("q4h PRN") == 6
    assert times_per_day("q6-8h PRN") == times_per_day("q6h PRN") == 4
    assert times_per_day("PRN") is None  # no interval stated -- not checkable
    assert times_per_day("as needed for allergic reaction") is None


def test_fexofenadine_frequency_is_tied_to_its_own_strength_not_the_drug():
    # Regression: 180 mg is once daily, 60 mg is BID -- a drug-level frequency pool
    # shared across both strengths would wrongly allow "180 mg BID".
    fexofenadine = next(d for d in GENERIC_POOL if d.generic == "fexofenadine")
    by_strength = {dose.strength: dose for dose in fexofenadine.doses}
    assert dose_frequencies(fexofenadine, by_strength["60 mg"]) == ("BID",)
    assert dose_frequencies(fexofenadine, by_strength["180 mg"]) == ("daily",)


def test_ipratropium_has_no_prn_frequency():
    # Regression: ipratropium is a scheduled maintenance bronchodilator, not a
    # rescue agent -- unlike albuterol, it must never be PRN-capable.
    for drug in ALL_DRUGS:
        if drug.generic == "ipratropium":
            assert not is_prn_capable(drug), drug
            for dose in drug.doses:
                assert not is_dose_prn_capable(drug, dose), (drug, dose)
                assert not dose_prn_frequencies(drug, dose), (drug, dose)


def test_every_declared_drug_class_groups_at_least_two_drugs():
    # A drug_class defined for only one drug restricts nothing -- either it's dead
    # weight or a sibling was meant to share it and doesn't.
    counts: dict[str, int] = {}
    for drug in ALL_DRUGS:
        if drug.drug_class:
            counts[drug.drug_class] = counts.get(drug.drug_class, 0) + 1
    for drug_class, count in counts.items():
        assert count >= 2, (drug_class, count)


def test_every_dose_has_at_least_one_resolvable_frequency():
    # A dose with neither its own frequencies/prn_frequencies nor a drug-level
    # default to fall back to would be unrenderable.
    for drug in ALL_DRUGS:
        for dose in drug.doses:
            assert all_dose_frequencies(drug, dose), (drug.generic, dose)


def test_prn_pool_spans_the_documented_indications_only():
    # PRN is restricted to drugs commonly used as needed in practice: rescue
    # inhalers, analgesics, antiemetics, sedative/anxiolytics, and laxatives. A
    # scheduled-only drug (e.g. a maintenance antihypertensive or an inhaled
    # corticosteroid controller) must never carry a prn_frequencies entry.
    prn_generics = {d.generic for d in ALL_DRUGS if is_prn_capable(d)}
    scheduled_controllers = {"fluticasone", "budesonide", "tiotropium", "salmeterol"}
    maintenance_antihypertensives = {"lisinopril", "losartan", "amlodipine"}
    assert scheduled_controllers.isdisjoint(prn_generics)
    assert maintenance_antihypertensives.isdisjoint(prn_generics)


def test_no_drug_has_overlapping_scheduled_and_prn_frequency_strings():
    # A frequency string should never appear in both buckets for the same drug --
    # that would make the scheduled/PRN distinction ambiguous for a consumer reading
    # the gold data.
    for drug in ALL_DRUGS:
        assert set(drug.frequencies).isdisjoint(drug.prn_frequencies), drug


def test_brand_pool_doses_and_frequencies_match_their_generic():
    # A brand's dosing must be its own ingredient's real dosing, not re-guessed --
    # checked here so a future edit to one side can't silently drift from the other.
    generics_by_name: dict[str, list] = {}
    for drug in GENERIC_POOL:
        generics_by_name.setdefault(drug.generic, []).append(drug)

    for brand in BRAND_POOL:
        matches = [
            d for d in generics_by_name.get(brand.generic, []) if d.category == brand.category
        ]
        assert matches, (brand.brand, brand.generic, brand.category)
        generic_entry = matches[0]
        brand_strengths = {dose.strength for dose in brand.doses}
        generic_strengths = {dose.strength for dose in generic_entry.doses}
        assert brand_strengths <= generic_strengths, (
            brand.brand,
            brand_strengths,
            generic_strengths,
        )
        assert set(brand.frequencies) <= set(generic_entry.frequencies), brand.brand
        assert set(brand.prn_frequencies) <= set(generic_entry.prn_frequencies), brand.brand
        assert brand.drug_class == generic_entry.drug_class, (
            brand.brand,
            brand.drug_class,
            generic_entry.drug_class,
        )


def test_dedup_keys_link_the_same_generic_across_different_categories():
    # Regression: ciprofloxacin is both an oral antibiotic (drug_class
    # "oral_antibiotic") and an otic drop (drug_class None). Deduplicating only by
    # drug_class would let both appear in one document as if they were unrelated
    # drugs; dedup_keys must still link them via their shared generic name.
    oral_cipro = next(
        d for d in GENERIC_POOL if d.generic == "ciprofloxacin" and d.category == "oral"
    )
    otic_cipro = next(
        d for d in GENERIC_POOL if d.generic == "ciprofloxacin" and d.category == "otic"
    )
    assert dedup_keys(oral_cipro) & dedup_keys(otic_cipro)


def test_ophthalmic_and_otic_routes_are_distinct_from_oral_routes():
    oral_routes = set(CATEGORY_PROFILES["oral"].routes)
    ophthalmic_routes = set(CATEGORY_PROFILES["ophthalmic"].routes)
    otic_routes = set(CATEGORY_PROFILES["otic"].routes)
    assert ophthalmic_routes == {"OU", "OS", "OD"}
    assert otic_routes == {"AU", "AS", "AD"}
    assert not (ophthalmic_routes | otic_routes) & oral_routes


def test_no_template_family_is_in_both_splits():
    assert set(TRAIN_FAMILIES) & set(TEST_FAMILIES) == set()
    assert set(TRAIN_FAMILIES) | set(TEST_FAMILIES) == set(TEMPLATE_FAMILIES)


def test_every_family_declares_at_least_one_notation_axis():
    assert set(FAMILY_NOTATION_AXES) == set(TEMPLATE_FAMILIES)
    for family, axes in FAMILY_NOTATION_AXES.items():
        assert axes, family
        assert axes <= set(NOTATION_AXES), (family, axes)


def test_declared_axes_union_to_every_axis_on_both_sides_of_the_split():
    # Documentation-level check only -- the real guarantee is enforced against
    # generated documents in tests/test_synthetic_data.py's coverage test.
    train_axes = set().union(*(FAMILY_NOTATION_AXES[f] for f in TRAIN_FAMILIES))
    test_axes = set().union(*(FAMILY_NOTATION_AXES[f] for f in TEST_FAMILIES))
    assert train_axes == set(NOTATION_AXES)
    assert test_axes == set(NOTATION_AXES)


# --- drug-name abbreviations ---


def test_every_abbreviation_expands_to_a_real_pool_drug():
    """A drug removed from GENERIC_POOL must fail here, not silently empty the corpus."""
    for abbreviation in ABBREVIATION_POOL:
        assert resolve_abbreviation(abbreviation).generic == abbreviation.generic


def test_abbreviation_surfaces_are_unique():
    surfaces = [a.surface for a in ABBREVIATION_POOL]
    assert len(surfaces) == len(set(surfaces))


def test_ambiguous_abbreviations_declare_a_non_drug_sense_and_others_do_not():
    for abbreviation in ABBREVIATION_POOL:
        assert abbreviation.ambiguous == bool(abbreviation.non_drug_senses), abbreviation.surface


def test_every_non_drug_sense_contains_its_own_surface_form():
    """A sense phrase that doesn't actually contain the abbreviation would make the
    negative label meaningless -- the collision is the whole point.

    Case-insensitive on purpose: notes write "Hct 32%" as readily as "HCT", and
    extract_rules normalizes case before matching, so a lowercase-written sense is just as
    live a false-positive opportunity as an upper-case one."""
    for abbreviation in ABBREVIATION_POOL:
        for sense in abbreviation.non_drug_senses:
            assert abbreviation.surface.lower() in sense.lower(), (abbreviation.surface, sense)


def test_no_abbreviation_expands_to_a_generic_another_abbreviation_also_claims():
    """Two surfaces meaning the same drug is fine (HCTZ/HCT). A surface whose expansion is
    contested -- DPH as diphenhydramine or phenytoin, LEV as any of three pool drugs -- is
    not representable here and must stay out of the pool; see the comment above
    ABBREVIATION_POOL."""
    assert {"DPH", "LEV"}.isdisjoint({a.surface for a in ABBREVIATION_POOL})


def test_an_abbreviation_resolving_to_a_duplicated_generic_takes_the_oral_form():
    """Two generics appear twice in GENERIC_POOL under different categories;
    resolve_abbreviation takes the first, which must be the oral one an abbreviated
    discharge-list prescription means."""
    cipro = next(a for a in ABBREVIATION_POOL if a.generic == "ciprofloxacin")
    assert resolve_abbreviation(cipro).category == "oral"


def test_abbreviation_axes_are_kept_out_of_the_layout_split_invariant():
    """NOTATION_AXES carries the "appears in BOTH layout splits" guarantee. The
    abbreviation corpus sits outside that split, so folding its axes in would make the
    two coverage tests above unsatisfiable -- and quietly weakening those tests to
    accommodate it is exactly the failure this guards against."""
    assert set(ABBREVIATION_AXES).isdisjoint(NOTATION_AXES)
    assert ABBREVIATION_FAMILY not in TEMPLATE_FAMILIES


def test_the_route_only_abbreviation_is_a_route_and_never_a_pool_drug():
    """INH is the inhaled route here, and isoniazid is deliberately not in the pool, so
    no document can render INH as a drug name."""
    assert ROUTE_ONLY_ABBREVIATION in CATEGORY_PROFILES[ROUTE_ONLY_ABBREVIATION_CATEGORY].routes
    assert ROUTE_ONLY_ABBREVIATION not in {a.surface for a in ABBREVIATION_POOL}
    assert "isoniazid" not in {d.generic for d in GENERIC_POOL}
