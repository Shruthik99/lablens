import csv
from importlib import resources

from lablens.synthetic_templates import (
    ALL_DRUGS,
    BRAND_POOL,
    CATEGORY_PROFILES,
    FAMILY_NOTATION_AXES,
    GENERIC_POOL,
    NOTATION_AXES,
    TAPER_SCHEDULES,
    TAPERABLE_GENERICS,
    TEMPLATE_FAMILIES,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    all_frequencies,
    is_prn_capable,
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
        assert profile.dosages, category


def test_every_pool_drug_has_at_least_one_frequency():
    # A drug with neither frequencies nor prn_frequencies would be unrenderable.
    for drug in ALL_DRUGS:
        assert all_frequencies(drug), drug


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


def test_brand_pool_strengths_and_frequencies_match_their_generic():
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
        assert set(brand.strengths) <= set(generic_entry.strengths) or (
            not brand.strengths and not generic_entry.strengths
        ), (brand.brand, brand.strengths, generic_entry.strengths)
        assert set(brand.frequencies) <= set(generic_entry.frequencies), brand.brand
        assert set(brand.prn_frequencies) <= set(generic_entry.prn_frequencies), brand.brand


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
