from lablens import rxnorm_brands

_RELATED_RESPONSE = {
    "relatedGroup": {
        "rxcui": "153165",
        "conceptGroup": [
            {"tty": "BN"},
            {
                "tty": "IN",
                "conceptProperties": [
                    {"rxcui": "17767", "name": "Amlodipine", "tty": "IN"},
                    {"rxcui": "18867", "name": "Benazepril", "tty": "IN"},
                ],
            },
        ],
    }
}


def test_fetch_ingredients_returns_every_ingredient_of_a_combination_brand(monkeypatch):
    monkeypatch.setattr(rxnorm_brands, "_get_json", lambda url, **kw: _RELATED_RESPONSE)
    ingredients = rxnorm_brands.fetch_ingredients("153165", timeout=1, retries=0)
    assert [i["name"] for i in ingredients] == ["amlodipine", "benazepril"]


def test_fetch_ingredients_returns_empty_when_rxnorm_knows_no_ingredient(monkeypatch):
    """A brand with no ingredient relation is ordinary vocabulary sparseness, not a build
    failure -- one unresolvable brand must not abort a 5,000-brand run."""
    monkeypatch.setattr(rxnorm_brands, "_get_json", lambda url, **kw: {"relatedGroup": {}})
    assert rxnorm_brands.fetch_ingredients("999", timeout=1, retries=0) == []


def test_build_rows_writes_one_row_per_brand_ingredient_pair():
    brands = [{"name": "lotrel", "rxcui": "153165"}, {"name": "lipitor", "rxcui": "153165"}]
    ingredients = {
        "153165": [
            {"name": "amlodipine", "rxcui": "17767"},
            {"name": "benazepril", "rxcui": "18867"},
        ]
    }
    rows = rxnorm_brands.build_rows(brands, ingredients, "02-Nov-2026")
    pairs = [(r["brand_name"], r["ingredient_name"]) for r in rows]
    assert pairs == [
        ("lipitor", "amlodipine"),
        ("lipitor", "benazepril"),
        ("lotrel", "amlodipine"),
        ("lotrel", "benazepril"),
    ]
    assert {r["rxnorm_version"] for r in rows} == {"02-Nov-2026"}


def test_build_rows_is_sorted_and_deduplicated():
    """The TSV is a committed resource; the same inputs must produce identical bytes."""
    brands = [{"name": "zocor", "rxcui": "1"}, {"name": "advil", "rxcui": "2"}]
    ingredients = {
        "1": [{"name": "simvastatin", "rxcui": "36567"}, {"name": "simvastatin", "rxcui": "36567"}],
        "2": [{"name": "ibuprofen", "rxcui": "5640"}],
    }
    rows = rxnorm_brands.build_rows(brands, ingredients, "02-Nov-2026")
    assert [r["brand_name"] for r in rows] == ["advil", "zocor"]
    assert len(rows) == 2


def test_written_tsv_is_byte_identical_across_runs(tmp_path):
    from lablens.rxnorm import write_tsv

    rows = rxnorm_brands.build_rows(
        [{"name": "lotrel", "rxcui": "1"}],
        {"1": [{"name": "amlodipine", "rxcui": "17767"}]},
        "02-Nov-2026",
    )
    first, second = tmp_path / "a.tsv", tmp_path / "b.tsv"
    write_tsv(first, rows, rxnorm_brands.COLUMNS)
    write_tsv(second, rows, rxnorm_brands.COLUMNS)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").splitlines()[0] == "\t".join(rxnorm_brands.COLUMNS)


def test_generics_for_returns_every_ingredient_and_empty_for_an_unknown_name(monkeypatch):
    monkeypatch.setattr(
        rxnorm_brands, "_load_map", lambda: {"lotrel": ("amlodipine", "benazepril")}
    )
    assert rxnorm_brands.generics_for("Lotrel") == ("amlodipine", "benazepril")
    assert rxnorm_brands.generics_for("metoprolol") == ()


def test_generics_for_degrades_to_empty_when_the_map_was_never_built(monkeypatch):
    """The lexicon is the system's spine and its absence is fatal; this table is an
    enhancement, so a missing file must degrade to surface-form-only retrieval.

    Absence is simulated rather than assumed: the map is a committed resource and is
    normally present, so a test that just called generics_for would pass only until someone
    built it.
    """

    def missing(*args, **kwargs):
        raise FileNotFoundError("resource not built")

    rxnorm_brands.clear_cache()
    monkeypatch.setattr(rxnorm_brands.resources, "files", missing)
    try:
        assert rxnorm_brands.generics_for("lotrel") == ()
    finally:
        rxnorm_brands.clear_cache()
