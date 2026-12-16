"""Build the brand -> generic (ingredient) map from the NLM RxNav API.

Runnable as: python -m lablens.rxnorm_brands [--out PATH] [--timeout SECONDS] [--retries N]
    [--limit N] [--sleep SECONDS]

Reads the BN (brand name) rows of `resources/rxnorm_lexicon.tsv` and resolves each to its
RxNorm ingredient(s), writing **one row per (brand, ingredient) pair**: a combination brand
resolves to several ingredients (Lotrel -> amlodipine + benazepril) and gets several rows, so
nothing downstream has to pick one arbitrarily. The RxNorm version is recorded per row, the
same provenance the lexicon itself carries.

Scope -- this table has exactly two uses:
  1. retrieval query expansion (lablens.retrieval), and
  2. a reader-facing "Lipitor (atorvastatin)" gloss.
It must **never** rewrite `Medication.drug`, which stays the surface form the document wrote,
and it is deliberately **not** wired into `ade_eval.drugs_match`. docs/bias.md records that gap
as unfixed on purpose: "changing `drugs_match` changes frozen-set scores." This module does not
reopen that decision.

It is also built from RxNav alone. `synthetic_data.py` emits its own `generic` field on brand
mentions; sourcing the map from that generator would make it circular against the very
evaluation it is scored by -- the same trap docs/decisions/README.md already names for
synthetic recall.

Privacy: only the RxNorm vocabulary is fetched, and only at build time. No document text is
ever sent anywhere, and nothing in this module runs on the request path -- serving reads the
committed TSV.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from functools import lru_cache
from importlib import resources
from pathlib import Path

# _get_json is private to rxnorm.py but is exactly the RxNav fetch-with-retry this module
# needs; importing it is the same cross-module reuse of a private that extract_cascade.py
# already does with extract_rules' context regexes, and is preferable to a second copy of
# the retry/backoff logic.
from lablens.rxnorm import RXNAV_BASE, RxNavError, _get_json, write_tsv

logger = logging.getLogger(__name__)

COLUMNS = ("brand_name", "brand_rxcui", "ingredient_name", "ingredient_rxcui", "rxnorm_version")

BRAND_TTY = "BN"
INGREDIENT_TTY = "IN"

BRAND_MAP_RESOURCE = "resources/rxnorm_brand_to_generic.tsv"
DEFAULT_OUT = Path(__file__).parent / "resources" / "rxnorm_brand_to_generic.tsv"
LEXICON_RESOURCE = "resources/rxnorm_lexicon.tsv"

# RxNav asks callers to stay under 20 requests/second. One brand is one request and the
# lexicon holds ~5,100 of them, so a small fixed pause keeps the whole build comfortably
# inside that limit at the cost of a few minutes.
DEFAULT_SLEEP_SECONDS = 0.06


def load_brand_rows() -> list[dict[str, str]]:
    """The lexicon's BN rows that carry an rxcui, as {name, rxcui}. A BN row without an rxcui
    cannot be resolved (nothing to ask RxNav about) and is skipped."""
    data = resources.files("lablens").joinpath(LEXICON_RESOURCE).read_text(encoding="utf-8")
    brands = []
    for row in csv.DictReader(data.splitlines(), delimiter="\t"):
        if row["tty"] == BRAND_TTY and row["rxcui"]:
            brands.append({"name": row["name"], "rxcui": row["rxcui"]})
    return brands


def lexicon_rxnorm_version() -> str:
    """The RxNorm release the lexicon was built from, copied onto every row written here so
    the two files can be checked against each other."""
    data = resources.files("lablens").joinpath(LEXICON_RESOURCE).read_text(encoding="utf-8")
    for row in csv.DictReader(data.splitlines(), delimiter="\t"):
        return row["rxnorm_version"]
    raise RxNavError("lexicon TSV has no rows to read a version from")


def fetch_ingredients(rxcui: str, *, timeout: float, retries: int) -> list[dict[str, str]]:
    """Ingredient concepts related to one brand RxCUI, as [{name, rxcui}, ...].

    A brand with several ingredients returns several concepts -- that is the combination case
    this module exists to represent, not an error. A brand RxNav knows no ingredient for
    returns an empty list rather than raising: a missing relation is ordinary vocabulary
    sparseness, and failing the whole build over one brand would be wrong.
    """
    url = f"{RXNAV_BASE}/rxcui/{rxcui}/related.json?tty={INGREDIENT_TTY}"
    data = _get_json(url, timeout=timeout, retries=retries)
    groups = data.get("relatedGroup", {}).get("conceptGroup") or []
    ingredients = []
    for group in groups:
        if group.get("tty") != INGREDIENT_TTY:
            continue
        for concept in group.get("conceptProperties") or []:
            name = (concept.get("name") or "").strip().lower()
            if name:
                ingredients.append({"name": name, "rxcui": concept.get("rxcui", "")})
    return ingredients


def build_rows(
    brands: list[dict[str, str]],
    ingredients_by_brand: dict[str, list[dict[str, str]]],
    version: str,
) -> list[dict[str, str]]:
    """One row per (brand, ingredient) pair, sorted and de-duplicated so the file is
    byte-identical for the same inputs on every platform."""
    seen: set[tuple[str, str]] = set()
    rows = []
    for brand in brands:
        for ingredient in ingredients_by_brand.get(brand["rxcui"], []):
            key = (brand["name"], ingredient["name"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "brand_name": brand["name"],
                    "brand_rxcui": brand["rxcui"],
                    "ingredient_name": ingredient["name"],
                    "ingredient_rxcui": ingredient["rxcui"],
                    "rxnorm_version": version,
                }
            )
    return sorted(rows, key=lambda r: (r["brand_name"], r["ingredient_name"]))


@lru_cache(maxsize=1)
def _load_map() -> dict[str, tuple[str, ...]]:
    """brand name (lowercase) -> its ingredient names, in file order.

    Returns an empty map when the resource has not been built yet, so retrieval degrades to
    surface-form-only queries rather than failing. The lexicon is the system's spine and its
    absence is fatal; this table is an enhancement and its absence is not.
    """
    try:
        data = resources.files("lablens").joinpath(BRAND_MAP_RESOURCE).read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.debug("brand->generic map not built; retrieval will use surface forms only")
        return {}
    mapping: dict[str, list[str]] = {}
    for row in csv.DictReader(data.splitlines(), delimiter="\t"):
        mapping.setdefault(row["brand_name"], []).append(row["ingredient_name"])
    return {brand: tuple(names) for brand, names in mapping.items()}


def clear_cache() -> None:
    _load_map.cache_clear()


def generics_for(name: str) -> tuple[str, ...]:
    """Ingredient names for a brand, or an empty tuple if `name` is not a known brand.

    Retrieval and display only -- see the module docstring. Never use this to rewrite an
    extracted drug string.
    """
    return _load_map().get(name.strip().lower(), ())


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Build the RxNorm brand->generic map.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--limit", type=int, default=None, help="Resolve only the first N brands (smoke tests)."
    )
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_SECONDS)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    version = lexicon_rxnorm_version()
    brands = load_brand_rows()
    if args.limit is not None:
        brands = brands[: args.limit]
    print(f"RxNorm version (from lexicon): {version}")
    print(f"brand rows to resolve: {len(brands)}")

    ingredients_by_brand: dict[str, list[dict[str, str]]] = {}
    unresolved = 0
    for i, brand in enumerate(brands, start=1):
        ingredients = fetch_ingredients(brand["rxcui"], timeout=args.timeout, retries=args.retries)
        if not ingredients:
            unresolved += 1
        ingredients_by_brand[brand["rxcui"]] = ingredients
        if i % 500 == 0:
            print(f"  resolved {i}/{len(brands)}")
        if args.sleep:
            time.sleep(args.sleep)

    rows = build_rows(brands, ingredients_by_brand, version)
    write_tsv(args.out, rows, COLUMNS)

    multi = sum(1 for b in brands if len(ingredients_by_brand.get(b["rxcui"], [])) > 1)
    print(f"rows: {len(rows)}")
    print(f"  brands resolved: {len(brands) - unresolved}")
    print(f"  brands with no ingredient in RxNorm: {unresolved}")
    print(f"  combination brands (>1 ingredient): {multi}")
    print(f"wrote {args.out}")
    return args.out


if __name__ == "__main__":
    main()
