"""Slice definitions for subgroup robustness analysis of the medication extractors.

Every slice here is computed from the GOLD side of an evaluation set -- the annotated drug
names and the sentence itself -- and never from a model's predictions. That ordering is the
whole point: a slice defined from predictions would move whenever the model moves, and
comparing extractors across it would be meaningless. All slice labels are therefore fixed
before any run record is read.

Slices:
  drug_class   brand / generic / not_in_lexicon, from the RxNorm term type of the gold name
  abbreviation abbrev / full_name, from the surface form of the gold name
  length_bin   short / medium / long, from sentence character length
  gold_count   zero / single / multiple, from the number of gold drugs in the sentence
  dataset      labeled post-hoc by the caller (ade / glaucoma)

drug_class and abbreviation are properties of a single drug mention, so they are only
defined for sentences with exactly one gold drug (see `single_gold_drug_only`). In those
sentences the sentence-level recall_hits/recall_total IS that one drug's outcome, which
makes attribution exact without re-running any extractor. length_bin and gold_count are
sentence-level and defined everywhere.

Nothing in this module returns, logs or stores sentence or drug text -- only labels.
"""

from __future__ import annotations

import re

from lablens import extract_rules

# --- drug_class ---

BRAND = "brand"
GENERIC = "generic"
NOT_IN_LEXICON = "not_in_lexicon"
DRUG_CLASSES = (BRAND, GENERIC, NOT_IN_LEXICON)

# RxNorm term types: BN is a brand name, IN an ingredient, PIN a precise ingredient.
_BRAND_TTYS = frozenset({"BN"})
_GENERIC_TTYS = frozenset({"IN", "PIN"})

# --- abbreviation ---

ABBREV = "abbrev"
FULL_NAME = "full_name"
ABBREVIATION_CLASSES = (ABBREV, FULL_NAME)

# A gold mention written entirely in capitals/digits and 2-6 characters long (ASA, HCTZ,
# MTX, NTG, 5FU). Deliberately a surface-form rule, not a curated list: the project has no
# abbreviation lexicon, and a hand-built one assembled while looking at these sets would be
# fitted to them. It will miss lowercase abbreviations and will catch a drug name shouted in
# all caps; both are stated as limitations in docs/bias.md rather than patched with
# special cases.
_ABBREV_RE = re.compile(r"^[A-Z0-9]{2,6}$")

# --- length_bin ---

SHORT = "short"
MEDIUM = "medium"
LONG = "long"
LENGTH_BINS = (SHORT, MEDIUM, LONG)

# Tertile cut points in characters, pre-registered from the ADE *dev* split (n=854:
# p33=100, p67=152) so the test splits never shaped them. Applied unchanged to glaucoma,
# where they are deliberately lopsided -- that skew is a reported property of the dataset,
# not a reason to refit the bins per dataset (which would make slices incomparable).
DEFAULT_LENGTH_BINS = (100, 152)

# --- gold_count ---

ZERO = "zero"
SINGLE = "single"
MULTIPLE = "multiple"
GOLD_COUNT_BINS = (ZERO, SINGLE, MULTIPLE)

# Slices below this many sentences are reported but flagged exploratory.
DEFAULT_MIN_SUPPORT = 30

SLICE_NAMES = ("drug_class", "abbreviation", "length_bin", "gold_count", "dataset")

# Slices defined on a single drug mention, so only valid where gold_count == "single".
SINGLE_DRUG_SLICES = frozenset({"drug_class", "abbreviation"})


def drug_class(name: str, mode: str = extract_rules.DEFAULT_LEXICON_MODE) -> str:
    """Classify a gold drug name as brand, generic, or absent from the lexicon.

    not_in_lexicon is a real, reportable category, not an error bucket: roughly a quarter of
    gold mentions in both evaluation sets fall in it, and for the rules extractor it is close
    to deterministic (it can only match terms the lexicon holds). That makes the slice
    diagnostic for rules and genuinely informative for T5/LLM -- see docs/bias.md.
    """
    entry = extract_rules.lookup(name, mode)
    if entry is None or entry.tty is None:
        return NOT_IN_LEXICON
    if entry.tty in _BRAND_TTYS:
        return BRAND
    if entry.tty in _GENERIC_TTYS:
        return GENERIC
    return NOT_IN_LEXICON


def abbreviation_class(name: str) -> str:
    """abbrev if the gold mention is a short all-caps/digit token, else full_name."""
    return ABBREV if _ABBREV_RE.match(name.strip()) else FULL_NAME


def length_bin(n_chars: int, bins: tuple[int, int] = DEFAULT_LENGTH_BINS) -> str:
    """Bin a sentence by character length. Bounds are inclusive: with (100, 152),
    100 -> short, 101 -> medium, 152 -> medium, 153 -> long."""
    low, high = bins
    if n_chars <= low:
        return SHORT
    if n_chars <= high:
        return MEDIUM
    return LONG


def gold_count_bin(n_gold: int) -> str:
    """Bin a sentence by how many gold drugs it holds."""
    if n_gold <= 0:
        return ZERO
    if n_gold == 1:
        return SINGLE
    return MULTIPLE


def single_gold_drug_only(slice_name: str) -> bool:
    """True for slices that are only defined on single-gold-drug sentences."""
    return slice_name in SINGLE_DRUG_SLICES


def build_slice_labels(
    gold_drugs: list[str],
    n_chars: int,
    dataset: str,
    *,
    mode: str = extract_rules.DEFAULT_LEXICON_MODE,
    bins: tuple[int, int] = DEFAULT_LENGTH_BINS,
) -> dict[str, str | None]:
    """All slice labels for one sentence, from its gold annotations alone.

    drug_class/abbreviation are None unless the sentence has exactly one gold drug, so that
    a sentence can never be counted under a drug-level slice whose outcome it does not
    cleanly attribute.
    """
    count_bin = gold_count_bin(len(gold_drugs))
    labels: dict[str, str | None] = {
        "length_bin": length_bin(n_chars, bins),
        "gold_count": count_bin,
        "dataset": dataset,
        "drug_class": None,
        "abbreviation": None,
    }
    if count_bin == SINGLE:
        name = gold_drugs[0]
        labels["drug_class"] = drug_class(name, mode)
        labels["abbreviation"] = abbreviation_class(name)
    return labels
