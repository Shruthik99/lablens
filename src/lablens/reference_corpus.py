"""Build the trusted reference corpus and its BM25 index.

Runnable as: python -m lablens.reference_corpus [--out data/reference] [--report PATH]
    [--dry-run] [--limit-ingredients N] [--no-cache|--refresh-cache]
    [--skip-medquad|--skip-mesh|--skip-rxclass|--skip-medlineplus]

**Only ingredients that matter are fetched.** The lexicon holds 18,406 IN/PIN names, most of
them obscure chemistry no discharge document names and no reference source covers. An
ingredient is selected if it has a brand name, is a curated abbreviation's target, or carries
an EPC/PE pharmacologic class; everything else is skipped. The selected set and the reason
for each is written to `reports/reference_corpus_ingredients.tsv` and committed, so the
corpus's scope is reviewable in a diff rather than implied. `--dry-run` reports the count and
stops. The trade is recorded in docs/data_card.md: an ingredient outside those three sets gets
no passage, and its explanation abstains.

**RxClass is walked by class, not by ingredient.** Asking "which classes does this ingredient
have?" is one request per ingredient; asking "who belongs to this class?" is one per class
(762 EPC + 1,873 PE) and yields the same mapping completely. That is both the cheaper query
and the one that can answer "which ingredients matter?" before any per-ingredient work.

Every request is cached under `data/reference_cache/` (see `lablens.fetching`), so an
interrupted build resumes rather than starting over, and every request carries a short
timeout so one hung endpoint cannot stall thousands of them.

**One bad fetch never aborts the build.** Connection-level failures are retried with bounded
backoff (`rxnorm._get_json`); a request that still fails is logged, counted per source in the
report's `fetch_failures`, and skipped, costing that term's passage rather than the hours of
work already done. Such a failure is deliberately **not** cached, so a later run retries it --
unlike a genuine "no such descriptor", which is cached precisely so it is never asked again.

Three sources, each already licence-checked in DATA_LICENSES.md:

| Source     | Contributes                   | Terms |
|------------|-------------------------------|-------|
| MedQuAD    | condition/disease passages    | CC BY 4.0; cite Ben Abacha & Demner-Fushman (2019) |
| MeSH (NLM) | term/procedure scope notes    | credit NLM, no implied endorsement, state version |
| RxClass    | drug class facts (EPC, PE)    | free NLM API; credit NLM, state RxNorm version |

**MedlinePlus is links only.** `medlineplus_links.tsv` maps an RxCUI to a URL and nothing
else. Its drug monographs are copyrighted and are never fetched, chunked, embedded, stored or
quoted -- docs/architecture.md section 8 states this as a hard limit on index construction,
and `_fetch_medlineplus_url` reads the link out of the Connect response and discards the rest.

**Matching is exact or it abstains.** MeSH is looked up by exact descriptor label, never by
prefix or fuzzy match: docs/data-inspection.md records prefix matching resolving "catheter" to
"Catheter Ablation", and a confidently wrong reference passage is worse than none. RxClass is
restricted to EPC (established pharmacologic class) and PE (physiologic effect). Where no
exact match exists, the drug simply gets no passage from that source and the explanation layer
abstains.

**This module owns the grounding guarantee retrieval relies on.** `subject_terms_for` tags a
passage with a drug name only when that name is literally present in the passage's own text,
as a whole word, so `retrieval.BM25Retriever` can treat a subject-tag hit as a grounded hit
and skip re-checking at query time. `IngredientMatcher` does that matching in one pass per
passage with semantics identical to `grounding.is_drug_grounded`, which the per-candidate
version used and which the equivalence test still pins it to.

Privacy: this is an offline build step. Only vocabulary terms and drug names are sent to NLM
endpoints -- never document text -- and nothing here runs on the request path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from lablens import extract_rules, retrieval, rxnorm_brands
from lablens.fetching import DEFAULT_PROGRESS_EVERY, FETCH_FAILED, MISS, JsonCache, Progress
from lablens.grounding import normalize
from lablens.rxnorm import RXNAV_BASE, RxNavError, _get_json, write_tsv

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = Path("data/reference")
DEFAULT_REPORT_PATH = Path("reports/reference_corpus_report.json")
# Committed, so the corpus's scope is reviewable in a diff rather than implied by whatever
# the lexicon happened to hold on build day. Drug vocabulary names only -- the same public
# vocabulary rxnorm_lexicon.tsv already commits, never patient data.
DEFAULT_INGREDIENTS_PATH = Path("reports/reference_corpus_ingredients.tsv")
# Deliberately OUTSIDE data/reference/, which holds the DVC-tracked build outputs: a resume
# cache is scratch, not a product of the stage. data/ is gitignored, so this is too.
DEFAULT_CACHE_DIR = Path("data/reference_cache")
DEFAULT_PARAMS_PATH = Path("params.yaml")

MEDQUAD_DATASET = "lavita/MedQuAD"
MEDQUAD_LICENSE = "CC BY 4.0"
MEDQUAD_ATTRIBUTION = (
    "MedQuAD (Ben Abacha & Demner-Fushman, 2019), CC BY 4.0. Segmented into passages; "
    "text otherwise unmodified."
)

MESH_LOOKUP_URL = "https://id.nlm.nih.gov/mesh/lookup/descriptor"
MESH_SPARQL_URL = "https://id.nlm.nih.gov/mesh/sparql"
MESH_LICENSE = "NLM Terms and Conditions"
MESH_ATTRIBUTION = (
    "Medical Subject Headings (MeSH), U.S. National Library of Medicine. "
    "NLM does not endorse this application."
)

RXCLASS_LICENSE = "NLM Terms and Conditions"
RXCLASS_ATTRIBUTION = (
    "RxClass, U.S. National Library of Medicine. NLM does not endorse this application."
)
# EPC (established pharmacologic class) and PE (physiologic effect) only. The other class
# types -- disease relations, indications, mechanism of action -- describe what a drug is used
# for or acts on, which is a clinical claim this project does not make ("explain, do not
# assess", architecture.md section 2). A pharmacologic class is a naming fact, not a judgment.
#
# Each class type is fetched from the single relation source that actually carries it,
# verified against the live API: EPC members come from DAILYMED (FDA SPL) and are empty in
# MEDRT; PE members come from MEDRT and are all but empty in DAILYMED. relaSource is
# mandatory -- omitting it is an HTTP error, not a wildcard.
RXCLASS_SOURCE_BY_CLASS_TYPE = {"EPC": "DAILYMED", "PE": "MEDRT"}
RXCLASS_CLASS_TYPES = tuple(RXCLASS_SOURCE_BY_CLASS_TYPE)

MEDLINEPLUS_CONNECT_URL = "https://connect.medlineplus.gov/service"
RXNORM_CODE_SYSTEM = "2.16.840.1.113883.6.88"  # RxNorm, per MedlinePlus Connect

MEDLINEPLUS_LINK_COLUMNS = ("rxcui", "ingredient_name", "url")

# A passage has to fit alongside a medication record in a 4B model's prompt. Sentence-aligned
# so a passage never ends mid-clause; a single sentence longer than this is kept whole rather
# than cut, since a truncated clinical sentence can invert its own meaning.
MAX_PASSAGE_CHARS = 1200

# Same sentence boundary rule as extract_rules/sectioning: punctuation then whitespace, so a
# decimal ("0.5 mg") is never a boundary.
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_SLEEP_SECONDS = 0.06

# Short on purpose. The previous 120 s meant a single hung request stalled the build for two
# minutes before the first retry; across thousands of requests that is the difference between
# a slow build and one that looks hung. Retry-with-backoff already covers a flaky endpoint.
DEFAULT_TIMEOUT_SECONDS = 30.0


def _clean(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", (text or "").strip())


@dataclass
class FetchFailures:
    """Per-source count of fetches that failed after every retry.

    A build spanning tens of thousands of NLM requests will lose some of them to transient
    connection resets, and losing hours of completed work to one of them is the wrong
    trade. A failure is logged, counted here, and skipped; the corpus is simply missing that
    term's passage until the next run retries it (the failure is never cached).
    """

    by_source: dict[str, int] = field(default_factory=dict)

    def record(self, source: str, term: str) -> None:
        self.by_source[source] = self.by_source.get(source, 0) + 1
        # The term is build-time RxNorm/MeSH vocabulary, not a value read from anyone's
        # document, so naming it here is not the patient-data leak architecture.md section 9
        # prohibits in request-path logs -- and without it a failure is unactionable. The
        # committed report still carries counts only.
        logger.warning("fetch failed after retries (%s): %s -- skipping", source, term)

    @property
    def total(self) -> int:
        return sum(self.by_source.values())

    def as_report(self) -> dict[str, Any]:
        return {"total": self.total, "by_source": dict(sorted(self.by_source.items()))}


def _pause(sleep: float, cache: JsonCache, url: str) -> None:
    """Rate-limit only when the network was actually used.

    A resume that is answered entirely from cache should run at local-disk speed; pausing
    between cache hits would make a free rerun as slow as the original build.
    """
    if sleep and cache.get(url) is MISS:
        time.sleep(sleep)


def resolve_medquad_revision(explicit: str | None, params_path: Path) -> str | None:
    """The pinned MedQuAD revision: the flag if given, else params.yaml.

    Reading params.yaml here is the same escape hatch `synthetic_data.py` and
    `data_quality.py` already use for values a CLI flag cannot carry cleanly, and it is what
    lets `make reference-corpus` pick up the pin without the Makefile restating it. Safe in
    this module -- it is a build script, not the serving path, so depending on pyyaml costs
    nothing (lablens.retrieval still must not).
    """
    if explicit:
        return explicit
    try:
        import yaml
    except ImportError:
        logger.warning("pyyaml not installed; cannot read the pinned MedQuAD revision")
        return None
    try:
        with open(params_path, encoding="utf-8") as f:
            revision = (yaml.safe_load(f) or {}).get("hf_revisions", {}).get("medquad")
    except FileNotFoundError:
        logger.warning("%s not found; MedQuAD revision unpinned", params_path)
        return None
    return revision or None


def chunk_passage_text(text: str, max_chars: int = MAX_PASSAGE_CHARS) -> list[str]:
    """Group sentences into passages of at most `max_chars`, never splitting a sentence."""
    sentences = [s for s in _SENTENCE_BREAK_RE.split(_clean(text)) if s]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


_WORD_CHAR_RE = re.compile(r"\w")
_TOKEN_RE = re.compile(r"\w+")


def _is_word_at(text: str, index: int) -> bool:
    return 0 <= index < len(text) and _WORD_CHAR_RE.match(text[index]) is not None


def _boundaries_ok(text: str, start: int, end: int, name: str) -> bool:
    """Exactly what `\\b<name>\\b` means at [start, end).

    A `\\b` next to a word character requires a non-word character (or an edge) outside it;
    a `\\b` next to a non-word character requires a word character outside it. The second
    case is why a name that does not begin and end with a word character cannot use the
    token index below.
    """
    if _WORD_CHAR_RE.match(name[0]):
        left = start == 0 or not _is_word_at(text, start - 1)
    else:
        left = _is_word_at(text, start - 1)
    if _WORD_CHAR_RE.match(name[-1]):
        right = not _is_word_at(text, end)
    else:
        right = _is_word_at(text, end)
    return left and right


class IngredientMatcher:
    """Finds every candidate name a passage mentions, in one pass over the passage.

    Replaces a per-candidate `grounding.is_drug_grounded` scan, which for the MedQuAD build
    meant 5,584 regex searches per passage -- each one re-normalizing the whole passage, and
    each compiling a distinct pattern against a `re` cache that only holds 512, so every
    single call recompiled. That is what made the step take hours of pure local computation.

    Here the passage is normalized and tokenized **once**, then each token is looked up in a
    dictionary keyed by the candidates' first token. A name is confirmed with `str.startswith`
    plus an explicit boundary check, so the matching semantics are identical to
    `\\b<name>\\b` on normalized text -- including nested names: a passage naming "insulin
    glargine" still reports both "insulin" and "insulin glargine", exactly as the
    per-candidate scan did.

    Keying on the first token is sound because a name can only begin at a token start, and
    the name's own leading `\\w+` run must then coincide with the haystack token there: if
    the name's first run ends inside the name the two runs are character-identical, and if
    the name is a single run then a longer haystack token would fail the trailing boundary
    anyway. Names that do not begin *and* end with a word character (71 of 5,584) break that
    assumption and fall back to a scan -- `str.find`, not a regex, so nothing is compiled.
    """

    def __init__(self, names: list[str]) -> None:
        self._by_first_token: dict[str, list[tuple[str, str]]] = {}
        self._irregular: list[tuple[str, str]] = []
        for original in names:
            if not original:
                continue
            name = normalize(original)
            if not name:
                continue
            if _WORD_CHAR_RE.match(name[0]) and _WORD_CHAR_RE.match(name[-1]):
                first_token = _TOKEN_RE.match(name).group(0)
                self._by_first_token.setdefault(first_token, []).append((name, original))
            else:
                self._irregular.append((name, original))

    def find(self, text: str) -> tuple[str, ...]:
        haystack = normalize(text)
        found: set[str] = set()

        for match in _TOKEN_RE.finditer(haystack):
            bucket = self._by_first_token.get(match.group(0))
            if bucket is None:
                continue
            start = match.start()
            for name, original in bucket:
                if original in found:
                    continue
                end = start + len(name)
                # The leading boundary holds by construction: we are at a token start and
                # the name begins with a word character.
                if haystack.startswith(name, start) and not _is_word_at(haystack, end):
                    found.add(original)

        for name, original in self._irregular:
            if original in found:
                continue
            at = haystack.find(name)
            while at != -1:
                if _boundaries_ok(haystack, at, at + len(name), name):
                    found.add(original)
                    break
                at = haystack.find(name, at + 1)

        return tuple(sorted(found))


def subject_terms_for(title: str, text: str, candidates: list[str]) -> tuple[str, ...]:
    """The candidate names this passage actually names, as whole words.

    This is the build-time half of retrieval's eligibility rule: a name is attached as a
    subject only if it is literally present here, so a subject-tag hit at query time is
    already a grounded hit.

    Builds a matcher per call, which is right for the one- or two-candidate callers (MeSH,
    RxClass). The MedQuAD build has 5,584 candidates and tens of thousands of passages, so it
    builds one `IngredientMatcher` up front and reuses it.
    """
    return IngredientMatcher(candidates).find(f"{title}\n{text}")


def _passage_record(
    passage_id: str,
    source: str,
    title: str,
    text: str,
    url: str | None,
    license_: str,
    attribution: str,
    subject_terms: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "id": passage_id,
        "source": source,
        "title": title,
        "text": text,
        "url": url,
        "license": license_,
        "attribution": attribution,
        "subject_terms": list(subject_terms),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def load_ingredient_names() -> list[str]:
    """Lexicon ingredient names (IN/PIN), the drug vocabulary the corpus is built around."""
    data = (
        resources.files("lablens")
        .joinpath("resources/rxnorm_lexicon.tsv")
        .read_text(encoding="utf-8")
    )
    names = []
    for row in csv.DictReader(data.splitlines(), delimiter="\t"):
        if row["tty"] in ("IN", "PIN") and row["name"]:
            names.append(row["name"])
    return sorted(set(names))


def load_ingredient_rxcuis() -> dict[str, str]:
    """Ingredient name -> RxCUI, for the RxClass and MedlinePlus lookups."""
    data = (
        resources.files("lablens")
        .joinpath("resources/rxnorm_lexicon.tsv")
        .read_text(encoding="utf-8")
    )
    out = {}
    for row in csv.DictReader(data.splitlines(), delimiter="\t"):
        if row["tty"] in ("IN", "PIN") and row["name"] and row["rxcui"]:
            out.setdefault(row["name"], row["rxcui"])
    return out


# --- which ingredients are worth building a corpus around ---------------------------------

REASON_BRAND = "brand"
REASON_ABBREVIATION = "abbreviation"
REASON_RXCLASS = "rxclass"

INGREDIENT_COLUMNS = ("ingredient_name", "rxcui", "reasons")


@dataclass(frozen=True)
class SelectedIngredient:
    name: str
    rxcui: str
    reasons: tuple[str, ...]


def load_brand_ingredients() -> set[str]:
    """Ingredients reachable from a brand name, per the committed brand->generic map.

    An ingredient someone's paperwork can name by brand is one a reader is likely to meet.
    Empty when the map has not been built, which simply drops this criterion rather than
    failing the build.
    """
    return {
        ingredient
        for ingredients in rxnorm_brands._load_map().values()
        for ingredient in ingredients
    }


def load_abbreviation_targets() -> set[str]:
    """Ingredients a curated clinical abbreviation expands to (MTX -> methotrexate).

    Small (around 30) but high-value: these are exactly the surface forms docs/bias.md
    measures the rules extractor missing entirely, so a reader meeting one needs the
    explanation most.
    """
    return {
        expansion.canonical.strip().lower() for expansion in extract_rules._ABBREVIATION_EXPANSIONS
    }


def select_ingredients(
    names: list[str],
    rxcuis: dict[str, str],
    rxclass_ingredients: set[str],
) -> list[SelectedIngredient]:
    """The ingredients worth fetching reference material for, each with why it qualified.

    An ingredient qualifies by having a brand name, by being an abbreviation target, or by
    carrying an EPC/PE pharmacologic class. Everything else in the lexicon is largely
    obscure chemistry that no discharge document names and that the reference sources do not
    cover anyway -- fetching for all 18,406 spends hours to find nothing. The trade is real
    and recorded in docs/data_card.md: an ingredient outside these three sets now gets no
    passage and its explanation abstains.
    """
    brands = load_brand_ingredients()
    abbreviations = load_abbreviation_targets()

    selected = []
    for name in names:
        reasons = []
        if name in brands:
            reasons.append(REASON_BRAND)
        if name in abbreviations:
            reasons.append(REASON_ABBREVIATION)
        if name in rxclass_ingredients:
            reasons.append(REASON_RXCLASS)
        if reasons:
            selected.append(
                SelectedIngredient(name=name, rxcui=rxcuis.get(name, ""), reasons=tuple(reasons))
            )
    return selected


def selection_counts(selected: list[SelectedIngredient], n_total: int) -> dict[str, Any]:
    by_reason: dict[str, int] = {}
    for ingredient in selected:
        for reason in ingredient.reasons:
            by_reason[reason] = by_reason.get(reason, 0) + 1
    return {
        "n_lexicon_ingredients": n_total,
        "n_selected": len(selected),
        "selected_fraction": (len(selected) / n_total) if n_total else None,
        "selected_by_reason": dict(sorted(by_reason.items())),
    }


def write_selected_ingredients(path: Path, selected: list[SelectedIngredient]) -> None:
    """Commit the corpus's scope, so it is reviewable in a diff and reproducible."""
    rows = [
        {
            "ingredient_name": ingredient.name,
            "rxcui": ingredient.rxcui,
            "reasons": "|".join(ingredient.reasons),
        }
        for ingredient in sorted(selected, key=lambda i: i.name)
    ]
    write_tsv(path, rows, INGREDIENT_COLUMNS)


# --- RxClass, walked by class rather than by ingredient -------------------------------------


def fetch_classes(
    class_type: str,
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    failures: FetchFailures | None = None,
) -> list[dict]:
    """Every RxClass class of one type (762 EPC, 1,873 PE at the time of writing)."""
    url = f"{RXNAV_BASE}/rxclass/allClasses.json?classTypes={class_type}"

    def load():
        try:
            data = _get_json(url, timeout=timeout, retries=retries)
        except RxNavError:
            return FETCH_FAILED
        return data.get("rxclassMinConceptList", {}).get("rxclassMinConcept") or []

    result = cache.fetch(url, load)
    if result is FETCH_FAILED:
        # Losing a whole class listing silently would silently shrink the ingredient
        # selection, so this one is loud: the run should be repeated rather than trusted.
        if failures is not None:
            failures.record("rxclass_all_classes", class_type)
        logger.error("could not list %s classes -- the selected set will be incomplete", class_type)
        return []
    return result


def fetch_class_members(
    class_id: str,
    rela_source: str,
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    failures: FetchFailures | None = None,
) -> list[dict[str, str]]:
    """Ingredient members of one class, as [{rxcui, name}]."""
    url = f"{RXNAV_BASE}/rxclass/classMembers.json?classId={class_id}&relaSource={rela_source}"

    def load():
        try:
            data = _get_json(url, timeout=timeout, retries=retries)
        except RxNavError:
            return FETCH_FAILED
        members = data.get("drugMemberGroup", {}).get("drugMember") or []
        out = []
        for member in members:
            concept = member.get("minConcept") or {}
            name = _clean(concept.get("name", "")).lower()
            if name and concept.get("tty") in ("IN", "PIN"):
                out.append({"name": name, "rxcui": concept.get("rxcui", "")})
        return out

    result = cache.fetch(url, load)
    if result is FETCH_FAILED:
        if failures is not None:
            failures.record("rxclass_members", class_id)
        return []
    return result


def build_class_map(
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    sleep: float,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
    failures: FetchFailures | None = None,
) -> dict[str, list[dict[str, str]]]:
    """ingredient name -> its EPC/PE classes, built by walking classes, not ingredients.

    Asking "which classes does this ingredient have?" once per ingredient is 18,406 requests.
    Asking "who belongs to this class?" once per class is ~2,635 and yields the same mapping
    completely -- and it answers the question before any per-ingredient work begins, which is
    what makes the selection count knowable up front.
    """
    classes: list[dict[str, str]] = []
    for class_type in RXCLASS_CLASS_TYPES:
        found = fetch_classes(
            class_type, cache=cache, timeout=timeout, retries=retries, failures=failures
        )
        print(f"  {class_type}: {len(found)} classes")
        classes.extend(
            {
                "class_id": c.get("classId", ""),
                "class_name": _clean(c.get("className", "")),
                "class_type": class_type,
            }
            for c in found
            if c.get("classId")
        )

    by_ingredient: dict[str, list[dict[str, str]]] = {}
    progress = Progress(len(classes), "rxclass members", every=progress_every)
    for klass in classes:
        source = RXCLASS_SOURCE_BY_CLASS_TYPE[klass["class_type"]]
        hit_cache = cache.get(
            f"{RXNAV_BASE}/rxclass/classMembers.json"
            f"?classId={klass['class_id']}&relaSource={source}"
        )
        members = fetch_class_members(
            klass["class_id"],
            source,
            cache=cache,
            timeout=timeout,
            retries=retries,
            failures=failures,
        )
        for member in members:
            entry = {
                "class_name": klass["class_name"],
                "class_type": klass["class_type"],
                "class_id": klass["class_id"],
            }
            existing = by_ingredient.setdefault(member["name"], [])
            if all(e["class_name"] != entry["class_name"] for e in existing):
                existing.append(entry)
        # Only pause when the network was actually used; a cached resume should be instant.
        if sleep and hit_cache is MISS:
            time.sleep(sleep)
        progress.advance()
    progress.finish()
    return by_ingredient


# --- MedQuAD -----------------------------------------------------------------------------


def build_medquad_passages(
    revision: str | None,
    candidates: list[str],
    *,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
) -> list[dict[str, Any]]:
    """MedQuAD question/answer rows with a non-empty answer, segmented into passages.

    Rows whose answer is blank are skipped: the MedlinePlus-sourced half of MedQuAD ships with
    answers removed for copyright, and docs/data-inspection.md records only 16,407 of 47,441
    rows carrying one.
    """
    from datasets import load_dataset  # heavy optional dep; imported where it is used

    dataset = load_dataset(MEDQUAD_DATASET, split="train", revision=revision)

    # Select the answered rows up front, in one cheap column read. Two reasons: roughly
    # two thirds of MedQuAD carries no answer at all (the MedlinePlus-sourced half is blanked
    # for copyright), and those rows are not spread evenly -- they sit in dense blocks. A
    # progress bar counting *all* rows therefore extrapolates a wildly wrong ETA from
    # whichever block it happens to be in. Counting answered rows measures the real work.
    answers = dataset["answer"]
    answered = [index for index, answer in enumerate(answers) if answer and answer.strip()]
    print(f"  medquad: {len(answered)} answered rows of {len(dataset)}")

    # One matcher for the whole build, not one per passage: constructing it is the only
    # per-candidate work, and it is paid once instead of tens of thousands of times.
    matcher = IngredientMatcher(candidates)

    passages: list[dict[str, Any]] = []
    progress = Progress(len(answered), "medquad answered rows", every=progress_every)
    for row_index in answered:
        progress.advance()
        row = dataset[row_index]
        answer = _clean(row.get("answer") or "")
        if not answer:
            continue
        title = _clean(row.get("question") or row.get("focus_area") or "")
        url = row.get("document_url") or None
        for ordinal, chunk in enumerate(chunk_passage_text(answer)):
            subjects = matcher.find(f"{title}\n{chunk}")
            if not subjects:
                continue  # a passage naming no drug can never be eligible; don't index it
            passages.append(
                _passage_record(
                    f"medquad:{row_index:06d}#{ordinal}",
                    "medquad",
                    title,
                    chunk,
                    url,
                    MEDQUAD_LICENSE,
                    MEDQUAD_ATTRIBUTION,
                    subjects,
                )
            )
    progress.finish()
    return passages


# --- MeSH --------------------------------------------------------------------------------


def fetch_mesh_descriptor(
    term: str,
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    failures: FetchFailures | None = None,
) -> dict[str, str] | None:
    """Exact-label MeSH descriptor lookup, or None.

    `match=exact` is not optional here: docs/data-inspection.md records prefix matching
    resolving "catheter" to "Catheter Ablation", and a wrong descriptor would attach a
    confidently wrong passage to a drug.
    """
    # urlencode, not an f-string: a descriptor label can contain spaces, commas and
    # parentheses, and an unescaped query string is rejected outright by urllib.
    url = f"{MESH_LOOKUP_URL}?{urlencode({'label': term, 'match': 'exact', 'limit': 1})}"

    def load():
        try:
            data = _get_json(url, timeout=timeout, retries=retries)
        except RxNavError:
            # Distinct from "no descriptor exists": this is not cached, so a later run
            # retries the term rather than inheriting a network blip as a fact.
            return FETCH_FAILED
        if not data:
            return None
        entry = data[0] if isinstance(data, list) else None
        if not entry or not entry.get("resource"):
            return None
        return {"uri": entry["resource"], "label": entry.get("label", term)}

    # Most lookups legitimately find nothing, and that None is cached like any other answer
    # -- otherwise a resume re-queries the whole failed majority (see fetching.JsonCache).
    result = cache.fetch(url, load)
    if result is FETCH_FAILED:
        if failures is not None:
            failures.record("mesh_lookup", term)
        return None
    return result


def fetch_mesh_scope_note(
    uri: str,
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    failures: FetchFailures | None = None,
) -> str | None:
    """The descriptor's preferred-concept scope note, the one descriptive sentence MeSH
    carries. No scope note -> no passage, rather than inventing one from the label."""
    descriptor_id = uri.rstrip("/").rsplit("/", 1)[-1]
    query = (
        "PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#> "
        "PREFIX mesh: <http://id.nlm.nih.gov/mesh/> "
        "SELECT ?note WHERE { "
        f"mesh:{descriptor_id} meshv:preferredConcept ?c . ?c meshv:scopeNote ?note . }}"
    )
    # The SPARQL query carries spaces and angle brackets, so it must be percent-encoded.
    url = f"{MESH_SPARQL_URL}?{urlencode({'query': query, 'format': 'JSON', 'inference': 'true'})}"

    def load():
        try:
            data = _get_json(url, timeout=timeout, retries=retries)
        except RxNavError:
            return FETCH_FAILED
        bindings = data.get("results", {}).get("bindings") or []
        if not bindings:
            return None
        return _clean(bindings[0].get("note", {}).get("value", "")) or None

    result = cache.fetch(url, load)
    if result is FETCH_FAILED:
        if failures is not None:
            failures.record("mesh_scope_note", uri)
        return None
    return result


def build_mesh_passages(
    names: list[str],
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    sleep: float,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
    failures: FetchFailures | None = None,
) -> list[dict[str, Any]]:
    passages: list[dict[str, Any]] = []
    progress = Progress(len(names), "mesh", every=progress_every)
    for name in names:
        descriptor = fetch_mesh_descriptor(
            name, cache=cache, timeout=timeout, retries=retries, failures=failures
        )
        _pause(sleep, cache, f"{MESH_LOOKUP_URL}?label={name}&match=exact&limit=1")
        if descriptor is None:
            progress.advance()
            continue
        note = fetch_mesh_scope_note(
            descriptor["uri"], cache=cache, timeout=timeout, retries=retries, failures=failures
        )
        if sleep:
            time.sleep(sleep)
        if not note:
            progress.advance()
            continue
        title = descriptor["label"]
        for ordinal, chunk in enumerate(chunk_passage_text(note)):
            subjects = subject_terms_for(title, chunk, [name])
            if not subjects:
                # The scope note does not name the drug itself; tag it with the descriptor
                # label we matched exactly, which is the subject by construction.
                subjects = (name,)
            passages.append(
                _passage_record(
                    f"mesh:{descriptor['uri'].rstrip('/').rsplit('/', 1)[-1]}#{ordinal}",
                    "mesh",
                    title,
                    chunk,
                    descriptor["uri"],
                    MESH_LICENSE,
                    MESH_ATTRIBUTION,
                    subjects,
                )
            )
        progress.advance()
    progress.finish()
    return passages


# --- RxClass -----------------------------------------------------------------------------


def rxclass_passage_text(ingredient: str, classes: list[dict[str, str]]) -> str:
    """One sentence naming the drug and its class(es).

    The sentence is assembled here, at build time, so the explanation layer can show it with
    no model call at all -- a class name needs no rephrasing, and sending it through an LLM
    would add a hallucination surface for nothing.
    """
    names = [c["class_name"] for c in classes]
    if len(names) == 1:
        listed = names[0]
    else:
        listed = ", ".join(names[:-1]) + f" and {names[-1]}"
    return f"{ingredient.capitalize()} belongs to the {listed} drug class."


def build_rxclass_passages(
    selected: list[SelectedIngredient],
    class_map: dict[str, list[dict[str, str]]],
) -> list[dict[str, Any]]:
    """Class-fact passages, assembled from the already-fetched class map.

    No network at all: `build_class_map` paid for this when it walked the classes, so the
    passage build is pure local work.
    """
    passages: list[dict[str, Any]] = []
    for ingredient in selected:
        classes = class_map.get(ingredient.name)
        if not classes:
            continue
        text = rxclass_passage_text(ingredient.name, classes)
        passages.append(
            _passage_record(
                f"rxclass:{ingredient.rxcui or ingredient.name}#0",
                "rxclass",
                ingredient.name,
                text,
                f"{RXNAV_BASE}/rxclass/class/byRxcui.json?rxcui={ingredient.rxcui}",
                RXCLASS_LICENSE,
                RXCLASS_ATTRIBUTION,
                subject_terms_for(ingredient.name, text, [ingredient.name]) or (ingredient.name,),
            )
        )
    return passages


# --- MedlinePlus (links only) --------------------------------------------------------------


def _medlineplus_url_for(rxcui: str) -> str:
    return f"{MEDLINEPLUS_CONNECT_URL}?" + urlencode(
        {
            "mainSearchCriteria.v.cs": RXNORM_CODE_SYSTEM,
            "mainSearchCriteria.v.c": rxcui,
            "knowledgeResponseType": "application/json",
        }
    )


def fetch_medlineplus_url(
    rxcui: str,
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    failures: FetchFailures | None = None,
) -> str | None:
    """The MedlinePlus "learn more" URL for an RxCUI, and nothing else.

    Only the link is read out of the Connect response; the summary text it also returns is
    discarded and never stored -- and because only the extracted href is what reaches the
    cache, the copyrighted monograph text is never written to disk either. MedlinePlus
    monographs are links-only, per DATA_LICENSES.md and architecture.md section 8.
    """
    url = _medlineplus_url_for(rxcui)

    def load():
        try:
            data = _get_json(url, timeout=timeout, retries=retries)
        except RxNavError:
            return FETCH_FAILED
        entries = data.get("feed", {}).get("entry") or []
        for entry in entries:
            for link in entry.get("link") or []:
                href = link.get("href")
                if href:
                    return href
        return None

    result = cache.fetch(url, load)
    if result is FETCH_FAILED:
        if failures is not None:
            failures.record("medlineplus", rxcui)
        return None
    return result


def build_medlineplus_links(
    selected: list[SelectedIngredient],
    *,
    cache: JsonCache,
    timeout: float,
    retries: int,
    sleep: float,
    progress_every: int = DEFAULT_PROGRESS_EVERY,
    failures: FetchFailures | None = None,
) -> list[dict[str, str]]:
    rows = []
    with_rxcui = [i for i in selected if i.rxcui]
    progress = Progress(len(with_rxcui), "medlineplus", every=progress_every)
    for ingredient in with_rxcui:
        href = fetch_medlineplus_url(
            ingredient.rxcui, cache=cache, timeout=timeout, retries=retries, failures=failures
        )
        _pause(sleep, cache, _medlineplus_url_for(ingredient.rxcui))
        if href:
            rows.append(
                {"rxcui": ingredient.rxcui, "ingredient_name": ingredient.name, "url": href}
            )
        progress.advance()
    progress.finish()
    return sorted(rows, key=lambda r: r["ingredient_name"])


# --- writing -------------------------------------------------------------------------------


def write_passages(path: Path, passages: list[dict[str, Any]]) -> None:
    """LF-only, sorted by id, one JSON object per line, so the same inputs hash identically
    on every platform -- the same determinism rule rxnorm.write_tsv states."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
            for record in sorted(passages, key=lambda r: r["id"])
        )


def write_index(path: Path, passages: list[dict[str, Any]]) -> None:
    objects = [retrieval._passage_from_record(r) for r in sorted(passages, key=lambda r: r["id"])]
    index = retrieval.build_index(objects)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(index, f, sort_keys=True, indent=None)
        f.write("\n")


def build_report(
    passages: list[dict[str, Any]],
    selected: list[SelectedIngredient],
    n_links: int,
    n_lexicon_ingredients: int,
    *,
    cache_stats: dict[str, int] | None = None,
    medquad_revision: str | None = None,
    fetch_failures: FetchFailures | None = None,
) -> dict:
    """Counts only -- no passage text, no drug names.

    Coverage is reported against the *selected* set, not the whole lexicon: the denominator
    is what the build actually tried to cover. `n_lexicon_ingredients` is kept alongside so
    the narrowing stays visible rather than flattering the ratio.
    """
    by_source: dict[str, int] = {}
    for record in passages:
        by_source[record["source"]] = by_source.get(record["source"], 0) + 1
    covered = {term for r in passages for term in r["subject_terms"]}
    report = {
        "n_passages": len(passages),
        "passages_by_source": dict(sorted(by_source.items())),
        "n_ingredients_with_a_passage": len(covered),
        "ingredient_coverage": (len(covered) / len(selected)) if selected else 0.0,
        "n_medlineplus_links": n_links,
        "medquad_revision": medquad_revision,
    }
    report.update(selection_counts(selected, n_lexicon_ingredients))
    if cache_stats is not None:
        report["cache"] = cache_stats
    # Counts only, never the terms that failed -- those go to the log.
    report["fetch_failures"] = (
        fetch_failures.as_report() if fetch_failures is not None else {"total": 0, "by_source": {}}
    )
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Build the trusted reference corpus.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--medquad-revision", default=None)
    parser.add_argument("--params-path", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument("--ingredients-out", type=Path, default=DEFAULT_INGREDIENTS_PATH)
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=(
            "Per-request timeout in seconds "
            f"(default: {DEFAULT_TIMEOUT_SECONDS}). Deliberately short: a hung request "
            "should fail and retry, not stall a multi-thousand-request build."
        ),
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_SECONDS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-cache", action="store_true", help="Disable the resume cache.")
    parser.add_argument(
        "--refresh-cache", action="store_true", help="Ignore cached entries but rewrite them."
    )
    parser.add_argument("--progress-every", type=int, default=DEFAULT_PROGRESS_EVERY)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the selected ingredient count and exit without building passages.",
    )
    parser.add_argument(
        "--limit-ingredients",
        type=int,
        default=None,
        help="Build from only the first N selected ingredients (smoke tests).",
    )
    parser.add_argument("--skip-medquad", action="store_true")
    parser.add_argument("--skip-mesh", action="store_true")
    parser.add_argument("--skip-rxclass", action="store_true")
    parser.add_argument("--skip-medlineplus", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    revision = resolve_medquad_revision(args.medquad_revision, args.params_path)
    if not args.skip_medquad and not revision:
        logger.warning(
            "no MedQuAD revision pinned: the build will follow the dataset's default branch "
            "and is not reproducible. Set params.yaml hf_revisions.medquad once resolved."
        )

    cache = JsonCache(None if args.no_cache else args.cache_dir, refresh=args.refresh_cache)
    failures = FetchFailures()
    names = load_ingredient_names()
    rxcuis = load_ingredient_rxcuis()

    # The RxClass walk comes first: it is both a selection criterion and the rxclass passage
    # source, so it decides the ingredient set before any per-ingredient work is spent.
    class_map: dict[str, list[dict[str, str]]] = {}
    if not args.skip_rxclass:
        print("Walking RxClass EPC/PE classes (this also decides the ingredient set)...")
        class_map = build_class_map(
            cache=cache,
            timeout=args.timeout,
            retries=args.retries,
            sleep=args.sleep,
            progress_every=args.progress_every,
            failures=failures,
        )

    selected = select_ingredients(names, rxcuis, set(class_map))
    counts = selection_counts(selected, len(names))
    print("\n=== Ingredient selection ===")
    print(f"  lexicon ingredients:  {counts['n_lexicon_ingredients']}")
    print(f"  selected:             {counts['n_selected']} ({counts['selected_fraction']:.1%})")
    for reason, count in counts["selected_by_reason"].items():
        print(f"    by {reason}: {count}")

    if args.limit_ingredients is not None:
        selected = selected[: args.limit_ingredients]
        print(f"  limited to the first {len(selected)} for this run")

    write_selected_ingredients(args.ingredients_out, selected)
    print(f"  scope written to {args.ingredients_out}")

    remaining = len(selected) * (0 if args.skip_mesh else 2) + (
        0 if args.skip_medlineplus else len(selected)
    )
    print(f"  estimated remaining requests: ~{remaining}\n")

    if args.dry_run:
        print("--dry-run: stopping before any passage is built.")
        return build_report(
            [],
            selected,
            0,
            len(names),
            cache_stats=cache.stats(),
            medquad_revision=revision,
            fetch_failures=failures,
        )

    selected_names = [i.name for i in selected]
    passages: list[dict[str, Any]] = []
    if not args.skip_rxclass:
        rxclass = build_rxclass_passages(selected, class_map)
        print(f"rxclass passages: {len(rxclass)}")
        passages.extend(rxclass)
    if not args.skip_mesh:
        mesh = build_mesh_passages(
            selected_names,
            cache=cache,
            timeout=args.timeout,
            retries=args.retries,
            sleep=args.sleep,
            progress_every=args.progress_every,
            failures=failures,
        )
        print(f"mesh passages: {len(mesh)}")
        passages.extend(mesh)
    if not args.skip_medquad:
        medquad = build_medquad_passages(
            revision, selected_names, progress_every=args.progress_every
        )
        print(f"medquad passages: {len(medquad)}")
        passages.extend(medquad)

    links: list[dict[str, str]] = []
    if not args.skip_medlineplus:
        links = build_medlineplus_links(
            selected,
            cache=cache,
            timeout=args.timeout,
            retries=args.retries,
            sleep=args.sleep,
            progress_every=args.progress_every,
            failures=failures,
        )
        print(f"medlineplus links: {len(links)}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_passages(args.out / retrieval.PASSAGES_FILENAME, passages)
    write_index(args.out / retrieval.INDEX_FILENAME, passages)
    write_tsv(args.out / "medlineplus_links.tsv", links, MEDLINEPLUS_LINK_COLUMNS)

    report = build_report(
        passages,
        selected,
        len(links),
        len(names),
        cache_stats=cache.stats(),
        medquad_revision=revision,
        fetch_failures=failures,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"ingredient coverage (of selected): {report['ingredient_coverage']:.3f}")
    print(f"cache: {report['cache']}")
    if failures.total:
        print(
            f"fetch failures (skipped, not cached -- rerun to retry): "
            f"{failures.total} {failures.as_report()['by_source']}"
        )
    print(f"wrote {args.out}, {args.ingredients_out} and {args.report}")
    return report


if __name__ == "__main__":
    main()
