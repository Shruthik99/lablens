"""Build the trusted reference corpus and its BM25 index.

Runnable as: python -m lablens.reference_corpus [--out data/reference] [--report PATH]
    [--medquad-revision SHA] [--limit-ingredients N] [--skip-medquad|--skip-mesh|--skip-rxclass]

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
passage with a drug name only when `grounding.is_drug_grounded` finds that name in the
passage's own text, so `retrieval.BM25Retriever` can treat a subject-tag hit as a grounded hit
and skip re-checking at query time.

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
from importlib import resources
from pathlib import Path
from typing import Any

from lablens import retrieval
from lablens.grounding import is_drug_grounded
from lablens.rxnorm import RXNAV_BASE, RxNavError, _get_json, write_tsv

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = Path("data/reference")
DEFAULT_REPORT_PATH = Path("reports/reference_corpus_report.json")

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
# DAILYMED (FDA SPL) and MEDRT are the two RxClass relation sources that carry EPC and PE;
# ATCPROD carries ATC classes and is deliberately not requested.
RXCLASS_RELA_SOURCES = ("DAILYMED", "MEDRT")
# EPC (established pharmacologic class) and PE (physiologic effect) only. The other class
# types -- disease relations, indications, mechanism of action -- describe what a drug is used
# for or acts on, which is a clinical claim this project does not make ("explain, do not
# assess", architecture.md section 2). A pharmacologic class is a naming fact, not a judgment.
RXCLASS_CLASS_TYPES = ("EPC", "PE")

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


def _clean(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", (text or "").strip())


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


def subject_terms_for(title: str, text: str, candidates: list[str]) -> tuple[str, ...]:
    """The candidate names this passage actually names, as whole words.

    This is the build-time half of retrieval's eligibility rule: a name is attached as a
    subject only if `is_drug_grounded` finds it here, so a subject-tag hit at query time is
    already a grounded hit.
    """
    haystack = f"{title}\n{text}"
    return tuple(sorted({c for c in candidates if c and is_drug_grounded(c, haystack)}))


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


# --- MedQuAD -----------------------------------------------------------------------------


def build_medquad_passages(revision: str | None, candidates: list[str]) -> list[dict[str, Any]]:
    """MedQuAD question/answer rows with a non-empty answer, segmented into passages.

    Rows whose answer is blank are skipped: the MedlinePlus-sourced half of MedQuAD ships with
    answers removed for copyright, and docs/data-inspection.md records only 16,407 of 47,441
    rows carrying one.
    """
    from datasets import load_dataset  # heavy optional dep; imported where it is used

    dataset = load_dataset(MEDQUAD_DATASET, split="train", revision=revision)
    passages: list[dict[str, Any]] = []
    for row_index, row in enumerate(dataset):
        answer = _clean(row.get("answer") or "")
        if not answer:
            continue
        title = _clean(row.get("question") or row.get("focus_area") or "")
        url = row.get("document_url") or None
        for ordinal, chunk in enumerate(chunk_passage_text(answer)):
            subjects = subject_terms_for(title, chunk, candidates)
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
    return passages


# --- MeSH --------------------------------------------------------------------------------


def fetch_mesh_descriptor(term: str, *, timeout: float, retries: int) -> dict[str, str] | None:
    """Exact-label MeSH descriptor lookup, or None.

    `match=exact` is not optional here: docs/data-inspection.md records prefix matching
    resolving "catheter" to "Catheter Ablation", and a wrong descriptor would attach a
    confidently wrong passage to a drug.
    """
    url = f"{MESH_LOOKUP_URL}?label={term}&match=exact&limit=1"
    try:
        data = _get_json(url, timeout=timeout, retries=retries)
    except RxNavError:
        logger.debug("MeSH lookup failed for one term")
        return None
    if not data:
        return None
    entry = data[0] if isinstance(data, list) else None
    if not entry or not entry.get("resource"):
        return None
    return {"uri": entry["resource"], "label": entry.get("label", term)}


def fetch_mesh_scope_note(uri: str, *, timeout: float, retries: int) -> str | None:
    """The descriptor's preferred-concept scope note, the one descriptive sentence MeSH
    carries. No scope note -> no passage, rather than inventing one from the label."""
    descriptor_id = uri.rstrip("/").rsplit("/", 1)[-1]
    query = (
        "PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#> "
        "PREFIX mesh: <http://id.nlm.nih.gov/mesh/> "
        "SELECT ?note WHERE { "
        f"mesh:{descriptor_id} meshv:preferredConcept ?c . ?c meshv:scopeNote ?note . }}"
    )
    url = f"{MESH_SPARQL_URL}?query={query}&format=JSON&inference=true"
    try:
        data = _get_json(url, timeout=timeout, retries=retries)
    except RxNavError:
        return None
    bindings = data.get("results", {}).get("bindings") or []
    if not bindings:
        return None
    return _clean(bindings[0].get("note", {}).get("value", "")) or None


def build_mesh_passages(
    names: list[str], *, timeout: float, retries: int, sleep: float
) -> list[dict[str, Any]]:
    passages: list[dict[str, Any]] = []
    for name in names:
        descriptor = fetch_mesh_descriptor(name, timeout=timeout, retries=retries)
        if sleep:
            time.sleep(sleep)
        if descriptor is None:
            continue
        note = fetch_mesh_scope_note(descriptor["uri"], timeout=timeout, retries=retries)
        if sleep:
            time.sleep(sleep)
        if not note:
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
    return passages


# --- RxClass -----------------------------------------------------------------------------


def fetch_rxclass_classes(rxcui: str, *, timeout: float, retries: int) -> list[dict[str, str]]:
    """EPC/PE classes for one ingredient RxCUI, as [{class_name, class_type, class_id}]."""
    sources = "+".join(RXCLASS_RELA_SOURCES)
    url = f"{RXNAV_BASE}/rxclass/class/byRxcui.json?rxcui={rxcui}&relaSource={sources}"
    try:
        data = _get_json(url, timeout=timeout, retries=retries)
    except RxNavError:
        return []
    items = data.get("rxclassDrugInfoList", {}).get("rxclassDrugInfo") or []
    classes: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        concept = item.get("rxclassMinConceptItem") or {}
        class_type = concept.get("classType", "")
        name = _clean(concept.get("className", ""))
        if class_type not in RXCLASS_CLASS_TYPES or not name or name in seen:
            continue
        seen.add(name)
        classes.append(
            {"class_name": name, "class_type": class_type, "class_id": concept.get("classId", "")}
        )
    return classes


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
    rxcuis: dict[str, str], *, timeout: float, retries: int, sleep: float
) -> list[dict[str, Any]]:
    passages: list[dict[str, Any]] = []
    for ingredient, rxcui in sorted(rxcuis.items()):
        classes = fetch_rxclass_classes(rxcui, timeout=timeout, retries=retries)
        if sleep:
            time.sleep(sleep)
        if not classes:
            continue
        text = rxclass_passage_text(ingredient, classes)
        passages.append(
            _passage_record(
                f"rxclass:{rxcui}#0",
                "rxclass",
                ingredient,
                text,
                f"{RXNAV_BASE}/rxclass/class/byRxcui.json?rxcui={rxcui}",
                RXCLASS_LICENSE,
                RXCLASS_ATTRIBUTION,
                subject_terms_for(ingredient, text, [ingredient]) or (ingredient,),
            )
        )
    return passages


# --- MedlinePlus (links only) --------------------------------------------------------------


def fetch_medlineplus_url(rxcui: str, *, timeout: float, retries: int) -> str | None:
    """The MedlinePlus "learn more" URL for an RxCUI, and nothing else.

    Only the link is read out of the Connect response; the summary text it also returns is
    discarded and never stored. MedlinePlus monographs are copyrighted -- links only, per
    DATA_LICENSES.md and architecture.md section 8.
    """
    url = (
        f"{MEDLINEPLUS_CONNECT_URL}?mainSearchCriteria.v.cs={RXNORM_CODE_SYSTEM}"
        f"&mainSearchCriteria.v.c={rxcui}&knowledgeResponseType=application/json"
    )
    try:
        data = _get_json(url, timeout=timeout, retries=retries)
    except RxNavError:
        return None
    entries = data.get("feed", {}).get("entry") or []
    for entry in entries:
        for link in entry.get("link") or []:
            href = link.get("href")
            if href:
                return href
    return None


def build_medlineplus_links(
    rxcuis: dict[str, str], *, timeout: float, retries: int, sleep: float
) -> list[dict[str, str]]:
    rows = []
    for ingredient, rxcui in sorted(rxcuis.items()):
        href = fetch_medlineplus_url(rxcui, timeout=timeout, retries=retries)
        if sleep:
            time.sleep(sleep)
        if href:
            rows.append({"rxcui": rxcui, "ingredient_name": ingredient, "url": href})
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


def build_report(passages: list[dict[str, Any]], n_ingredients: int, n_links: int) -> dict:
    """Counts only -- no passage text, no drug names."""
    by_source: dict[str, int] = {}
    for record in passages:
        by_source[record["source"]] = by_source.get(record["source"], 0) + 1
    covered = {term for r in passages for term in r["subject_terms"]}
    return {
        "n_passages": len(passages),
        "passages_by_source": dict(sorted(by_source.items())),
        "n_lexicon_ingredients": n_ingredients,
        "n_ingredients_with_a_passage": len(covered),
        "ingredient_coverage": (len(covered) / n_ingredients) if n_ingredients else 0.0,
        "n_medlineplus_links": n_links,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Build the trusted reference corpus.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--medquad-revision", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_SECONDS)
    parser.add_argument(
        "--limit-ingredients",
        type=int,
        default=None,
        help="Build from only the first N lexicon ingredients (smoke tests).",
    )
    parser.add_argument("--skip-medquad", action="store_true")
    parser.add_argument("--skip-mesh", action="store_true")
    parser.add_argument("--skip-rxclass", action="store_true")
    parser.add_argument("--skip-medlineplus", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if not args.skip_medquad and not args.medquad_revision:
        logger.warning(
            "no MedQuAD revision pinned: the build will follow the dataset's default branch "
            "and is not reproducible. Set params.yaml hf_revisions.medquad once resolved."
        )

    names = load_ingredient_names()
    rxcuis = load_ingredient_rxcuis()
    if args.limit_ingredients is not None:
        names = names[: args.limit_ingredients]
        rxcuis = {n: rxcuis[n] for n in names if n in rxcuis}
    print(f"lexicon ingredients: {len(names)}")

    passages: list[dict[str, Any]] = []
    if not args.skip_rxclass:
        rxclass = build_rxclass_passages(
            rxcuis, timeout=args.timeout, retries=args.retries, sleep=args.sleep
        )
        print(f"rxclass passages: {len(rxclass)}")
        passages.extend(rxclass)
    if not args.skip_mesh:
        mesh = build_mesh_passages(
            names, timeout=args.timeout, retries=args.retries, sleep=args.sleep
        )
        print(f"mesh passages: {len(mesh)}")
        passages.extend(mesh)
    if not args.skip_medquad:
        medquad = build_medquad_passages(args.medquad_revision, names)
        print(f"medquad passages: {len(medquad)}")
        passages.extend(medquad)

    links: list[dict[str, str]] = []
    if not args.skip_medlineplus:
        links = build_medlineplus_links(
            rxcuis, timeout=args.timeout, retries=args.retries, sleep=args.sleep
        )
        print(f"medlineplus links: {len(links)}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_passages(args.out / retrieval.PASSAGES_FILENAME, passages)
    write_index(args.out / retrieval.INDEX_FILENAME, passages)
    write_tsv(args.out / "medlineplus_links.tsv", links, MEDLINEPLUS_LINK_COLUMNS)

    report = build_report(passages, len(names), len(links))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"ingredient coverage: {report['ingredient_coverage']:.3f}")
    print(f"wrote {args.out} and {args.report}")
    return report


if __name__ == "__main__":
    main()
