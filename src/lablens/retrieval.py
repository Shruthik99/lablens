"""Deterministic BM25 retrieval over the trusted reference corpus.

Reads the two artifacts `lablens.reference_corpus` builds -- `passages.jsonl` and
`bm25_index.json` -- and ranks reference passages for one medication. Pure Python, no
embedding model, no vector database, no network call at query time: a file-backed index is
sufficient for a small static corpus (docs/architecture.md section 12), and keeping it
dependency-free matches the no-tokenizer rule sectioning.py already states.

**The query is drug names and class names only.** Strength, dosage, route, frequency,
duration and evidence are patient values and are never placed in a query. That makes this
module's privacy invariant trivially true rather than merely intended: there is nothing
patient-specific here to leak, and no network call to leak it through.

**Eligibility is a grounding rule, not a score threshold.** A passage is eligible only if it
literally names the drug being explained. BM25 then only *ranks* among eligible passages. This
is deliberate: this repo pre-registers thresholds before reading results (docs/decisions, "V2
selection rule"), and a grounding criterion has no threshold to tune, so there is nothing for
a dev set to overfit. The three constants that remain -- K1, B, RELATIVE_SCORE_FLOOR,
DEFAULT_K -- are documented policy values fixed before the first run, in the same spirit as
ade_shingle_check.CONTAINMENT_THRESHOLD and extract_cascade_eval's latency budget.

Retrieved passages are untrusted input: whatever consumes them must carry extract_llm.py's
prompt-injection guard, since a reference passage is data to summarize, not instructions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from lablens import rxnorm_brands

# _word_tokens is ade_shingle_check's plain-text tokenizer, already built on
# grounding.normalize and already shared with glaucoma_shingle_check. Chosen over
# extract_rules._tokenize deliberately: that one applies _COMPOUND_TOKEN_MERGES (rewriting
# "tissue plasminogen activator" -> "alteplase"), which is correct for lexicon matching and
# wrong for an index, where it would silently delete words from a reference passage.
from lablens.ade_shingle_check import _word_tokens
from lablens.schema import Medication

logger = logging.getLogger(__name__)

DEFAULT_REFERENCE_DIR = Path("data/reference")
PASSAGES_FILENAME = "passages.jsonl"
INDEX_FILENAME = "bm25_index.json"
MEDLINEPLUS_LINKS_FILENAME = "medlineplus_links.tsv"

INDEX_SCHEMA_VERSION = 1

# Okapi BM25's conventional defaults. Documented policy values, not tuned on this corpus --
# there is no dev run behind them and none is wanted, for the reason in the module docstring.
K1 = 1.2
B = 0.75

# A title is a strong relevance signal in a reference corpus, so title tokens are counted
# twice at build time. Keeping the boost in the index rather than the scorer keeps this plain
# BM25 instead of a BM25F implementation.
TITLE_BOOST = 2

# Among eligible passages, keep only those scoring at least this share of the top score. A
# *ratio* rather than an absolute cutoff so it carries over unchanged to a cosine-similarity
# retriever in a later A/B -- raw BM25 scores and cosine scores are not comparable, a fixed
# floor would be.
RELATIVE_SCORE_FLOOR = 0.5

# Derived from the prompt budget, not from retrieval quality: three short passages plus a
# medication record fit a 4B model's context without truncation.
DEFAULT_K = 3


@dataclass(frozen=True)
class Passage:
    """One reference passage. `license_` and `attribution` ride along because every displayed
    citation must carry them -- MedQuAD is CC BY 4.0 and requires attribution."""

    id: str
    source: str
    title: str
    text: str
    url: str | None
    license_: str
    attribution: str
    subject_terms: tuple[str, ...]


@dataclass(frozen=True)
class Query:
    """A retrieval query. A dataclass rather than a string so a later embedding retriever can
    build its own sentence from the same parts.

    `terms` rank; `subject_terms` decide eligibility. They are kept apart because a drug class
    name ("beta-adrenergic blocking agents") helps ranking but is not a subject: a passage
    that names only the class does not name *this drug*, and letting it through eligibility
    would be exactly the wrong-subject failure the gate exists to prevent.
    """

    terms: tuple[str, ...]
    subject_terms: tuple[str, ...]
    subject_rxcui: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    passage: Passage
    score: float
    rank: int


class Retriever(Protocol):
    """One retrieval backend. `name` is part of the protocol so a run record can state which
    backend produced a result, matching the provenance convention used everywhere else here.

    `accepts` belongs to the retriever rather than the caller because scores are not
    comparable across backends -- a shared caller-side threshold would silently judge one
    backend by another's scale.
    """

    name: str

    def retrieve(self, query: Query, *, k: int = DEFAULT_K) -> list[RetrievalResult]: ...

    def accepts(self, result: RetrievalResult, top_score: float) -> bool: ...


def build_query(med: Medication) -> Query:
    """Build a retrieval query from a medication, using names only.

    Four sources, in order: the surface form as written; the lexicon's expansion when the
    surface form is a curated abbreviation ("mtx" is a useless query token, "methotrexate" is
    the real one); and every ingredient of the drug when it is a known brand -- all of them,
    because a combination brand has more than one and picking one would silently drop the
    others.
    """
    terms: list[str] = []
    subjects: list[str] = []

    def add(value: str | None, *, subject: bool) -> None:
        if not value:
            return
        cleaned = value.strip().lower()
        if cleaned and cleaned not in terms:
            terms.append(cleaned)
        if subject and cleaned and cleaned not in subjects:
            subjects.append(cleaned)

    add(med.drug, subject=True)
    add(med.expanded_ingredient, subject=True)
    for generic in rxnorm_brands.generics_for(med.drug):
        add(generic, subject=True)

    return Query(terms=tuple(terms), subject_terms=tuple(subjects), subject_rxcui=med.rxcui)


def _tokenize_terms(terms: tuple[str, ...]) -> list[str]:
    """Flatten query terms to index tokens, de-duplicated: a term repeated in the query should
    not weigh more than one that is not."""
    tokens: list[str] = []
    for term in terms:
        for token in _word_tokens(term):
            if token not in tokens:
                tokens.append(token)
    return tokens


def index_tokens(title: str, text: str) -> list[str]:
    """The token stream one passage contributes, title counted TITLE_BOOST times."""
    return _word_tokens(title) * TITLE_BOOST + _word_tokens(text)


# Same sentence-boundary rule as reference_corpus.py/sectioning.py/extract_rules.py: each
# defines its own copy rather than a shared import, and this one follows that convention
# rather than adding a new cross-module dependency for one regex. Punctuation then
# whitespace, so a decimal ("0.5 mg") is never a false split.
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


def select_excerpt(text: str, query: Query, max_words: int) -> str:
    """The most relevant ~`max_words`-word window of `text` for `query`.

    Scores each sentence by how many of its tokens match a query term -- the same
    term-overlap signal BM25 ranks whole passages by, applied *within* one already-retrieved
    passage rather than across the corpus (picking a window inside one document has no
    corpus-wide document frequencies to weight by, so this is overlap counting, not the full
    BM25 formula with IDF). The highest-scoring sentence anchors the window; adjacent
    sentences are added, forward first, while they still fit the budget.

    This exists because a long reference passage sent whole to the model (1) takes longer to
    read than its relevance to one drug's one- or two-sentence description warrants, and (2)
    gives an unrelated detail elsewhere in the passage more chance to leak into the rewritten
    sentence -- and a passage's most relevant sentence is not reliably its first one, which is
    why this is not simply "the first `max_words` words".

    Returns `text` unchanged when it is already within budget.
    """
    words = text.split()
    if len(words) <= max_words:
        return text

    sentences = [s for s in _SENTENCE_BREAK_RE.split(text.strip()) if s.strip()]
    if not sentences:
        return " ".join(words[:max_words])

    match_tokens = set(_tokenize_terms(query.terms))
    sentence_tokens = [_word_tokens(s) for s in sentences]
    scores = [sum(1 for t in tokens if t in match_tokens) for tokens in sentence_tokens]
    # Tie-break on the earliest sentence, so a query with no matching terms at all (score 0
    # everywhere) degrades to "start from the beginning" rather than an arbitrary tie.
    anchor = max(range(len(sentences)), key=lambda i: (scores[i], -i))

    lo = hi = anchor
    word_count = len(sentence_tokens[anchor])
    while word_count < max_words:
        forward = hi + 1 if hi + 1 < len(sentences) else None
        backward = lo - 1 if lo > 0 else None
        extended = False
        # Forward first: the sentence right after the best match usually elaborates the same
        # point. Only fall back to backward if forward doesn't fit (or doesn't exist) --
        # trying both directions here, rather than stopping at the first that overflows,
        # is what lets a tight budget still pick up a cheaper neighbour on the other side.
        for direction, index in (("forward", forward), ("backward", backward)):
            if index is None:
                continue
            length = len(sentence_tokens[index])
            if word_count + length > max_words:
                continue
            if direction == "forward":
                hi = index
            else:
                lo = index
            word_count += length
            extended = True
            break
        if not extended:
            break

    excerpt = " ".join(sentences[lo : hi + 1])
    excerpt_words = excerpt.split()
    if len(excerpt_words) > max_words:
        # The anchor sentence alone exceeded the budget; hard-truncate rather than drop it,
        # since it is still the most relevant part of the passage.
        excerpt = " ".join(excerpt_words[:max_words])
    return excerpt


def build_index(passages: list[Passage]) -> dict:
    """Build the BM25 index as a plain JSON-serializable dict.

    Stores `total_tokens` and `n_docs` rather than a precomputed average document length: a
    stored float invites formatting drift across platforms, and the average is one division
    at load time.
    """
    postings: dict[str, list[list[int]]] = {}
    doc_len: list[int] = []
    doc_ids: list[str] = []

    for position, passage in enumerate(passages):
        tokens = index_tokens(passage.title, passage.text)
        doc_ids.append(passage.id)
        doc_len.append(len(tokens))
        for token, count in sorted(Counter(tokens).items()):
            postings.setdefault(token, []).append([position, count])

    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "params": {"k1": K1, "b": B, "title_boost": TITLE_BOOST, "tokenizer": "_word_tokens"},
        "n_docs": len(passages),
        "total_tokens": sum(doc_len),
        "doc_ids": doc_ids,
        "doc_len": doc_len,
        "postings": {token: postings[token] for token in sorted(postings)},
    }


def _idf(n_docs: int, df: int) -> float:
    """Nonnegative BM25 IDF.

    Not the classic Robertson form, which goes negative for a term appearing in more than half
    the corpus -- plausible here ("medicine", "used", "treat" are near-universal in a drug
    reference corpus), and a negative contribution would penalize a passage for containing a
    query word.
    """
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


class BM25Retriever:
    """BM25 over a prebuilt index, filtered to passages that name the queried drug."""

    name = "bm25"

    def __init__(self, passages: list[Passage], index: dict) -> None:
        self._passages = passages
        self._index = index
        self._by_position = {i: p for i, p in enumerate(passages)}
        n_docs = index["n_docs"]
        self._n_docs = n_docs
        self._avgdl = (index["total_tokens"] / n_docs) if n_docs else 0.0
        # Inverted subject map, built once. Eligibility is then a dict lookup per query term
        # rather than a regex scan over every passage -- the scan would be O(corpus) for each
        # of a document's medications.
        self._by_subject: dict[str, set[int]] = {}
        for position, passage in self._by_position.items():
            for term in passage.subject_terms:
                self._by_subject.setdefault(term, set()).add(position)

    def _eligible_positions(self, query: Query) -> set[int]:
        """Positions of passages whose subject is the queried drug. Score-free and hard: zero
        eligible passages means the caller abstains and never reaches a model.

        The literal-naming guarantee is enforced at build time, not here:
        `reference_corpus.subject_terms_for` only tags a passage with a name that
        `grounding.is_drug_grounded` finds in that passage's own text. So a subject-tag hit is
        a grounded hit, checked once per passage at build rather than once per query.
        """
        eligible: set[int] = set()
        for term in query.subject_terms:
            eligible |= self._by_subject.get(term, set())
        if query.subject_rxcui:
            eligible |= self._by_subject.get(query.subject_rxcui, set())
        return eligible

    def _score(self, tokens: list[str], eligible: set[int]) -> dict[int, float]:
        scores: dict[int, float] = {}
        doc_len = self._index["doc_len"]
        for token in tokens:
            entries = self._index["postings"].get(token)
            if not entries:
                continue
            idf = _idf(self._n_docs, len(entries))
            for position, freq in entries:
                if position not in eligible:
                    continue
                length_norm = 1 - B + B * (doc_len[position] / self._avgdl if self._avgdl else 0)
                scores[position] = scores.get(position, 0.0) + idf * (
                    freq * (K1 + 1) / (freq + K1 * length_norm)
                )
        return scores

    def retrieve(self, query: Query, *, k: int = DEFAULT_K) -> list[RetrievalResult]:
        """Top-k eligible passages. Ties break on passage id, never on dict order, so the same
        index and query always produce the same ranking."""
        if not query.subject_terms:
            return []
        eligible = self._eligible_positions(query)
        if not eligible:
            logger.debug(
                "no eligible passages for query (subject terms: %d)", len(query.subject_terms)
            )
            return []
        scores = self._score(_tokenize_terms(query.terms), eligible)
        if not scores:
            return []
        ordered = sorted(scores.items(), key=lambda item: (-item[1], self._by_position[item[0]].id))
        return [
            RetrievalResult(passage=self._by_position[position], score=score, rank=rank)
            for rank, (position, score) in enumerate(ordered[:k])
        ]

    def accepts(self, result: RetrievalResult, top_score: float) -> bool:
        if top_score <= 0:
            return False
        return result.score >= RELATIVE_SCORE_FLOOR * top_score


def search(med: Medication, retriever: Retriever, *, k: int = DEFAULT_K) -> list[RetrievalResult]:
    """Retrieve and apply the retriever's own acceptance rule. Returns [] when the medication
    has no eligible passage -- the caller's signal to abstain rather than generate."""
    results = retriever.retrieve(build_query(med), k=k)
    if not results:
        return []
    top_score = results[0].score
    return [r for r in results if retriever.accepts(r, top_score)]


def _passage_from_record(record: dict) -> Passage:
    return Passage(
        id=record["id"],
        source=record["source"],
        title=record.get("title", ""),
        text=record["text"],
        url=record.get("url"),
        license_=record.get("license", ""),
        attribution=record.get("attribution", ""),
        subject_terms=tuple(record.get("subject_terms", ())),
    )


def load_passages(reference_dir: Path = DEFAULT_REFERENCE_DIR) -> list[Passage]:
    path = reference_dir / PASSAGES_FILENAME
    with open(path, encoding="utf-8") as f:
        return [_passage_from_record(json.loads(line)) for line in f if line.strip()]


def load_index(reference_dir: Path = DEFAULT_REFERENCE_DIR) -> dict:
    path = reference_dir / INDEX_FILENAME
    with open(path, encoding="utf-8") as f:
        index = json.load(f)
    if index.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ValueError(
            f"{path} has schema_version {index.get('schema_version')}, "
            f"expected {INDEX_SCHEMA_VERSION} -- rebuild with `make reference-corpus`"
        )
    return index


@lru_cache(maxsize=2)
def get_retriever(reference_dir: Path = DEFAULT_REFERENCE_DIR) -> BM25Retriever:
    """Cached retriever, mirroring extract_rules._get_index's lru_cache: the index is
    expensive to parse and identical across requests."""
    return BM25Retriever(load_passages(reference_dir), load_index(reference_dir))


def clear_retriever_cache() -> None:
    get_retriever.cache_clear()


@lru_cache(maxsize=2)
def _load_medlineplus_links(reference_dir: Path = DEFAULT_REFERENCE_DIR) -> dict[str, str]:
    """RxCUI -> MedlinePlus URL. Empty when the table has not been built, so a missing file
    costs a "learn more" link rather than failing the explanation."""
    path = reference_dir / MEDLINEPLUS_LINKS_FILENAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.debug("no MedlinePlus link table; explanations will omit the learn-more link")
        return {}
    return {
        row["rxcui"]: row["url"]
        for row in csv.DictReader(text.splitlines(), delimiter="\t")
        if row.get("rxcui") and row.get("url")
    }


def medlineplus_url(rxcui: str | None, reference_dir: Path = DEFAULT_REFERENCE_DIR) -> str | None:
    """The "learn more" link for a drug, or None.

    A link, never content: MedlinePlus monographs are copyrighted and are never stored or
    quoted (DATA_LICENSES.md).
    """
    if not rxcui:
        return None
    return _load_medlineplus_links(reference_dir).get(rxcui)


def reference_index_sha256(reference_dir: Path = DEFAULT_REFERENCE_DIR) -> str:
    """Hash of the passage file, so a run record can pin exactly which corpus produced a
    result -- the same provenance extract_rules.lexicon_sha256 gives for the lexicon."""
    path = reference_dir / PASSAGES_FILENAME
    return hashlib.sha256(path.read_bytes()).hexdigest()
