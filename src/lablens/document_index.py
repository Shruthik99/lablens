"""A BM25 index over one patient's own document, for the Q&A document route.

**The problem this module exists to solve.** `retrieval.BM25Retriever` treats eligibility
as a grounding rule, not a score threshold: a passage is a candidate only if it literally
names the drug being asked about (`Query.subject_terms`), and an empty `subject_terms`
query returns `[]` before any scoring happens at all. That is exactly right for the
reference corpus -- a general description must never ground against a passage that does
not name its own subject. It is exactly wrong here: "what do I take at bedtime?" names no
drug at all, and every chunk of the reader's own document is a legitimate candidate.

**Why a new class, rather than a flag on `BM25Retriever` that turns eligibility off.** Two
independent reasons, either sufficient on its own:

- *Semantic.* `BM25Retriever`'s unconditional eligibility check is the one place in this
  repository that structurally cannot return a passage failing to name its own subject.
  Adding a flag to disable it would make that guarantee conditional on every caller
  remembering not to set the flag -- the opposite of a structural guarantee.
- *Mechanical.* `src/lablens/retrieval.py` is a declared DVC dependency of the
  `reference_corpus` pipeline stage. Editing it at all -- even additively -- marks that
  stage stale and schedules a rebuild that re-fetches MedQuAD over the network, for a
  change that has nothing to do with the reference corpus. Importing *from* `retrieval.py`,
  as this module does, creates no such dependency edge.

`DocumentRetriever` therefore composes a private `retrieval.BM25Retriever` instance and
calls its own `_score` method directly with every position marked eligible, rather than
going through `retrieve()` (which would refuse the query before scoring runs). This is the
same cross-module reuse of a private implementation detail that `faithfulness.py` already
does with four names from `extract_rules`, and `extract_cascade.py` with its context
regexes -- one scoring implementation stays canonical, and this module leans on it rather
than forking a second copy that a future BM25 fix would have to remember to also apply here.

**Section.ALLERGIES chunks are never indexed.** `extract_cascade._extract_chunk` skips an
allergy chunk before any extractor ever sees it, so a drug named only in an allergy list can
never become a `Medication`. Without the same exclusion here, a document question could
retrieve the allergy line directly and a model could answer from it -- reopening, through
the Q&A door, the exact invariant `summary.py`'s own docstring calls a safety invariant, not
an oversight.
"""

from __future__ import annotations

import re

from lablens import extract_rules, retrieval, rxnorm_brands, sectioning
from lablens.retrieval import Passage, Query, RetrievalResult
from lablens.schema import DocumentCitation
from lablens.sectioning import Chunk, Section

DOCUMENT_SOURCE = "document"

# Total over Section, the same convention explanations._ACTION_PHRASE/_SETTING_PHRASE
# follow: a new Section member is a KeyError here rather than a silent empty title. ALLERGIES
# keeps an entry even though an allergy chunk is never actually indexed (see the module
# docstring) -- completeness here costs nothing and a missing case would be a trap for
# whoever adds a ninth Section member later.
_SECTION_TITLES: dict[Section, str] = {
    Section.DISCHARGE_MEDICATIONS: "Discharge medications",
    Section.HOME_MEDICATIONS: "Home medications",
    Section.START: "Medications started",
    Section.STOP: "Medications stopped",
    Section.CONTINUE: "Medications continued",
    Section.PLAN: "Plan",
    Section.ALLERGIES: "Allergies",
    Section.OTHER: "Other",
}

# The reverse of the table above, for document_citation to recover a chunk's Section from a
# retrieved Passage's title. Safe only because _SECTION_TITLES's values are all distinct --
# pinned by a test.
_SECTION_BY_TITLE: dict[str, Section] = {
    title: section for section, title in _SECTION_TITLES.items()
}

_PASSAGE_ID_RE = re.compile(r"^doc:(\d+)-(\d+)$")


def passage_id(chunk: Chunk) -> str:
    """A document chunk's passage id: its own character span, which is also its identity.

    Unique within a document by construction -- `sectioning.chunk_document`'s chunks never
    overlap -- stable across re-chunking the same text, and reconstructible from the id
    alone (see `span_of`), so a citation never needs anything beyond the id and the original
    document text. The section is deliberately *not* part of the id: it is metadata that
    would move if the sectioning rules changed, which would make the id non-derivable from
    the span alone.
    """
    return f"doc:{chunk.start}-{chunk.end}"


def span_of(document_passage_id: str) -> tuple[int, int]:
    """(start, end) for a document passage id built by `passage_id`."""
    match = _PASSAGE_ID_RE.match(document_passage_id)
    if match is None:
        raise ValueError(f"not a document passage id: {document_passage_id!r}")
    return int(match.group(1)), int(match.group(2))


def passage_for(chunk: Chunk) -> Passage:
    """One document chunk as a `Passage`.

    `subject_terms` is empty on purpose: that field means "names this drug" for the
    reference corpus, and a document chunk has no subject in that sense. The valuable side
    effect is structural, not incidental -- a document `Passage` handed to a reference
    `BM25Retriever` by mistake retrieves nothing (its eligibility check requires non-empty
    `subject_terms`), which is the correct direction for that mistake to fail in. `license_`
    and `attribution` are empty strings, not omissions: the reader's own document carries
    neither.
    """
    return Passage(
        id=passage_id(chunk),
        source=DOCUMENT_SOURCE,
        title=_SECTION_TITLES[chunk.section],
        text=chunk.text,
        url=None,
        license_="",
        attribution="",
        subject_terms=(),
    )


def build_document_passages(text: str) -> list[Passage]:
    """One `Passage` per non-allergy chunk of `text` -- see the module docstring for why
    `Section.ALLERGIES` chunks are excluded before indexing, not filtered afterward."""
    return [
        passage_for(chunk)
        for chunk in sectioning.chunk_document(text)
        if chunk.section != Section.ALLERGIES
    ]


class DocumentRetriever:
    """BM25 over one document's own chunks. Every chunk is eligible -- there is no subject
    to restrict against, unlike the reference corpus (see the module docstring)."""

    name = "document"

    def __init__(self, passages: list[Passage]) -> None:
        self._passages = passages
        self._bm25 = retrieval.BM25Retriever(passages, retrieval.build_index(passages))
        self._n = len(passages)

    def retrieve(self, query: Query, *, k: int = retrieval.DEFAULT_K) -> list[RetrievalResult]:
        """Top-k chunks by term overlap. Deliberately does not call
        `BM25Retriever.retrieve`, which would refuse an empty-`subject_terms` query before
        scoring; instead it reuses that instance's own `_score` with every position marked
        eligible -- one BM25 implementation, reused, not a second copy of it."""
        if self._n == 0:
            return []
        scores = self._bm25._score(retrieval._tokenize_terms(query.terms), set(range(self._n)))
        if not scores:
            return []
        ordered = sorted(
            scores.items(), key=lambda item: (-item[1], self._bm25._by_position[item[0]].id)
        )
        return [
            RetrievalResult(passage=self._bm25._by_position[position], score=score, rank=rank)
            for rank, (position, score) in enumerate(ordered[:k])
        ]

    def accepts(self, result: RetrievalResult, top_score: float) -> bool:
        """Delegates to the composed `BM25Retriever`, which reads
        `retrieval.RELATIVE_SCORE_FLOOR` -- the acceptance floor is the same constant by
        construction, not a second copy of it that could drift from the original."""
        return self._bm25.accepts(result, top_score)


def build_document_index(text: str) -> DocumentRetriever:
    """A fresh `DocumentRetriever` for `text`.

    Deliberately uncached: an `lru_cache` here (the pattern `retrieval.get_retriever` uses)
    would be request-scoped server state keyed on patient document text, which
    docs/architecture.md sections 9 and 12 forbid outright. `get_retriever`'s cache is
    correct because the reference corpus is one static artifact shared by every request;
    this index is different on every call by design. This is precisely the optimisation a
    later contributor will reach for -- don't.
    """
    return DocumentRetriever(build_document_passages(text))


def build_document_query(question: str) -> Query:
    """A retrieval query built from the question's own words, plus the generic name of any
    brand it mentions.

    No stoplist, and none is wanted: BM25's own IDF already makes a question word that
    appears in no chunk contribute nothing, and a word appearing in nearly every chunk earns
    a low IDF on its own -- a curated stopword list would be a tuned artifact in a module
    whose whole point is that nothing here is tuned.

    `subject_terms` is empty on purpose, matching `passage_for`: a document query handed to
    the *reference* retriever by mistake therefore retrieves nothing, the correct direction
    to fail in.
    """
    index = extract_rules._get_index(extract_rules.WITH_BRANDS, True)
    names = [name for _entry, name, _start, _end in extract_rules._find_drugs(question, index)]
    expansions = [generic for name in names for generic in rxnorm_brands.generics_for(name)]
    terms: list[str] = []
    for term in (question, *expansions):
        if term and term not in terms:
            terms.append(term)
    return Query(terms=tuple(terms), subject_terms=(), subject_rxcui=None)


def document_citation(passage: Passage, document_text: str) -> DocumentCitation:
    """A reader-facing citation for one retrieved document chunk.

    Re-verifies `document_text[start:end] == passage.text` at the moment a span becomes
    reader-facing -- `Chunk`'s own invariant, checked again here so a span can never
    silently drift between indexing and display. Raises rather than returning a citation
    that does not actually quote the document.
    """
    start, end = span_of(passage.id)
    quote = document_text[start:end]
    if quote != passage.text:
        raise ValueError(f"document span {passage.id} drifted from the indexed chunk")
    section = _SECTION_BY_TITLE[passage.title]
    return DocumentCitation(
        chunk_id=passage.id, section=section.value, start=start, end=end, quote=quote
    )
