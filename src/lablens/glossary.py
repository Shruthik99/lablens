"""A small curated table of prescription shorthand (BID, PRN, PO, ...), answered
deterministically -- no retrieval, no model call, no faithfulness check needed because
there is nothing generated to check.

**Scope: notation only.** Every entry explains how a prescription is *written*, never a
drug, a drug class, a condition, or an effect. "What does BID mean?" is notation; "what
does a beta blocker do?" is retrieval's job (`lablens.explanations.describe`); "what does
PRN mean for my pain?" names the reader's own document and is a document question
(`lablens.qa_fields`), not this module's. Keeping that line matches the two-index
separation the whole Q&A design holds to (docs/architecture.md section 8): this module is
a third source, alongside the patient's document and the reference corpus, and it must not
quietly become either of them.

**Reuse, not re-enumeration.** `faithfulness.py` already carries a drug-shorthand table
(`_SOURCE_EXPANSIONS`), but its values are grounding strings for the faithfulness gate, not
reader-facing prose -- "bid": "twice a day 2 times a day" is written to make a substring
search succeed, not to be shown to anyone. This module reuses that table's *key set*, tested
by `tests/test_glossary.py`, and writes its own one-sentence definitions. Route and
frequency terms are additionally checked against `extract_rules._ROUTE_RE` /
`extract_rules._FREQUENCY_RE`: a term those regexes cannot see is a term no document will
ever contain written that way, so an entry here would be answering a question no real
document raises.

This also why the table cannot live in `extract_rules.py` itself: that module is a DVC
dependency of two pipeline stages (`prepare_t5`, `reference_corpus`), and adding a
reader-facing prose table to it would mark both stale for a change that affects neither.

**Against "advice by another name".** A definition is "twice a day"; an instruction is
"take it twice a day". The difference matters here specifically because a system that
*can* answer "what does BID mean" might be tempted to also answer "should I take my BID
medicine twice today", and the fixed third-person template plus `PROHIBITED_PATTERN` below
exist to keep every entry on the definition side of that line, checked by
`tests/test_glossary.py` rather than left to review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from lablens.faithfulness import _EVERY_N_HOURS_RE
from lablens.grounding import normalize

Family = Literal["frequency", "route", "timing", "as_needed"]


@dataclass(frozen=True)
class GlossaryEntry:
    """One piece of prescription notation and its plain-English reading.

    `term` is the canonical lookup key (lowercase, no punctuation); `aliases` are other
    spellings a reader might type for the same notation ("subq" and "sc" are the same
    route). `plain` is always third person, about the notation, never about the reader --
    see the module docstring.
    """

    term: str
    aliases: tuple[str, ...]
    plain: str
    family: Family


# A fixed, deliberately plain phrasing: "<TERM> is prescription shorthand for <meaning>."
# Keeping every entry to this one shape is what makes PROHIBITED_PATTERN's job easy -- a
# definition in this shape has nowhere for an instruction or a judgement to hide.
ENTRIES: tuple[GlossaryEntry, ...] = (
    # --- frequency: every key in faithfulness._SOURCE_EXPANSIONS is reachable from one of
    # these, either as a term or as an alias (see tests/test_glossary.py).
    GlossaryEntry(
        term="bid",
        aliases=("twice daily",),
        plain="BID is prescription shorthand for twice a day.",
        family="frequency",
    ),
    GlossaryEntry(
        term="tid",
        aliases=(),
        plain="TID is prescription shorthand for three times a day.",
        family="frequency",
    ),
    GlossaryEntry(
        term="qid",
        aliases=(),
        plain="QID is prescription shorthand for four times a day.",
        family="frequency",
    ),
    GlossaryEntry(
        term="qhs",
        aliases=(),
        plain="QHS is prescription shorthand for once a day, at bedtime.",
        family="frequency",
    ),
    GlossaryEntry(
        term="daily",
        aliases=("qd",),
        plain="DAILY is prescription shorthand for once a day.",
        family="frequency",
    ),
    # --- as-needed: PRN's own branch in extract_rules._FREQUENCY_RE ("prn|as needed")
    # covers the first entry; STAT has no frequency-regex authority behind it, noted here
    # rather than claimed.
    GlossaryEntry(
        term="prn",
        aliases=("as needed",),
        plain=(
            "PRN is prescription shorthand for as needed -- only when you need it, "
            "not on a fixed schedule."
        ),
        family="as_needed",
    ),
    GlossaryEntry(
        term="stat",
        aliases=(),
        plain="STAT is prescription shorthand for right away, not on a fixed schedule.",
        family="as_needed",
    ),
    # --- timing: no regex authority in extract_rules behind any of these three -- flagged
    # here rather than silently treated the same as the frequency/route entries above.
    GlossaryEntry(
        term="ac",
        aliases=(),
        plain="AC is prescription shorthand for before meals.",
        family="timing",
    ),
    GlossaryEntry(
        term="pc",
        aliases=(),
        plain="PC is prescription shorthand for after meals.",
        family="timing",
    ),
    GlossaryEntry(
        term="hs",
        aliases=(),
        plain="HS is prescription shorthand for at bedtime.",
        family="timing",
    ),
    # --- route: every term below must be matched by extract_rules._ROUTE_RE (see
    # tests/test_glossary.py); aliases need not be.
    GlossaryEntry(
        term="po",
        aliases=(),
        plain="PO is prescription shorthand for by mouth.",
        family="route",
    ),
    GlossaryEntry(
        term="iv",
        aliases=(),
        plain="IV is prescription shorthand for into a vein.",
        family="route",
    ),
    GlossaryEntry(
        term="im",
        aliases=(),
        plain="IM is prescription shorthand for into a muscle.",
        family="route",
    ),
    GlossaryEntry(
        term="subq",
        aliases=("sc", "subcut", "subcutaneous"),
        plain="SUBQ is prescription shorthand for under the skin.",
        family="route",
    ),
    GlossaryEntry(
        term="topical",
        aliases=(),
        plain="TOPICAL is prescription shorthand for applied to the skin.",
        family="route",
    ),
    # "inh" is deliberately excluded from extract_rules._ABBREVIATION_EXPANSIONS as a drug
    # abbreviation (it would collide with isoniazid) for exactly this reason: it is the
    # route, not a drug. This entry is the direct, documented reader-facing side of that
    # exclusion. The term itself is "inhaled" (which extract_rules._ROUTE_RE matches); "inh"
    # is an alias.
    GlossaryEntry(
        term="inhaled",
        aliases=("inh",),
        plain="INHALED (or INH) is prescription shorthand for breathed in, usually with an inhaler.",
        family="route",
    ),
)

MAX_ENTRIES = 25

# Catches an instruction or a judgement hiding inside what should be a plain definition.
# "twice a day" is a definition; "take it twice a day" is an instruction -- this is the
# difference the pattern exists to catch, and every entry's `plain` is checked against it.
PROHIBITED_PATTERN = re.compile(
    r"\b(you should|you must|take it|do not|don't|avoid|never|always|safe|unsafe|"
    r"call your|ask your)\b",
    re.IGNORECASE,
)

_DEFINITIONAL_LEAD_RE = re.compile(r"^\s*what\s+(?:does|is|are|'s)\s+", re.IGNORECASE)
_DEFINITIONAL_TRAIL_RE = re.compile(r"\s+mean\s*$", re.IGNORECASE)
_TRAILING_PUNCTUATION_RE = re.compile(r"[?.!]+$")

_BY_KEY: dict[str, GlossaryEntry] = {}
for _entry in ENTRIES:
    _BY_KEY.setdefault(_entry.term, _entry)
    for _alias in _entry.aliases:
        _BY_KEY.setdefault(_alias, _entry)


def lookup(term: str) -> GlossaryEntry | None:
    """The glossary entry for `term`, by exact match on its canonical term or an alias.

    Also resolves `qNh` (q4h, q6h, q8h, q12h, any N) by one regex branch rather than a
    table row apiece -- `faithfulness._EVERY_N_HOURS_RE` is reused rather than re-derived,
    the same cross-module private reuse `faithfulness.py` already does with
    `extract_rules`'s regexes.
    """
    cleaned = normalize(term)
    match = _EVERY_N_HOURS_RE.fullmatch(cleaned)
    if match:
        hours = match.group(1)
        return GlossaryEntry(
            term=cleaned,
            aliases=(),
            plain=f"{cleaned.upper()} is prescription shorthand for every {hours} hours.",
            family="frequency",
        )
    return _BY_KEY.get(cleaned)


def term_in(question: str) -> str | None:
    """The glossary term `question` asks about, or None.

    Fires only when the question, with its definitional frame stripped ("what is ...",
    "what does ... mean", trailing punctuation), is **exactly** a known term or alias.
    "What does 1 tab PO BID mean on my list?" does not fire: the remainder after stripping
    is the whole clause, not a bare term, and a question naming the reader's own list is a
    document question, not a request for a definition.
    """
    text = _TRAILING_PUNCTUATION_RE.sub("", question.strip())
    text = _DEFINITIONAL_LEAD_RE.sub("", text)
    text = _DEFINITIONAL_TRAIL_RE.sub("", text)
    entry = lookup(text.strip())
    return entry.term if entry else None
