"""Deterministic section detection and chunk splitting, with character offsets into the
original text.

Produces `Chunk` records (section, kind, character offsets) from raw document text, ahead
of any model call -- a pure function of the input string: no RNG, no model, no I/O. Section
and kind are independent: a chunk always gets a `kind` describing its own shape (list item,
table row, sentence, paragraph) even when its `section` falls back to `Section.OTHER`
because no header matched one of the recognized clinical labels.

Not wired into `extract_rules` or `extract_t5` -- both still operate on whole documents.
This module only produces chunks; using them to bound a model call is later work.
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class Section(str, Enum):
    DISCHARGE_MEDICATIONS = "discharge_medications"
    HOME_MEDICATIONS = "home_medications"
    START = "start"
    STOP = "stop"
    CONTINUE = "continue"
    PLAN = "plan"
    ALLERGIES = "allergies"
    OTHER = "other"


class Kind(str, Enum):
    LIST_ITEM = "list item"
    TABLE_ROW = "table row"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"


@dataclass(frozen=True)
class Chunk:
    """One chunk of a document: `text` is always `text[start:end]` of the original string,
    never a reconstruction, so offsets are exact by construction."""

    text: str
    start: int
    end: int
    section: Section
    kind: Kind
    line_start: int  # 1-indexed, matches extract_rules.extract()'s line_number convention
    line_end: int


# Flan-T5's input cap (extract_t5._MAX_INPUT_TOKENS = 768 subword tokens) is what this
# constant stays under, without this module ever importing a tokenizer -- no NLP/tokenizer
# dependency exists anywhere in this codebase today, and chunking must stay deterministic
# and dependency-free like every other text-handling module here. Clinical text tokenizes
# denser than general English (drug names, dosage units and abbreviations split into more
# subwords than everyday prose), so use ~3.2 chars/token rather than the more typical ~4:
# 768 * 3.2 ~= 2458 chars. Rounded down to 2400 for a small margin plus headroom for a
# future prompt prefix placed around the chunk text. This is a proxy, not a measurement --
# a later T5-integration step should confirm it against the real tokenizer on representative
# chunks.
_MAX_CHUNK_CHARS = 2400

# Same sentence boundary rule as extract_rules._SENTENCE_BREAK_RE and
# ade_data._SENTENCE_SPLIT_RE: punctuation followed by whitespace, so a decimal dose
# ("0.5 mg") is never split. Kept as a third copy rather than a shared import -- the
# other two are already duplicated rather than centralized, and a chunker-specific home
# for this regex isn't more natural than either existing one.
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")

# A numbered ("1. ") or bulleted ("- ", "* ") list item, anchored to the start of the line.
_LIST_ITEM_RE = re.compile(r"^(?:\d+\.\s|[-*]\s)")

# A header "label" line: short text ending in a colon, either alone on the line
# ("Discharge Medications:") or followed by its own content on the same line
# ("Allergies: penicillin, latex", "Plan: Continue lisinopril ..."). Anchored to line start
# -- clinical headers in practice aren't indented; data that needs indentation tolerance
# would add `\s*` here.
_LABEL_LINE_RE = re.compile(r"^(?P<label>[^:\n]{1,80}):(?P<rest>.*)$")

_PAREN_RE = re.compile(r"\([^)]*\)")
_MAX_LABEL_WORDS = 6

# Status-section keywords, matched anywhere in the header text (not just line-initial) so
# common clinical phrasings are covered, not only the single word on its own: "Medications
# to Stop", "Discontinued Medications", "Continue Taking", "Medications to Continue", "New
# Medications", "Begin". `\w*` on the verb stem catches inflections (discontinued/
# discontinuing, continuing/continued) without listing each one.
_STOP_RE = re.compile(r"\b(?:stop|discontinu\w*)\b")
_CONTINUE_RE = re.compile(r"\bcontinu\w*\b")
_START_RE = re.compile(r"\b(?:start\w*|begin\w*|new medications?)\b")


@dataclass(frozen=True)
class _Line:
    text: str
    start: int
    end: int


@dataclass
class _PendingItem:
    start: int
    end: int
    section: Section


def _lines_with_offsets(text: str) -> list[_Line]:
    """Same CRLF-safe line/offset pattern as extract_rules.extract(): every (start, end)
    indexes the original text, including any stripped `\\r`."""
    lines = []
    offset = 0
    for raw_line in text.split("\n"):
        line_start = offset
        offset = line_start + len(raw_line) + 1
        line = raw_line.removesuffix("\r")
        line_end = line_start + len(line)
        lines.append(_Line(line, line_start, line_end))
    return lines


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def _is_short_label(label: str) -> bool:
    without_parens = _PAREN_RE.sub("", label)
    words = without_parens.split()
    return 0 < len(words) <= _MAX_LABEL_WORDS


def _match_label(line: str) -> tuple[str, bool] | None:
    """(label text, is_standalone) if `line` is a recognized header label, else None.
    is_standalone is True when nothing follows the colon (a pure section header); False
    when content follows on the same line (the label still sets the section, and that
    content still gets chunked below)."""
    match = _LABEL_LINE_RE.match(line)
    if match is None:
        return None
    label = match.group("label").strip()
    if not _is_short_label(label):
        return None
    rest = match.group("rest")
    return label, rest.strip() == ""


def _map_label_to_section(label: str) -> Section:
    """First-match-wins keyword mapping from a header's own text to the closed section
    vocabulary. Headers that match nothing recognized -- "Eye Drops:", "TAPER:", "Steroid
    Taper Schedule:", SOAP's "Subjective:"/"Objective:"/"Assessment:", any table header row
    -- fall to OTHER deliberately: none of them state one of the seven named concepts, and
    guessing would be worse than an honest fallback. "TAPER:" is not folded into PLAN: a
    dosage schedule and a plan narrative have different internal shape that `kind` needs to
    tell apart, and both belong to a held-out synthetic family this module must not
    special-case by name.

    START/STOP/CONTINUE match anywhere in the header (via `_START_RE`/`_STOP_RE`/
    `_CONTINUE_RE`), not only a line-initial word, so phrasings like "Medications to Stop"
    or "Continue Taking" resolve the same as "STOP TAKING:"/"CONTINUE:" -- these three feed
    medication status (`schema.Action`) once extraction is wired to sections, so the
    keyword rules are kept general and documented rather than anchored to any one family's
    exact header text.
    """
    lowered = label.lower()
    if "discharge" in lowered and "medication" in lowered:
        return Section.DISCHARGE_MEDICATIONS
    if "home" in lowered and "medication" in lowered:
        return Section.HOME_MEDICATIONS
    if "allerg" in lowered:
        return Section.ALLERGIES
    if _STOP_RE.search(lowered):
        return Section.STOP
    if _CONTINUE_RE.search(lowered):
        return Section.CONTINUE
    if _START_RE.search(lowered):
        return Section.START
    if lowered.startswith("plan"):
        return Section.PLAN
    return Section.OTHER


def _table_cells(line: str) -> list[str] | None:
    """Cells of a `|`-delimited line, or None if the line isn't table-shaped (no pipe, or
    fewer than two non-empty cells)."""
    if "|" not in line:
        return None
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    cells = [cell for cell in cells if cell]
    return cells if len(cells) >= 2 else None


def _is_table_header_start(lines: list[_Line], i: int) -> bool:
    """True if line i looks like a table header *and* the next line also looks tabular --
    confirming a header-over-rows structure, not a one-off line with a stray pipe."""
    if i + 1 >= len(lines):
        return False
    return _table_cells(lines[i].text) is not None and _table_cells(lines[i + 1].text) is not None


def _line_index_at(lines: list[_Line], offset: int) -> int:
    for i, line in enumerate(lines):
        if line.start <= offset <= line.end:
            return i
    return len(lines) - 1


def _make_chunk(
    text: str, start: int, end: int, lines: list[_Line], section: Section, kind: Kind
) -> Chunk:
    line_start = _line_index_at(lines, start) + 1
    line_end = _line_index_at(lines, max(start, end - 1)) + 1
    return Chunk(
        text=text[start:end],
        start=start,
        end=end,
        section=section,
        kind=kind,
        line_start=line_start,
        line_end=line_end,
    )


def _split_long_piece(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Hard-split [start, end) on the last space at or before the cutoff, repeated until
    every piece fits `_MAX_CHUNK_CHARS`. Defensive only -- no TRAIN_FAMILIES document or ADE
    sentence is long enough to reach this path."""
    pieces = []
    pos = start
    while end - pos > _MAX_CHUNK_CHARS:
        cutoff = pos + _MAX_CHUNK_CHARS
        split_at = text.rfind(" ", pos, cutoff + 1)
        if split_at <= pos:
            split_at = cutoff
        pieces.append((pos, split_at))
        pos = split_at
        while pos < end and text[pos] == " ":
            pos += 1
    if pos < end:
        pieces.append((pos, end))
    return pieces


def _emit_piece(
    text: str, start: int, end: int, section: Section, lines: list[_Line]
) -> list[Chunk]:
    if end <= start:
        return []
    if end - start <= _MAX_CHUNK_CHARS:
        return [_make_chunk(text, start, end, lines, section, Kind.SENTENCE)]
    return [
        _make_chunk(text, piece_start, piece_end, lines, section, Kind.PARAGRAPH)
        for piece_start, piece_end in _split_long_piece(text, start, end)
    ]


def _emit_prose_run(
    text: str, run_start: int, run_end: int, section: Section, lines: list[_Line]
) -> list[Chunk]:
    """Sentence-split [run_start, run_end) of `text`, oversized sentences falling back to a
    hard-split PARAGRAPH (see _split_long_piece)."""
    run_text = text[run_start:run_end]
    chunks: list[Chunk] = []
    pos = 0
    for match in _SENTENCE_BREAK_RE.finditer(run_text):
        chunks.extend(_emit_piece(text, run_start + pos, run_start + match.start(), section, lines))
        pos = match.end()
    if pos < len(run_text):
        chunks.extend(_emit_piece(text, run_start + pos, run_end, section, lines))
    return chunks


def chunk_document(text: str) -> list[Chunk]:
    """Split `text` into `Chunk`s with exact character offsets, a normalized `section`, and
    a `kind` describing each chunk's own shape. Deterministic: calling this twice on the
    same input produces identical output.

    Within a section, in order of precedence: a tabular header's rows each become one
    TABLE_ROW chunk; a numbered/bulleted line becomes one LIST_ITEM chunk; an unmarked line
    directly continuing a list item (no blank line, no new header, no new list marker -- the
    multi-line taper-step shape) is folded into that same chunk rather than starting a new
    one; everything else is prose, sentence-split into SENTENCE chunks (PARAGRAPH only for a
    single sentence too long to fit _MAX_CHUNK_CHARS on its own).
    """
    lines = _lines_with_offsets(text)
    chunks: list[Chunk] = []
    current_section = Section.OTHER
    in_table = False
    prev_was_boundary = True
    pending_item: _PendingItem | None = None
    prose_start: int | None = None

    def flush_pending_item() -> None:
        nonlocal pending_item
        if pending_item is not None:
            chunks.append(
                _make_chunk(
                    text,
                    pending_item.start,
                    pending_item.end,
                    lines,
                    pending_item.section,
                    Kind.LIST_ITEM,
                )
            )
            pending_item = None

    def flush_prose_run(end_line_exclusive: int) -> None:
        nonlocal prose_start
        if prose_start is not None and end_line_exclusive > prose_start:
            run_start = lines[prose_start].start
            run_end = lines[end_line_exclusive - 1].end
            chunks.extend(_emit_prose_run(text, run_start, run_end, current_section, lines))
        prose_start = None

    for i, line in enumerate(lines):
        logger.debug("line %d: %r", i + 1, line.text)

        if _is_blank(line.text):
            flush_pending_item()
            flush_prose_run(i)
            in_table = False
            prev_was_boundary = True
            continue

        if in_table:
            cells = _table_cells(line.text)
            if cells is not None:
                chunks.append(
                    _make_chunk(text, line.start, line.end, lines, current_section, Kind.TABLE_ROW)
                )
                prev_was_boundary = False
                continue
            in_table = False

        # Only a label line keeps the NEXT line eligible to be read as a header too (two
        # adjacent header-like lines, e.g. SOAP's back-to-back Subjective/Objective/
        # Assessment/Plan, each still count); everything else resets it to False below.
        is_label_line = False
        if prev_was_boundary:
            label = _match_label(line.text)
            if label is not None:
                label_text, is_standalone = label
                flush_pending_item()
                flush_prose_run(i)
                current_section = _map_label_to_section(label_text)
                logger.debug("label %r -> section %s", label_text, current_section)
                is_label_line = True
                if is_standalone:
                    prev_was_boundary = True
                    continue
                # Inline label: this line's own trailing content still needs a chunk below.

        if not in_table and _is_table_header_start(lines, i):
            flush_pending_item()
            flush_prose_run(i)
            in_table = True
            prev_was_boundary = is_label_line
            continue

        if _LIST_ITEM_RE.match(line.text):
            flush_pending_item()
            flush_prose_run(i)
            pending_item = _PendingItem(start=line.start, end=line.end, section=current_section)
            prev_was_boundary = is_label_line
            continue

        if pending_item is not None:
            pending_item.end = line.end
            prev_was_boundary = is_label_line
            continue

        if prose_start is None:
            prose_start = i
        prev_was_boundary = is_label_line

    flush_pending_item()
    flush_prose_run(len(lines))
    return chunks
