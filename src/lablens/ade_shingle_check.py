"""Near-duplicate check between ADE Corpus v2 sentences and the 450 Flan-T5 training notes
(data/t5/train.jsonl), using normalized word shingles and containment similarity.

Containment, not Jaccard: a short ADE sentence copied verbatim into a long training note
would score low on Jaccard (the note's many other shingles inflate the union), even though
the sentence is fully present. Containment instead asks what share of the *sentence's*
shingles are found in the note, so a verbatim copy scores 1.0 regardless of note length.

This is a different, coarser signal than ade_data.py's leakage check (which compares ADE
sentences against a freshly-resampled 500-note pool using exact match / SequenceMatcher ratio,
and excludes hits from the corpus before the split is built). This script checks the exact 450
notes Flan-T5 was actually trained on and only reports matches -- it does not exclude anything
or modify data/ade/sentences.jsonl or data/ade/split.json.

Runnable as: python -m lablens.ade_shingle_check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from lablens.ade_data import load_sentences
from lablens.grounding import normalize

DEFAULT_SENTENCES_PATH = Path("data/ade/sentences.jsonl")
DEFAULT_TRAIN_PATH = Path("data/t5/train.jsonl")
TRAIN_INPUT_PREFIX = "extract medications: "

SHINGLE_SIZE = 5
CONTAINMENT_THRESHOLD = 0.8

_WORD_RE = re.compile(r"\w+")


def _word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(normalize(text))


def shingles(text: str, size: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    """Normalized word shingles of `text`. Shorter than `size` words -> one shingle of
    everything there is, so very short sentences can still match (and are not silently
    excluded from the check)."""
    tokens = _word_tokens(text)
    if not tokens:
        return set()
    if len(tokens) < size:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def containment(sentence_shingles: set[Any], note_shingles: set[Any]) -> float:
    """Share of `sentence_shingles` also present in `note_shingles` -- directional, unlike
    Jaccard, so a short sentence fully contained in a much longer note still scores 1.0."""
    if not sentence_shingles:
        return 0.0
    return len(sentence_shingles & note_shingles) / len(sentence_shingles)


def load_training_notes(path: Path) -> list[str]:
    """The 450 Flan-T5 training notes, as the (truncated) note text actually used for
    training -- the literal train.jsonl "input" field with its task prefix stripped."""
    notes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            text = record["input"]
            text = text.removeprefix(TRAIN_INPUT_PREFIX)
            notes.append(text)
    return notes


def build_shingle_index(
    notes: list[str], shingle_size: int = SHINGLE_SIZE
) -> tuple[list[set[tuple[str, ...]]], dict[tuple[str, ...], set[int]]]:
    """Per-note shingle sets, plus an inverted index (shingle -> note indices) so a sentence
    only needs full containment computed against notes it shares at least one shingle with,
    instead of against all 450 every time."""
    note_shingles = [shingles(note, shingle_size) for note in notes]
    index: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for i, note_shingle_set in enumerate(note_shingles):
        for shingle in note_shingle_set:
            index[shingle].add(i)
    return note_shingles, index


def find_shingle_near_duplicates(
    ade_records: list[dict[str, Any]],
    training_notes: list[str],
    shingle_size: int = SHINGLE_SIZE,
    threshold: float = CONTAINMENT_THRESHOLD,
) -> list[dict[str, Any]]:
    """For each ADE sentence, its best-matching training note by word-shingle containment
    (share of the sentence's shingles found in the note), if that containment is >=
    threshold. Report-only: callers decide what (if anything) to do with the result."""
    note_shingles, index = build_shingle_index(training_notes, shingle_size)

    matches = []
    for record in ade_records:
        sentence_shingles = shingles(record["text"], shingle_size)
        if not sentence_shingles:
            continue

        candidate_indexes: set[int] = set()
        for shingle in sentence_shingles:
            candidate_indexes |= index.get(shingle, set())

        best_score = 0.0
        best_index = None
        for note_index in candidate_indexes:
            score = containment(sentence_shingles, note_shingles[note_index])
            if score > best_score:
                best_score = score
                best_index = note_index

        if best_index is not None and best_score >= threshold:
            matches.append(
                {
                    "sentence_id": record["id"],
                    "sentence_text": record["text"],
                    "containment": best_score,
                    "note_index": best_index,
                    "note_text": training_notes[best_index],
                }
            )
    return matches


def format_report(matches: list[dict[str, Any]], n_sentences: int, n_notes: int) -> str:
    lines = [
        (
            f"Checked {n_sentences} ADE sentences against {n_notes} Flan-T5 training notes "
            f"(word shingles, size={SHINGLE_SIZE}, containment >= {CONTAINMENT_THRESHOLD})."
        ),
        f"Near-duplicates found: {len(matches)}",
    ]
    for match in matches:
        lines.append(
            f"\n[{match['containment']:.3f}] ADE sentence {match['sentence_id']}: "
            f"{match['sentence_text']!r}"
        )
        lines.append(f"    matches training note {match['note_index']}: {match['note_text']!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentences", type=Path, default=DEFAULT_SENTENCES_PATH)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    ade_records = load_sentences(args.sentences)
    training_notes = load_training_notes(args.train)

    matches = find_shingle_near_duplicates(ade_records, training_notes)
    print(format_report(matches, len(ade_records), len(training_notes)))


if __name__ == "__main__":
    main()
