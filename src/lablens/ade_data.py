"""Download and prepare ADE Corpus v2 for evaluation.

Groups the drug-ADE and drug-dosage relation configs into one record per unique sentence,
checks for leakage against the Flan-T5 training sample (prepare_t5_data's --n 500 --seed 42
note sample), and saves a deterministic dev/test split. ADE Corpus v2's own license is not
stated on its dataset page; see DATA_LICENSES.md -- local evaluation only, never redistributed.

Privacy: only the public ADE Corpus v2 and augmented-clinical-notes datasets are fetched.
No document text is ever sent anywhere else.

Runnable as: python -m lablens.ade_data [--out data/ade] [--n 500] [--seed 42]
    [--dev-frac 0.2] [--ade-revision <sha>] [--notes-revision <sha>]
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from lablens.grounding import normalize
from lablens.prepare_t5_data import _fix_literal_newlines
from lablens.splits import resolve_held_out_ids

ADE_DATASET = "ade-benchmark-corpus/ade_corpus_v2"
ADE_RELATION_CONFIG = "Ade_corpus_v2_drug_ade_relation"
ADE_DOSAGE_CONFIG = "Ade_corpus_v2_drug_dosage_relation"
NOTES_DATASET = "AGBonnet/augmented-clinical-notes"

DEV_FRAC = 0.2
SPLIT_SEED = 42
TRAINING_SAMPLE_N = 500
TRAINING_SAMPLE_SEED = 42

# Pinned HF Hub commit SHAs so an upstream dataset update can't silently change pipeline
# output between runs; override via --ade-revision/--notes-revision (or params.yaml) to
# deliberately bump them.
ADE_REVISION = "4ba01c71687dd7c996597042449448ea312126cf"
NOTES_REVISION = "c1cb55e3fb2a08bef749c0de59500ef97ca582b6"

# Same sentence boundary rule as extract_rules._SENTENCE_BREAK_RE: punctuation followed by
# whitespace, so a decimal dose is never split.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Cheap prefilter before the exact (and more expensive) ratio check below.
_JACCARD_PREFILTER = 0.7
_NEAR_DUP_RATIO = 0.9


def _drug_start(row: dict[str, Any]) -> int:
    """Earliest character offset of this row's drug mention, for ordering multiple dosage
    facts about the same drug within one sentence (ade_dose_eval.py pairs them against
    predicted mentions in this order). Defaults to 0 for a row with no span info (e.g. a
    hand-built test fixture)."""
    starts = row.get("indexes", {}).get("drug", {}).get("start_char")
    return min(starts) if starts else 0


def group_by_sentence(
    ade_rows: list[dict[str, Any]], dosage_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Group drug-ADE and drug-dosage relation rows into one record per unique sentence:
    gold drugs are the union of every annotated drug span; gold dosages (from the dosage
    config only) are kept linked to the drug they describe, with the drug mention's span
    for ordering. Exact-duplicate dosage rows (same drug, dosage text, and span -- ADE
    itself repeats some annotations verbatim) collapse to one.
    """
    sentences: dict[str, dict[str, Any]] = {}
    for row in ade_rows:
        entry = sentences.setdefault(row["text"], {"drugs": set(), "dosages": []})
        entry["drugs"].add(row["drug"])
    for row in dosage_rows:
        entry = sentences.setdefault(row["text"], {"drugs": set(), "dosages": []})
        entry["drugs"].add(row["drug"])
        dosage_entry = {
            "drug": row["drug"],
            "dosage": row["dosage"],
            "drug_start": _drug_start(row),
        }
        if dosage_entry not in entry["dosages"]:
            entry["dosages"].append(dosage_entry)
    return sentences


def assign_ids(sentences: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Give each unique sentence a stable id: sorted by text, not HF row/load order, so ids
    don't change across re-downloads."""
    records = []
    for sentence_id, text in enumerate(sorted(sentences)):
        entry = sentences[text]
        records.append(
            {
                "id": sentence_id,
                "text": text,
                "drugs": sorted(entry["drugs"]),
                "dosages": entry["dosages"],
            }
        )
    return records


def split_into_sentences(note_text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(note_text) if s.strip()]


def _tokens(text: str) -> set[str]:
    return set(normalize(text).split())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_leaked_sentences(
    ade_texts: list[str], training_sentences: list[str]
) -> dict[str, dict[str, Any]]:
    """For each ADE sentence, find an exact or near-duplicate match among
    training_sentences. A cheap token-Jaccard prefilter keeps this from running a full
    difflib comparison against every training sentence for every ADE sentence. Returns
    {ade_text: {"match": ..., "kind": "exact" | "near", ["ratio": ...]}} for matches only.
    """
    normalized_training = [(s, normalize(s), _tokens(s)) for s in training_sentences]
    leaks: dict[str, dict[str, Any]] = {}
    for ade_text in ade_texts:
        norm_ade = normalize(ade_text)
        tokens_ade = _tokens(ade_text)
        exact_match = None
        best_near_match = None
        best_ratio = 0.0
        for raw, norm_train, tokens_train in normalized_training:
            if norm_train == norm_ade:
                exact_match = raw
                break
            if _jaccard(tokens_ade, tokens_train) >= _JACCARD_PREFILTER:
                ratio = difflib.SequenceMatcher(None, norm_ade, norm_train).ratio()
                if ratio >= _NEAR_DUP_RATIO and ratio > best_ratio:
                    best_near_match = raw
                    best_ratio = ratio
        if exact_match is not None:
            leaks[ade_text] = {"match": exact_match, "kind": "exact"}
        elif best_near_match is not None:
            leaks[ade_text] = {"match": best_near_match, "kind": "near", "ratio": best_ratio}
    return leaks


def make_split(
    ids: list[int], seed: int = SPLIT_SEED, dev_frac: float = DEV_FRAC
) -> tuple[list[int], list[int]]:
    """Deterministic dev/test split: same seed always yields the same split."""
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    n_dev = round(len(shuffled) * dev_frac)
    return sorted(shuffled[:n_dev]), sorted(shuffled[n_dev:])


def load_sentences(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def load_split(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def _training_sentences(n: int, seed: int, revision: str | None = None) -> list[str]:
    """Rebuild the same note sample prepare_t5_data/audit_weak_labels use (same --n/--seed,
    held-out notes already excluded), split into sentences, for the leakage check."""
    from datasets import load_dataset

    dataset = load_dataset(NOTES_DATASET, split="train", revision=revision)
    held_out_ids = resolve_held_out_ids(dataset)
    dataset = dataset.shuffle(seed=seed)

    sentences: list[str] = []
    n_examples = 0
    for row in dataset:
        if row["idx"] in held_out_ids:
            continue
        note_text = _fix_literal_newlines(row["note"])
        sentences.extend(split_into_sentences(note_text))
        n_examples += 1
        if n_examples >= n:
            break
    return sentences


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download and prepare ADE Corpus v2.")
    parser.add_argument(
        "--out", type=Path, default=Path("data/ade"), help="Output directory (default: data/ade)."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=TRAINING_SAMPLE_N,
        help="Number of training notes to rebuild for the leakage check (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=TRAINING_SAMPLE_SEED,
        help="Shuffle seed for the training-sample rebuild (default: 42).",
    )
    parser.add_argument(
        "--dev-frac",
        type=float,
        default=DEV_FRAC,
        help="Fraction of sentences held out for dev (default: 0.2).",
    )
    parser.add_argument(
        "--ade-revision",
        default=ADE_REVISION,
        help="HF Hub commit SHA to pin ade_corpus_v2 to.",
    )
    parser.add_argument(
        "--notes-revision",
        default=NOTES_REVISION,
        help="HF Hub commit SHA to pin augmented-clinical-notes to.",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    from datasets import load_dataset

    ade_rows = list(
        load_dataset(ADE_DATASET, ADE_RELATION_CONFIG, split="train", revision=args.ade_revision)
    )
    dosage_rows = list(
        load_dataset(ADE_DATASET, ADE_DOSAGE_CONFIG, split="train", revision=args.ade_revision)
    )
    print(f"{ADE_RELATION_CONFIG}: {len(ade_rows)} rows")
    print(f"{ADE_DOSAGE_CONFIG}: {len(dosage_rows)} rows")

    grouped = group_by_sentence(ade_rows, dosage_rows)
    print(f"Unique sentences: {len(grouped)}")

    print(f"Rebuilding the {args.n}-note training sample for the leakage check...")
    training_sentences = _training_sentences(args.n, args.seed, revision=args.notes_revision)
    leaks = find_leaked_sentences(list(grouped), training_sentences)
    print(f"Leaked sentences (exact or near-duplicate with training data): {len(leaks)}")
    for ade_text, info in list(leaks.items())[:5]:
        print(f"  [{info['kind']}] {ade_text!r}")
        print(f"    matches: {info['match']!r}")

    for ade_text in leaks:
        del grouped[ade_text]
    print(f"Sentences remaining after excluding leaks: {len(grouped)}")

    records = assign_ids(grouped)

    args.out.mkdir(parents=True, exist_ok=True)
    sentences_path = args.out / "sentences.jsonl"
    _write_jsonl(sentences_path, records)

    dev_ids, test_ids = make_split([r["id"] for r in records], dev_frac=args.dev_frac)
    split_path = args.out / "split.json"
    with open(split_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "seed": SPLIT_SEED,
                "dev_frac": args.dev_frac,
                "dev_ids": dev_ids,
                "test_ids": test_ids,
            },
            f,
        )
    print(f"Dev: {len(dev_ids)}  Test: {len(test_ids)}")

    leakage_report_path = args.out / "leakage_report.json"
    with open(leakage_report_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump([{"ade_text": k, **v} for k, v in leaks.items()], f, indent=2)

    print(f"Wrote {sentences_path}, {split_path}, {leakage_report_path}")


if __name__ == "__main__":
    main()
