# Decision log

One page, options/choice/reason. Decisions with a full write-up are linked; the rest are
summarized here only.

## Evaluation integrity

**Frozen test sets.** *Options:* tune extractors/models against ADE test and glaucoma to
maximize headline numbers, or keep them untouched. *Choice:* ADE test and glaucoma are
report-only; all rules/model development and error analysis happens on ADE dev or synthetic
data. *Reason:* a test score that shaped the system under test isn't a test score.

**V2 selection rule (pre-registered).** *Options:* pick whichever of V2/V3 scores highest on a
single headline number after the fact, or commit to a rule before looking at test-split results.
*Choice:* promote V3 over V2 only if F1 is not clearly worse **and** abbreviation recall improves,
both measured on ADE dev. V3 didn't clear this bar (identical abbreviation recall to V2 at seed
42, worse precision at seed 1337) → **V2 selected**. *Reason:* choosing criteria after seeing
results overfits the selection itself to the dev set.

**V3 synthetic-abbreviation audit.** *Options:* accept V3's 1.000 synthetic-abbreviation score as
supporting evidence, or audit it for leakage/shortcut learning first. *Choice:* audited before
freezing Phase 3 — no document/near-duplicate leakage, but near-total surface/dose/negative
overlap between the training and held-out abbreviation documents; the 1.000 is within-generator
diagnostic, not a generalization claim. *Reason:* a perfect held-out score needs to rule out
contamination and shortcut learning before it's trusted. Full write-up:
[`0002-v3-synthetic-abbreviation-audit.md`](0002-v3-synthetic-abbreviation-audit.md).

## Extraction design

**RxNorm lexicon: flag ambiguous names, don't delete them.** *Options:* drop ambiguous
common-English-word names (iron, oxygen, sodium) from the lexicon, or keep them gated behind a
context check. *Choice:* keep every name; ambiguous ones are matched only with a nearby dose,
route, or medication-verb context (`*_context` lexicon modes). *Reason:* dropping loses real
recall; an ungated match on a common word is a worse failure than a missed one. Full write-up:
[`0001-rxnorm-lexicon-ambiguity.md`](0001-rxnorm-lexicon-ambiguity.md).

**Conservative, adjacency-based dose attribution.** *Options:* attribute any strength/dosage/route
in a sentence to the nearest drug mention, or only to one immediately adjacent with nothing (no
other drug, "and", comma-separated item) in between. *Choice:* adjacency-only. *Reason:* a sentence
listing several drugs can place a dose far from the drug it actually belongs to; nearest-match
attribution invents wrong drug-dose pairs. Adjacency-only trades some recall for not fabricating
pairings. (`src/lablens/extract_rules.py`, around the dose-attribution regexes.)

**No Med7 (or other off-the-shelf pretrained medication-NER model).** *Options:* add Med7 as a
fourth extractor baseline, or keep three (rules, fine-tuned Flan-T5, local LLM). *Choice:* keep
three; Med7 and similar models were not evaluated. *Reason:* scope decision, not an evaluation —
three extractors already cover the comparisons this project needs. Adding an off-the-shelf
baseline is possible future work.

## Data pipeline

**Deduplication normalizes but never strips punctuation.** *Options:* dedupe the note pool by
exact text, or normalize first (casefold + collapse whitespace), or also strip punctuation.
*Choice:* casefold + collapse whitespace only; punctuation preserved. *Reason:* punctuation can be
clinically meaningful ("2.5 mg" vs. "25 mg" differ by a period alone) — stripping it would merge
notes that aren't actually duplicates.

**Held-out exclusion fix.** *Found:* `HELD_OUT_NOTE_INDEXES` is 25 integer row positions, but
every consumer tested `row["idx"] in HELD_OUT_NOTE_INDEXES` against `idx`, a **string** from a
different id space — the test was always `False`. *Choice:* `lablens.splits.resolve_held_out_ids`
resolves the 25 row positions to actual ids before exclusion. *Reason:* the latent bug had let 1 of
25 reserved notes into `train.jsonl`; no reported evaluation had read those notes yet, but the
fix closes the gap before one could. Full detail: `docs/bias.md`, "Defect fixed: the held-out
exclusion never excluded anything."

**Synthetic data training-use policy (changed 2026-12-07).** *Options:* keep the original rule
("no extractor is ever retrained on synthetic data"), or allow training on it with a narrower
restriction on how scores from it can be used. *Choice:* synthetic documents may train a model, but
only in the V3 ablation; a model trained on this generator's output is still scored on the
synthetic sets, but those scores are reported only, never used to select a model. *Reason:*
training on synthetic data without that restriction would let a model's own training distribution
validate itself. Full detail: `docs/data_card.md`, "Synthetic Discharge Documents."

**Deferred: `ade_data` performance optimization.** *Options:* optimize `ade_data`'s rebuild/leakage
check now, or defer it. *Choice:* deferred to Phase 4, along with hyperparameter search and new
frameworks. *Reason:* Phase 3's scope was the data rebuild, V2/V3 ablation, and final evaluation;
none of the deferred items block that.
