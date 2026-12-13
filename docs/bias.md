# Bias, representation and subgroup robustness

What was measured, what it showed, and what it does not show. Reports are under
`reports/bias/`. Run with `make bias` (and `make bias-audit` for the hand-check).

Two things are kept strictly apart:

- **Training-pool demographics** (age, sex) describe the notes the Flan-T5 weak-label data is
  drawn from. They come from GPT-4-written summaries, not charts.
- **Evaluation-set slices** describe *text and drug properties* on ADE Corpus v2 and the
  glaucoma set. Neither set carries demographics.

The two are never joined. There is no demographic result on any evaluation set in this
project, and none can be produced from the data available.

## Demographic metadata (training pool)

`make bias-demographics` -> `reports/bias/demographics_validation.json`. 29,975 eligible notes
(30,000 total minus the 25 reserved held-out notes, correctly excluded — see "Defect fixed:
the held-out exclusion" below). The scan uses the same predicate `prepare_t5_data` uses, so it
describes the pool sampling actually draws from rather than an idealized one.

- Age: 416 missing (1.4%), 44 present but unparseable (0.1%).
- Sex: 596 missing (2.0%), 74 present but unrecognized (0.2%).
- Age groups: 0-17 4,265 / 18-44 10,282 / 45-64 8,829 / 65-79 4,985 / 80+ 1,154 / unknown 460.
- Sex: female 14,017 / male 15,288 / other 74 / unknown 596.
- `unknown` is an explicit category everywhere. Nothing is imputed, and `unknown` carries its
  own quota in stratified sampling rather than being dropped or merged into a group.

Values are parsed with documented rules: sub-year ages ("3 months", "a month old") and newborn
terms become 0; a digit is taken first if present (the leftmost one), otherwise a spelled-out
cardinal number is tried (zero to one hundred twenty, hyphenated compounds included, "a"/"an"
meaning one before a unit — see "Hand audit" below for why); anything outside 0-120 or with no
number at all is `unknown`. A value that is present but unrecognizable (sex "qwerty") is
counted separately from a missing one, so a recording oddity never hides inside the missing
rate.

### Hand audit

`make bias-audit` writes 20 sampled notes to `data/bias/audit/demographics_sample.csv`
(git-ignored) with the parsed age and sex and two blank check columns. Fill them in, then
`make bias-audit-summarize` prints agreement counts only. The note text is dropped when the
CSV is read back, so the summarize step cannot print it even by accident — the same contract
as `glaucoma-audit`.

Result (n=20, seed=42), logged to MLflow (`bias-analysis` experiment, `analysis=
demographics_audit`):

| Field | Agree | Disagree | 95% Wilson CI |
|---|---|---|---|
| age | 19/20 | 1 | [0.764, 0.991] |
| sex | 20/20 | 0 | [0.839, 1.000] |

The one age disagreement: the note gave the age as a **number word** ("three") rather than a
digit, which `parse_age`'s digit-matching regex didn't recognize, so it returned `unknown`
instead of 3. This was a general parser gap, not a one-off — any note that spells out an age
in words was more likely to be misclassified as `unknown` than one that writes a digit.

**Fixed** (2026-12-06): `parse_age` now also tries a spelled-out cardinal number (zero
through one hundred twenty) when no digit is found, including hyphenated compounds
("twenty-five") and "a"/"an" meaning one directly before a unit ("a month old", "an hour
old") — see `_parse_number_word` in `src/lablens/bias_demographics.py`. It's deliberately
narrow about *where* a number word counts as an age — either the whole value is nothing but
the number phrase, or the number phrase sits immediately before a unit word — so a stray
number word in unrelated text (e.g. "one of three siblings") isn't picked up; a stated digit
elsewhere in the same value still takes priority over any word. No case-specific patching:
it's the same general rule for every note.

Before/after over the full eligible pool (`reports/bias/demographics_validation.json`,
`make bias-demographics`):

| | unparseable | unknown age group | 0-17 | 18-44 | 45-64 | 65-79 | 80+ |
|---|---|---|---|---|---|---|---|
| Before | 630 (2.1%) | 1,046 | 3,883 | 10,188 | 8,757 | 4,955 | 1,146 |
| After | 44 (0.1%) | 460 | 4,265 | 10,282 | 8,829 | 4,985 | 1,154 |

Most of the 630 previously-unparseable ages turned out to be spelled-out numbers: `unknown`
age groups drop by 586 (1,046 -> 460; the remaining 44 are genuinely unparseable, e.g. "adult"),
nearly all landing in `0-17` (+382, the age group where a spelled-out age is most common in
this corpus) with smaller gains elsewhere. `missing`
(416, no age recorded at all) is untouched, as expected — this fix only changes how a
*present* value is parsed. The representation sample below reflects the same correction (the
500 selected notes don't change, only how some of them are labeled).

## Representation

`make bias-representation` -> `reports/bias/representation.json`. Sample of 500 vs the
eligible pool, using total variation distance (0 = identical to the pool, 1 = disjoint).

| Dimension | TVD, random (Phase 2) | TVD, proportional over the deduplicated pool (committed) |
|---|---|---|
| age_group | 0.0341 | 0.0021 |
| sex | 0.0200 | 0.0015 |
| age_group x sex | 0.0622 | 0.0054 |

A plain random sample of 500 was already close to the pool; the skew that existed was small,
and nothing here suggested a group was badly under-represented. The committed sample is now
proportional over a deduplicated pool, which closes most of what little gap there was. The two
columns differ by both the strategy *and* the pool, so see "Mitigation" below for the
strategy-only comparison.

Pool composition after deduplication (eligible = 24,331): 0-17 3,526 | 18-44 8,444 |
45-64 7,093 | 65-79 3,999 | 80+ 912 | unknown 357; female 11,359 | male 12,447 | other 64 |
unknown 461.

### Weak-label attrition is mildly uneven

About 75% of visited notes are dropped because the merged weak label has no medications. That
drop is not uniform:

| Age group | drop rate | | Sex | drop rate |
|---|---|---|---|---|
| 0-17 | 0.807 | | female | 0.748 |
| 18-44 | 0.747 | | male | 0.754 |
| 45-64 | 0.742 | | unknown | 0.868 |
| 65-79 | 0.722 | | other | 1.000 (5 notes) |
| 80+ | 0.776 | | | |

Pediatric notes are ~10 points more likely to yield no weak label than 65-79 notes, and notes
whose sex is missing drop hardest. This is reported as *selection*, not eligibility: it is
excluded from the pool denominator so it stays visible instead of being absorbed. The "other"
row is 5 notes and means nothing on its own.

## Pool deduplication (Phase 3 rebuild, 2026-12-07)

The note pool carries a large amount of duplicate content. `lablens.note_dedup` groups notes
by the SHA-256 of their normalized text and keeps the first occurrence in the dataset's
original, unshuffled order:

| | notes |
|---|---|
| before | 30,000 |
| unique | 24,348 |
| **dropped as duplicates** | **5,652 (18.8%)** |
| largest duplicate group | 5 |
| eligible after held-out exclusion | 24,331 |

Normalization is casefold and whitespace-collapse only (it reuses `grounding.normalize`).
Punctuation is deliberately **not** stripped: "2.5 mg" and "25 mg" differ by a period alone,
and merging them would drop a real prescription as a duplicate.

Two details worth keeping straight:

- The representative is chosen in **unshuffled** order, before `.shuffle(seed=...)`, exactly as
  `splits.resolve_held_out_ids` resolves held-out ids. `bias_demographics.scan_pool` reads the
  pool unshuffled and `prepare_t5_data` reads it shuffled; a "first one wins while iterating"
  rule would pick a different representative in each, and the sampled pool would stop matching
  the pool this document describes.
- Deduplication runs across the **whole** dataset, held-out notes included, so a trainable note
  whose text duplicates a reserved evaluation note is dropped rather than kept. 8 of the 25
  reserved notes were themselves later duplicates of earlier ones.

## Mitigation: stratified sampling

`prepare_t5_data` takes `--sampling-strategy {random,proportional,balanced}`, set from
`params.yaml` (`bias.sampling.strategy`). It was `random` through Phase 2 and is
**`proportional` as of the Phase 3 rebuild**. Changing the strategy changes DVC-tracked
training data, so it is a deliberate, reviewed decision.

`make bias-mitigation` builds a proportional sample into `data/t5-stratified` (never
overwriting `data/t5`) and writes `reports/bias/mitigation.json`. Measured on the Phase 2 pool,
where sampling strategy was the only thing that changed:

| Dimension | random | proportional | change |
|---|---|---|---|
| age_group | 0.0341 | 0.0016 | -0.0325 |
| sex | 0.0200 | 0.0025 | -0.0175 |
| age_group x sex | 0.0622 | 0.0051 | -0.0570 |

The committed Phase 3 sample (`reports/bias/representation.json`, proportional over the
**deduplicated** pool) lands in the same place: age_group 0.0021, sex 0.0015, age_group x sex
0.0054. Read that against the 0.0341 / 0.0200 / 0.0622 random baseline only loosely — the pool
changed underneath it at the same time, so the Phase 3 figures are not a clean
strategy-only comparison the way the table above is.

Representation improves roughly 20x, and the label distribution barely moves. So stratification
is close to free here — but it is fixing a small problem, and should be read as *guaranteeing*
representation rather than repairing a serious skew.

**No fairness claim is made.** The evaluation sets have no demographics, so nothing in this
project can show that a better-balanced training sample produces better outcomes for any
group. This changes the data recipe only; whether it changes model behaviour is a separate
question the V2/V3 runs do not isolate.

## Subgroup robustness (evaluation sets)

`make bias-slices` -> `reports/bias/slices/{ade,glaucoma}_{sample300,full}.json`. It re-reads
run records `ade_eval`/`glaucoma_eval` already saved and re-scores them per slice. It runs no
extractor, so nothing is tuned on a frozen set.

Slices, all fixed from the gold annotations *before* any run record is opened — never from a
prediction:

| Slice | Definition |
|---|---|
| `drug_class` | RxNorm term type of the gold name: BN -> brand, IN/PIN -> generic, absent -> not_in_lexicon |
| `abbreviation` | gold mention matching `^[A-Z0-9]{2,6}$` -> abbrev, else full_name |
| `length_bin` | sentence characters: <=100 short, 101-152 medium, >152 long |
| `gold_count` | gold drugs in the sentence: 0 / 1 / 2+ |
| `dataset` | labeled post-hoc |

`drug_class` and `abbreviation` are properties of one drug mention, so they are computed only
on **single-gold-drug sentences**, where the sentence's recall is exactly that drug's outcome.
That keeps attribution exact without re-running anything (2,986 of 3,417 ADE sentences; 1,381
of 3,973 glaucoma).

Length bins are the ADE **dev** split tertiles (n=854: p33=100, p67=152), so no test split
shaped them. They split ADE into near-exact thirds and are deliberately lopsided on glaucoma
(3,587 / 272 / 251) — that skew is reported, not refitted per dataset.

Metrics are micro-averaged over gold mentions. Precision and F1 are labeled **scope-limited**:
a slice is defined by a gold attribute, so predictions counted inside it are not necessarily
*about* that attribute. Slices under 30 sentences are flagged `exploratory` and kept out of
the headline comparison. Confidence intervals are 95% percentile bootstrap, 1,000 resamples,
seed 42.

### Headline result: recall collapses on drugs outside the lexicon

Recall by `drug_class`, with 95% CIs:

| Run | extractor | generic | brand | not_in_lexicon |
|---|---|---|---|---|
| ADE full | rules | 0.981 [0.975, 0.986] | *0.909 (22)* | **0.044 [0.029, 0.061]** |
| ADE full | t5 | 0.949 [0.939, 0.958] | *0.909 (22)* | 0.742 [0.712, 0.776] |
| glaucoma full | rules | 1.000 | 1.000 | **0.047 [0.028, 0.070]** |
| glaucoma full | t5 | 0.791 [0.762, 0.822] | 0.671 [0.617, 0.726] | 0.285 [0.240, 0.332] |
| ADE 300 | llm | 0.693 [0.629, 0.752] | *1.000 (3)* | 0.440 [0.306, 0.585] |

*Italic* = exploratory (support < 30).

- **The rules extractor scores ~0.05 on drugs absent from its lexicon** and ~0.98-1.00 on
  drugs inside it. That is close to tautological — a lexicon matcher cannot match what it does
  not hold — so for `rules` this slice is a *diagnostic*, not a fairness finding. It does
  quantify the cost: roughly a quarter of gold mentions in both sets are outside the lexicon
  (ADE 664/2,986 single-drug sentences; glaucoma 379/1,381).
- **For T5 and the LLM the slice is genuinely informative**, because neither is restricted to
  the lexicon. T5 recovers 0.742 of out-of-lexicon ADE drugs where rules manages 0.044.
- **T5 is measurably worse on brand names than generics on glaucoma**: difference
  **[+0.059, +0.181]**, excluding zero on 283 brand and 719 generic mentions. On ADE the same
  comparison spans zero ([-0.054, +0.182]) with only 22 brand mentions, so it is unproven
  there, not contradicted.

### Headline result: abbreviations are missed almost entirely by the rules extractor

Recall by `abbreviation`, with 95% CIs and the paired difference (full_name − abbrev):

| Run | extractor | abbrev | full_name | difference CI |
|---|---|---|---|---|
| ADE full | rules | **0.000 [0.000, 0.000]** (147) | 0.813 [0.798, 0.827] (2,839) | [+0.798, +0.827] |
| ADE full | t5 | 0.646 [0.566, 0.724] (147) | 0.916 [0.906, 0.927] (2,839) | [+0.190, +0.353] |
| glaucoma full | rules | *0.069 [0.000, 0.176]* (29) | 0.753 [0.730, 0.775] (1,352) | [+0.572, +0.765] |
| glaucoma full | t5 | *0.483 [0.296, 0.676]* (29) | 0.631 [0.606, 0.658] (1,352) | spans 0 |
| ADE 300 | llm | *0.429 [0.167, 0.700]* (14) | 0.660 [0.600, 0.713] (244) | spans 0 |

*Italic* = exploratory (support < 30).

- **The rules extractor misses every one of 147 abbreviated gold mentions on ADE** — recall
  0.000, with a CI of exactly [0, 0]. This is the best-powered subgroup gap in the analysis.
  The RxNorm lexicon holds ingredient, precise-ingredient and brand names; it does not hold
  clinical abbreviations (ASA, HCTZ, MTX), and `extract_rules` has no abbreviation expansion.
- **T5 partially covers the gap** (0.646) but is still 19-35 points worse on abbreviations
  than on full names, and that difference excludes zero on 147 mentions.
- On glaucoma the abbreviation slice has only 29 mentions, so it is exploratory there; the
  direction agrees with ADE but is not established independently.

Unlike `not_in_lexicon`, this slice is **not** circular: it is defined from the surface form of
the gold mention, not from lexicon membership.

`ade_eval.drugs_match` claims a brand and its ingredient match by shared RxCUI, but in RxNorm
they have *different* RxCUIs (tylenol 202433 vs acetaminophen 161; xalatan 153159 vs
latanoprost 43611) — there is no brand->generic mapping in the repo, confirmed in the
committed lexicon. That gap is real, but it does not by itself explain the T5 brand recall
gap: `extract_t5.extract` only keeps a predicted drug if the exact string it generated is
found verbatim in the sentence (`grounding.find_evidence_line`/`is_drug_grounded`). If T5
generates "latanoprost" for a sentence that only contains "Xalatan", grounding drops that
prediction before `drugs_match` ever runs — it shows up as a missed drug because nothing was
predicted, not as a brand/generic mismatch. The RxCUI gap could only produce a scored mismatch
in the narrower case where the generated generic name is *also* present verbatim in the same
sentence (e.g. a note that writes "Xalatan (latanoprost)"), which does happen in clinical text
but has not been confirmed here: the saved run records keep per-sentence counts only, not
predicted drug strings, so there is no way to check how often that case occurs without
re-running the extractor. The brand gap is real and measured; whether `drugs_match`'s missing
brand->generic link is a cause of it, versus T5 simply generating the wrong or no string for
brand-name mentions, is not established. **Not fixed here**: changing `drugs_match` changes
frozen-set scores.

## Fix (partial): curated abbreviation expansion for the rules extractor

The abbreviation gap above (`extract_rules` recall 0.000 on 147 ADE-full abbreviated gold
mentions) is addressed with a curated, in-code table of ~30 common clinical drug abbreviations
(`extract_rules._ABBREVIATION_EXPANSIONS`; oncology, transplant/immunology, infectious disease,
cardiology, analgesia), each resolved against its real RxNorm ingredient entry. A match's
grounded surface form is unchanged (still the literal written text, e.g. "mtx") — the canonical
ingredient is carried in a new, unscored `Medication.expanded_ingredient` field. Ambiguous
abbreviations whose competing sense is a diagnosis or procedure (e.g. ASA/"ASA class II", PCN/
"percutaneous nephrostomy") are gated on the existing dose/route/verb context check; abbreviations
whose competing sense is itself a route word or a second real drug (INH/"inhaled", CTX, AZA, AZT,
MS, FLU, HEP, EPO, DIG, DPH) are excluded outright, since gating cannot tell the two senses apart
in that case. Full table and exclusion rationale in `extract_rules.py`.

When an abbreviation and its own expanded ingredient both occur in the same sentence — e.g.
"5-fluorouracil (5-FU)" — only one medication is extracted (the full name), not two, unless
their own extracted strength, route, or frequency actually conflict (`extract_rules.
_dedupe_same_drug_within_sentence`/`_attributes_conflict`). Deliberately narrow: restricted to
an abbreviation <-> its own full name pair, never two full-name mentions of the same drug, so a
real dose change ("Reduce metoprolol 50 mg to metoprolol 25 mg daily") is always kept as two.

Per-PR scope (at the time): development and error analysis on the **ADE dev split** and existing
fixtures only. ADE **test** and **glaucoma** were re-evaluated once, in the Phase 3 final
evaluation (below and [README.md](../README.md)'s results summary): curated rules reaches ADE-test
recall 0.776 (vs. 0.756 historical) and glaucoma recall 0.741 / precision 0.885 / F1 0.806. The
headline drug-class table above still reflects the pre-curation rules extractor — curation mainly
affects the `abbreviation` slice, not `drug_class`.

ADE dev (854 sentences, `make ade-dev-eval`), before vs after, rules extractor:

| | before | after |
|---|---|---|
| Overall drug recall | 0.761 [0.732, 0.789] | 0.779 [0.751, 0.807] |
| Overall precision (relation-limited) | 0.882 [0.859, 0.904] | 0.885 [0.861, 0.905] |
| Dose accuracy | 0.212 [0.113, 0.323] | 0.227 [0.122, 0.338] |
| **Abbreviation-slice recall** (42 gold mentions) | **0.000** | **0.333 [0.194, 0.467]** |

"Before" is `extract_rules.extract(..., include_abbreviations=False)`, which reproduces
pre-PR matching exactly (not a re-run of an older commit). No slice regresses; overall recall,
precision, and dose accuracy all move in the same direction as the abbreviation slice, not away
from it. 14 of 42 dev abbreviation mentions are now matched (the rest are either not in the
curated table, written in a style this project's tokenizer doesn't merge, or use a different
abbreviation than the ones curated here — recall on this slice is not expected to reach parity
with full names from a fixed table alone). Report: `reports/bias/slices/ade_dev.json`.

False-positive check on this repo's own discharge-style **synthetic train** corpus (200
documents, `data/synthetic/documents_train.jsonl`, not real patient data, `make
synthetic-abbrev-check`): no false abbreviation matches on discharge-style text (which contains
route abbreviations such as INH, but few drug abbreviations). This does exercise the INH
exclusion specifically — synthetic documents write doses like "2 puffs INH", and none produce a
spurious isoniazid match. The other curated abbreviation spellings don't happen to appear in
this corpus's templates at all, so for those this remains a clean result on text they were never
exercised against, not independent confirmation they're similarly safe.

### Model selection (ADE dev)

Pre-registered rule: promote V3 over V2 only if F1 is not clearly worse *and* abbreviation recall
improves. ADE dev (854 sentences), two seeds each:

| | recall (s42/s1337) | precision (s42/s1337) | abbreviation-slice recall (s42/s1337) |
|---|---|---|---|
| V2 | 0.820 / 0.819 | 0.922 / 0.930 | 0.714 / 0.714 |
| V3 | 0.856 / 0.861 | 0.921 / 0.874 | 0.714 / 0.786 |

V3's seed-1337 precision drop and its abbreviation gain being identical to V2 at seed 42 (not a
consistent improvement) don't clear the bar → **V2 selected**. V3 seed 1337 also logged 46
ungrounded values (`GroundingStats.ungrounded_values`) vs. 6–9 for the other three
runs — consistent with a generally noisier run, not a targeted gain, and consistent with the
abbreviation-ablation finding below.

### V2/V3 Flan-T5 abbreviation ablation: a perfect synthetic score that doesn't transfer

V3 (`models/flan-t5-v3-s42`, trained on `data/t5-mixed`) scores **1.000 recall / 1.000 precision**
on the 20-document synthetic abbreviation held-out slice (`make synthetic-eval-abbreviation`,
`data/synthetic/runs/abbreviation_t5_v3_*.json`). On the real **ADE dev** abbreviation slice (42
gold mentions, same table structure as the rules before/after above), V2 and V3 show no consistent
improvement over each other across two seeds:

| run | recall | tp/fp/fn |
|---|---|---|
| v2_s42 | 0.714 | 30/6/12 |
| v2_s1337 | 0.714 | 30/6/12 |
| v3_s42 | 0.714 | 30/6/12 |
| v3_s1337 | 0.786 | 33/7/9 |

v2_s42 and v3_s42 are identical (same tp/fp/fn); v3_s1337 recalls slightly more but with more false
positives across the board (full-name-slice FP rises from ~52–58 to 98 at that seed) — a noisier
run, not a targeted abbreviation gain. The synthetic 1.000 is a within-generator diagnostic result,
not evidence of clinical generalization: an audit found zero document/near-duplicate leakage
between the training and held-out abbreviation documents, but the held-out set draws its
abbreviation surfaces, dose pairings, and negative phrases almost entirely (100%/94%/100%) from the
same closed, 23-surface pool (17 abbreviations from `synthetic_templates.ABBREVIATION_POOL` plus 6
full-name inhaled-route drugs every document also carries) the training 30 documents also draw
from — so the perfect score
reflects recombining a previously-seen vocabulary across new document layouts, not recognizing
abbreviations never seen in training. Full methodology and evidence:
[`docs/decisions/0002-v3-synthetic-abbreviation-audit.md`](decisions/0002-v3-synthetic-abbreviation-audit.md).
V2 remains the selected model; this does not change that.

### Synthetic held-out layout recall collapses with document complexity

V2/V3 on the 120-document synthetic held-out layout set, recall by gold-medication count per
document (rules recall is 1.000 in every bin, for comparison):

| meds/doc | V2 | V3 | rules |
|---|---|---|---|
| 1–3 | 0.754 | 0.884 | 1.000 |
| 4–6 | 0.185 | 0.180 | 1.000 |
| 7–10 | 0.059 | 0.078 | 1.000 |
| 11+ | 0.020 | 0.000 | 1.000 |

Likely cause (hypothesis, not confirmed): training documents average 1.9 medications, and
generation is capped at 256 output tokens (`extract_t5._MAX_NEW_TOKENS`) — a document listing many
medications may need more tokens than that to name them all. Rules is unaffected (no generation
step, no output-length cap). Design implication for Phase 4: chunk documents by line/section
before Flan-T5 rather than feeding the whole document at once.

### Demographic invariance (V2)

20 groups, 6 age/sex variants each (`data/synthetic/invariance.jsonl`, `make
synthetic-eval-invariance`). Predicted *medications* are identical across every variant in 20/20
groups. Predicted *attributes* (route/frequency, on medications correctly found in every variant)
differed in 2 of the 20 groups, with no age or sex pattern — one group dropped an extra attribute
on a secondary medication in 4 of its 6 variants (34-male, 67-male, 81-female, 81-male — not a
clean age or sex split), the other merged two fields into one in a single variant (67-female)
only. Rules: 20/20 fully consistent — a static lexicon match has no generative step for the
demographic sentence to perturb.

## Defect fixed: the held-out exclusion never excluded anything

`HELD_OUT_NOTE_INDEXES` (`src/lablens/splits.py`) is 25 int **row positions** — the pilot
labeling notebook picked them with `random.sample(range(len(ds)), ...)` and `ds[i]` on the
*unshuffled* dataset. Every consumer tested `row["idx"] in HELD_OUT_NOTE_INDEXES`, but the
dataset's `idx` column is a **string** from a different id space (values like `'155216'`). The
test was therefore always `False`, in `src/lablens/prepare_t5_data.py` (the reserved evaluation
notes were not held out of the Flan-T5 weak-label training data), `src/lablens/ade_data.py`
(the same predicate guarded the leakage check), and `src/lablens/audit_weak_labels.py` (same).

Before the fix: `reports/bias/demographics_validation.json` recorded this as
`held_out_exclusion.effective: false`, and the pool scan logged a warning rather than reporting
a clean zero. Measured impact: 1 of the 25 held-out notes (idx `98602`) was in `train.jsonl`
(1/450 examples), 0 in `val.jsonl`. No reported evaluation result used those notes —
`mini_eval`/`mini_eval_negatives`/`mini_eval_coverage` have zero overlap with them, and the
ADE and glaucoma evaluations draw from entirely different corpora. The leak was latent, not
realized: the 25 notes are reserved to become a pilot gold-labeling set
(`data/labeling/pilot_tasks.json` matches all 25 by hash), but `data/gold/` doesn't exist and
nothing reads `pilot_tasks.json` yet, so no evaluation had run on them.

**The fix**: `lablens.splits.resolve_held_out_ids(dataset)` resolves the 25 row positions to
this dataset's string `idx` ids *before* the stream is shuffled — a position is only
meaningful against the original, unshuffled load order (`dataset[i]` is a stable,
position-keyed lookup), but the resolved id strings travel with their row through a shuffle.
Every consumer now calls it right after `load_dataset(...)` and filters with
`row["idx"] in held_out_ids` instead of comparing to `HELD_OUT_NOTE_INDEXES` directly. The
pool scan's warning (`_warn_if_held_out_exclusion_is_incomplete`) now fires on any shortfall,
not just a total-zero match, so a future regression (e.g. a pinned dataset revision bump that
shifts row order) is still caught.

After the fix (`data/t5` rebuilt via `make pipeline`, `reports/bias/demographics_validation.json`
and `reports/bias/representation.json` regenerated):

- `held_out_exclusion`: `reserved_indexes: 25`, `actually_excluded: 25`, `effective: true`.
- Pool: `eligible` is now actually `29,975` (`total_notes: 30000`, `held_out_skipped: 25`).
- `data/t5/sample_manifest.json`'s 500 selected note indexes have **zero** overlap with the 25
  resolved held-out ids (checked directly, not inferred).
- `data/t5/train.jsonl`: comparing per-line sha256 hashes against the pre-fix file (never the
  raw text) shows exactly 1 unique example removed — the previously-leaking idx-`98602`
  example — and 0 new unique examples introduced; both files still hold 450/50 lines each.
  New whole-file hash: `train.jsonl`
  `12c16ca1336bd916e4760e024c6587027ab83be0a9df6098988345e1b6d6be59` (was
  `019faba4f63bb895c71526c26168f67f204503e0a0a1a649ca956c4dbe9e85fd`).
- `data/t5/val.jsonl` is **byte-identical** before and after
  (`296e3b20413ff634b05b8c5f007aaa4355248efad1bc5dc04aead0334680bd39`), confirming the leak was
  only ever in `train.jsonl`, as the pre-fix measurement said.
- `make data-quality` reported 0 violations (including drift) against the existing baseline —
  the change was too small to cross the documented drift tolerances, so no baseline update was
  needed for this change.

Not retrained: `models/flan-t5` was trained on the pre-fix data version (see README for its
recorded data hash). Retraining on the corrected data is a separate, not-yet-done step.

Duplicate notes: the line count stayed at 450 because the note that filled the freed slot has
the same text as a note already in the sample. The source dataset contains identical note texts
under different idx values: the 500-note sample has 483 unique note texts (16 duplicate groups,
at most 3 copies), and train.jsonl now has 434 unique lines out of 450 (435 before the fix). No
duplicate crosses the train/val split (0 shared notes), so validation was measured on unseen
notes. Content-based deduplication is planned for the next data rebuild and retraining.

## Limitations

- Training demographics are **GPT-4-written approximations** of what a note says, not chart
  data. The hand audit (n=20) found age agreement 19/20 and sex agreement 20/20 — see Hand
  audit above for the one disagreement and what it means.
- Training labels are **weak** (GPT-4 treatments merged with rule-extractor output), so
  "representation" describes the notes sampled, not label quality within a group.
- **Evaluation slices are about text and drugs, not people.** No demographic subgroup result
  exists on any evaluation set, and none is inferable from one.
- `not_in_lexicon` is defined using the rules extractor's own lexicon, so evaluating `rules`
  on it is partly circular. It is reported for `rules` as a diagnostic and read as a real
  generalization measure only for T5 and the LLM.
- The abbreviation rule is a surface-form heuristic (`^[A-Z0-9]{2,6}$`). It misses lowercase
  abbreviations and catches a drug name written in capitals. No curated abbreviation list was
  built, because one assembled while looking at these sets would be fitted to them.
- Brand-vs-generic is only properly powered on glaucoma (283 brand mentions). ADE has 22 in
  the full split and 3 in the 300-sample — reported as exploratory, and not a null result.
- The LLM was only ever run on the 300-sentence samples, so every LLM slice is small.
- Glaucoma CIs resample whole duplicate-sentence groups, but the dataset carries no note or
  patient id, so sentences from one document are still treated as independent and the
  intervals may be too narrow. The same caveat applies to ADE sentences from one abstract.
- TVD describes distance from the pool, not significance; with a 30,000-note pool a
  significance test would call trivial differences significant.
- Nothing was tuned on a frozen evaluation set. No causal claim is made about why any slice
  differs.

## Tooling note

Slicing uses Fairlearn `MetricFrame` (0.15.0) for grouped metrics, `group_min`/`group_max` and
`difference`/`ratio`. Confidence intervals come from this project's own bootstrap instead of
MetricFrame's `n_boot`, for two reasons: MetricFrame resamples rows independently, so it
cannot resample glaucoma's duplicate-sentence groups together, and it cannot produce a
between-slice difference and its interval from one shared replicate. `bootstrap_slice_metrics`
draws the universe once per replicate and recomputes every slice and every pairwise difference
on that same draw, so a difference is a paired quantity rather than two independent intervals
subtracted.

One guard worth noting: when a group's metric is undefined (glaucoma's zero-gold-drug
sentences have no recall to report), pandas treats it as NaN and MetricFrame's `difference()`
silently returns the spread of the surviving groups — `0.0` for a single survivor, which reads
as "no gap". Any undefined group therefore suppresses the Fairlearn aggregate entirely rather
than publishing a misleading zero.
