# 2. V3's 1.000 synthetic-abbreviation score is within-generator diagnostic, not clinical generalization (2026-12-13, accepted)

**Context:** V3 (`models/flan-t5-v3-s42`) scored 1.000 recall / 1.000 precision on the 20-document
synthetic abbreviation held-out slice (`make synthetic-eval-abbreviation`), but V2 and V3 show no
consistent improvement over each other on the real ADE-dev abbreviation slice across both seeds.
The V2/V3 ablation is also confounded by design: V3's synthetic share adds 83 layout documents and
30 abbreviation documents together (`reports/t5_mix_report.json`), so a held-out-abbreviation score
alone cannot isolate what the abbreviation documents specifically contributed. Before Phase 3 is
frozen, this audits whether the 1.000 reflects genuine generalization to unseen abbreviations,
train/held-out leakage, or a narrower shortcut (recombining an already-seen, closed vocabulary) —
and records the distinction regardless of which it is.

**Decision:** V2 remains the selected model (pre-registered rule, unaffected by this audit). V3
remains an experimental checkpoint. The synthetic 1.000 is **not** evidence for or against
promoting V3, and must not be reported as evidence of clinical abbreviation-handling
generalization — it is a within-generator diagnostic result, for the reasons below.

## Evidence

### 1. No document/near-duplicate leakage (verified)
`data/synthetic/documents_abbrev.jsonl` has exactly 50 records, ids `synth-abbrev-0000`..`-0049`,
sequential and unique. `t5_mix.py`'s positional split (`--n-abbrev-train 30`, matching
`params.yaml`'s `t5_mix.n_abbreviation_train_documents` and `reports/t5_mix_report.json`'s
`abbreviation_corpus.trained_on: 30`) gives training `synth-abbrev-0000`..`-0029` and held-out
`synth-abbrev-0030`..`-0049`, confirmed directly from the file (not assumed from config).

| check | result |
|---|---|
| Exact document-text overlap (30 train vs. 20 held-out) | **0** |
| Near-duplicates (containment ≥ 0.8, `ade_shingle_check.find_shingle_near_duplicates`, the same tool/threshold used for the real-data pool) vs. the 30 abbreviation training docs | **0** |
| Near-duplicates (containment ≥ 0.8) vs. all 563 examples in `data/t5-mixed/train.jsonl` (`"input"` field — `doc_id` isn't carried into this file, so text-level checking is the only way to verify) | **0** |

No document, and no near-duplicate of a document, crossed the train/held-out boundary.

### 2. Real-data leakage into ADE: already checked, out of scope here (cited, not re-derived)
`src/lablens/ade_data.py`'s `find_leaked_sentences` (exact + near-dup, token-Jaccard≥0.7 prefilter
then `difflib.SequenceMatcher`≥0.9) compares ADE Corpus v2 against the real 500-note
`augmented_clinical_notes` training sample: `data/ade/leakage_report.json` is `[]` (0 leaked),
per `docs/data_card.md`. This check has nothing to do with `documents_abbrev.jsonl` — a different
corpus entirely — which is exactly why check #1 above was necessary as new work.

### 3. Shortcut learning: the held-out set recombines an already-seen, closed vocabulary
Contamination is ruled out, but the held-out set is not testing *novel* abbreviations:

| check | result |
|---|---|
| Distinct abbreviation surfaces (`medications[].drug`) | train = 23, held-out = 23 |
| Held-out surfaces already present in training | **23/23 (100%)** |
| Distinct (drug, strength) combinations | train = 37, held-out = 33 |
| Held-out combinations already present in training | **31/33 (94%)** |
| Distinct negative phrases (`non_prescriptions[].text`) | train = 38, held-out = 33 |
| Held-out negatives already present in training | **33/33 (100%)** |
| Verbatim medication-line overlap (e.g. `"1. ASA 81 mg p.o. daily"`) | 36 of 102 distinct held-out lines also appear verbatim in training |

The 23 distinct `medications[].drug` surfaces are **17 curated abbreviations**
(`synthetic_templates.ABBREVIATION_POOL` — DPH and LEV are deliberately excluded: both read as
more than one GENERIC_POOL drug depending on sense, e.g. LEV as levetiracetam, levofloxacin, or
levothyroxine, which this corpus has no way to disambiguate or label) **plus 6 full-name
inhaled-route drugs** (Albuterol, Budesonide, Fluticasone, Ipratropium, Salmeterol, Tiotropium —
`GENERIC_POOL`'s inhaled category, rendered unabbreviated; every abbreviation-corpus document is
forced to carry at least one INH-routed medication regardless of chance, per
`synthetic_templates.ROUTE_ONLY_ABBREVIATION`). Both the 30-document training slice and the 20-document
held-out slice are samples from that same small, closed set, rearranged into different documents
and templates. A perfect held-out score here demonstrates the model recombines previously-seen
surface→expansion mappings across new document layouts — a real and useful property, distinct from
generalizing to an abbreviation it has never seen a single example of.

### 4. V3's 1.000 is unconditionally clean (not a scoring artifact)
`data/synthetic/runs/abbreviation_t5_v3_301f10fefea5.json`'s 20 `per_sentence` entries each have
`recall_hits == recall_total == precision_hits == precision_total` (totals 79/79/79/79 across 20
documents) — zero misses, zero false positives, and no document with 0 gold mentions trivially
inflating the rate. `synthetic_eval.evaluate_documents`/`score_document` iterate every record
unconditionally regardless of whether the extractor returns an empty prediction list, so there is
no silent-drop path that could be hiding a miss.

### 5. No consistent improvement on real ADE-dev abbreviations
`reports/bias/slices/ade_dev.json`, abbreviation slice, 42 gold mentions:

| run | recall | tp/fp/fn |
|---|---|---|
| v2_s42 | 0.714 | 30/6/12 |
| v2_s1337 | 0.714 | 30/6/12 |
| v3_s42 | 0.714 | 30/6/12 |
| v3_s1337 | 0.786 | 33/7/9 |

v2_s42 and v3_s42 are **identical** (same tp/fp/fn) — V3 adds nothing over V2 at the pre-registered
seed. v3_s1337 recalls slightly more but with more false positives across the board (full-name
slice FP jumps from ~52–58 to 98 at that seed) — consistent with a generally noisier run, not a
targeted abbreviation improvement. Two seeds, no consistent direction.

### 6. Illustrative held-out documents (synthetic, non-patient — safe to show)
Three of the 20, spanning the gold-medication-count range:

```
synth-abbrev-0030 (3 gold meds):
  Discharge Medications:
  1. HCQ 200 mg by mouth daily
  2. PHT 100 mg p.o. TID
  3. Fluticasone 1 puff INH BID
  History: known PHT. known relapsing-remitting MS. CBC and BMP.
  Note: Phenytoin was held on admission and restarted at discharge.
  gold: [('HCQ','200 mg'), ('PHT','100 mg'), ('Fluticasone', None)]

synth-abbrev-0043 (5 gold meds):
  Discharge Medications:
  1. PHT 100 mg p.o. TID
  2. KCl 20 mEq by mouth daily
  3. APAP 650 mg by mouth PRN
  4. AMOX 250 mg PO BID
  5. Salmeterol 1 puff INH BID
  History: PHT on echo. FA pulse intact. HTN. h/o CAD.
  Note: Potassium Chloride was held on admission and restarted at discharge.
  gold: [('PHT','100 mg'), ('KCl','20 mEq'), ('APAP','650 mg'), ('AMOX','250 mg'), ('Salmeterol', None)]
```
Both `HCQ`/`PHT`/`KCl`/`APAP`/`AMOX` and their dose pairings appear in the training 30 as well
(§3) — consistent with recombination of known elements rather than novel-abbreviation recall.

## Distinguishing contamination, shortcut learning, and limited test diversity
These are three different failure modes a perfect held-out score can mask, and this audit found a
different answer for each:
- **Contamination** (the test set literally leaked into training): ruled out — §1, zero document
  or near-duplicate overlap at containment ≥ 0.8.
- **Shortcut learning** (the model exploits a narrower regularity than true generalization): likely
  present — §3, 100% surface coverage and 94% dose-combination overlap mean the held-out set tests
  recombination of a previously-seen vocabulary, not recognition of unseen abbreviations.
- **Limited test diversity** (even a clean, non-shortcut result wouldn't be a strong claim): also
  true structurally — 20 documents, one generator, one fixed pool of 23 drug surfaces (17
  abbreviations plus 6 full-name inhaled-route drugs). Even at
  zero overlap and zero shortcut exploitation, this is a small within-distribution test, not an
  independent benchmark.

## Known limits / future work (explicitly deferred, not built here)
- An abbreviation test set sourced independently of this generator (different vocabulary, authored
  separately from the training pool).
- A human-verified six-field gold set for medication extraction generally, to validate automated
  scoring against clinical judgment.

## References
- Kapoor, S. & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based
  science. *Patterns*.
- Lee, K. et al. (2022). Deduplicating Training Data Makes Language Models Better. *ACL*.
- Ribeiro, M. T. et al. (2020). Beyond Accuracy: Behavioral Testing of NLP Models with CheckList. *ACL*.
- Koontz, Oronoz & Perez (2023). Evaluating Data Augmentation for Medication Identification in
  Clinical Notes. *RANLP*, pp. 578–585. https://aclanthology.org/2023.ranlp-1.63/ (surnames only,
  as supplied — first initials not independently verified)
