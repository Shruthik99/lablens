# Data card

Datasets actually used in the pipeline and evaluations. Numbers are read from
`reports/data_report.json`, `reports/glaucoma_quality_report.json`, `reports/validation_report.json`,
and `params.yaml`, not estimated. See [DATA_LICENSES.md](../DATA_LICENSES.md) for the full license
table and [docs/bias.md](bias.md) for the demographic and subgroup analysis built on top of these
datasets.

## Augmented Clinical Notes

- **Purpose**: source of discharge-style clinical notes. Weak-label training data for the Flan-T5
  extractor (via `prepare_t5_data`) and the note pool for bias/representation analysis.
- **Source**: `AGBonnet/augmented-clinical-notes` on Hugging Face.
- **License**: MIT.
- **Pinned revision**: `c1cb55e3fb2a08bef749c0de59500ef97ca582b6` (`params.yaml` → `hf_revisions.augmented_clinical_notes`).
- **Size**: 30,000 case-report notes; **24,348 unique** after content deduplication (5,652
  duplicates dropped, 18.8%), and **24,331 eligible** after also excluding the 25 reserved
  held-out notes. Deduplication groups notes by the SHA-256 of their casefolded,
  whitespace-collapsed text — punctuation is deliberately preserved, since "2.5 mg" and
  "25 mg" differ by a period alone (`lablens.note_dedup`, see [docs/bias.md](bias.md)).
- **Format**: each row has a truncated `note` (~300 words) and a complete `full_note` (315–1,117
  words, median 459), plus a GPT-4-written `summary` JSON (treatments, age, sex).
- **Fields used**: `full_note` text, GPT-4 summary's `treatments`/`age`/`sex` fields (for weak
  labels and demographic slicing only, never joined to evaluation results).
- **Splits**: `prepare_t5_data --n 500 --seed 42` draws the training sample, **proportionally
  stratified by age group and sex** (`params.yaml` → `bias.sampling.strategy`) from the
  deduplicated pool; 25 notes are reserved held-out and excluded by position-resolved id (see
  "Known issues"). 450 train / 50 val. `lablens.t5_mix` then builds `data/t5-mixed` for the V3
  ablation by adding 113 synthetic examples (one per four real).
- **Preprocessing**: summaries parsed with `strict=False`; age parsed from digits or spelled-out
  cardinals (0–120) with sub-year/newborn terms mapped to 0; sex and age fall back to an explicit
  `unknown` category, never imputed.
- **Privacy**: de-identified, published research dataset; used locally for evaluation and training
  only, never sent to external services, never committed as raw text.
- **Known issues**:
  - Summaries are generated from the truncated `note`, not `full_note` — 64/66 sample treatment
    names appeared in the first ~300 words in manual inspection, so weak labels undercount drugs
    mentioned later in the note.
  - Age: 416 missing (1.4%), 44 present but unparseable (0.1%). Sex: 596 missing (2.0%), 74 present
    but unrecognized (0.2%) (`reports/bias/demographics_validation.json`).
  - Demographics come from GPT-4-written summaries, not charts — a proxy for true demographics,
    not a verified clinical record.
  - A held-out-exclusion defect (reserved notes addressed by string index instead of integer
    position) went undetected until 2026-12-06; fixed via position-resolved ids.

## RxNorm (NLM RxNav API)

- **Purpose**: medication-name lexicon the rules-based extractor matches against.
- **Source**: NLM RxNav REST API (`https://rxnav.nlm.nih.gov/REST`), term types IN
  (ingredient), PIN (precise ingredient), BN (brand name).
- **License**: free NLM API; credit NLM, no implied endorsement, state the RxNorm version used.
- **Pinned revision**: RxNorm version `02-Nov-2026`, recorded per-row in
  `src/lablens/resources/rxnorm_lexicon.tsv`.
- **Size**: 23,522 lexicon entries (`rxnorm_lexicon.tsv`, one header row + 23,522 data rows).
- **Format**: TSV with columns `name, rxcui, tty, ambiguous, source, rxnorm_version`.
- **Fields used**: `name` for matching, `rxcui`/`tty` for provenance, `ambiguous` to gate
  common-English-word names (`iron`, `oxygen`, `sodium`) behind a dose/route/verb context check.
- **Splits**: none — a static lexicon, rebuilt with `make build-lexicon` and committed.
- **Preprocessing**: merged with a hand-written lexicon and an ambiguity list (both committed
  inputs, never overwritten by a rebuild).
- **Privacy**: only drug names/terms are sent to RxNav; no document text ever leaves the machine.
- **Known issues**: the rules extractor has no brand-name → generic-name mapping, so a brand-only
  mention (e.g. a trade name not also listed as an ingredient) can miss where a generic-name
  mention would hit (see [docs/bias.md](bias.md) bias-slicing findings).

## ADE Corpus v2

- **Purpose**: external, real-text evaluation set for drug-mention and dosage extraction.
- **Source**: `ade-benchmark-corpus/ade_corpus_v2` on Hugging Face, `Ade_corpus_v2_drug_ade_relation`
  and `Ade_corpus_v2_drug_dosage_relation` configs, grouped into one record per unique sentence.
- **License**: not stated on the dataset page. Local evaluation only; never redistributed.
- **Pinned revision**: `4ba01c71687dd7c996597042449448ea312126cf` (`params.yaml` →
  `hf_revisions.ade_corpus_v2`).
- **Size**: dev 854 sentences, test 3,417 sentences (`reports/data_report.json` → `ade_split`).
- **Format**: one record per unique sentence, with drug/dosage spans and character offsets.
- **Fields used**: sentence text, drug mention spans, dosage relation spans.
- **Splits**: deterministic dev/test split (`dev_frac: 0.2`, `seed: 42`), checked for leakage
  against the Flan-T5 training sample before splitting.
- **Preprocessing**: drug-ADE and drug-dosage relation rows for the same sentence are merged into
  one record; sentence boundaries use the same punctuation+whitespace rule as the rules extractor.
- **Privacy**: public research dataset; used locally for evaluation only, never committed as raw
  text, never sent to external services.
- **Known issues**: **relation-limited labels** — ADE Corpus v2 is built from relation-extraction
  configs (drug-ADE, drug-dosage), so a sentence's labeled drugs are the ones that participate in
  one of those two relations, not an exhaustive list of every drug mention in the sentence. A
  precision/recall score against this set measures relation-scoped accuracy, not full-sentence NER
  accuracy.

## Glaucoma_Med_Dataset

- **Purpose**: frozen, test-only external evaluation set for medication-annotation extraction on a
  different clinical subdomain (glaucoma treatment notes).
- **Source**: `jche253/Glaucoma_Med_Dataset` on Hugging Face. Chen et al., *Transl Vis Sci Technol*
  2022;11(11):20.
- **License**: BSD 3-Clause.
- **Pinned revision**: `15e67ea86ed0678425ec0948032f3fe9f77f30db`; ingestion additionally verifies
  the annotations file by SHA-1 (`expected_annotations_blob_sha1` ==
  `actual_annotations_blob_sha1`, both `b25b418be604145bdb6833fece0c9eb28f0eee08`) before use.
- **Size**: 5,511 valid sentence records ingested (9 rejected as unparseable JSON, out of 5,520
  non-blank lines); 4,110 after collapsing exact-duplicate groups.
- **Format**: one JSON record per sentence, with label spans over 9 raw label types (`DRUG`,
  `DOSAGE`, `FREQUENCY`, `ROUTE`, `STRENGTH`, `DURATION`, `ADHERENCE`, `DRUG STOP`, `DRUG USE`).
- **Fields used**: sentence text; 5 of the 9 label types are mapped to Lab Lens's schema (`drug`,
  `dosage`, `frequency`, `route`, `duration`) — `ADHERENCE`, `DRUG STOP`, and `DRUG USE` are kept in
  the report but marked `unused` and not evaluated against.
- **Splits**: none — frozen, test-only external set. No note identifier field exists in
  `Combined_annotations.jsonl`, so sentences cannot be reliably grouped or split by source note;
  best-effort substring matching against `Deidentified_Notes/*.txt` covers 3,620 of 4,828 eligible
  sentences (74.98%) as a coverage estimate only, never used to assign or split records.
- **Preprocessing**: 1,267 of 5,511 records needed asterisk-ID repair during parsing; label entries
  dropped for out-of-bounds spans (2) or corrupted label names (67); 310 exact-duplicate groups
  collapsed (1,401 records) and 23 conflicting-duplicate groups kept as separate variants (137
  records) rather than silently merged.
- **Privacy**: public, de-identified research dataset; used locally for evaluation only. No
  sentence or note text appears in `reports/glaucoma_quality_report.json` — counts, label names,
  and hashes only.
- **Known issues**:
  - Duplicate sentences (310 exact groups, plus 23 conflicting-label groups) are a property of the
    source dataset, not a Lab Lens defect.
  - No reliable note identifier exists; any note-level grouping is a coverage estimate, not ground
    truth.
  - Flan-T5 underperforms rules/LLM extraction on this out-of-domain subdomain (see
    [docs/bias.md](bias.md) and the README results summary) — a hand audit of 50 unmatched Flan-T5
    predictions found 0 were real drugs, i.e. the gap is a true recall failure, not a
    scoring artifact.

## Synthetic Discharge Documents

- **Purpose**: fills gaps no other dataset here covers -- discharge-style document
  layout (numbered medication lists, CONTINUE/STOP sections, tables, SOAP notes),
  notation breadth the rules extractor cannot parse (percent strengths,
  ophthalmic/otic routes, drop/puff dosages, tapers), negatives (allergies,
  discussed-but-not-prescribed drugs), abbreviated drug names, and exact character-offset
  gold labels. Never a replacement for real data and never used in the frozen ADE/glaucoma
  evaluations. **Training use changed on 2026-12-07**: synthetic documents may be used to
  train, but only in the V3 ablation (`data/t5-mixed`, built by `lablens.t5_mix` from
  `documents_train.jsonl` and `documents_abbrev.jsonl`). This replaces the earlier blanket
  "no extractor is retrained on it" rule. The constraint that replaced it is narrower but
  strict: a model trained on this generator's output is still *scored* on the synthetic
  sets, but those scores are **reported only and never used to select a model**, because
  the training and evaluation text come from the same generator.
- **Source**: generated in-repo, template-based and seeded (no LLM), by
  `src/lablens/synthetic_data.py` from the drug pool and notation vocabulary in
  `src/lablens/synthetic_templates.py`. Drug names are chosen from general knowledge of
  commonly prescribed US medications, never from the ADE or glaucoma evaluation sets
  (`make synthetic-pool-overlap` reports, but never enforces, how much the pool
  overlaps those sets); notation (abbreviations, routes, strengths, tapers) is authored
  from general prescribing convention, not derived from `extract_rules.py`'s regexes.
- **License**: not applicable -- generated content, no upstream source.
- **Pinned revision**: not an upstream revision; reproducibility comes from the
  committed generator code plus `params.yaml` → `synthetic.seed` (`42`),
  `synthetic.n_train_documents`/`n_test_documents`/`invariance.*`, and
  `synthetic.list_family_medication_count` (`min`/`max`). `manifest.json` records a
  `pool_sha256` of the drug pool and category profiles that produced a run.
- **Size**: 200 train documents, 120 test documents, 120 invariance-set documents (20
  base documents x 3 ages x 2 sexes), and 50 abbreviation-corpus documents at the committed
  defaults
  (`reports/data_report.json` → `synthetic`). Document length ranges 73-750 characters
  and 2-19 medications overall, by design: "list-style" families
  (`discharge_numbered_list`, `continue_stop_sections`'s CONTINUE section,
  `discharge_table`, `allergy_and_home_meds`'s home-meds section) draw their count
  from `synthetic.list_family_medication_count` (committed range 2-15, matching real
  discharge medication lists, which commonly run 10-20 items), while
  narrative/SOAP-style families (`narrative_plan`, `soap_plan`, `ophthalmic_regimen`,
  `steroid_taper`) stay at their own small, fixed sizes (3-5 medications) regardless
  of that range, since a narrative or SOAP Plan paragraph names a handful of
  medications by design. Strength, dosage form, and unit count are authored together
  per drug (`synthetic_templates.Dose`), never combined independently, so a document
  never states an impossible regimen (e.g. a drug in the wrong form, or a total dose
  above its usual single-dose range); drugs that would read as a redundant
  prescription together (two antibiotics, two antipsychotics, ...) share a
  `drug_class` and never both appear in one document. A document never repeats the
  same drug (brand and generic forms of one ingredient count as the same drug, as
  does the same generic under a different route) except a taper's own steps, which
  deliberately repeat one drug across a schedule.
- **Format**: one JSON document per line (`data/synthetic/documents_train.jsonl`,
  `documents_test.jsonl`, `invariance.jsonl`, `documents_abbrev.jsonl`), each with `text`,
  a `medications` list
  (the `Medication` schema plus exact per-mention `start`/`end` offsets, a per-field
  `spans` map, and `line_span`), and a `non_prescriptions` list (`kind` ∈ `allergy`,
  `discussed_not_prescribed`, `family_history`, `lab_or_test`).
- **Fields used**: all of them -- this is the first Lab Lens dataset to populate
  `Medication.action`/`setting` (every other extractor leaves both `unknown`).
- **Abbreviation corpus** (`documents_abbrev.jsonl`, 50 documents, family
  `abbreviation_discharge_list`): abbreviated drug names, which no other Lab Lens corpus
  contains. Note the pre-existing `abbreviation` entry in `NOTATION_AXES` is a different
  thing — it covers *route and frequency* abbreviations (PO, BID, QHS, INH, SC). This
  corpus covers abbreviated **drug names** and sits **outside the layout train/test
  split**; its four axes are listed in `synthetic_templates.ABBREVIATION_AXES` and every
  document carries all four by construction:
  - an abbreviated prescription (`HCTZ 25 mg PO daily`), gold `drug` kept exactly as
    written, with the expansion in the non-scored `generic` field — the same convention
    brand names already use;
  - an ambiguous abbreviation in its non-drug sense (`ASA class II`, `history of MS`),
    labeled `non_prescriptions`;
  - a short all-caps token that is never a drug (`PT/OT`, `COPD`);
  - `INH` as the inhaled **route**, never as a drug — isoniazid is deliberately absent
    from the pool, so every INH here is a false-positive opportunity.
  17 surface forms, 10 of which are **not** in `extract_rules._ABBREVIATION_EXPANSIONS`,
  so the corpus is not solvable by the extractor's own table. Authored from general US
  clinical writing convention, never derived from that table and never from an ADE or
  glaucoma sentence.

  Five surfaces are ambiguous (`ASA`, `MS`, `FA`, `HCT`, `PHT`) and each appears **both**
  as a prescription and as a labeled non-drug negative — `Hct 32%`, `PHT on echo`,
  `ASA class II`, `history of MS`, `right FA access site`. Each also appears in documents
  where it is a non-drug term *only*, so "these letters are a drug somewhere in this
  document" is never a free correct answer. Two invariants in
  `tests/test_synthetic_data.py` enforce both halves.

  `DPH` and `LEV` are deliberately excluded. Their competing senses are other *drugs*
  (diphenhydramine/phenytoin; levetiracetam/levofloxacin/levothyroxine, all three in the
  pool), so the `generic` expansion would silently pick a side and no `non_prescriptions`
  entry can express the ambiguity. The rule: a surface qualifies only if its competing
  sense is absent, or expressible as a non-drug negative.
- **Splits**: by template family, over document **layout only** --
  `discharge_table`, `steroid_taper`, and `soap_plan` (`params.yaml` →
  `synthetic.held_out_families`) are rendered only into `documents_test.jsonl`, so it
  measures generalization to unseen layouts. Every notation axis (abbreviations,
  percent strengths, ophthalmic/otic routes, drop/puff dosages, PRN, tapers, stops,
  allergies) appears in both splits by construction -- a held-out-set score gap
  reflects unseen layout, not unseen notation.
- **Preprocessing**: none -- documents are generated directly in final form. Offsets
  are recorded as each document is constructed, never recovered by searching the
  finished text.
- **Privacy**: contains no real patient data of any kind -- every document is built
  entirely from the committed vocabulary in `synthetic_templates.py`. The generator
  never logs document text, only counts.
- **Known issues**:
  - **Regimens are plausible but not clinically reviewed.** Strengths, dosage
    forms/counts, frequencies, and daily-dose ceilings are authored from general
    prescribing knowledge and checked against each other by the tests described
    above (own-strength ceiling, own-frequency pairing, daily-max), but no
    pharmacist or clinician has reviewed the pool; treat it as internally
    consistent synthetic data, not verified prescribing guidance.
  - **Not representative of real discharge documents.** Template documents have no
    OCR noise, no within-document abbreviation inconsistency, and no transcription
    errors; scores on this set may over- or under-estimate real extractor
    performance, in either direction -- the layouts are cleaner than real paperwork,
    but the notation is deliberately harder than what the current extractors handle.
  - **Synthetic offsets are not the line-bound convention `extract_rules.py` uses.**
    `Medication.start`/`end` here is the drug mention's own span; the containing line
    is recovered via the separate `line_span` field, not `start`/`end` itself.
  - **Demographic invariance is defined over medication field tuples, not raw
    offsets** -- offsets necessarily shift with a variant's demographic sentence
    length, so "expected outputs identical" means the drug/strength/dosage/route/
    frequency/duration/action/setting tuple, never the character positions.
  - **Invariance ages are adult-only (34, 67, 81).** Paediatric dosing is
    weight-based, so an identical-output expectation into childhood would encode a
    clinical error, not a fairness property -- no paediatric age is included.
  - **Document-level drug matching can overcount abbreviation recall on
    `documents_abbrev.jsonl`.** Every document restates one abbreviated prescription under
    its full ingredient name (the co-occurrence case), so that drug appears twice: once
    abbreviated, once not. A document- or sentence-level drug-*set* metric — which is what
    `ade_eval.score_sentence` computes — can then credit an extractor that only caught the
    full name. Abbreviation recall on this corpus must therefore be attributed by line or
    span, not by "does this drug name appear anywhere in the document" — see
    `lablens.synthetic_eval.score_document`/`evaluate_documents`, and
    `tests/test_synthetic_data.py::test_document_level_drug_matching_overcounts_abbreviation_recall`,
    which pins the structural guarantee (the restatement is never on the same line as any
    gold medication) that makes that attribution possible.
    **Correction (2026-12-07):** an earlier version of this entry reported specific numbers
    (0.597 document-level vs 0.409 per-mention) for the rules extractor, measured with an
    ad hoc script that resolved an abbreviation's identity from the synthetic generator's
    own abbreviation→generic map rather than from `drugs_match`/`extract_rules.lookup` (the
    only resolution any real evaluation actually has access to). Recomputed correctly
    (`tests/test_synthetic_eval.py`), **the rules extractor shows no such gap on this
    corpus**: `drugs_match`'s gold-side identity resolution requires
    `extract_rules.lookup(gold_drug)` to succeed, which it does only for the 7 of 17 pool
    surfaces also curated in `extract_rules._ABBREVIATION_EXPANSIONS` — and rules catches
    every one of those directly on its own prescription line, so the restatement never has
    anything left to rescue. The artifact is real and the per-mention scorer is still
    necessary — it is a genuine risk for T5/LLM, which can plausibly recognize an
    ingredient's full name without recognizing its abbreviation, in a way a static lexicon
    lookup cannot — but it is a property of what the EXTRACTOR fails to resolve, not an
    automatic consequence of the corpus design, and the rules numbers above should not
    have been cited as a demonstrated instance of it. A constructed scenario (a stub that
    withholds exactly the recognizable-identity abbreviations) reproduces it reliably:
    0.373 document-level vs 0.275 per-mention, in
    `test_rules_extractor_abbreviation_corpus_per_mention_recall_is_lower_than_naive_document_level`.
  - **The abbreviation corpus is a probe, not a sample.** Every document carries every
    abbreviation axis by construction, so its length and medication-count distributions are
    narrow and deliberately unrepresentative. It is excluded from the synthetic
    data-quality frame for that reason (as `invariance.jsonl` already is), and a score on
    it describes the handful of phenomena it was built from, nothing wider.
  - **A perfect held-out abbreviation score here is not a generalization claim, by
    construction.** The pool's abbreviation surfaces, dose pairings, and negative phrases are
    a small closed set (23 distinct drug surfaces: 17 abbreviations from
    `synthetic_templates.ABBREVIATION_POOL` plus 6 full-name inhaled-route drugs every document
    also carries) shared by the training 30 and held-out 20 documents alike (confirmed:
    0 document/near-duplicate overlap between them, but 100%/94%/100% surface/dose/negative
    overlap) — so a high score reflects recombining known surfaces across new document
    layouts, not recognizing an abbreviation never seen in training. V3 scored 1.000/1.000
    on this slice with no corresponding, consistent improvement on real ADE-dev abbreviations
    across two seeds. See
    [`docs/decisions/0002-v3-synthetic-abbreviation-audit.md`](decisions/0002-v3-synthetic-abbreviation-audit.md)
    for the full audit and [`docs/bias.md`](bias.md) for the real-data comparison table.

## Reference corpus (Phase 4)

Built by `lablens.reference_corpus` into `data/reference/` (DVC stage `reference_corpus`), and
read by `lablens.retrieval` to supply the general, non-patient-specific half of a medication
explanation. It holds **no patient data and no document text** — it is a vocabulary of public
reference passages, keyed to the RxNorm lexicon's ingredient names.

- **MedQuAD** — condition passages (CC BY 4.0, cite Ben Abacha & Demner-Fushman 2019). Only
  rows carrying an answer are usable: the MedlinePlus-sourced half ships with answers removed
  for copyright, which is why coverage is condition-centric. Answers are segmented into
  passages; the text is otherwise unmodified.
- **MeSH (NLM)** — preferred-concept scope notes, matched by **exact** descriptor label. No
  prefix or fuzzy matching: prefix matching resolved "catheter" to "Catheter Ablation" during
  Phase 1 inspection, and a confidently wrong reference passage is worse than none.
- **RxClass (NLM RxNav API)** — EPC and PE classes only. Mechanism-of-action, indication and
  disease classes are excluded: they describe what a drug is used for, which is a clinical
  claim this project does not make.
- **MedlinePlus Connect** — "learn more" **links only**. `medlineplus_links.tsv` stores an
  RxCUI and a URL; the summary text Connect also returns is discarded and never stored.

### Scope: which ingredients the corpus covers

The corpus is **not** built for every name in the lexicon. Of 18,406 IN/PIN ingredients, most
are obscure chemistry that no discharge document names and that none of the three sources
describes; fetching for all of them costs tens of thousands of requests to find almost
nothing. An ingredient is included when at least one of these holds:

| Reason | Source | Why it matters |
|---|---|---|
| `brand` | an entry in `rxnorm_brand_to_generic.tsv` | a drug a reader's paperwork can name by brand |
| `abbreviation` | a target of `extract_rules._ABBREVIATION_EXPANSIONS` | the surface forms [bias.md](bias.md) measures the rules extractor missing entirely |
| `rxclass` | carries an EPC or PE class | has a pharmacologic class fact worth stating |

The selected set and the reason for each ingredient is written to
`reports/reference_corpus_ingredients.tsv` and **committed**, so the corpus's scope is
reviewable in a diff and reproducible, rather than implied by whatever the lexicon held on
build day. `python -m lablens.reference_corpus --dry-run` reports the count without
fetching.

**The trade, stated plainly:** an ingredient outside all three sets gets no passage, so its
explanation abstains and the reader sees the deterministic facts plus a MedlinePlus link.
Given MedQuAD is condition-centric and MeSH is matched on exact descriptors only, coverage
for those ingredients was expected to be near zero regardless — but this is a deliberate
narrowing, not an accident of the data, and `reference_corpus_report.json` records both the
selected count and the lexicon total so the ratio is never read without it.

Related: `src/lablens/resources/rxnorm_brand_to_generic.tsv` (`lablens.rxnorm_brands`), a
committed brand→generic map built from RxNav related concepts at the same pinned RxNorm
version, with one row per (brand, ingredient) pair so combination brands keep all their
ingredients. It is read for retrieval and display only and is deliberately not wired into
`ade_eval.drugs_match`, which would move frozen-set scores.

## Planned, not yet used

Listed in [DATA_LICENSES.md](../DATA_LICENSES.md) as checked (Phase 1 inspection) but not wired
into any pipeline stage or evaluation yet:

- **ClinOCR-Bench** — OCR test set (MIT).
- **Noisy Medical Document Images** (Kaggle, `devp1866`) — OCR test set (CC BY-SA 4.0).
- **FLORES+**, **IN22-Conv** (`ai4bharat`) — Hindi translation testing (gated terms / CC BY 4.0).
