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
- **Size**: 30,000 case-report notes; 29,975 eligible after excluding 25 reserved held-out notes.
- **Format**: each row has a truncated `note` (~300 words) and a complete `full_note` (315–1,117
  words, median 459), plus a GPT-4-written `summary` JSON (treatments, age, sex).
- **Fields used**: `full_note` text, GPT-4 summary's `treatments`/`age`/`sex` fields (for weak
  labels and demographic slicing only, never joined to evaluation results).
- **Splits**: `prepare_t5_data --n 500 --seed 42` draws the training sample; 25 notes are reserved
  held-out and excluded by position-resolved id (see "Known issues").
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
  discussed-but-not-prescribed drugs), and exact character-offset gold labels. Never a
  replacement for real data, never used in the frozen ADE/glaucoma evaluations, and no
  extractor is retrained on it (CLAUDE.md).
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
  base documents x 3 ages x 2 sexes) at the committed defaults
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
  `documents_test.jsonl`, `invariance.jsonl`), each with `text`, a `medications` list
  (the `Medication` schema plus exact per-mention `start`/`end` offsets, a per-field
  `spans` map, and `line_span`), and a `non_prescriptions` list (`kind` ∈ `allergy`,
  `discussed_not_prescribed`, `family_history`, `lab_or_test`).
- **Fields used**: all of them -- this is the first Lab Lens dataset to populate
  `Medication.action`/`setting` (every other extractor leaves both `unknown`).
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

## Planned, not yet used

Listed in [DATA_LICENSES.md](../DATA_LICENSES.md) as checked (Phase 1 inspection) but not wired
into any pipeline stage or evaluation yet:

- **MedQuAD** — condition explanations (CC BY 4.0, cite Ben Abacha & Demner-Fushman 2019).
- **MeSH (NLM)** — procedure/term explanations (free NLM API, credit NLM, state version).
- **RxClass (NLM RxNav API)** — drug class lookups (free NLM API).
- **MedlinePlus Connect** — "learn more" links only (drug monographs are copyrighted, never
  copied).
- **ClinOCR-Bench** — OCR test set (MIT).
- **Noisy Medical Document Images** (Kaggle, `devp1866`) — OCR test set (CC BY-SA 4.0).
- **FLORES+**, **IN22-Conv** (`ai4bharat`) — Hindi translation testing (gated terms / CC BY 4.0).
