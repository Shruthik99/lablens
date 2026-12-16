# Lab Lens

Research prototype with one goal: help patients and families understand their hospital discharge
documents.

**Working today.** Grounded medication extraction — drug, strength, dosage, route, frequency and
duration — with the exact source line and character span behind every value; a value that is not
literally in the document is never shown. Around it sit an evaluation harness (three extractors
scored on public datasets, with bias slicing and MLflow tracking) and a reproducible DVC/Airflow
data pipeline.

**Phase 4, built as libraries.** Document sectioning and a chunked rules-first extraction cascade
with medication status (start/stop/continue); plain-language explanations and a grouped discharge
summary, where patient facts are rendered deterministically from the extracted record and a local
model only rephrases a cited reference passage, behind a faithfulness gate. Not yet served: the
API still exposes extraction alone. Question answering and the RAG router remain designs. See
[docs/architecture.md](docs/architecture.md) for what is built and what is not.

**Future work.** Multilingual support — Hindi, Spanish, French, Telugu, Tamil, Malayalam and
Kannada — once the English version is complete. This version is English only.

## Scope
- Research prototype, not medical advice, not for clinical use. No regulatory claims are made.
- Explains what a document says; does not judge severity or give medical advice.
- Evaluated and demoed only on public, fictional or synthetic documents, or published,
  de-identified research datasets used locally for evaluation only. No identifiable or
  unauthorized patient data is ever used, committed, or sent to external services.
- Local-first: document processing and the language model run locally. NLM lookups (RxNorm,
  RxClass, MeSH) use the network but receive only drug names and terms, never document text.

## Setup
```
python -m venv .venv
.venv\Scripts\Activate.ps1
make setup   # pip install -e ".[dev,api]"
make lint
make test
```
Other extras (`notebooks`, `tracking`, `train`, `bias`, `pipeline`) are installed as needed, e.g.
`pip install -e ".[pipeline]"`; see `pyproject.toml` for what each pulls in. `requirements-pipeline.txt`
is a pinned, cross-platform reference lock of the `pipeline` extra (regenerate with the `uv`
command in its header). Docker: `make up`/`make down` runs the API (`Dockerfile`); `make
airflow-up`/`make airflow-down` runs the scheduled pipeline (`airflow/`, see below).

## Running the pipeline
`make pipeline` (`dvc repro`) runs the DVC-tracked stages locally: `ade_data`, `prepare_t5`,
`glaucoma_data`, `synthetic_data` → `mix_t5` → `validate` → `data_quality` → `data_report`.

`prepare_t5` builds the real training data (`data/t5`): the note pool is content-deduplicated
(`lablens.note_dedup`) and then sampled proportionally by age group and sex. `mix_t5` builds the
V3 ablation's training set (`data/t5-mixed`) by adding one synthetic example per four real ones;
`reports/t5_mix_report.json` records the counts, token totals and optimizer-step confound.

In Docker, a weekly Airflow 3 DAG (`lablens_data_pipeline`) runs the same stages, then `dvc push`.
Copy `airflow/.env.example` to `airflow/.env`, fill in an admin username/password and the two
generated secrets (commands included in the file), then `make airflow-up` and trigger the DAG from
the UI (`http://localhost:8080`) or `airflow dags trigger lablens_data_pipeline`. Every task posts
a Slack alert on failure (set `SLACK_WEBHOOK_URL` in `airflow/.env`; test with `make alert-test`).
See [docs/pipeline.md](docs/pipeline.md) for forcing a full recompute (`force` DAG param) and the
Gantt chart.

## Reproducibility
- Source datasets are pinned to specific Hugging Face/GitHub revisions (`params.yaml` →
  `hf_revisions`, `glaucoma.revision`), not "latest" — see [docs/data_card.md](docs/data_card.md).
- `params.yaml` holds every other reproducibility-relevant value (sample size/seed, split
  fractions, bias-slicing bins, data-quality thresholds and drift tolerances), each with a
  one-line rationale in the file itself.
- DVC tracks pipeline inputs/outputs and pushes/pulls to a local-filesystem remote, defaulting to
  a `dvc-storage` folder **next to** this repo checkout (`.dvc/config`'s `url = ../../dvc-storage`,
  relative to `.dvc/`). `make data-push` (`dvc push`) uses this remote. To use your own location:
  native, `dvc remote modify --local localremote url <your-path>` (writes to gitignored
  `.dvc/config.local`); Airflow, set `DVC_STORAGE_PATH` in `airflow/.env`.
- A forced full recompute of the pipeline was verified byte-identical on Linux (the Airflow
  container's platform) — see [docs/pipeline.md](docs/pipeline.md).
- V2/V3 were trained on Kaggle: `data/t5`, `data/synthetic`, and `data/t5-mixed` were rebuilt
  there and md5-checked against `dvc.lock` before training; each checkpoint's `run_info.json`
  records the training-data file hashes it actually used. Training requires a single GPU — on a
  dual-GPU notebook, `Seq2SeqTrainer` used both by default, doubling the effective batch size and
  roughly halving the optimizer steps versus the intended setting (`CUDA_VISIBLE_DEVICES=0`
  required — see [docs/kaggle_retrain.md](docs/kaggle_retrain.md)).

## Code structure
- `src/lablens/extract_rules.py`, `extract_llm.py`, `extract_t5.py`, `grounding.py`, `rxnorm.py` —
  the three extractors (rules, local LLM, fine-tuned Flan-T5) and the RxNorm lexicon they match
  against.
- `src/lablens/ade_data.py`, `glaucoma_data.py`, `prepare_t5_data.py`, `splits.py`,
  `note_dedup.py`, `t5_mix.py`, `schema.py`, `t5_format.py`, `validate_data.py`,
  `data_quality.py`, `data_report.py` — dataset ingestion, pool deduplication, splitting, the
  real+synthetic training mix, schema validation and the DVC pipeline's
  `validate`/`data_quality`/`data_report` stages.
- `src/lablens/train_t5.py` — Flan-T5 fine-tuning.
- `src/lablens/evaluate.py`, `ade_eval.py`, `ade_compare_runs.py`, `ade_dose_eval.py`,
  `ade_dose_false_positives.py`, `ade_false_positives.py`, `ade_shingle_check.py`,
  `glaucoma_eval.py`, `glaucoma_views.py`, `glaucoma_shingle_check.py`, `glaucoma_audit.py`,
  `compare_lexicons.py` — evaluation against the gold/ADE/glaucoma sets, with MLflow tracking.
- `src/lablens/bias_demographics.py`, `bias_eval.py`, `bias_representation.py`,
  `audit_weak_labels.py` — demographic metadata validation, subgroup-slice scoring and
  representation analysis (see [docs/bias.md](docs/bias.md)).
- `src/lablens/sectioning.py`, `extract_cascade.py`, `extract_cascade_eval.py` — document
  sectioning/chunking and the chunked rules-first extraction cascade, with its dev-only
  comparison driver.
- `src/lablens/reference_corpus.py`, `retrieval.py`, `rxnorm_brands.py`, `explanations.py`,
  `summary.py`, `faithfulness.py`, `explain_eval.py` — the trusted reference corpus (MedQuAD,
  MeSH, RxClass) and its BM25 index, the brand→generic map, per-medication explanations and the
  discharge summary, the faithfulness gate every generated sentence crosses, and the dev-only
  evaluation.
- `src/lablens/pipeline_gantt.py`, `alerts.py`, `api.py` — pipeline timing analysis, Slack failure
  alerts, and the FastAPI service.

## Results summary (Phase 3 final)
Numbers below are read from `reports/*.json`, `data/*/runs/*.json`, and `docs/bias.md`, not
estimated. Three Flan-T5 checkpoints appear: **V1** (historical — trained before the held-out
pool fix, kept as-is for comparison), **V2** (trained on the corrected real data, **selected**),
and **V3** (V2's data plus a small synthetic share, **experimental**, not selected). "Curated
rules" is the rules extractor with its curated clinical-abbreviation table (`docs/decisions/
0001-rxnorm-lexicon-ambiguity.md`); "historical rules" is the same extractor with that table
disabled, reproducing pre-curation behavior exactly.

**Selection** (ADE dev, 854 sentences, pre-registered rule — see "Model selection" in
[docs/bias.md](docs/bias.md)):

| | recall (seed 42 / 1337) | precision (seed 42 / 1337) | abbreviation-slice recall (42 / 1337) |
|---|---|---|---|
| V2 | 0.820 / 0.819 | 0.922 / 0.930 | 0.714 / 0.714 |
| V3 | 0.856 / 0.861 | 0.921 / 0.874 | 0.714 / 0.786 |

Rule: promote V3 only if F1 is not clearly worse *and* abbreviation recall improves. V3's
precision drop at seed 1337 and its inconsistent abbreviation gain (identical to V2 at seed 42)
don't clear that bar → **V2 selected**. V3 seed 1337 also logged 46 ungrounded values vs. 6–9 for
the other three runs — a noisier run, not a targeted improvement.

**ADE test** (3,417 sentences, frozen, report-only):

| | recall | precision |
|---|---|---|
| curated rules | 0.776 | 0.886 |
| V1 (historical) | 0.832 | 0.922 |
| V2 (selected) | 0.811 | 0.919 |
| V3 (experimental) | 0.843 | 0.912 |

F1: V2 vs. V1 −0.013 [−0.020, −0.006]; V3 vs. V2 +0.014 [+0.006, +0.022]. Every Flan-T5 checkpoint
beats curated rules by F1 +0.034 to +0.049. Curated rules vs. historical rules: recall 0.756 →
0.776 — the first time this is measured on test (the curation work was developed and checked on
the dev split only; this test-split gap is a post-hoc measurement, not something tuned on).

**ADE 300-sample** (fixed sample, includes the cached local-LLM run):

| | recall | precision |
|---|---|---|
| rules | 0.819 | 0.902 |
| V2 | 0.834 | 0.942 |
| V3 | 0.883 | 0.939 |
| LLM (Qwen, cached) | 0.639 | 0.937 |

**Glaucoma_Med_Dataset** (deduplicated view, 3,973 sentences, out-of-domain subdomain,
**post-hoc** — not part of model selection, which happened on ADE dev only):

| | recall | precision | F1 |
|---|---|---|---|
| curated rules | 0.741 | 0.885 | 0.806 |
| V1 (historical) | 0.594 | 0.401 | 0.479 |
| V2 (selected) | 0.608 | 0.398 | 0.481 |
| V3 (experimental) | 0.736 | 0.320 | 0.446 |

F1 V3 vs. V2: −0.035. V3's field-level accuracy here: route 23%, strength 87%. **Development-informed,
not an independent result**: V3's ophthalmic/route synthetic templates were written after
reviewing glaucoma failures.

**Synthetic held-out layouts** (120 documents, **reported — not used for selection**, see
[docs/bias.md](docs/bias.md)):

| | recall | precision |
|---|---|---|
| rules | 1.000 | 0.987 |
| V2 | 0.235 | 0.902 |
| V3 | 0.258 | 0.996 |

(Precision re-scored after a Phase 4 fix to `synthetic_eval.score_document`: matching is now by
span containment and precision counts raw predicted mentions rather than names deduplicated per
line, which moved V2/V3 precision up — recall and every number below are unchanged; see
[docs/architecture.md](docs/architecture.md) section 6.)

Rules' 1.000 is expected — it's the same lexicon these documents were generated against, not
evidence of a hard test. Recall collapses with document complexity for both T5 checkpoints: by
gold-medication count per document, V2/V3/rules recall is 0.754/0.884/1.000 (1–3 meds),
0.185/0.180/1.000 (4–6), 0.059/0.078/1.000 (7–10), 0.020/0.000/1.000 (11+). Likely cause
(hypothesis): training documents average 1.9 medications, and generation is capped at 256 output
tokens (`extract_t5._MAX_NEW_TOKENS`) — a document listing many medications may need more tokens
than that. Design implication for Phase 4: chunk documents by line/section before Flan-T5 rather
than feeding the whole document at once.

**Synthetic abbreviation held-out** (20 documents, **reported — not used for selection**):

| | recall | precision |
|---|---|---|
| rules | 0.557 | 0.688 |
| V2 | 0.506 | 0.816 |
| V3 | 1.000 | 1.000 |

Audited in [`docs/decisions/0002-v3-synthetic-abbreviation-audit.md`](docs/decisions/0002-v3-synthetic-abbreviation-audit.md):
no document or near-duplicate leakage between the 30 training and 20 held-out documents, but
100%/94%/100% abbreviation-surface/drug-dose/negative-phrase overlap between them — V3's 1.000
reflects recombining an already-seen, closed vocabulary, not recognizing unseen abbreviations, and
does not correspond to a consistent improvement on real ADE-dev abbreviations (see "Selection"
above).

**Demographic invariance** (V2, 20 groups × 6 age/sex variants, see [docs/bias.md](docs/bias.md)):
predicted medications identical across all variants in 20/20 groups; predicted *attributes*
(route/frequency) differed in 2/20 groups with no age or sex pattern. Rules: 20/20 fully
consistent (a static lexicon has no generative step to perturb).

**Bias and representation** ([docs/bias.md](docs/bias.md)): training-pool demographics and
evaluation-set slices are measured separately and never joined. Known gaps: the rules extractor
was near-zero recall on drug abbreviations before curation (now partially fixed, see
`docs/decisions/0001-rxnorm-lexicon-ambiguity.md`); Flan-T5 is measurably worse on brand names
than generics, and `drugs_match`'s missing brand → generic RxCUI link is a real but unconfirmed
contributor.

**Pipeline orchestration** ([docs/pipeline.md](docs/pipeline.md)): making every Airflow task pass
`dvc repro --single-item` cut a forced full-recompute's critical path from 339s to 104s, by
stopping each task from re-walking and re-running its already-satisfied upstream stages.

## Limitations
- `models/flan-t5` (V1) was trained on the data version from **before** the held-out-exclusion fix
  (`data/t5/train.jsonl` sha256 `019faba4f63bb895c71526c26168f67f204503e0a0a1a649ca956c4dbe9e85fd`,
  recorded in `models/flan-t5/run_info.json`). V2 and V3 were retrained on the corrected,
  deduplicated pool (`docs/bias.md`'s Phase 3 rebuild section); V1 is kept only as a historical
  comparison point, not a current recommendation.
- Training-pool age/sex come from GPT-4-written note summaries, not charts — a proxy for true
  demographics (see [docs/data_card.md](docs/data_card.md)).
- The glaucoma evaluation set has no reliable note identifier; any note-level grouping is a
  best-effort coverage estimate, never a ground-truth assignment.
- ADE Corpus v2 labels are relation-limited (drug-ADE, drug-dosage configs only), so ADE scores
  measure relation-scoped accuracy, not exhaustive per-sentence drug detection.
- `ade_data`'s leakage check describes a note sample that is no longer exactly the Flan-T5
  training sample. It rebuilds the sample independently (first `--n` of the shuffled stream),
  so it misses the pool deduplication and proportional sampling `prepare_t5` now applies.
  Deliberately not fixed: correcting it changes which sentences are excluded, and `assign_ids`
  numbers sentences by sorted text *after* that exclusion, so every ADE sentence id — and with
  it the dev/test split and every cached evaluation run record — would move. Overlap against
  the real training files is verified separately with `make ade-shingle-check`
  ([docs/pipeline.md](docs/pipeline.md)).
- Gold labeling on the held-out notes is not yet done.
