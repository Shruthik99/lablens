# Lab Lens

Research prototype that helps patients and families understand hospital discharge documents.
It extracts each medication (drug, dose, route, frequency, status) with the exact source text,
explains medical terms, and answers questions only from the document and trusted sources.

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
- `src/lablens/pipeline_gantt.py`, `alerts.py`, `api.py` — pipeline timing analysis, Slack failure
  alerts, and the FastAPI service.

## Results summary
Numbers below are read from `reports/*.json` and `docs/bias.md`, not estimated.

- **ADE Corpus v2** (test, 3,417 sentences, relation-limited labels — see
  [docs/data_card.md](docs/data_card.md)): rules recall 0.756 / precision 0.885; Flan-T5 recall
  0.832 / precision 0.922. Flan-T5 F1 is +0.060 higher [+0.049, +0.070].
- **Glaucoma_Med_Dataset** (deduplicated view, 3,973 sentences, out-of-domain subdomain): rules
  recall 0.741 / precision 0.889 / F1 0.808, vs. Flan-T5 F1 0.479 (difference -0.329
  [-0.350, -0.308]). On a 300-sample comparison across all three extractors: rules F1 0.842, LLM
  F1 0.719, Flan-T5 F1 0.478 — the LLM extractor used the `route` field on 44% of predictions
  vs. 1.9% for rules. A hand audit of 50 unmatched Flan-T5 predictions found 0 were real drugs,
  i.e. Flan-T5's gap here is a genuine recall failure on this subdomain, not a scoring artifact.
- **Bias and representation** ([docs/bias.md](docs/bias.md)): training-pool demographics and
  evaluation-set slices are measured separately and never joined. Slices are fixed from gold
  annotations before any run is read. Known gaps: the rules extractor is near-zero recall on
  drug abbreviations (RxNorm holds no clinical abbreviations, e.g. ASA, HCTZ); Flan-T5 is
  measurably worse on brand names than generics, and `drugs_match`'s missing brand → generic
  RxCUI link is a real but unconfirmed contributor.
- **Pipeline orchestration** ([docs/pipeline.md](docs/pipeline.md)): making every Airflow task
  pass `dvc repro --single-item` cut a forced full-recompute's critical path from 339s to 104s,
  by stopping each task from re-walking and re-running its already-satisfied upstream stages.

## Limitations
- `models/flan-t5` was trained on the data version from **before** the held-out-exclusion fix
  (`data/t5/train.jsonl` sha256 `019faba4f63bb895c71526c26168f67f204503e0a0a1a649ca956c4dbe9e85fd`,
  recorded in `models/flan-t5/run_info.json`). Retraining on the corrected data is a separate,
  not-yet-done step.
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
