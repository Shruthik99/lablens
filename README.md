# Lab Lens

Research prototype that helps patients and families understand hospital discharge documents.
It extracts each medication (drug, dose, route, frequency, status) with the exact source text,
explains medical terms, and answers questions only from the document and trusted sources.

## Status
Early development. Done: project setup, data inspection, annotation guide, rule-based /
local-LLM / fine-tuned-T5 extractors, evaluation with MLflow tracking, RxNorm lexicon.
Next: gold labeling on the held-out notes.

## Medication lexicon
The rules extractor matches against RxNorm concepts fetched from the NLM RxNav API
(`make build-lexicon`, committed as `src/lablens/resources/rxnorm_lexicon.tsv` with RxCUI,
term type and RxNorm version). Names that are also ordinary English — `iron`, `oxygen`,
`sodium` — are kept but flagged, and the `*_context` modes emit them only when a dose,
route or medication verb is nearby. The default mode is `with_brands_context`
(ingredients, precise ingredients and brand names, with the ambiguity gate on); select
another with `--lexicon-mode` on `lablens.evaluate`. See
[docs/decisions/0001-rxnorm-lexicon-ambiguity.md](docs/decisions/0001-rxnorm-lexicon-ambiguity.md)
and compare configurations with `make eval-modes`.

## Bias and subgroup robustness
`make bias` measures who the training sample represents (age/sex from the notes' GPT-written
summaries, with an explicit `unknown` category and no imputation) and where extraction quality
is uneven across slices of the evaluation sets (brand vs generic, abbreviation vs full name,
sentence length, gold-drug count). Slices are fixed from the gold annotations before any run
record is read, never from predictions, and the evaluation sets carry no demographics -- so
training-pool demographics are never joined to evaluation results. `prepare_t5_data` gained an
opt-in stratified sampler (`bias.sampling.strategy`, default `random`, which is byte-identical
to the previous behaviour). See [docs/bias.md](docs/bias.md) for results, limitations, and the
held-out-exclusion defect it turned up and its fix.

`models/flan-t5` was trained on the data version from **before** that held-out-exclusion fix
(`data/t5/train.jsonl` sha256 `019faba4f63bb895c71526c26168f67f204503e0a0a1a649ca956c4dbe9e85fd`,
`val.jsonl` sha256 `296e3b20413ff634b05b8c5f007aaa4355248efad1bc5dc04aead0334680bd39` — recorded
in `models/flan-t5/run_info.json`). Retraining on the corrected data is a separate, not-yet-done
step.

## Scope
- Research prototype, not medical advice, not for clinical use. No regulatory claims are made.
- Explains what a document says; does not judge severity or give medical advice.
- Evaluated and demoed only on public, fictional or synthetic documents, or published, de-identified research datasets used locally for evaluation only. No identifiable or unauthorized patient data is ever used, committed, or sent to external services.
- Local-first: document processing and the language model run locally. NLM lookups (RxNorm, RxClass, MeSH) use the network but receive only drug names and terms, never document text.

## Data
See [DATA_LICENSES.md](DATA_LICENSES.md) for sources and licenses, and
[docs/data-inspection.md](docs/data-inspection.md) for what the data looks like.

## Data storage
DVC pushes/pulls data to a local-filesystem remote, defaulting to a `dvc-storage` folder
**next to** this repo checkout (one level up from the repo root, e.g. `../lablens` and
`../dvc-storage` as siblings) -- see `.dvc/config`'s `url = ../../dvc-storage` (relative to
`.dvc/`, not the repo root). `make data-push` (`dvc push`) uses this remote.

To use your own location instead:
- Native (`make data-push`, `make pipeline`): `dvc remote modify --local localremote url
  <your-path>` -- writes only to the gitignored `.dvc/config.local`.
- Airflow (Docker): set `DVC_STORAGE_PATH=<your-path>` in `airflow/.env` (copied from
  `airflow/.env.example`); defaults to the same sibling `dvc-storage` folder as above if
  unset.

## Setup
```
python -m venv .venv
.venv\Scripts\Activate.ps1
make setup
make lint
make test
```

## Airflow
A weekly Airflow 3 DAG (`lablens_data_pipeline`) runs the DVC pipeline
(`ade_data`, `prepare_t5`, `glaucoma_data` → `validate` → `data_report` → `dvc push`) in Docker.

Copy `airflow/.env.example` to `airflow/.env`, fill in an admin username/password and
the two generated secrets (commands included in the file), then:
```
make airflow-up
```
Log in at http://localhost:8080 with the credentials from `airflow/.env`, and trigger
`lablens_data_pipeline` from the UI, or via CLI:
```
docker compose -f airflow/docker-compose.yml exec airflow-scheduler airflow dags trigger lablens_data_pipeline
```
Stop everything with:
```
make airflow-down
```

See [docs/pipeline.md](docs/pipeline.md) for forcing a full recompute (`force` DAG param),
where the Gantt chart lives, and known pipeline bottlenecks/optimizations.

### Failure alerts
Every task in `lablens_data_pipeline` has a Slack `on_failure_callback` (`lablens.alerts`,
wired via `default_args`), so a failure anywhere posts a message with the DAG/task/run id,
try number, a task-log link, and a short (truncated) exception summary -- no document or
dataset content. This includes `validate`: since Airflow's default trigger rule fails a
task's own run the same way for any raised exception, a data-quality anomaly
`validate_data.py` catches fails `validate`'s task and triggers the same alert as a plain
infra error -- no separate anomaly-detection path needed.

Set `SLACK_WEBHOOK_URL` in `airflow/.env` to enable it (left unset, a warning is logged and
the task is unaffected); `AIRFLOW_LOG_BASE_URL` optionally overrides the task-log link's base
URL (default `http://localhost:8080`). With Airflow already running (`make airflow-up`), send
one test message through the exact same code path with:
```
make alert-test
```
(runs inside the `airflow-scheduler` container, where the webhook URL is already loaded from
`airflow/.env` -- so it's never typed into a host shell).