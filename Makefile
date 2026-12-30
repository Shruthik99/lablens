.PHONY: setup lint test mix-t5 build-lexicon eval eval-track eval-llm eval-t5 eval-negatives eval-modes ade-data ade-eval ade-eval-llm ade-eval-t5 ade-eval-t5-full ade-eval-rules-300 ade-eval-t5-300 ade-false-positives ade-dev-eval ade-dev-t5 ade-compare-dev-ablation ade-eval-final-rules ade-eval-final-t5 ade-dose-eval ade-dose-false-positives ade-compare-runs ade-shingle-check glaucoma-eval glaucoma-eval-original glaucoma-eval-t5 glaucoma-eval-t5-original glaucoma-eval-300-rules glaucoma-eval-300-t5 glaucoma-eval-300-llm glaucoma-compare-runs glaucoma-eval-final-rules glaucoma-eval-final-t5 glaucoma-shingle-check glaucoma-audit glaucoma-audit-summarize glaucoma-audit-track mlflow-ui api up down logs pipeline data-push airflow-up airflow-down alert-test pipeline-gantt data-quality data-quality-baseline bias bias-demographics bias-audit bias-audit-summarize bias-audit-track bias-representation bias-slices bias-slices-track bias-mitigation synthetic-data synthetic-pool-overlap synthetic-abbrev-check synthetic-eval-held-out synthetic-eval-abbreviation synthetic-eval-invariance cascade-eval-dev cascade-eval-synthetic-dev cascade-compare-dev build-brand-map reference-corpus explain-eval explain-audit explain-audit-summarize

setup:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev,api]"
	python -m pre_commit install

lint:
	python -m ruff check .
	python -m black --check .

test:
	python -m pytest

build-lexicon:
	python -m lablens.rxnorm

# Brand -> generic (ingredient) map for the lexicon's BN rows, written to the committed
# resources/rxnorm_brand_to_generic.tsv. One row per (brand, ingredient) pair, so a
# combination brand resolves to all of its ingredients. ~5,100 RxNav requests, a few minutes.
# Read for retrieval query expansion and a "Lipitor (atorvastatin)" display gloss ONLY --
# never to rewrite Medication.drug, and never wired into ade_eval.drugs_match (that would
# move frozen-set scores; see docs/bias.md). LIMIT= resolves only the first N, for a smoke test.
build-brand-map:
	python -m lablens.rxnorm_brands $(if $(LIMIT),--limit $(LIMIT),)

# Trusted reference corpus + BM25 index under data/reference (MedQuAD, MeSH scope notes,
# RxClass EPC/PE classes), plus a MedlinePlus links-only table. MedlinePlus monographs are
# copyrighted and are never fetched or stored -- URLs only. Needs the `notebooks` or
# `pipeline` extra for `datasets` (MedQuAD); skip that source with SKIP="--skip-medquad".
#
# The MedQuAD revision comes from params.yaml (hf_revisions.medquad), read by the script
# itself, so this target and `dvc repro reference_corpus` build the same pinned corpus.
# Responses are cached under data/reference_cache/, so an interrupted build resumes instead
# of starting over; DRY_RUN=1 reports the selected ingredient count and stops.
# Usage: make reference-corpus
#        make reference-corpus DRY_RUN=1
#        make reference-corpus LIMIT=25 SKIP="--skip-medquad"
reference-corpus:
	python -m lablens.reference_corpus $(if $(DRY_RUN),--dry-run,) $(if $(LIMIT),--limit-ingredients $(LIMIT),) $(SKIP)

eval:
	python -m lablens.evaluate tests/fixtures/mini_eval.json

eval-track:
	python -m lablens.evaluate tests/fixtures/mini_eval.json --track

eval-llm:
	python -m lablens.evaluate tests/fixtures/mini_eval.json --extractor llm --track

eval-t5:
	python -m lablens.evaluate tests/fixtures/mini_eval.json --extractor t5 --track

eval-negatives:
	python -m lablens.evaluate tests/fixtures/mini_eval_negatives.json --lexicon-mode ingredients_context

eval-modes:
	python -m lablens.compare_lexicons tests/fixtures/mini_eval.json tests/fixtures/mini_eval_negatives.json tests/fixtures/mini_eval_coverage.json

ade-data:
	python -m lablens.ade_data

ade-eval:
	python -m lablens.ade_eval --track

ade-eval-llm:
	python -m lablens.ade_eval --extractor llm --track

ade-eval-t5:
	python -m lablens.ade_eval --extractor t5 --track

ade-eval-t5-full:
	python -m lablens.ade_eval --extractor t5 --sample full --track

ade-eval-rules-300:
	python -m lablens.ade_eval --extractor rules --sample 300 --track

ade-eval-t5-300:
	python -m lablens.ade_eval --extractor t5 --sample 300 --track

ade-false-positives:
	python -m lablens.ade_false_positives

# Dev only; test stays report-only. recall/precision on the dev split, then the abbreviation
# slice specifically (bias_eval.py's "dev" tier), for before/after comparisons when changing
# the rules extractor's lexicon/matching.
ade-dev-eval:
	python -m lablens.ade_eval --split dev
	python -m lablens.bias_eval --dataset ade --tier dev --show-slice abbreviation

# Dev-split t5 eval for one fine-tuned checkpoint, labeled for ade_compare_runs.
# --sample full (ade_eval defaults t5 to a 300-sentence sample) so this matches ade-dev-eval's
# full-dev rules run on the same sentences -- without it the two runs have different sample
# fingerprints and ade_compare_runs can't pair them.
# Usage: make ade-dev-t5 MODEL=models/flan-t5-v2-s42 LABEL=v2_s42
ade-dev-t5:
	python -m lablens.ade_eval --extractor t5 --model-dir $(MODEL) --sample full --split dev --run-label $(LABEL)

# Four-way paired comparison of the V2/V3 x seed42/seed1337 dev runs (from ade-dev-t5 above).
# Relies on all four sharing one sample fingerprint (same dev sentences).
ade-compare-dev-ablation:
	python -m lablens.ade_compare_runs \
		$(wildcard data/ade/runs/t5_v2_s42_*.json) \
		$(wildcard data/ade/runs/t5_v2_s1337_*.json) \
		$(wildcard data/ade/runs/t5_v3_s42_*.json) \
		$(wildcard data/ade/runs/t5_v3_s1337_*.json)

ade-dose-eval:
	python -m lablens.ade_dose_eval --track

ade-dose-false-positives:
	python -m lablens.ade_dose_false_positives

ade-compare-runs:
	python -m lablens.ade_compare_runs $(RUNS)

# ADE test-split final matrix (curated rules vs the selected V2/V3 checkpoints). LABEL
# defaults to "curated" -- MUST stay non-empty: data/ade/runs/ already has a historical,
# pre-abbreviation-curation rules_<fingerprint>.json at this same (test, full) fingerprint,
# and an empty run-label would silently overwrite it. SAMPLE defaults to full; SAMPLE=300
# reproduces the cached-Qwen fixed-300 sample (data/ade/runs/llm_961412c21009.json) for the
# 4-way row. Compare with `make ade-compare-runs RUNS="..."` once each prints its saved path.
# Usage: make ade-eval-final-rules
#        make ade-eval-final-rules SAMPLE=300
ade-eval-final-rules:
	python -m lablens.ade_eval --extractor rules --split test --sample $(or $(SAMPLE),full) --run-label $(or $(LABEL),curated) --track

# Usage: make ade-eval-final-t5 MODEL=models/flan-t5-v2-s42 LABEL=v2
#        make ade-eval-final-t5 MODEL=models/flan-t5-v2-s42 LABEL=v2 SAMPLE=300
ade-eval-final-t5:
	python -m lablens.ade_eval --extractor t5 --model-dir $(MODEL) --split test --sample $(or $(SAMPLE),full) --run-label $(LABEL) --track

ade-shingle-check:
	python -m lablens.ade_shingle_check

glaucoma-eval:
	python -m lablens.glaucoma_eval --view deduplicated --track

glaucoma-eval-original:
	python -m lablens.glaucoma_eval --view original --track

glaucoma-eval-t5:
	python -m lablens.glaucoma_eval --extractor t5 --view deduplicated --track

glaucoma-eval-t5-original:
	python -m lablens.glaucoma_eval --extractor t5 --view original --track

glaucoma-eval-300-rules:
	python -m lablens.glaucoma_eval --extractor rules --view deduplicated --sample 300 --track

glaucoma-eval-300-t5:
	python -m lablens.glaucoma_eval --extractor t5 --view deduplicated --sample 300 --track

glaucoma-eval-300-llm:
	python -m lablens.glaucoma_eval --extractor llm --view deduplicated --sample 300 --track

glaucoma-compare-runs:
	python -m lablens.ade_compare_runs $(RUNS)

# Glaucoma deduplicated-view final matrix, reported post-hoc (glaucoma isn't part of model
# selection -- that happened on ADE dev). LABEL defaults to "curated" -- MUST stay
# non-empty, same collision reasoning as ade-eval-final-rules above (there's a historical
# data/glaucoma/runs/rules_deduplicated_full_<fingerprint>.json at this same view/sample).
# Compare with `make glaucoma-compare-runs RUNS="..."` once each prints its saved path.
glaucoma-eval-final-rules:
	python -m lablens.glaucoma_eval --extractor rules --view deduplicated --sample full --run-label $(or $(LABEL),curated) --track

# Usage: make glaucoma-eval-final-t5 MODEL=models/flan-t5-v2-s42 LABEL=v2
glaucoma-eval-final-t5:
	python -m lablens.glaucoma_eval --extractor t5 --model-dir $(MODEL) --view deduplicated --sample full --run-label $(LABEL) --track

glaucoma-shingle-check:
	python -m lablens.glaucoma_shingle_check

glaucoma-audit:
	python -m lablens.glaucoma_audit write

glaucoma-audit-summarize:
	python -m lablens.glaucoma_audit summarize

glaucoma-audit-track:
	python -m lablens.glaucoma_audit summarize --track

mlflow-ui:
	python -m mlflow ui --backend-store-uri sqlite:///mlflow.db

api:
	python -m uvicorn lablens.api:app --reload --port 8000

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

pipeline:
	dvc repro

# Builds the V3 training mix (data/t5-mixed) from the cleaned real data and a small
# synthetic share. Part of `dvc repro`; this target is for rebuilding it alone.
mix-t5:
	dvc repro mix_t5

data-push:
	dvc push

airflow-up:
	docker compose -f airflow/docker-compose.yml up --build -d

airflow-down:
	docker compose -f airflow/docker-compose.yml down

alert-test:
	docker compose -f airflow/docker-compose.yml exec airflow-scheduler python -m lablens.alerts

# Per-task durations and the realized critical path for a finished lablens_data_pipeline run,
# via the Airflow CLI inside the scheduler container (never the REST API). See docs/pipeline.md.
# Usage: make pipeline-gantt RUN_ID=<run_id>
pipeline-gantt:
	docker compose -f airflow/docker-compose.yml exec airflow-scheduler python -m lablens.pipeline_gantt $(RUN_ID)

# --- bias, representation and subgroup robustness ---

# Scans the pinned note dataset and reports age/sex missing-rates. Counts only.
bias-demographics:
	python -m lablens.bias_demographics validate

# Writes a local CSV of sampled notes for you to check age/sex by hand (git-ignored,
# never printed), then reports agreement counts only -- same two-step contract as
# glaucoma-audit.
bias-audit:
	python -m lablens.bias_demographics audit-write

bias-audit-summarize:
	python -m lablens.bias_demographics audit-summarize

bias-audit-track:
	python -m lablens.bias_demographics audit-summarize --track

# Compares the training sample against the eligible pool. Needs the sample manifest that
# prepare_t5_data writes, so run `make pipeline` (or `dvc repro prepare_t5`) first.
bias-representation:
	python -m lablens.bias_representation

# Re-reads saved ade_eval/glaucoma_eval run records and re-scores them per slice. Runs no
# extractor, so it cannot tune anything on a frozen evaluation set.
bias-slices:
	python -m lablens.bias_eval

bias-slices-track:
	python -m lablens.bias_eval --track

# Builds a stratified sample into a scratch directory and compares its representation with
# the committed random one. Deliberately writes to data/t5-stratified, NOT data/t5, so the
# DVC-tracked training data is never overwritten by an experiment.
bias-mitigation:
	python -m lablens.prepare_t5_data --out data/t5-stratified \
		--sampling-strategy proportional --n $(or $(N),500)
	python -m lablens.bias_representation \
		--compare-manifest data/t5-stratified/sample_manifest.json

bias: bias-demographics bias-representation bias-slices

# --- synthetic discharge documents (gap-filling, never used in the frozen ADE/
# glaucoma evaluations -- see docs/data_card.md and CLAUDE.md) ---

synthetic-data:
	python -m lablens.synthetic_data --out data/synthetic --params-path params.yaml \
		--quality-report reports/synthetic_quality_report.json

# Counts only, read from already-ingested data/ade and data/glaucoma (run `make
# pipeline` first if those aren't present). Deliberately NOT part of `dvc repro`/the
# Airflow DAG, like `make data-quality-baseline` -- a human-reviewed accounting, never
# an enforced constraint (see synthetic_templates.py's module docstring).
synthetic-pool-overlap:
	python -m lablens.synthetic_data --pool-overlap reports/synthetic/pool_overlap.json \
		--ade-sentences data/ade/sentences.jsonl \
		--glaucoma-sentences data/glaucoma/sentences_original.jsonl

# Counts only, never document text: new drug matches the rules extractor's curated
# abbreviation table produces on the synthetic train corpus, as a false-positive check on
# discharge-style text (data/synthetic/documents_train.jsonl, not real patient data).
# DATA_FILE selects which corpus to check; documents_abbrev.jsonl is the one built to
# exercise abbreviated drug names specifically.
synthetic-abbrev-check:
	python -m lablens.synthetic_abbreviation_check $(if $(DATA_FILE),--data-file $(DATA_FILE),)

# Synthetic held-out layout set (data/synthetic/documents_test.jsonl) -- reported, not used
# for selection. EXTRACTOR=rules|t5; MODEL/LABEL only apply to t5. Compare with
# `make ade-compare-runs RUNS="..."` (dataset-agnostic) once each prints its saved path.
# Usage: make synthetic-eval-held-out EXTRACTOR=rules LABEL=curated
#        make synthetic-eval-held-out EXTRACTOR=t5 MODEL=models/flan-t5-v2-s42 LABEL=v2
synthetic-eval-held-out:
	python -m lablens.synthetic_eval --eval-set held_out --extractor $(EXTRACTOR) $(if $(MODEL),--model-dir $(MODEL)) $(if $(LABEL),--run-label $(LABEL))

# Synthetic abbreviation held-out slice -- the 20 of 50 documents_abbrev.jsonl documents
# NOT used in V3 training (see t5_mix.py's --n-abbrev-train). Same params as above.
synthetic-eval-abbreviation:
	python -m lablens.synthetic_eval --eval-set abbreviation --extractor $(EXTRACTOR) $(if $(MODEL),--model-dir $(MODEL)) $(if $(LABEL),--run-label $(LABEL))

# Demographic-invariance robustness check for the selected V2 model only -- no comparison,
# no run record (see synthetic_eval.check_invariance).
synthetic-eval-invariance:
	python -m lablens.synthetic_eval --eval-set invariance --extractor t5 --model-dir models/flan-t5-v2-s42

# Phase 4 cascade/union validation, development data only -- never TEST_FAMILIES or any
# frozen/held-out split (docs/architecture.md section 6, "Phase 4 validation
# (pre-registered)"). MODE=rules|cascade|union.
# Usage: make cascade-eval-dev MODE=cascade MODEL=models/flan-t5-v2-s42 LABEL=cascade_v2
cascade-eval-dev:
	python -m lablens.ade_eval --extractor $(MODE) --model-dir $(MODEL) --sample full --split dev --run-label $(LABEL)

# Synthetic train-family (never held-out) dev run, same comparison.
# Usage: make cascade-eval-synthetic-dev MODE=cascade MODEL=models/flan-t5-v2-s42 LABEL=cascade_v2
cascade-eval-synthetic-dev:
	python -m lablens.synthetic_eval --eval-set train_dev --extractor $(MODE) $(if $(MODEL),--model-dir $(MODEL)) $(if $(LABEL),--run-label $(LABEL))

# Three-way rules/cascade/union comparison. ADE dev decides adoption (the two pre-registered
# acceptance rules); synthetic train-family documents are a guard only, not a recall test --
# rules already scores 1.000 recall there by construction (see docs/architecture.md section
# 6). Latency budget defaults to the pre-registered 5 s/document (extraction only); override
# with BUDGET= only to explore, never to pass a failing run.
# Usage: make cascade-compare-dev MODEL=models/flan-t5-v2-s42
cascade-compare-dev:
	python -m lablens.extract_cascade_eval --model-dir $(MODEL) --latency-budget-seconds $(or $(BUDGET),5.0)

# --- Phase 4 explanations and discharge summary ---

# Explanation/summary evaluation on development data only -- synthetic TRAIN_FAMILIES
# documents plus an ADE dev retrieval-coverage count. Never TEST_FAMILIES, held-out, ADE test
# or glaucoma. Needs the reference corpus (`make reference-corpus`) and, for the model path,
# a running Ollama; with Ollama stopped it still runs and reports the degradation. Reports
# and stops: nothing is tuned from these numbers (see docs/architecture.md section 10b).
# Model defaults to params.yaml's explain.generation_model (docs/architecture.md section 10b,
# "Generation model decision"); MODEL= overrides it for one run without editing params.yaml.
explain-eval:
	python -m lablens.explain_eval $(if $(LIMIT),--limit $(LIMIT),) $(if $(MODEL),--model $(MODEL),)

# Two-step manual review, same contract as glaucoma-audit/bias-audit. `explain-audit` writes a
# gitignored local CSV of generated descriptions for a human to mark up -- the question is
# "does this sentence say only what the cited passage says?", which the automated gate cannot
# answer. `explain-audit-summarize` then reports counts only, never the text.
explain-audit:
	python -m lablens.explain_eval audit-write $(if $(N),--n $(N),)

explain-audit-summarize:
	python -m lablens.explain_eval audit-summarize

data-quality:
	python -m lablens.data_quality --t5-dir data/t5 --ade-dir data/ade \
		--glaucoma-dir data/glaucoma --synthetic-dir data/synthetic --params-path params.yaml

# Deliberately NOT part of `pipeline` (dvc repro) or the Airflow DAG -- the only
# explicit, human-reviewed action that overwrites a committed baseline under
# reports/data_quality/baseline/. Per-dataset, not all-or-nothing: pass DATASETS to
# name which baseline(s) to rewrite (one or more of t5, ade, glaucoma, synthetic);
# with none, the underlying command refuses rather than rewriting every baseline.
# Run it, inspect the resulting `git diff`, and commit only if the new baseline is
# actually intended. Usage: make data-quality-baseline DATASETS=synthetic
#                           make data-quality-baseline DATASETS="t5 ade"
data-quality-baseline:
	python -m lablens.data_quality --t5-dir data/t5 --ade-dir data/ade \
		--glaucoma-dir data/glaucoma --synthetic-dir data/synthetic \
		--stats-dir reports/data_quality/stats \
		--baseline-dir reports/data_quality/baseline --accept-baseline $(DATASETS)
