.PHONY: setup lint test build-lexicon eval eval-track eval-llm eval-t5 eval-negatives eval-modes ade-data ade-eval ade-eval-llm ade-eval-t5 ade-eval-t5-full ade-eval-rules-300 ade-eval-t5-300 ade-false-positives ade-dose-eval ade-dose-false-positives ade-compare-runs ade-shingle-check mlflow-ui api up down logs pipeline data-push airflow-up airflow-down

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

ade-dose-eval:
	python -m lablens.ade_dose_eval --track

ade-dose-false-positives:
	python -m lablens.ade_dose_false_positives

ade-compare-runs:
	python -m lablens.ade_compare_runs $(RUNS)

ade-shingle-check:
	python -m lablens.ade_shingle_check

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

data-push:
	dvc push

airflow-up:
	docker compose -f airflow/docker-compose.yml up --build -d

airflow-down:
	docker compose -f airflow/docker-compose.yml down
