"""Tests for the Airflow DAG definition.

Skipped unless apache-airflow is installed -- airflow is never part of any
pyproject.toml extra installed by CI (`make setup` only installs dev,api); it only
exists inside the Airflow Docker image (airflow/Dockerfile). Runs when a developer
has apache-airflow installed locally, or inside the Airflow container.

Skip check imports a submodule rather than bare "airflow": this repo has its own
top-level airflow/ directory, which Python treats as an (empty) namespace package when
the real apache-airflow isn't installed, so `import airflow` alone would "succeed"
vacuously and `importorskip("airflow")` wouldn't skip.
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("airflow.providers.standard.operators.bash")

DAG_PATH = Path(__file__).resolve().parents[1] / "airflow" / "dags" / "lablens_data_pipeline.py"


def _load_dag_module():
    spec = importlib.util.spec_from_file_location("lablens_data_pipeline", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dag_has_expected_task_ids():
    dag = _load_dag_module().dag
    assert set(dag.task_ids) == {
        "ade_data",
        "prepare_t5",
        "glaucoma_data",
        "validate",
        "data_quality",
        "data_report",
        "log_data_report",
        "dvc_push",
    }


def test_dag_task_dependencies():
    dag = _load_dag_module().dag
    assert dag.get_task("validate").upstream_task_ids == {
        "ade_data",
        "prepare_t5",
        "glaucoma_data",
    }
    assert dag.get_task("data_quality").upstream_task_ids == {"validate"}
    assert dag.get_task("data_report").upstream_task_ids == {"data_quality"}
    assert dag.get_task("log_data_report").upstream_task_ids == {"data_report"}
    assert dag.get_task("dvc_push").upstream_task_ids == {"log_data_report"}
    assert dag.get_task("ade_data").downstream_task_ids == {"validate"}
    assert dag.get_task("prepare_t5").downstream_task_ids == {"validate"}
    assert dag.get_task("glaucoma_data").downstream_task_ids == {"validate"}
    assert dag.get_task("validate").downstream_task_ids == {"data_quality"}
    assert dag.get_task("data_quality").downstream_task_ids == {"data_report"}


def test_every_task_has_the_slack_failure_alert_callback():
    from lablens.alerts import on_task_failure_alert

    dag = _load_dag_module().dag
    for task_id in dag.task_ids:
        callback = dag.get_task(task_id).on_failure_callback
        callbacks = callback if isinstance(callback, list) else [callback]
        assert on_task_failure_alert in callbacks, f"{task_id} is missing on_failure_callback"
