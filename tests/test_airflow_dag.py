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
        "synthetic_data",
        "mix_t5",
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
        "glaucoma_data",
        "mix_t5",
    }
    # mix_t5 consumes prepare_t5's and synthetic_data's outputs, so those two reach
    # validate through it rather than directly.
    assert dag.get_task("mix_t5").upstream_task_ids == {"prepare_t5", "synthetic_data"}
    assert dag.get_task("data_quality").upstream_task_ids == {"validate"}
    assert dag.get_task("data_report").upstream_task_ids == {"data_quality"}
    assert dag.get_task("log_data_report").upstream_task_ids == {"data_report"}
    assert dag.get_task("dvc_push").upstream_task_ids == {"log_data_report"}
    assert dag.get_task("ade_data").downstream_task_ids == {"validate"}
    assert dag.get_task("prepare_t5").downstream_task_ids == {"mix_t5"}
    assert dag.get_task("glaucoma_data").downstream_task_ids == {"validate"}
    assert dag.get_task("synthetic_data").downstream_task_ids == {"mix_t5"}
    assert dag.get_task("mix_t5").downstream_task_ids == {"validate"}
    assert dag.get_task("validate").downstream_task_ids == {"data_quality"}
    assert dag.get_task("data_quality").downstream_task_ids == {"data_report"}


def test_every_task_has_the_slack_failure_alert_callback():
    from lablens.alerts import on_task_failure_alert

    dag = _load_dag_module().dag
    for task_id in dag.task_ids:
        callback = dag.get_task(task_id).on_failure_callback
        callbacks = callback if isinstance(callback, list) else [callback]
        assert on_task_failure_alert in callbacks, f"{task_id} is missing on_failure_callback"


# Every dvc-repro task's bash_command, templated with force on/off (DAG params default to
# off; "on" mirrors passing `-c '{"force": true}'` when triggering a run).
_DVC_REPRO_TASK_IDS = (
    "ade_data",
    "prepare_t5",
    "glaucoma_data",
    "synthetic_data",
    "mix_t5",
    "validate",
    "data_quality",
    "data_report",
)


def _render_bash_command(dag, task_id: str, force: bool) -> str:
    from jinja2 import Template

    return Template(dag.get_task(task_id).bash_command).render(params={"force": force})


def test_force_param_defaults_to_false():
    dag = _load_dag_module().dag
    assert dag.params["force"] is False


def test_force_param_is_a_boolean_param():
    dag = _load_dag_module().dag
    assert dag.params.get_param("force").schema.get("type") == "boolean"


def test_single_item_flag_is_always_present_regardless_of_force():
    # Every DVC task reproduces only its own stage -- never upstream, never downstream --
    # since Airflow's task order (see test_dag_task_dependencies) already guarantees each
    # stage runs after its dependencies; DVC doesn't need to re-walk and re-run them too.
    dag = _load_dag_module().dag
    for task_id in _DVC_REPRO_TASK_IDS:
        for force in (True, False):
            rendered = _render_bash_command(dag, task_id, force=force)
            assert "--single-item" in rendered, (task_id, force, rendered)


def test_force_true_adds_dvc_force_flag_to_every_dvc_repro_task():
    dag = _load_dag_module().dag
    for task_id in _DVC_REPRO_TASK_IDS:
        rendered = _render_bash_command(dag, task_id, force=True)
        assert f"dvc repro --single-item --force {task_id}" in rendered, (task_id, rendered)


def test_force_false_omits_the_dvc_force_flag():
    dag = _load_dag_module().dag
    for task_id in _DVC_REPRO_TASK_IDS:
        rendered = _render_bash_command(dag, task_id, force=False)
        assert "--force" not in rendered
        assert (
            f"dvc repro --single-item  {task_id}" in rendered
            or f"dvc repro --single-item {task_id}" in rendered
        )


def test_force_param_does_not_affect_non_dvc_repro_tasks():
    dag = _load_dag_module().dag
    assert "{{" not in dag.get_task("dvc_push").bash_command
    assert not hasattr(dag.get_task("log_data_report"), "bash_command")
