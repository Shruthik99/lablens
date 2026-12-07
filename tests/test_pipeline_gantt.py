"""Tests for lablens.pipeline_gantt.

The pure data-transform functions (JSON parsing, critical-path graph algorithm, filename
sanitization) run unconditionally -- no Airflow needed. load_dag_dependencies is the one
function that loads the real DAG module, so it's gated the same way tests/test_airflow_dag.py
gates the rest of the DAG-dependent suite.
"""

import json
from datetime import datetime, timedelta

import pytest

from lablens.pipeline_gantt import (
    add_queued_delays,
    build_report,
    compute_critical_path,
    parse_task_states,
    safe_filename,
)


def _state_row(task_id, state, start, end):
    return {
        "dag_id": "lablens_data_pipeline",
        "logical_date": "2026-01-01T00:00:00+00:00",
        "task_id": task_id,
        "state": state,
        "start_date": start,
        "end_date": end,
    }


# --- parse_task_states ---


def test_parse_task_states_computes_duration():
    raw = json.dumps(
        [
            _state_row(
                "ade_data", "success", "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:10+00:00"
            )
        ]
    )
    tasks = parse_task_states(raw)
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == "ade_data"
    assert tasks[0]["state"] == "success"
    assert tasks[0]["duration_seconds"] == pytest.approx(10.0)


def test_parse_task_states_handles_a_task_with_no_end_date_yet():
    raw = json.dumps([_state_row("validate", "running", "2026-01-01T00:00:00+00:00", "")])
    tasks = parse_task_states(raw)
    assert tasks[0]["end"] is None
    assert tasks[0]["duration_seconds"] is None


def test_parse_task_states_handles_a_task_with_no_start_date_at_all():
    raw = json.dumps([_state_row("dvc_push", "", "", "")])
    tasks = parse_task_states(raw)
    assert tasks[0]["start"] is None
    assert tasks[0]["end"] is None
    assert tasks[0]["duration_seconds"] is None


# --- compute_critical_path ---

_EPOCH = datetime(2026, 1, 1)


def _at(offset_seconds):
    return _EPOCH + timedelta(seconds=offset_seconds)


def _task(task_id, start, end):
    """start/end are seconds offset from a fixed epoch, for readability -- real values are
    always datetimes, same shape parse_task_states produces."""
    return {
        "task_id": task_id,
        "state": "success",
        "start": _at(start),
        "end": _at(end),
        "duration_seconds": end - start,
    }


def test_critical_path_follows_the_slowest_parallel_root():
    # Three parallel roots feeding validate -- prepare_t5 finishes last, so it's the
    # realized bottleneck predecessor, not ade_data or glaucoma_data.
    tasks = [
        _task("ade_data", 0, 5),
        _task("prepare_t5", 0, 20),
        _task("glaucoma_data", 0, 8),
        _task("validate", 20, 25),
    ]
    upstream = {
        "ade_data": set(),
        "prepare_t5": set(),
        "glaucoma_data": set(),
        "validate": {"ade_data", "prepare_t5", "glaucoma_data"},
    }
    assert compute_critical_path(tasks, upstream) == ["prepare_t5", "validate"]


def test_critical_path_walks_a_simple_sequential_chain():
    tasks = [_task("a", 0, 5), _task("b", 5, 12), _task("c", 12, 15)]
    upstream = {"a": set(), "b": {"a"}, "c": {"b"}}
    assert compute_critical_path(tasks, upstream) == ["a", "b", "c"]


def test_critical_path_is_empty_when_nothing_has_finished():
    tasks = [{"task_id": "a", "state": "running", "start": _at(0), "end": None}]
    assert compute_critical_path(tasks, {"a": set()}) == []


def test_critical_path_stops_at_an_unfinished_upstream_task():
    tasks = [
        {"task_id": "a", "state": "running", "start": _at(0), "end": None},
        _task("b", 5, 10),
    ]
    upstream = {"a": set(), "b": {"a"}}
    assert compute_critical_path(tasks, upstream) == ["b"]


# --- add_queued_delays ---


def test_queued_delay_is_the_gap_after_the_slowest_upstream_task():
    tasks = [_task("ade_data", 0, 5), _task("prepare_t5", 0, 20), _task("validate", 23, 25)]
    upstream = {"ade_data": set(), "prepare_t5": set(), "validate": {"ade_data", "prepare_t5"}}
    add_queued_delays(tasks, upstream)
    by_id = {t["task_id"]: t for t in tasks}
    assert by_id["validate"]["queued_delay_seconds"] == 3  # 23 - max(5, 20)
    assert by_id["ade_data"]["queued_delay_seconds"] is None  # root task, no upstream


def test_queued_delay_is_none_when_upstream_has_not_finished():
    tasks = [
        {"task_id": "a", "state": "running", "start": _at(0), "end": None},
        _task("b", 10, 15),
    ]
    upstream = {"a": set(), "b": {"a"}}
    add_queued_delays(tasks, upstream)
    assert tasks[1]["queued_delay_seconds"] is None


# --- build_report ---


def test_build_report_computes_total_wall_seconds_and_critical_path_duration():
    tasks = [_task("a", 0, 5), _task("b", 5, 12)]
    add_queued_delays(tasks, {"a": set(), "b": {"a"}})
    report = build_report("lablens_data_pipeline", "manual__run", tasks, ["a", "b"])
    assert report["total_wall_seconds"] == 12
    assert report["critical_path_duration_seconds"] == 12
    assert report["critical_path"] == ["a", "b"]
    assert report["dag_id"] == "lablens_data_pipeline"
    assert report["run_id"] == "manual__run"
    assert "generated_at" not in report and "timestamp" not in report


# --- safe_filename ---


def test_safe_filename_strips_characters_invalid_on_windows():
    run_id = "manual__2026-01-01T00:00:00+00:00"
    safe = safe_filename(run_id)
    assert ":" not in safe
    assert safe == "manual__2026-01-01T00_00_00+00_00"


def test_safe_filename_leaves_a_plain_run_id_unchanged():
    assert safe_filename("manual_run_1") == "manual_run_1"


# --- load_dag_dependencies (needs a real Airflow install, same guard as test_airflow_dag.py) ---
# A plain module-level pytest.importorskip would abort collection of this whole file (it
# raises at import time, before pytest can tell "skip this one test" from "skip everything
# after this line"); skipif on just this test keeps the pure-function tests above running
# unconditionally even when apache-airflow isn't installed.

try:
    import airflow.providers.standard.operators.bash  # noqa: F401

    _AIRFLOW_INSTALLED = True
except ImportError:
    _AIRFLOW_INSTALLED = False


@pytest.mark.skipif(not _AIRFLOW_INSTALLED, reason="apache-airflow is not installed")
def test_load_dag_dependencies_matches_the_known_dag_shape():
    from lablens.pipeline_gantt import load_dag_dependencies

    deps = load_dag_dependencies()
    assert deps["validate"] == {"ade_data", "prepare_t5", "glaucoma_data"}
    assert deps["data_quality"] == {"validate"}
    assert deps["data_report"] == {"data_quality"}
    assert deps["log_data_report"] == {"data_report"}
    assert deps["dvc_push"] == {"log_data_report"}
    assert deps["ade_data"] == set()
