"""Per-task timing and critical-path extraction for a finished Airflow DAG run.

Reads task states via the Airflow CLI inside the container (`airflow tasks
states-for-dag-run <dag_id> <run_id> -o json`) -- never the REST API, so no credential ever
needs to be read, constructed, or logged by this script: the CLI already resolves its own
metadata-DB connection from the container's own environment. Computes each task's wall-clock
duration and the REALIZED critical path for this run (the actual bottleneck chain, not a
theoretical one), then writes reports/pipeline/gantt_<run_id>.json.

The dependency graph used for the critical-path walk is read directly off the live DAG object
(the same importlib loading tests/test_airflow_dag.py uses), so it can't go stale against the
real pipeline shape.

Runnable as (inside the Airflow container, e.g. via `make pipeline-gantt RUN_ID=<run_id>`):
    python -m lablens.pipeline_gantt <run_id> [--dag-id lablens_data_pipeline]
        [--out-dir reports/pipeline]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DAG_ID = "lablens_data_pipeline"
DEFAULT_OUT_DIR = Path("reports/pipeline")
DAG_PATH = Path(__file__).resolve().parents[2] / "airflow" / "dags" / "lablens_data_pipeline.py"

# Characters invalid in a Windows filename -- this repo is developed on Windows even though
# the script itself runs inside a Linux container, on a bind-mounted copy of the same repo.
# Airflow run ids routinely contain ":" (e.g. "manual__2026-01-01T00:00:00+00:00").
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*]')


def safe_filename(run_id: str) -> str:
    """Make `run_id` safe to use in a filename on any OS. The real run_id is still recorded
    unmodified inside the JSON content below; only the filename is sanitized."""
    return _UNSAFE_FILENAME_CHARS_RE.sub("_", run_id)


def fetch_task_states_json(dag_id: str, run_id: str) -> str:
    """Run `airflow tasks states-for-dag-run` and return its raw JSON stdout.

    Shells out to the Airflow CLI already running inside this container, which resolves its
    own metadata-DB connection from the container's environment -- this function never reads,
    builds, or logs a credential of any kind.
    """
    result = subprocess.run(
        ["airflow", "tasks", "states-for-dag-run", dag_id, run_id, "-o", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"airflow tasks states-for-dag-run {dag_id} {run_id} failed "
            f"(exit {result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout


def _parse_iso(value: str) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def parse_task_states(raw_json: str) -> list[dict[str, Any]]:
    """Parse the CLI's JSON rows (dag_id, logical_date, task_id, state, start_date, end_date
    -- each of the last two an ISO string or "") into {task_id, state, start, end,
    duration_seconds}. A task with no end yet (still running) gets duration_seconds=None
    rather than raising.
    """
    rows = json.loads(raw_json)
    tasks = []
    for row in rows:
        start = _parse_iso(row.get("start_date", ""))
        end = _parse_iso(row.get("end_date", ""))
        duration = (end - start).total_seconds() if start is not None and end is not None else None
        tasks.append(
            {
                "task_id": row["task_id"],
                "state": row.get("state") or "",
                "start": start,
                "end": end,
                "duration_seconds": duration,
            }
        )
    return tasks


def load_dag_dependencies(dag_path: Path = DAG_PATH) -> dict[str, set[str]]:
    """{task_id: upstream_task_ids}, read straight off the live DAG object (same loading
    approach as tests/test_airflow_dag.py) so this never hardcodes the pipeline's shape."""
    spec = importlib.util.spec_from_file_location("lablens_data_pipeline", dag_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dag = module.dag
    return {task_id: set(dag.get_task(task_id).upstream_task_ids) for task_id in dag.task_ids}


def compute_critical_path(tasks: list[dict[str, Any]], upstream: dict[str, set[str]]) -> list[str]:
    """The REALIZED critical path for this run: starting from the task that finished last,
    repeatedly step to whichever upstream task finished last -- the actual bottleneck
    predecessor that gated the current task's start, since this DAG's all_success trigger
    rule means a task can't start before every upstream finishes -- until a root task (no
    upstream) is reached. Returned in chronological order. Tasks with no end yet are ignored;
    returns [] if no task has finished.
    """
    by_id = {t["task_id"]: t for t in tasks if t["end"] is not None}
    if not by_id:
        return []
    current = max(by_id.values(), key=lambda t: t["end"])["task_id"]
    path = [current]
    while upstream.get(current):
        candidates = [by_id[u] for u in upstream[current] if u in by_id]
        if not candidates:
            break
        current = max(candidates, key=lambda t: t["end"])["task_id"]
        path.append(current)
    path.reverse()
    return path


def add_queued_delays(tasks: list[dict[str, Any]], upstream: dict[str, set[str]]) -> None:
    """In place: queued_delay_seconds = this task's start minus the latest end among its
    upstream tasks -- the gap between "could have started" and "actually started"
    (scheduler/executor overhead), a bottleneck signal distinct from a task's own compute
    time. None for root tasks (no upstream) or when timing data is incomplete.
    """
    by_id = {t["task_id"]: t for t in tasks}
    for task in tasks:
        ups = [by_id[u] for u in upstream.get(task["task_id"], ()) if u in by_id]
        ends = [u["end"] for u in ups if u["end"] is not None]
        if task["start"] is not None and ends:
            task["queued_delay_seconds"] = (task["start"] - max(ends)).total_seconds()
        else:
            task["queued_delay_seconds"] = None


def build_report(
    dag_id: str, run_id: str, tasks: list[dict[str, Any]], critical_path: list[str]
) -> dict[str, Any]:
    """Assemble the final JSON-serializable report. No generated-at/timestamp field -- the
    tasks' own start/end already carry all the real timing for this run."""
    starts = [t["start"] for t in tasks if t["start"] is not None]
    ends = [t["end"] for t in tasks if t["end"] is not None]
    total_wall_seconds = (max(ends) - min(starts)).total_seconds() if starts and ends else None

    by_id = {t["task_id"]: t for t in tasks}
    critical_path_duration = None
    if critical_path:
        first, last = by_id[critical_path[0]], by_id[critical_path[-1]]
        if first["start"] is not None and last["end"] is not None:
            critical_path_duration = (last["end"] - first["start"]).total_seconds()

    return {
        "dag_id": dag_id,
        "run_id": run_id,
        "tasks": [
            {
                "task_id": t["task_id"],
                "state": t["state"],
                "start": t["start"].isoformat() if t["start"] is not None else None,
                "end": t["end"].isoformat() if t["end"] is not None else None,
                "duration_seconds": t["duration_seconds"],
                "queued_delay_seconds": t["queued_delay_seconds"],
            }
            for t in tasks
        ],
        "critical_path": critical_path,
        "critical_path_duration_seconds": critical_path_duration,
        "total_wall_seconds": total_wall_seconds,
    }


def write_json_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def format_summary(report: dict[str, Any]) -> str:
    lines = [f"Gantt summary for {report['dag_id']} run {report['run_id']}:"]
    critical = set(report["critical_path"])
    for t in report["tasks"]:
        duration = f"{t['duration_seconds']:.1f}s" if t["duration_seconds"] is not None else "n/a"
        marker = "*" if t["task_id"] in critical else " "
        lines.append(f"  {marker} {t['task_id']:<20} {t['state']:<10} {duration}")
    if report["critical_path_duration_seconds"] is not None:
        lines.append(
            f"Critical path ({' -> '.join(report['critical_path'])}): "
            f"{report['critical_path_duration_seconds']:.1f}s"
        )
    if report["total_wall_seconds"] is not None:
        lines.append(f"Total wall time: {report['total_wall_seconds']:.1f}s")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description=(
            "Extract per-task durations and the critical path from a finished Airflow DAG "
            "run, via the Airflow CLI (never the REST API)."
        )
    )
    parser.add_argument(
        "run_id", help="The finished DAG run's run_id, as shown in the Airflow UI/CLI."
    )
    parser.add_argument("--dag-id", default=DEFAULT_DAG_ID, help="DAG id (default: %(default)s).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for gantt_<run_id>.json (default: %(default)s).",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    raw = fetch_task_states_json(args.dag_id, args.run_id)
    tasks = parse_task_states(raw)
    upstream = load_dag_dependencies()
    critical_path = compute_critical_path(tasks, upstream)
    add_queued_delays(tasks, upstream)
    report = build_report(args.dag_id, args.run_id, tasks, critical_path)

    out_path = args.out_dir / f"gantt_{safe_filename(args.run_id)}.json"
    write_json_report(out_path, report)
    print(format_summary(report))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
