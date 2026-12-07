"""Weekly DAG that runs the Lab Lens DVC data pipeline and pushes results.

Mirrors the dependency graph in dvc.yaml: ade_data, prepare_t5, glaucoma_data, and
synthetic_data don't depend on each other or on one another's outputs, all four feed
validate (which depends on all four stages' outputs), validate feeds data_quality
(GX-based statistical checks and drift detection, see lablens/data_quality.py), and
data_quality feeds data_report (which depends on both reports). A failure anywhere
stops everything downstream via Airflow's default all_success trigger rule -- no
special config needed.

Every DVC task runs `dvc repro --single-item`, reproducing only its own named stage rather
than also re-walking and re-running its upstream stages: Airflow's task order above already
guarantees every stage runs after its dependencies, so DVC doesn't need to re-check them too.
Without --single-item, a downstream `dvc repro --force <stage>` (see the `force` param below)
would force-reproduce every upstream stage as well -- e.g. data_report would redo validate,
data_quality, prepare_t5, ade_data and glaucoma_data all over again, each task repeating work
earlier tasks already did.
"""

import json
import logging
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG, Param

from lablens.alerts import on_task_failure_alert

REPO_DIR = "/opt/airflow/lablens"

default_args = {
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    # Fires for every task (propagated via default_args, like retries/retry_delay above) --
    # including validate, so a data-quality anomaly validate_data.py catches (which fails
    # validate's task) alerts the same way a plain infra failure does. See lablens/alerts.py.
    "on_failure_callback": on_task_failure_alert,
}


def _log_data_report(**_context):
    with open(f"{REPO_DIR}/reports/data_report.json") as f:
        report = json.load(f)
    logging.getLogger(__name__).info("data_report metrics: %s", json.dumps(report, indent=2))


with DAG(
    dag_id="lablens_data_pipeline",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["dvc", "data"],
    params={
        "force": Param(
            False,
            type="boolean",
            description=(
                "Recompute every DVC stage via `dvc repro --single-item --force <stage>`, "
                "ignoring DVC's own change-detection cache. --single-item means each task "
                "still reproduces only its own stage, never upstream or downstream ones -- "
                "useful for a benchmark run whose Gantt chart should show real work instead "
                "of cache-hit no-ops."
            ),
        )
    },
) as dag:
    # Jinja-rendered at task execution time; {{ params.force }} is the resolved bool from
    # this run's conf (or the default above). --single-item is unconditional (see module
    # docstring); the force branch leaves an extra space in the rendered command when force
    # is false, which both bash and `dvc repro` ignore.
    _dvc_repro_flags = "--single-item {{ '--force' if params.force else '' }}"
    ade_data = BashOperator(
        task_id="ade_data",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} ade_data",
    )
    prepare_t5 = BashOperator(
        task_id="prepare_t5",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} prepare_t5",
    )
    glaucoma_data = BashOperator(
        task_id="glaucoma_data",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} glaucoma_data",
    )
    synthetic_data = BashOperator(
        task_id="synthetic_data",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} synthetic_data",
    )
    mix_t5 = BashOperator(
        task_id="mix_t5",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} mix_t5",
    )
    validate = BashOperator(
        task_id="validate",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} validate",
    )
    data_quality = BashOperator(
        task_id="data_quality",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} data_quality",
    )
    data_report = BashOperator(
        task_id="data_report",
        bash_command=f"cd {REPO_DIR} && dvc repro {_dvc_repro_flags} data_report",
    )
    log_data_report = PythonOperator(
        task_id="log_data_report",
        python_callable=_log_data_report,
    )
    dvc_push = BashOperator(
        task_id="dvc_push",
        # containerremote is defined in the container's global DVC config by
        # entrypoint-wrapper.sh, not the repo's (bind-mounted, host-shared) config.
        bash_command=f"cd {REPO_DIR} && dvc push -r containerremote",
    )

    # mix_t5 reads prepare_t5's and synthetic_data's outputs, so unlike the other four it
    # cannot run in the first wave -- it sits between them and validate.
    ([ade_data, glaucoma_data] >> validate)
    [prepare_t5, synthetic_data] >> mix_t5 >> validate
    (validate >> data_quality >> data_report >> log_data_report >> dvc_push)
