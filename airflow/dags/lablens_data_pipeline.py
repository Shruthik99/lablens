"""Weekly DAG that runs the Lab Lens DVC data pipeline and pushes results.

Mirrors the dependency graph in dvc.yaml: ade_data, prepare_t5, and glaucoma_data don't
depend on each other or on one another's outputs, all three feed validate (which depends
on all three stages' outputs), validate feeds data_quality (GX-based statistical checks
and drift detection, see lablens/data_quality.py), and data_quality feeds data_report
(which depends on both reports). A failure anywhere stops everything downstream via
Airflow's default all_success trigger rule -- no special config needed.
"""

import json
import logging
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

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
) as dag:
    ade_data = BashOperator(
        task_id="ade_data",
        bash_command=f"cd {REPO_DIR} && dvc repro ade_data",
    )
    prepare_t5 = BashOperator(
        task_id="prepare_t5",
        bash_command=f"cd {REPO_DIR} && dvc repro prepare_t5",
    )
    glaucoma_data = BashOperator(
        task_id="glaucoma_data",
        bash_command=f"cd {REPO_DIR} && dvc repro glaucoma_data",
    )
    validate = BashOperator(
        task_id="validate",
        bash_command=f"cd {REPO_DIR} && dvc repro validate",
    )
    data_quality = BashOperator(
        task_id="data_quality",
        bash_command=f"cd {REPO_DIR} && dvc repro data_quality",
    )
    data_report = BashOperator(
        task_id="data_report",
        bash_command=f"cd {REPO_DIR} && dvc repro data_report",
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

    (
        [ade_data, prepare_t5, glaucoma_data]
        >> validate
        >> data_quality
        >> data_report
        >> log_data_report
        >> dvc_push
    )
