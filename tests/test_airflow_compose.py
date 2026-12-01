"""Guards the Airflow compose topology against localhost drift.

Airflow 3 task runners reach the API server's execution API over HTTP. Under
LocalExecutor tasks run inside the scheduler container, so a localhost URL is refused
and tasks die at "Pre Execute" before the command runs. Needs no airflow import, so
unlike tests/test_airflow_dag.py this runs in CI.
"""

from pathlib import Path

import yaml

COMPOSE_PATH = Path(__file__).resolve().parents[1] / "airflow" / "docker-compose.yml"


def _load_compose():
    return yaml.safe_load(COMPOSE_PATH.read_text())


def test_execution_api_url_points_at_apiserver():
    url = _load_compose()["x-airflow-common"]["environment"][
        "AIRFLOW__CORE__EXECUTION_API_SERVER_URL"
    ]
    assert "airflow-apiserver" in url
    assert "localhost" not in url
    assert url.rstrip("/").endswith("/execution")


def test_apiserver_service_name_matches_execution_api_url():
    # A rename of the service would otherwise silently reintroduce the outage.
    assert "airflow-apiserver" in _load_compose()["services"]
