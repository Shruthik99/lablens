"""Slack failure alerting for the Airflow data pipeline, via an incoming webhook (plain
urllib -- no new HTTP-client dependency).

Wired in as every task's on_failure_callback (airflow/dags/lablens_data_pipeline.py, via
default_args), so a plain infra failure and a data-quality anomaly caught by
validate_data.py (which fails validate's task the same way) both trigger the same alert.

Never logs the webhook URL itself, anywhere -- not in the missing-URL warning (there's no URL
to log in that branch), and not in the failed-post warning (post_to_slack's own raised
exceptions never carry the URL in their message either; see post_to_slack's docstring). The
exception summary is truncated as a defense-in-depth measure on top of validate_data.py/the
DVC stage scripts' existing discipline of never putting document/sentence text into an
exception message -- this module does not re-derive that guarantee, it assumes it.

Runnable standalone (e.g. `make alert-test`, inside the Airflow container where
SLACK_WEBHOOK_URL is already loaded from airflow/.env) as: python -m lablens.alerts
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any
from urllib.parse import quote

logger = logging.getLogger(__name__)

SLACK_WEBHOOK_URL_ENV = "SLACK_WEBHOOK_URL"
LOG_BASE_URL_ENV = "AIRFLOW_LOG_BASE_URL"
DEFAULT_LOG_BASE_URL = "http://localhost:8080"
MAX_EXCEPTION_CHARS = 300
DEFAULT_TIMEOUT_SECONDS = 10.0


def truncate_exception(text: str, limit: int = MAX_EXCEPTION_CHARS) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "... (truncated)"


def build_task_log_url(
    base_url: str, *, dag_id: str, run_id: str, task_id: str, try_number: int
) -> str:
    """Airflow 3's task-instance-details UI route. Revisit this one function if the pinned
    Airflow version's UI uses a different path."""
    return (
        f"{base_url.rstrip('/')}/dags/{quote(dag_id)}/runs/{quote(run_id)}"
        f"/tasks/{quote(task_id)}?try_number={try_number}"
    )


def build_slack_message(
    *,
    dag_id: str,
    task_id: str,
    run_id: str,
    try_number: int,
    log_url: str,
    exception_summary: str,
) -> dict[str, str]:
    text = (
        ":rotating_light: *Airflow task failed*\n"
        f"*DAG*: `{dag_id}`    *Task*: `{task_id}`\n"
        f"*Run*: `{run_id}`    *Try*: {try_number}\n"
        f"*Log*: {log_url}\n"
        f"*Error*: ```{exception_summary}```"
    )
    return {"text": text}


def post_to_slack(
    webhook_url: str, payload: dict[str, Any], *, timeout: float = DEFAULT_TIMEOUT_SECONDS
) -> None:
    """POST `payload` as JSON to a Slack incoming webhook. Raises
    urllib.error.URLError/HTTPError (or a socket timeout) on failure -- callers decide
    whether to swallow it. Never wraps the raised exception with a message that includes
    `webhook_url`; urllib's own HTTPError/URLError __str__ forms (code+msg, reason) don't
    include the URL either, so logging str(exc) anywhere downstream is safe."""
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        webhook_url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def send_alert(
    *,
    dag_id: str,
    task_id: str,
    run_id: str,
    try_number: int,
    exception_text: str,
    webhook_url: str | None = None,
    log_base_url: str | None = None,
) -> None:
    """Post one Slack failure alert. The one function both the real on_failure_callback and
    `make alert-test` call. Never raises: an unset/blank webhook URL logs a warning (naming
    the env var, never a URL) and returns; a failed post is logged as a warning and
    swallowed."""
    url = webhook_url if webhook_url is not None else os.environ.get(SLACK_WEBHOOK_URL_ENV, "")
    if not url:
        logger.warning(
            "%s is not set; skipping Slack failure alert for %s.%s (run_id=%s)",
            SLACK_WEBHOOK_URL_ENV,
            dag_id,
            task_id,
            run_id,
        )
        return

    base_url = (
        log_base_url
        if log_base_url is not None
        else os.environ.get(LOG_BASE_URL_ENV, DEFAULT_LOG_BASE_URL)
    )
    log_url = build_task_log_url(
        base_url, dag_id=dag_id, run_id=run_id, task_id=task_id, try_number=try_number
    )
    message = build_slack_message(
        dag_id=dag_id,
        task_id=task_id,
        run_id=run_id,
        try_number=try_number,
        log_url=log_url,
        exception_summary=truncate_exception(exception_text),
    )

    try:
        post_to_slack(url, message)
    except Exception as exc:  # noqa: BLE001 -- alerting must never fail the task
        logger.warning(
            "Failed to post Slack failure alert for %s.%s (run_id=%s): %s",
            dag_id,
            task_id,
            run_id,
            exc,
        )


def on_task_failure_alert(context: dict[str, Any]) -> None:
    """Airflow on_failure_callback, wired via default_args so every task in the DAG gets it.
    Never raises -- a context-shape surprise must not affect task state, which is already
    "failed" by the time this runs."""
    try:
        task_instance = context.get("task_instance") or context["ti"]
        exception = context.get("exception")
        send_alert(
            dag_id=task_instance.dag_id,
            task_id=task_instance.task_id,
            run_id=task_instance.run_id,
            try_number=task_instance.try_number,
            exception_text=str(exception) if exception is not None else "(no exception captured)",
        )
    except Exception:  # noqa: BLE001 -- alerting must never fail the task
        logger.warning("Slack failure-alert callback itself raised an error; skipping")


def main(argv: list[str] | None = None) -> None:
    """`make alert-test`'s entry point: sends one test message via send_alert, the identical
    function the real callback uses, reading SLACK_WEBHOOK_URL from the environment."""
    del argv
    logging.basicConfig(level=logging.INFO)
    send_alert(
        dag_id="alert-test",
        task_id="alert-test",
        run_id="manual-test",
        try_number=1,
        exception_text="This is a test alert sent by `make alert-test` -- no real task failed.",
    )
    print(
        "Sent test alert via send_alert() (or logged a warning above if "
        f"{SLACK_WEBHOOK_URL_ENV} is unset or unreachable)."
    )


if __name__ == "__main__":
    main()
