"""Tests for lablens.alerts. The HTTP call (urllib) is always mocked/stubbed -- no real
network access, and the webhook URL (when one is used at all) is always a fake placeholder,
never a real secret.
"""

from unittest.mock import MagicMock

from lablens import alerts

FAKE_WEBHOOK_URL = "https://hooks.slack.example/T000/B000/fakefakefakefakefakefake"


# --- post_to_slack: the actual HTTP call, mocked ---


def test_post_to_slack_posts_json_to_the_given_url(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["data"] = request.data
        captured["timeout"] = timeout
        return MagicMock(__enter__=lambda s: s, __exit__=lambda *a: None, read=lambda: b"ok")

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_urlopen)

    alerts.post_to_slack(FAKE_WEBHOOK_URL, {"text": "hello"})

    assert captured["url"] == FAKE_WEBHOOK_URL
    assert captured["method"] == "POST"
    assert b"hello" in captured["data"]


def test_post_to_slack_propagates_failure(monkeypatch):
    def failing_urlopen(request, timeout=None):
        raise OSError("boom")

    monkeypatch.setattr(alerts.urllib.request, "urlopen", failing_urlopen)

    try:
        alerts.post_to_slack(FAKE_WEBHOOK_URL, {"text": "hello"})
    except OSError:
        pass
    else:
        raise AssertionError("expected post_to_slack to propagate the failure")


# --- truncate_exception ---


def test_truncate_exception_leaves_short_text_untouched():
    assert alerts.truncate_exception("short error") == "short error"


def test_truncate_exception_shortens_long_text():
    long_text = "x" * 1000
    truncated = alerts.truncate_exception(long_text, limit=50)
    assert truncated == "x" * 50 + "... (truncated)"


def test_truncate_exception_strips_whitespace():
    assert alerts.truncate_exception("  padded  \n") == "padded"


# --- build_task_log_url ---


def test_build_task_log_url_contains_all_identifiers():
    url = alerts.build_task_log_url(
        "http://localhost:8080",
        dag_id="lablens_data_pipeline",
        run_id="scheduled__2026-01-01T00:00:00+00:00",
        task_id="validate",
        try_number=2,
    )
    assert url.startswith("http://localhost:8080/dags/lablens_data_pipeline/")
    assert "validate" in url
    assert "try_number=2" in url


def test_build_task_log_url_strips_trailing_slash_on_base():
    url = alerts.build_task_log_url(
        "http://localhost:8080/", dag_id="d", run_id="r", task_id="t", try_number=1
    )
    assert "//dags" not in url


# --- build_slack_message ---


def test_build_slack_message_includes_all_fields():
    message = alerts.build_slack_message(
        dag_id="lablens_data_pipeline",
        task_id="validate",
        run_id="run-1",
        try_number=2,
        log_url="http://localhost:8080/dags/lablens_data_pipeline/runs/run-1/tasks/validate",
        exception_summary="ValueError: boom",
    )
    text = message["text"]
    assert "lablens_data_pipeline" in text
    assert "validate" in text
    assert "run-1" in text
    assert "2" in text
    assert "http://localhost:8080" in text
    assert "ValueError: boom" in text


# --- send_alert: missing URL ---


def test_send_alert_skips_and_warns_when_url_missing(monkeypatch, caplog):
    monkeypatch.delenv(alerts.SLACK_WEBHOOK_URL_ENV, raising=False)
    called = []
    monkeypatch.setattr(alerts, "post_to_slack", lambda *a, **k: called.append((a, k)))

    with caplog.at_level("WARNING"):
        alerts.send_alert(dag_id="d", task_id="t", run_id="r", try_number=1, exception_text="boom")

    assert called == []
    assert any(alerts.SLACK_WEBHOOK_URL_ENV in record.message for record in caplog.records)


def test_send_alert_skips_when_url_is_blank_string(monkeypatch):
    called = []
    monkeypatch.setattr(alerts, "post_to_slack", lambda *a, **k: called.append(True))

    alerts.send_alert(
        dag_id="d", task_id="t", run_id="r", try_number=1, exception_text="boom", webhook_url=""
    )

    assert called == []


# --- send_alert: posts expected payload when URL present ---


def test_send_alert_posts_expected_payload_via_post_to_slack(monkeypatch):
    captured = {}

    def fake_post(webhook_url, payload, **kwargs):
        captured["url"] = webhook_url
        captured["payload"] = payload

    monkeypatch.setattr(alerts, "post_to_slack", fake_post)

    alerts.send_alert(
        dag_id="lablens_data_pipeline",
        task_id="validate",
        run_id="run-1",
        try_number=1,
        exception_text="boom",
        webhook_url=FAKE_WEBHOOK_URL,
    )

    assert captured["url"] == FAKE_WEBHOOK_URL
    assert "validate" in captured["payload"]["text"]
    assert "boom" in captured["payload"]["text"]


# --- send_alert: never raises, never logs the URL ---


def test_send_alert_swallows_post_failure_without_raising(monkeypatch):
    def failing_post(*args, **kwargs):
        raise OSError("network down")

    monkeypatch.setattr(alerts, "post_to_slack", failing_post)

    # Must not raise.
    alerts.send_alert(
        dag_id="d",
        task_id="t",
        run_id="r",
        try_number=1,
        exception_text="boom",
        webhook_url=FAKE_WEBHOOK_URL,
    )


def test_send_alert_never_logs_the_webhook_url_on_post_failure(monkeypatch, caplog):
    def failing_post(*args, **kwargs):
        raise OSError("network down")

    monkeypatch.setattr(alerts, "post_to_slack", failing_post)

    with caplog.at_level("WARNING"):
        alerts.send_alert(
            dag_id="d",
            task_id="t",
            run_id="r",
            try_number=1,
            exception_text="boom",
            webhook_url=FAKE_WEBHOOK_URL,
        )

    for record in caplog.records:
        assert FAKE_WEBHOOK_URL not in record.message
        assert "hooks.slack.example" not in record.message


# --- on_task_failure_alert: Airflow context handling ---


class _FakeTaskInstance:
    def __init__(self, dag_id, task_id, run_id, try_number):
        self.dag_id = dag_id
        self.task_id = task_id
        self.run_id = run_id
        self.try_number = try_number


def test_on_task_failure_alert_extracts_context_and_calls_send_alert(monkeypatch):
    captured = {}
    monkeypatch.setattr(alerts, "send_alert", lambda **kwargs: captured.update(kwargs))

    context = {
        "task_instance": _FakeTaskInstance("lablens_data_pipeline", "validate", "run-1", 2),
        "exception": ValueError("bad span"),
    }
    alerts.on_task_failure_alert(context)

    assert captured["dag_id"] == "lablens_data_pipeline"
    assert captured["task_id"] == "validate"
    assert captured["run_id"] == "run-1"
    assert captured["try_number"] == 2
    assert "bad span" in captured["exception_text"]


def test_on_task_failure_alert_falls_back_to_ti_key(monkeypatch):
    captured = {}
    monkeypatch.setattr(alerts, "send_alert", lambda **kwargs: captured.update(kwargs))

    context = {"ti": _FakeTaskInstance("d", "t", "r", 1), "exception": None}
    alerts.on_task_failure_alert(context)

    assert captured["dag_id"] == "d"
    assert captured["exception_text"] == "(no exception captured)"


def test_on_task_failure_alert_never_raises_on_malformed_context():
    # Missing both "task_instance" and "ti" -- must not raise.
    alerts.on_task_failure_alert({})
