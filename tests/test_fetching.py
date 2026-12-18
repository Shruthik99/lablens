from lablens.fetching import FETCH_FAILED, MISS, JsonCache, Progress, format_duration


def test_a_cached_value_is_returned_without_calling_the_loader(tmp_path):
    cache = JsonCache(tmp_path)
    calls = []

    def loader():
        calls.append(1)
        return {"value": 1}

    assert cache.fetch("http://example.test/a", loader) == {"value": 1}
    assert cache.fetch("http://example.test/a", loader) == {"value": 1}
    assert len(calls) == 1, "the second fetch should have been served from disk"


def test_a_none_result_is_cached_too(tmp_path):
    """The case that makes the cache worth having: most MeSH lookups find nothing, so a
    cache that only stored successes would re-query the whole failed majority on resume."""
    cache = JsonCache(tmp_path)
    calls = []

    def loader():
        calls.append(1)

    assert cache.fetch("http://example.test/missing", loader) is None
    assert cache.fetch("http://example.test/missing", loader) is None
    assert len(calls) == 1


def test_an_interrupted_build_resumes_without_touching_the_network(tmp_path):
    """A fresh cache object over the same directory is what a rerun actually looks like."""
    first = JsonCache(tmp_path)
    first.fetch("http://example.test/a", lambda: {"v": "a"})
    first.fetch("http://example.test/b", lambda: {"v": "b"})

    def must_not_run():
        raise AssertionError("a resumed build must not refetch a cached URL")

    resumed = JsonCache(tmp_path)
    assert resumed.fetch("http://example.test/a", must_not_run) == {"v": "a"}
    assert resumed.fetch("http://example.test/b", must_not_run) == {"v": "b"}
    assert resumed.hits == 2


def test_different_urls_do_not_collide(tmp_path):
    cache = JsonCache(tmp_path)
    cache.fetch("http://example.test/a", lambda: "A")
    cache.fetch("http://example.test/b", lambda: "B")
    assert cache.fetch("http://example.test/a", lambda: "wrong") == "A"
    assert cache.fetch("http://example.test/b", lambda: "wrong") == "B"


def test_refresh_ignores_existing_entries_but_rewrites_them(tmp_path):
    JsonCache(tmp_path).fetch("http://example.test/a", lambda: "old")
    refreshing = JsonCache(tmp_path, refresh=True)
    assert refreshing.fetch("http://example.test/a", lambda: "new") == "new"
    assert JsonCache(tmp_path).fetch("http://example.test/a", lambda: "wrong") == "new"


def test_a_disabled_cache_always_calls_the_loader(tmp_path):
    cache = JsonCache(None)
    calls = []
    for _ in range(3):
        cache.fetch("http://example.test/a", lambda: calls.append(1))
    assert len(calls) == 3
    assert not cache.enabled


def test_an_unreadable_entry_is_treated_as_absent(tmp_path):
    """A half-written entry from an interrupted run must not be read back as real."""
    cache = JsonCache(tmp_path)
    cache.fetch("http://example.test/a", lambda: "good")
    corrupted = next(tmp_path.glob("*.json"))
    corrupted.write_text("{not json", encoding="utf-8")

    assert JsonCache(tmp_path).fetch("http://example.test/a", lambda: "refetched") == "refetched"


def test_get_distinguishes_a_miss_from_a_cached_none(tmp_path):
    cache = JsonCache(tmp_path)
    assert cache.get("http://example.test/never") is MISS
    cache.put("http://example.test/none", None)
    assert cache.get("http://example.test/none") is None


def test_cache_stats_count_hits_and_misses(tmp_path):
    cache = JsonCache(tmp_path)
    cache.fetch("http://example.test/a", lambda: 1)
    cache.fetch("http://example.test/a", lambda: 1)
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["writes"] == 1


# --- progress --------------------------------------------------------------------------------


def test_progress_reports_every_n_items_and_estimates_what_is_left():
    lines = []
    progress = Progress(1000, "mesh", every=500, emit=lines.append)
    for _ in range(1000):
        progress.advance()
    progress.finish()

    # Two interim reports (at 500; 1000 is the final, not an interim) plus the summary.
    assert len(lines) == 2
    assert "mesh: 500/1000 (50%)" in lines[0]
    assert "eta" in lines[0]
    assert "1000/1000 done in" in lines[1]


def test_progress_is_quiet_below_the_reporting_interval():
    lines = []
    progress = Progress(10, "mesh", every=500, emit=lines.append)
    for _ in range(10):
        progress.advance()
    assert lines == []


def test_progress_handles_an_empty_workload():
    lines = []
    Progress(0, "mesh", emit=lines.append).finish()
    assert "0/0" in lines[0]


def test_format_duration_is_compact_at_every_scale():
    assert format_duration(45) == "45s"
    assert format_duration(151) == "2m31s"
    assert format_duration(3780) == "1h03m"
    assert format_duration(-1) == "0s"


# --- fetch failures are never cached ---------------------------------------------------------


def test_a_failed_fetch_is_not_cached_so_a_later_run_retries_it(tmp_path):
    """The distinction the sentinel exists for: a transient connection reset must not be
    written to disk as though it were a fact about the vocabulary."""
    cache = JsonCache(tmp_path)
    assert cache.fetch("http://example.test/flaky", lambda: FETCH_FAILED) is FETCH_FAILED
    assert list(tmp_path.glob("*.json")) == [], "a failure must leave nothing on disk"

    # A later run asks again, and this time it succeeds.
    assert JsonCache(tmp_path).fetch("http://example.test/flaky", lambda: {"ok": True}) == {
        "ok": True
    }


def test_a_failure_and_a_genuine_absence_are_recorded_differently(tmp_path):
    cache = JsonCache(tmp_path)
    cache.fetch("http://example.test/absent", lambda: None)
    cache.fetch("http://example.test/failed", lambda: FETCH_FAILED)

    resumed = JsonCache(tmp_path)
    # The absence is remembered...
    assert resumed.fetch("http://example.test/absent", lambda: "should not run") is None
    # ...the failure is not.
    assert resumed.fetch("http://example.test/failed", lambda: "retried") == "retried"


def test_failures_are_counted_in_cache_stats(tmp_path):
    cache = JsonCache(tmp_path)
    cache.fetch("http://example.test/a", lambda: FETCH_FAILED)
    cache.fetch("http://example.test/b", lambda: FETCH_FAILED)
    cache.fetch("http://example.test/c", lambda: "fine")
    stats = cache.stats()
    assert stats["failures"] == 2
    assert stats["writes"] == 1


def test_failures_are_counted_even_with_the_cache_disabled():
    cache = JsonCache(None)
    assert cache.fetch("http://example.test/a", lambda: FETCH_FAILED) is FETCH_FAILED
    assert cache.stats()["failures"] == 1
