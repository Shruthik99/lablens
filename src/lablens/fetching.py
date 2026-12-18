"""Shared helpers for the offline build scripts: a resumable response cache and progress
reporting with an estimate of time remaining.

Both exist because the reference-corpus build makes thousands of NLM requests and a build
that cannot be interrupted safely, or that prints nothing for an hour, is unusable in
practice.

`JsonCache` is content-addressed by request URL and **caches "no result" outcomes too**.
That matters more than it sounds: most MeSH descriptor lookups find nothing, so a cache that
only stored successes would re-query the entire failed majority on every resume and barely
help at all.

Build-time only. Nothing here is on the request path, and the cache holds public vocabulary
responses -- drug and term names -- never document text or patient data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Distinguishes "not in the cache" from a cached value that happens to be None. A cached
# None is a real, useful answer -- it is how a known-absent MeSH descriptor is remembered.
MISS = object()

# Returned by a loader whose fetch failed after every retry, as opposed to one that
# successfully learned the answer is "nothing". The difference matters: a None is cached so
# the build never asks again, while a FETCH_FAILED is deliberately NOT cached, so a later
# run retries the term instead of inheriting a transient network blip as though it were a
# fact about the vocabulary.
FETCH_FAILED = object()

DEFAULT_PROGRESS_EVERY = 500


def format_duration(seconds: float) -> str:
    """Compact human duration: "45s", "2m31s", "1h03m"."""
    seconds = max(int(seconds), 0)
    if seconds < 60:
        return f"{seconds}s"
    minutes, remainder = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{remainder:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


class JsonCache:
    """On-disk cache of fetched JSON, keyed by the request URL.

    `directory=None` disables it entirely. `refresh=True` ignores existing entries but still
    writes fresh ones, so a stale corpus can be rebuilt without deleting files by hand.
    """

    def __init__(self, directory: Path | None, *, refresh: bool = False) -> None:
        self.directory = directory
        self.refresh = refresh
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.failures = 0
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        return self.directory / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"

    def get(self, key: str) -> Any:
        """The cached payload, or `MISS`."""
        if not self.enabled or self.refresh:
            return MISS
        try:
            # The parse must stay inside the try: a truncated entry from an interrupted
            # write parses, not reads, as the failure, and the whole point of the cache is
            # to survive an interrupted build rather than crash the next one.
            record = json.loads(self._path(key).read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.misses += 1
            return MISS
        except (OSError, json.JSONDecodeError):
            logger.debug("discarding an unreadable cache entry")
            self.misses += 1
            return MISS
        self.hits += 1
        return record.get("payload")

    def put(self, key: str, payload: Any) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        record = {"url": key, "fetched_at": time.time(), "payload": payload}
        # Write to a temporary file and replace, so an interrupt cannot leave a half-written
        # entry that a later run would read as real.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
        self.writes += 1

    def fetch(self, key: str, loader: Callable[[], Any]) -> Any:
        """Return the cached payload for `key`, else call `loader()` and cache its result.

        `loader` returning None is cached like any other value -- that is the negative
        caching the module docstring describes. `loader` returning `FETCH_FAILED` is
        counted and returned but **never written**, so the next run retries it.
        """
        cached = self.get(key)
        if cached is not MISS:
            return cached
        value = loader()
        if value is FETCH_FAILED:
            self.failures += 1
            return value
        self.put(key, value)
        return value

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "failures": self.failures,
        }


class Progress:
    """Periodic progress for a long loop: done, percent, elapsed, and an ETA.

    The ETA is a linear extrapolation from the average rate so far, which is honest for the
    uniform per-item work these builds do. It is reported, not relied on.
    """

    def __init__(
        self,
        total: int,
        label: str,
        *,
        every: int = DEFAULT_PROGRESS_EVERY,
        emit: Callable[[str], None] = print,
    ) -> None:
        self.total = total
        self.label = label
        self.every = max(every, 1)
        self.emit = emit
        self.done = 0
        self._started = time.monotonic()

    def advance(self, n: int = 1) -> None:
        self.done += n
        if self.done % self.every == 0 and self.done < self.total:
            self.emit(self._line())

    def finish(self) -> None:
        self.emit(self._line(final=True))

    def _line(self, *, final: bool = False) -> str:
        elapsed = time.monotonic() - self._started
        percent = (100 * self.done / self.total) if self.total else 100.0
        if final:
            return f"  {self.label}: {self.done}/{self.total} done in {format_duration(elapsed)}"
        rate = self.done / elapsed if elapsed > 0 else 0
        remaining = (self.total - self.done) / rate if rate > 0 else 0
        return (
            f"  {self.label}: {self.done}/{self.total} ({percent:.0f}%) "
            f"elapsed {format_duration(elapsed)} eta {format_duration(remaining)}"
        )
