import random

from lablens.note_dedup import DedupStats, content_key, resolve_duplicate_ids


class _FakeDataset:
    """Minimal stand-in for datasets.Dataset's iteration and seeded shuffle -- the same
    stub tests/test_splits.py uses, for the same reason (the `datasets` package isn't in
    the dev/api extras CI installs)."""

    def __init__(self, rows):
        self._rows = list(rows)

    def __getitem__(self, position):
        return self._rows[position]

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)

    def shuffle(self, seed):
        rows = list(self._rows)
        random.Random(seed).shuffle(rows)
        return _FakeDataset(rows)


# --- content_key ---


def test_content_key_ignores_case_and_whitespace_differences():
    assert content_key("Take Aspirin  81 mg\n daily") == content_key("take aspirin 81 mg daily")


def test_content_key_keeps_punctuation_so_decimal_doses_never_merge():
    """The normalization deliberately stops at casefold + whitespace. Stripping punctuation
    would collapse "2.5 mg" onto "25 mg" -- two different prescriptions -- and silently drop
    one of them from the pool as a duplicate."""
    assert content_key("lisinopril 2.5 mg daily") != content_key("lisinopril 25 mg daily")


def test_content_key_treats_a_literal_backslash_n_as_whitespace():
    """Some notes encode line breaks as the two characters "\\n" rather than a newline (see
    prepare_t5_data._fix_literal_newlines); the same note under both encodings is one note."""
    assert content_key("line one\\nline two") == content_key("line one\nline two")


def test_content_key_distinguishes_genuinely_different_notes():
    assert content_key("patient on metformin") != content_key("patient on metoprolol")


# --- resolve_duplicate_ids ---


def _dataset(*notes):
    return _FakeDataset({"idx": f"id{i}", "note": note} for i, note in enumerate(notes))


def test_resolve_duplicate_ids_is_empty_when_every_note_is_unique():
    dataset = _dataset("alpha", "beta", "gamma")

    assert resolve_duplicate_ids(dataset) == frozenset()


def test_resolve_duplicate_ids_drops_every_copy_but_the_first_position():
    dataset = _dataset("alpha", "beta", "ALPHA", "gamma", "alpha  ")

    dropped = resolve_duplicate_ids(dataset)

    assert dropped == {"id2", "id4"}


def test_representative_is_the_first_position_not_the_first_row_iterated():
    """The sampler reads the pool shuffled and the pool scan reads it unshuffled. Resolving
    before the shuffle is what makes both keep the SAME representative; a "first one wins"
    rule applied while iterating would pick whichever copy the shuffle happened to surface
    first, and the sampled pool would stop matching the described pool."""
    dataset = _dataset("alpha", "beta", "alpha", "gamma", "beta")
    dropped = resolve_duplicate_ids(dataset)

    for seed in (0, 1, 42, 12345):
        kept = {row["idx"] for row in dataset.shuffle(seed=seed) if row["idx"] not in dropped}
        assert kept == {"id0", "id1", "id3"}


def test_resolve_duplicate_ids_records_counts_and_a_group_size_histogram():
    dataset = _dataset("alpha", "beta", "alpha", "gamma", "alpha", "beta")
    stats = DedupStats()

    dropped = resolve_duplicate_ids(dataset, stats=stats)

    assert len(dropped) == 3
    assert stats.total_notes == 6
    assert stats.unique_notes == 3
    assert stats.duplicates_dropped == 3
    # one group of 3 (alpha), one of 2 (beta), one of 1 (gamma)
    assert dict(stats.group_size_counts) == {3: 1, 2: 1, 1: 1}
    assert stats.largest_group == 3


def test_dedup_stats_report_is_counts_only():
    stats = DedupStats()
    resolve_duplicate_ids(_dataset("alpha", "alpha"), stats=stats)

    report = stats.as_report()

    assert report["before"] == 2
    assert report["after"] == 1
    assert report["duplicates_dropped"] == 1
    assert report["group_size_counts"] == {"2": 1}
    # Every value is a count, a label or a documented policy string -- never note text.
    assert "alpha" not in repr(report)


def test_largest_group_is_zero_for_an_empty_pool():
    stats = DedupStats()
    assert resolve_duplicate_ids(_FakeDataset([]), stats=stats) == frozenset()
    assert stats.largest_group == 0
