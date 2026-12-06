import random

from lablens.splits import resolve_held_out_ids


class _FakeDataset:
    """Minimal stand-in for datasets.Dataset's position-indexed access, iteration and seeded
    shuffle -- just enough of the HF Dataset API resolve_held_out_ids and its callers rely on,
    without requiring the `datasets` package (not in the `dev`/`api` extras CI installs)."""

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


def _make_dataset(n: int) -> _FakeDataset:
    """A synthetic dataset whose `idx` strings are deliberately unrelated to row position --
    reversed and offset, so a position never coincides with its own idx as a string, and some
    idx strings equal a *different* row's position number (to catch the old int-vs-string bug
    specifically: a naive fix comparing idx strings to stringified positions would wrongly
    exclude those rows)."""
    return _FakeDataset({"idx": str(100 + (n - 1 - i)), "marker": i} for i in range(n))


def test_resolve_held_out_ids_maps_positions_to_this_dataset_idx_strings():
    dataset = _make_dataset(10)
    positions = frozenset({0, 3, 7})

    ids = resolve_held_out_ids(dataset, positions)

    assert ids == {dataset[i]["idx"] for i in positions}
    assert ids == {"109", "106", "102"}


def test_exclusion_is_shuffle_invariant():
    """Resolving ids before a shuffle and filtering by idx afterward must exclude exactly the
    rows that were originally at the held-out positions, regardless of shuffle order."""
    dataset = _make_dataset(20)
    positions = frozenset({1, 4, 9, 15})
    excluded_markers = {dataset[i]["marker"] for i in positions}

    for seed in (0, 1, 42, 12345):
        ids = resolve_held_out_ids(dataset, positions)
        shuffled = dataset.shuffle(seed=seed)
        kept_markers = {row["marker"] for row in shuffled if row["idx"] not in ids}
        assert kept_markers == set(range(20)) - excluded_markers


def test_held_out_idx_string_does_not_collide_with_a_differently_positioned_rows_idx():
    """A row whose idx string happens to equal another row's held-out *position* as a string
    must not be excluded -- only the row that actually sits at that position should be."""
    dataset = _FakeDataset(
        [
            {"idx": "3", "marker": 0},
            {"idx": "x1", "marker": 1},
            {"idx": "x2", "marker": 2},
            {"idx": "x3", "marker": 3},
        ]
    )
    positions = frozenset({3})

    ids = resolve_held_out_ids(dataset, positions)

    assert ids == {"x3"}
    assert "3" not in ids
    kept_markers = {row["marker"] for row in dataset if row["idx"] not in ids}
    assert kept_markers == {0, 1, 2}
