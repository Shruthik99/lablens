"""Note indexes reserved for evaluation across the project.

These come from the pilot gold-labeling set and must never be used for training.
"""

from typing import Any

HELD_OUT_NOTE_INDEXES = frozenset(
    {
        10611,
        4943,
        12937,
        21329,
        1582,
        2373,
        26911,
        17559,
        3084,
        19096,
        1900,
        29809,
        16627,
        7035,
        1228,
        2816,
        14209,
        13702,
        2289,
        7886,
        2972,
        18056,
        13910,
        1936,
        27094,
    }
)


def resolve_held_out_ids(
    dataset: Any, positions: frozenset[int] = HELD_OUT_NOTE_INDEXES
) -> frozenset[str]:
    """Resolve HELD_OUT_NOTE_INDEXES (row positions in the dataset's original, unshuffled
    load order) to this dataset's string `idx` ids.

    Call this on `dataset` immediately after `load_dataset(...)` and before any `.shuffle()`:
    a position is only meaningful against unshuffled load order (`dataset[i]` is a stable,
    position-keyed lookup), but the idx strings this returns travel with their row through a
    shuffle, so callers can filter correctly afterwards with `row["idx"] in these ids` no
    matter what order iteration later visits rows in.
    """
    return frozenset(dataset[i]["idx"] for i in positions)
