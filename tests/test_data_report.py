import json

from lablens.data_report import compute_glaucoma_stats


def _write_lines(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_compute_glaucoma_stats_counts_labels_and_sentences_with_and_without_medications(tmp_path):
    original = tmp_path / "sentences_original.jsonl"
    deduplicated = tmp_path / "sentences_deduplicated.jsonl"
    records = [
        {"source_line": 1, "text": "a", "labels": [[0, 1, "DRUG"], [0, 1, "ROUTE"]]},
        {"source_line": 2, "text": "b", "labels": []},
    ]
    _write_lines(original, records)
    _write_lines(deduplicated, records)

    stats = compute_glaucoma_stats(original, deduplicated)

    assert stats["total_sentences"] == 2
    assert stats["sentences_with_medications"] == 1
    assert stats["sentences_without_medications"] == 1
    assert stats["label_counts"] == {"DRUG": 1, "ROUTE": 1}
    assert stats["label_names_found"] == ["DRUG", "ROUTE"]
    assert stats["avg_labels_per_sentence"] == 1.0


def test_compute_glaucoma_stats_counts_duplicate_and_conflict_groups(tmp_path):
    original = tmp_path / "sentences_original.jsonl"
    deduplicated = tmp_path / "sentences_deduplicated.jsonl"
    _write_lines(
        original,
        [
            {"source_line": 1, "text": "Repeated.", "labels": [[0, 1, "DRUG"]]},
            {"source_line": 2, "text": "Repeated.", "labels": [[0, 1, "DRUG"]]},
            {"source_line": 3, "text": "Conflicting.", "labels": [[0, 1, "DRUG"]]},
            {"source_line": 4, "text": "Conflicting.", "labels": [[0, 1, "ROUTE"]]},
        ],
    )
    _write_lines(
        deduplicated,
        [
            {
                "source_line": 1,
                "text": "Repeated.",
                "labels": [[0, 1, "DRUG"]],
                "duplicate_of_lines": [2],
            },
            {
                "source_line": 3,
                "text": "Conflicting.",
                "labels": [[0, 1, "DRUG"]],
                "conflict_group_size": 2,
                "conflict_variant_index": 0,
            },
            {
                "source_line": 4,
                "text": "Conflicting.",
                "labels": [[0, 1, "ROUTE"]],
                "conflict_group_size": 2,
                "conflict_variant_index": 1,
            },
        ],
    )

    stats = compute_glaucoma_stats(original, deduplicated)

    assert stats["deduplicated_total"] == 3
    assert stats["duplicate_groups_collapsed"] == 1
    assert stats["conflicting_groups"] == 1
