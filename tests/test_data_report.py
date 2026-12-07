import json

from lablens.data_report import compute_glaucoma_stats, compute_synthetic_stats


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


def test_compute_synthetic_stats_counts_documents_and_reads_the_manifest(tmp_path):
    train = tmp_path / "documents_train.jsonl"
    test = tmp_path / "documents_test.jsonl"
    invariance = tmp_path / "invariance.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_lines(
        train,
        [
            {
                "family": "discharge_numbered_list",
                "medications": [{"drug": "aspirin"}],
                "non_prescriptions": [],
            }
        ],
    )
    _write_lines(
        test,
        [{"family": "soap_plan", "medications": [], "non_prescriptions": [{"kind": "allergy"}]}],
    )
    _write_lines(
        invariance,
        [
            {
                "invariance_group": "synth-invariance-0000",
                "medications": [],
                "non_prescriptions": [],
            },
            {
                "invariance_group": "synth-invariance-0000",
                "medications": [],
                "non_prescriptions": [],
            },
        ],
    )
    manifest.write_text(json.dumps({"seed": 42, "pool_sha256": "abc123"}), encoding="utf-8")

    stats = compute_synthetic_stats(train, test, invariance, manifest)

    assert stats["train"] == {
        "documents": 1,
        "total_medications": 1,
        "total_non_prescriptions": 0,
        "by_family": {"discharge_numbered_list": 1},
    }
    assert stats["test"]["total_non_prescriptions"] == 1
    assert stats["invariance"] == {"documents": 2, "groups": 1}
    assert stats["seed"] == 42
    assert stats["pool_sha256"] == "abc123"
