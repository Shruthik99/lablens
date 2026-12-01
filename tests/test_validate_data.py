import json

from lablens.validate_data import (
    validate_ade_sentences,
    validate_ade_split,
    validate_glaucoma_sentences,
    validate_t5_file,
)


def _write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_validate_t5_file_passes_for_well_formed_lines(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_lines(
        path,
        [
            json.dumps({"input": "note text", "target": "drug: metformin | strength: 500 mg"}),
            json.dumps({"input": "note text", "target": "none"}),
        ],
    )

    assert validate_t5_file(path) == []


def test_validate_t5_file_flags_missing_target(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_lines(path, [json.dumps({"input": "note text"})])

    violations = validate_t5_file(path)

    assert len(violations) == 1
    assert "missing or empty 'target'" in violations[0]


def test_validate_t5_file_flags_unparseable_target(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_lines(path, [json.dumps({"input": "note text", "target": "not a valid target"})])

    violations = validate_t5_file(path)

    assert len(violations) == 1
    assert "does not parse" in violations[0]


def test_validate_t5_file_flags_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.jsonl"

    violations = validate_t5_file(path)

    assert len(violations) == 1
    assert "does not exist" in violations[0]


def test_validate_ade_sentences_passes_for_well_formed_records(tmp_path):
    path = tmp_path / "sentences.jsonl"
    _write_lines(
        path,
        [
            json.dumps(
                {"id": 0, "text": "A reaction occurred.", "drugs": ["aspirin"], "dosages": []}
            )
        ],
    )

    assert validate_ade_sentences(path) == []


def test_validate_ade_sentences_flags_empty_text(tmp_path):
    path = tmp_path / "sentences.jsonl"
    _write_lines(path, [json.dumps({"id": 0, "text": "  ", "drugs": [], "dosages": []})])

    violations = validate_ade_sentences(path)

    assert len(violations) == 1
    assert "empty 'text'" in violations[0]


def test_validate_ade_sentences_flags_missing_field(tmp_path):
    path = tmp_path / "sentences.jsonl"
    _write_lines(path, [json.dumps({"id": 0, "text": "A reaction occurred.", "drugs": []})])

    violations = validate_ade_sentences(path)

    assert len(violations) == 1
    assert "missing field 'dosages'" in violations[0]


def test_validate_ade_split_passes_when_disjoint(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"dev_ids": [0, 1], "test_ids": [2, 3]}), encoding="utf-8")

    assert validate_ade_split(path) == []


def test_validate_ade_split_flags_overlap(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"dev_ids": [0, 1, 2], "test_ids": [2, 3]}), encoding="utf-8")

    violations = validate_ade_split(path)

    assert len(violations) == 1
    assert "overlap" in violations[0]
    assert "[2]" in violations[0]


def test_validate_glaucoma_sentences_passes_for_well_formed_records(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    _write_lines(
        path,
        [
            json.dumps(
                {
                    "source_line": 1,
                    "text": "Latanoprost qhs OU.",
                    "labels": [[0, 11, "DRUG"]],
                    "was_repaired": False,
                }
            )
        ],
    )

    assert validate_glaucoma_sentences(path) == []


def test_validate_glaucoma_sentences_flags_missing_field(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    _write_lines(path, [json.dumps({"source_line": 1, "text": "Latanoprost qhs OU."})])

    violations = validate_glaucoma_sentences(path)

    assert len(violations) == 1
    assert "missing field 'labels'" in violations[0]


def test_validate_glaucoma_sentences_flags_empty_text(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    _write_lines(path, [json.dumps({"source_line": 1, "text": "  ", "labels": []})])

    violations = validate_glaucoma_sentences(path)

    assert len(violations) == 1
    assert "empty 'text'" in violations[0]


def test_validate_glaucoma_sentences_flags_out_of_bounds_span(tmp_path):
    path = tmp_path / "sentences_original.jsonl"
    _write_lines(
        path,
        [
            json.dumps(
                {
                    "source_line": 1,
                    "text": "Latanoprost qhs OU.",
                    "labels": [[0, 50, "DRUG"]],
                }
            )
        ],
    )

    violations = validate_glaucoma_sentences(path)

    assert len(violations) == 1
    assert "out-of-bounds label span" in violations[0]


def test_validate_glaucoma_sentences_flags_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.jsonl"

    violations = validate_glaucoma_sentences(path)

    assert len(violations) == 1
    assert "does not exist" in violations[0]
