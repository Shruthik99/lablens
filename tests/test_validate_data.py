import json

from lablens.validate_data import (
    validate_ade_sentences,
    validate_ade_split,
    validate_glaucoma_sentences,
    validate_mixed_is_superset_of_real,
    validate_synthetic_documents,
    validate_synthetic_manifest,
    validate_t5_file,
    validate_t5_split_disjoint,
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


def _write_split(tmp_path, train_inputs, val_inputs):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    _write_lines(train, [json.dumps({"input": t, "target": "none"}) for t in train_inputs])
    _write_lines(val, [json.dumps({"input": t, "target": "none"}) for t in val_inputs])
    return train, val


def test_validate_t5_split_disjoint_passes_for_disjoint_splits(tmp_path):
    train, val = _write_split(tmp_path, ["note a", "note b"], ["note c"])

    assert validate_t5_split_disjoint(train, val) == []


def test_validate_t5_split_disjoint_flags_a_shared_example(tmp_path):
    train, val = _write_split(tmp_path, ["note a", "note b"], ["note c", "note b"])

    violations = validate_t5_split_disjoint(train, val)

    assert len(violations) == 1
    assert "val.jsonl:2" in violations[0]
    assert "train.jsonl:2" in violations[0]


def test_validate_t5_split_disjoint_ignores_case_and_whitespace(tmp_path):
    """Same note, different spacing/case is still the same note in both splits."""
    train, val = _write_split(tmp_path, ["Note  A"], ["note a"])

    assert len(validate_t5_split_disjoint(train, val)) == 1


def test_validate_t5_split_disjoint_never_echoes_example_text(tmp_path):
    train, val = _write_split(tmp_path, ["secret note text"], ["secret note text"])

    violations = validate_t5_split_disjoint(train, val)

    assert len(violations) == 1
    assert "secret note text" not in violations[0]


def test_validate_t5_split_disjoint_defers_to_validate_t5_file_on_a_missing_file(tmp_path):
    train, _ = _write_split(tmp_path, ["note a"], [])

    assert validate_t5_split_disjoint(train, tmp_path / "missing.jsonl") == []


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


def _well_formed_synthetic_document():
    text = "Discharge Medications:\n1. Lisinopril 10 mg PO daily\n"
    return {
        "doc_id": "synth-train-0000",
        "family": "discharge_numbered_list",
        "split": "train",
        "text": text,
        "demographics": None,
        "invariance_group": None,
        "medications": [
            {
                "drug": "Lisinopril",
                "generic": None,
                "strength": "10 mg",
                "dosage": None,
                "route": "PO",
                "frequency": "daily",
                "duration": None,
                "action": "unknown",
                "setting": "at_discharge",
                "evidence": "1. Lisinopril 10 mg PO daily",
                "start": 26,
                "end": 36,
                "line_span": [23, 51],
                "spans": {
                    "drug": [26, 36],
                    "strength": [37, 42],
                    "route": [43, 45],
                    "frequency": [46, 51],
                },
            }
        ],
        "non_prescriptions": [],
    }


def test_validate_synthetic_documents_passes_for_well_formed_records(tmp_path):
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(_well_formed_synthetic_document()) + "\n", encoding="utf-8")

    assert validate_synthetic_documents(path) == []


def test_validate_synthetic_documents_flags_drug_span_text_mismatch(tmp_path):
    doc = _well_formed_synthetic_document()
    doc["medications"][0]["start"] = 0
    doc["medications"][0]["end"] = 10
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "'drug' span does not match the text" in violations[0]


def test_validate_synthetic_documents_flags_out_of_bounds_span(tmp_path):
    doc = _well_formed_synthetic_document()
    doc["medications"][0]["end"] = 9999
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "out-of-bounds span" in violations[0]


def test_validate_synthetic_documents_flags_span_value_mismatch(tmp_path):
    doc = _well_formed_synthetic_document()
    doc["medications"][0]["spans"]["strength"] = [0, 5]
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "spans['strength']" in violations[0]
    assert "does not match its value" in violations[0]


def test_validate_synthetic_documents_flags_evidence_line_span_mismatch(tmp_path):
    doc = _well_formed_synthetic_document()
    doc["medications"][0]["evidence"] = "something else entirely"
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "'evidence' does not match line_span" in violations[0]


def test_validate_synthetic_documents_flags_missing_field(tmp_path):
    doc = _well_formed_synthetic_document()
    del doc["family"]
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "missing field 'family'" in violations[0]


def test_validate_synthetic_documents_flags_non_prescription_span_mismatch(tmp_path):
    doc = _well_formed_synthetic_document()
    doc["non_prescriptions"] = [{"text": "penicillin", "start": 0, "end": 5, "kind": "allergy"}]
    path = tmp_path / "documents_train.jsonl"
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8")

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "non_prescriptions entry text does not match its span" in violations[0]


def test_validate_synthetic_documents_flags_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.jsonl"

    violations = validate_synthetic_documents(path)

    assert len(violations) == 1
    assert "does not exist" in violations[0]


def test_validate_synthetic_manifest_passes_for_well_formed_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"seed": 42, "counts": {}, "families": {}}), encoding="utf-8")

    assert validate_synthetic_manifest(path) == []


def test_validate_synthetic_manifest_flags_missing_field(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"counts": {}, "families": {}}), encoding="utf-8")

    violations = validate_synthetic_manifest(path)

    assert len(violations) == 1
    assert "missing 'seed'" in violations[0]


def test_validate_synthetic_manifest_flags_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.json"

    violations = validate_synthetic_manifest(path)

    assert len(violations) == 1
    assert "does not exist" in violations[0]


def _write_t5(path, pairs):
    _write_lines(path, [json.dumps({"input": i, "target": t}) for i, t in pairs])


def test_mixed_superset_passes_when_the_mix_is_real_plus_synthetic(tmp_path):
    real = tmp_path / "train.jsonl"
    mixed = tmp_path / "mixed.jsonl"
    _write_t5(real, [("note a", "none"), ("note b", "none")])
    _write_t5(mixed, [("note a", "none"), ("note b", "none"), ("synthetic doc", "drug: HCTZ")])

    assert validate_mixed_is_superset_of_real(real, mixed) == []


def test_mixed_superset_flags_a_dropped_real_example(tmp_path):
    real = tmp_path / "train.jsonl"
    mixed = tmp_path / "mixed.jsonl"
    _write_t5(real, [("note a", "none"), ("note b", "none")])
    _write_t5(mixed, [("note a", "none"), ("synthetic doc", "drug: HCTZ")])

    violations = validate_mixed_is_superset_of_real(real, mixed)

    assert len(violations) == 1
    assert "1 of the 2 examples" in violations[0]


def test_mixed_superset_flags_an_altered_target(tmp_path):
    """A real example whose target changed is not the same training signal, even though
    its input still matches."""
    real = tmp_path / "train.jsonl"
    mixed = tmp_path / "mixed.jsonl"
    _write_t5(real, [("note a", "drug: metformin")])
    _write_t5(mixed, [("note a", "drug: metoprolol")])

    assert len(validate_mixed_is_superset_of_real(real, mixed)) == 1


def test_mixed_superset_never_echoes_example_text(tmp_path):
    real = tmp_path / "train.jsonl"
    mixed = tmp_path / "mixed.jsonl"
    _write_t5(real, [("secret note text", "none")])
    _write_t5(mixed, [("something else", "none")])

    violations = validate_mixed_is_superset_of_real(real, mixed)

    assert "secret note text" not in violations[0]


def test_mixed_superset_defers_on_a_missing_file(tmp_path):
    real = tmp_path / "train.jsonl"
    _write_t5(real, [("note a", "none")])

    assert validate_mixed_is_superset_of_real(real, tmp_path / "missing.jsonl") == []
