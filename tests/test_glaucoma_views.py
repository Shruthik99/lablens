import json

from lablens import glaucoma_views


def make_record(source_line, text, labels):
    return {"source_line": source_line, "text": text, "labels": labels}


# --- exclude_conflicting_groups ---


def test_exclude_conflicting_groups_drops_conflicting_duplicate_variants():
    records = [
        make_record(1, "Latanoprost qhs OU.", [[0, 11, "DRUG"]]),
        make_record(2, "Latanoprost qhs OU.", [[0, 11, "DRUG"], [12, 15, "FREQUENCY"]]),
        make_record(3, "Timolol BID OU.", [[0, 7, "DRUG"]]),
    ]
    kept, stats = glaucoma_views.exclude_conflicting_groups(records)

    kept_lines = {r["source_line"] for r in kept}
    assert kept_lines == {3}
    assert stats["conflicting_groups_excluded"] == 1
    assert stats["original_records_excluded"] == 2
    assert stats["excluded_source_lines"] == [1, 2]


def test_exclude_conflicting_groups_keeps_exact_duplicates():
    records = [
        make_record(1, "Latanoprost qhs OU.", [[0, 11, "DRUG"]]),
        make_record(2, "Latanoprost qhs OU.", [[0, 11, "DRUG"]]),
        make_record(3, "Timolol BID OU.", [[0, 7, "DRUG"]]),
    ]
    kept, stats = glaucoma_views.exclude_conflicting_groups(records)

    assert {r["source_line"] for r in kept} == {1, 2, 3}
    assert stats["conflicting_groups_excluded"] == 0
    assert stats["original_records_excluded"] == 0


def test_exclude_conflicting_groups_label_order_does_not_matter():
    # Same label set, different order -- must NOT be classified as conflicting (policy 1:
    # canonicalize as (start, end, label), ignoring order, before comparing).
    records = [
        make_record(1, "Latanoprost 5 mg OU.", [[0, 11, "DRUG"], [12, 16, "STRENGTH"]]),
        make_record(2, "Latanoprost 5 mg OU.", [[12, 16, "STRENGTH"], [0, 11, "DRUG"]]),
    ]
    kept, stats = glaucoma_views.exclude_conflicting_groups(records)

    assert len(kept) == 2
    assert stats["conflicting_groups_excluded"] == 0


# --- duplicate_group_key ---


def test_duplicate_group_key_deduplicated_view_uses_source_line():
    record = make_record(7, "Timolol BID OU.", [[0, 7, "DRUG"]])
    assert glaucoma_views.duplicate_group_key(record, "deduplicated") == "7"


def test_duplicate_group_key_original_view_groups_identical_text():
    a = make_record(1, "Timolol BID OU.", [[0, 7, "DRUG"]])
    b = make_record(2, "Timolol BID OU.", [[0, 7, "DRUG"]])
    c = make_record(3, "Latanoprost qhs OU.", [[0, 11, "DRUG"]])

    key_a = glaucoma_views.duplicate_group_key(a, "original")
    key_b = glaucoma_views.duplicate_group_key(b, "original")
    key_c = glaucoma_views.duplicate_group_key(c, "original")

    assert key_a == key_b
    assert key_a != key_c


# --- no_ophthalmic_annotations ---


def test_no_ophthalmic_annotations_true_when_no_labels():
    record = make_record(1, "Patient denies eye pain.", [])
    assert glaucoma_views.no_ophthalmic_annotations(record)


def test_no_ophthalmic_annotations_false_when_labeled():
    record = make_record(1, "Timolol BID OU.", [[0, 7, "DRUG"]])
    assert not glaucoma_views.no_ophthalmic_annotations(record)


# --- load_scored_view ---


def test_load_scored_view_excludes_conflicts_and_tags_group_key(tmp_path):
    path = tmp_path / "sentences_deduplicated.jsonl"
    lines = [
        make_record(1, "Latanoprost qhs OU.", [[0, 11, "DRUG"]]),
        make_record(2, "Latanoprost qhs OU.", [[0, 11, "DRUG"], [12, 15, "FREQUENCY"]]),
        make_record(3, "Timolol BID OU.", [[0, 7, "DRUG"]]),
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)

    records, stats = glaucoma_views.load_scored_view(tmp_path, "deduplicated")

    assert {r["source_line"] for r in records} == {3}
    assert stats["conflicting_groups_excluded"] == 1
    assert all("_dup_group_key" in r for r in records)
