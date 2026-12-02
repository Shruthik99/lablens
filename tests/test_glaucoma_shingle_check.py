from lablens.glaucoma_shingle_check import format_report, to_shingle_records


def test_to_shingle_records_adapts_source_line_to_id():
    records = [{"source_line": 7, "text": "Timolol BID OU.", "labels": []}]

    shingle_records = to_shingle_records(records)

    assert shingle_records == [{"id": 7, "text": "Timolol BID OU."}]


def test_format_report_never_includes_sentence_or_note_text():
    matches = [
        {
            "sentence_id": 3,
            "sentence_text": "Secret patient sentence about latanoprost.",
            "containment": 0.9,
            "note_index": 12,
            "note_text": "Secret training note content.",
        }
    ]

    report = format_report(matches, n_sentences=100, n_notes=450)

    assert "Secret patient sentence" not in report
    assert "Secret training note content" not in report
    assert "latanoprost" not in report
    assert "source_line 3" in report
    assert "0.900" in report
