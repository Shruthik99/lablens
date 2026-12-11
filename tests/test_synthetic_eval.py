import json

from lablens import ade_eval, extract_rules
from lablens.grounding import normalize
from lablens.schema import Medication
from lablens.synthetic_data import _ListFamilyRange, generate_split
from lablens.synthetic_eval import (
    check_invariance,
    evaluate_documents,
    main,
    score_document,
)
from lablens.synthetic_templates import ABBREVIATION_FAMILY, ABBREVIATION_POOL


def _med(drug: str, start: int, end: int) -> Medication:
    return Medication(drug=drug, evidence=drug, start=start, end=end)


def _line_bounds(text: str, needle: str) -> tuple[int, int]:
    """Bounds of the line containing the first occurrence of `needle`, for building test
    fixtures without hand-counting offsets."""
    pos = text.index(needle)
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return start, len(text) if end == -1 else end


def _gold(drug: str, line_span: tuple[int, int]) -> dict:
    return {"drug": drug, "line_span": list(line_span)}


# --- score_document: the PR-3 fix -----------------------------------------------------


def test_score_document_matches_an_abbreviation_on_its_own_line():
    line1 = "1. HCTZ 25 mg PO daily"
    text = f"{line1}\n"
    line_span = _line_bounds(text, "HCTZ")
    record = {"text": text, "medications": [_gold("HCTZ", line_span)]}
    predicted = [_med("HCTZ", *line_span)]

    result = score_document(record, predicted)

    assert result == {
        "recall_hits": 1,
        "recall_total": 1,
        "precision_hits": 1,
        "precision_total": 1,
    }


def test_score_document_does_not_credit_a_restatement_on_a_different_line():
    """The exact PR-3 scenario: the abbreviation is missed on its own line, but the full
    ingredient name is correctly found elsewhere (the generator's co-occurrence negative).
    A per-mention scorer must not let the restatement stand in for the missed mention."""
    line1 = "1. HCTZ 25 mg PO daily"
    line2 = "Note: hydrochlorothiazide was held on admission."
    text = f"{line1}\n{line2}\n"
    hctz_span = _line_bounds(text, "HCTZ")
    restatement_span = _line_bounds(text, "hydrochlorothiazide")
    record = {"text": text, "medications": [_gold("HCTZ", hctz_span)]}
    # Extractor missed the abbreviation entirely, but matched the restatement line.
    predicted = [_med("hydrochlorothiazide", *restatement_span)]

    result = score_document(record, predicted)

    assert result["recall_hits"] == 0
    assert result["recall_total"] == 1
    # The restatement match has no gold mention on ITS line, so it is a pure false positive.
    assert result["precision_hits"] == 0
    assert result["precision_total"] == 1


def test_score_document_handles_multiple_gold_mentions_on_different_lines():
    line1 = "1. HCTZ 25 mg PO daily"
    line2 = "2. Lisinopril 10 mg PO daily"
    text = f"{line1}\n{line2}\n"
    hctz_span = _line_bounds(text, "HCTZ")
    lis_span = _line_bounds(text, "Lisinopril")
    record = {
        "text": text,
        "medications": [_gold("HCTZ", hctz_span), _gold("Lisinopril", lis_span)],
    }
    predicted = [_med("HCTZ", *hctz_span)]  # only the first one found

    result = score_document(record, predicted)

    assert result["recall_hits"] == 1
    assert result["recall_total"] == 2
    assert result["precision_hits"] == 1
    assert result["precision_total"] == 1


def test_score_document_counts_a_prediction_on_a_non_prescription_line_as_a_false_positive():
    """A line with no gold medication at all (an allergy, a lab value, any
    non_prescriptions entry) still contributes a predicted mention there as a pure FP --
    this dataset labels every drug mention, so there's no "maybe it's real" caveat."""
    text = "Allergies: penicillin.\n"
    span = _line_bounds(text, "penicillin")
    record = {"text": text, "medications": []}
    predicted = [_med("penicillin", *span)]

    result = score_document(record, predicted)

    assert result == {
        "recall_hits": 0,
        "recall_total": 0,
        "precision_hits": 0,
        "precision_total": 1,
    }


def test_score_document_handles_no_predictions_at_all():
    text = "1. HCTZ 25 mg PO daily\n"
    span = _line_bounds(text, "HCTZ")
    record = {"text": text, "medications": [_gold("HCTZ", span)]}

    result = score_document(record, [])

    assert result["recall_hits"] == 0
    assert result["recall_total"] == 1
    assert result["precision_total"] == 0


def test_score_document_handles_a_document_with_no_gold_medications_and_no_predictions():
    record = {"text": "No medications discussed.\n", "medications": []}

    assert score_document(record, []) == {
        "recall_hits": 0,
        "recall_total": 0,
        "precision_hits": 0,
        "precision_total": 0,
    }


def test_score_document_reuses_drugs_match_identity_not_bare_string_equality():
    """Qualifier-stripped/RxCUI-shared identity (ade_eval.drugs_match) applies here exactly
    as it does for ADE/glaucoma -- no separate matching rule for synthetic documents."""
    text = "1. Mitomycin C 10 mg IV once.\n"
    span = _line_bounds(text, "Mitomycin")
    record = {"text": text, "medications": [_gold("mitomycin C", span)]}
    predicted = [_med("mitomycin", *span)]

    assert score_document(record, predicted)["recall_hits"] == 1


# --- evaluate_documents: aggregation + ade_compare_runs-compatible shape -------------


def test_evaluate_documents_aggregates_recall_precision_and_tags_ids():
    docs = [
        {
            "doc_id": "d1",
            "text": "1. HCTZ 25 mg PO daily\n",
            "medications": [_gold("HCTZ", _line_bounds("1. HCTZ 25 mg PO daily\n", "HCTZ"))],
        },
        {
            "doc_id": "d2",
            "text": "1. Lisinopril 10 mg PO daily\n",
            "medications": [],
        },
    ]

    def fake_extract(text):
        if "HCTZ" in text:
            return [_med("HCTZ", *_line_bounds(text, "HCTZ"))]
        return []

    metrics = evaluate_documents(docs, fake_extract)

    assert metrics["n_documents"] == 2
    assert metrics["n_gold_mentions"] == 1
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["f1"] == 1.0
    assert [r["id"] for r in metrics["per_sentence"]] == ["d1", "d2"]
    assert all(
        key in metrics["per_sentence"][0]
        for key in ("recall_hits", "recall_total", "precision_hits", "precision_total", "id")
    )


def test_evaluate_documents_is_compatible_with_ade_compare_runs_shape():
    """The saved-record contract glaucoma_eval.py already follows: "per_sentence" entries
    use ADE-compatible key names so ade_compare_runs.py works unmodified on a saved run
    built from this module."""
    from lablens.ade_compare_runs import align_by_id, compute_metric

    docs = [
        {
            "doc_id": "d1",
            "text": "1. HCTZ 25 mg PO daily\n",
            "medications": [_gold("HCTZ", _line_bounds("1. HCTZ 25 mg PO daily\n", "HCTZ"))],
        }
    ]
    metrics = evaluate_documents(docs, lambda text: [_med("HCTZ", *_line_bounds(text, "HCTZ"))])
    fake_run = {"per_sentence": metrics["per_sentence"]}

    aligned = align_by_id(fake_run)
    assert compute_metric(aligned, "recall") == 1.0


# --- regression: recreates the PR-3 inflation on the real generated corpus ------------


def test_naive_document_level_matching_cannot_be_fooled_by_the_restatement_for_rules():
    """The rules extractor shows NO document-level-vs-per-mention gap on this corpus, and
    this is worth pinning precisely rather than leaving as an assumption.

    ade_eval.drugs_match's gold-side identity resolution requires
    extract_rules.lookup(gold_drug) to succeed. For this pool, that is true only for the
    surfaces also curated in extract_rules._ABBREVIATION_EXPANSIONS -- and the rules
    extractor, being a static lexicon lookup rather than a generative model, catches every
    one of those directly on its own prescription line regardless of the restatement
    existing at all. So naive (document-level) and per-mention recall come out identical
    for rules here -- this is a real, checked property, not a gap this module happens not
    to exercise. See the next test for the scenario that DOES produce a gap.
    """
    extract_rules.warm_lexicon_cache()
    docs = generate_split(
        42, 50, (ABBREVIATION_FAMILY,), "abbrev", "synth-abbrev", _ListFamilyRange(2, 15)
    )

    for doc in docs:
        predicted = extract_rules.extract(doc["text"])
        per_mention = score_document(doc, predicted)
        predicted_names = [med.drug for med in predicted]
        naive_hits = sum(
            1
            for med in doc["medications"]
            if any(ade_eval.drugs_match(name, med["drug"]) for name in predicted_names)
        )
        assert naive_hits == per_mention["recall_hits"], doc["doc_id"]


def test_rules_extractor_abbreviation_corpus_per_mention_recall_is_lower_than_naive_document_level():
    """Reconstructs the risk the per-mention scorer actually guards against: a generative
    extractor that recognizes an ingredient's full name (the restatement) without ever
    recognizing its own abbreviation -- plausible for T5/LLM, impossible for a static
    lexicon lookup (see the previous test).

    Simulated here with a stub over the REAL rules extractor and the REAL committed
    corpus: strip any prediction for a surface the rules extractor can otherwise resolve
    (the same curated-abbreviation subset the previous test identifies), leaving every
    other prediction -- including the restatement's own correct full-name match --
    untouched. This reproduces a genuine, reproducible document-level-vs-per-mention gap
    without needing a real model in a test.
    """
    extract_rules.warm_lexicon_cache()
    resolvable_table = {e.surface.upper() for e in extract_rules._ABBREVIATION_EXPANSIONS}
    handicapped = {
        normalize(a.surface) for a in ABBREVIATION_POOL if a.surface.upper() in resolvable_table
    }
    assert handicapped  # the scenario requires at least one resolvable-but-withheld surface

    def handicapped_extract(text):
        predicted = extract_rules.extract(text)
        return [p for p in predicted if normalize(p.drug) not in handicapped]

    docs = generate_split(
        42, 50, (ABBREVIATION_FAMILY,), "abbrev", "synth-abbrev", _ListFamilyRange(2, 15)
    )

    per_mention_hits = per_mention_total = naive_hits = naive_total = 0
    for doc in docs:
        predicted = handicapped_extract(doc["text"])
        result = score_document(doc, predicted)
        per_mention_hits += result["recall_hits"]
        per_mention_total += result["recall_total"]

        predicted_names = [med.drug for med in predicted]
        for med in doc["medications"]:
            naive_total += 1
            if any(ade_eval.drugs_match(name, med["drug"]) for name in predicted_names):
                naive_hits += 1

    assert per_mention_total == naive_total  # same gold mentions, different attribution
    assert naive_total > 0
    per_mention_recall = per_mention_hits / per_mention_total
    naive_recall = naive_hits / naive_total
    assert per_mention_recall < naive_recall


# --- check_invariance ------------------------------------------------------------------


def _invariance_record(group: str, doc_id: str, text: str) -> dict:
    return {"invariance_group": group, "doc_id": doc_id, "text": text}


def test_check_invariance_reports_a_fully_consistent_group():
    records = [
        _invariance_record("g0", "g0-a", "variant a"),
        _invariance_record("g0", "g0-b", "variant b"),
    ]

    def stable_extract(_text):
        return [_med("HCTZ", 0, 4)]

    result = check_invariance(records, stable_extract)

    assert result["n_documents"] == 2
    assert result["n_groups"] == 1
    assert result["n_consistent_groups"] == 1
    assert result["consistency_rate"] == 1.0
    assert result["inconsistent_groups"] == []


def test_check_invariance_flags_a_group_with_a_differing_prediction():
    records = [
        _invariance_record("g0", "g0-a", "variant a"),
        _invariance_record("g0", "g0-b", "variant b"),
        _invariance_record("g1", "g1-a", "variant a"),
        _invariance_record("g1", "g1-b", "variant b"),
    ]

    def flaky_extract(text):
        # Only g1's "b" variant drops the detection entirely; everything else is stable.
        if "g1-b" in text:
            return []
        return [_med("HCTZ", 0, 4)]

    # Tag which record each stub call is scoring, so it can single out g1-b specifically.
    for record in records:
        record["text"] = f"{record['doc_id']} {record['text']}"

    result = check_invariance(records, flaky_extract)

    assert result["n_groups"] == 2
    assert result["n_consistent_groups"] == 1
    assert result["consistency_rate"] == 0.5
    assert result["inconsistent_groups"] == ["g1"]


def test_check_invariance_handles_no_records():
    assert check_invariance([], lambda text: [])["consistency_rate"] is None


# --- CLI: main() -------------------------------------------------------------------------


def _write_jsonl(path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def test_main_held_out_saves_a_run_record_compatible_with_ade_compare_runs(tmp_path, monkeypatch):
    synthetic_dir = tmp_path / "synthetic"
    synthetic_dir.mkdir()
    doc = {
        "doc_id": "synth-test-0000",
        "text": "1. HCTZ 25 mg PO daily\n",
        "medications": [{"drug": "HCTZ", "line_span": [0, 23]}],
    }
    _write_jsonl(synthetic_dir / "documents_test.jsonl", [doc])
    runs_dir = tmp_path / "runs"

    monkeypatch.setattr(
        ade_eval,
        "build_extract_fn",
        lambda extractor, **kwargs: (lambda text: [_med("HCTZ", 0, 23)], None),
    )

    metrics = main(
        [
            "--eval-set",
            "held_out",
            "--synthetic-dir",
            str(synthetic_dir),
            "--runs-dir",
            str(runs_dir),
            "--run-label",
            "unit_test",
        ]
    )

    assert metrics["recall"] == 1.0
    saved = list(runs_dir.glob("held_out_rules_unit_test_*.json"))
    assert len(saved) == 1
    record = json.loads(saved[0].read_text(encoding="utf-8"))
    assert record["run_label"] == "unit_test"
    assert record["per_sentence"][0]["id"] == "synth-test-0000"


def test_main_abbreviation_slices_after_n_abbrev_train(tmp_path, monkeypatch):
    synthetic_dir = tmp_path / "synthetic"
    synthetic_dir.mkdir()
    docs = [
        {"doc_id": f"synth-abbrev-{i:04d}", "text": "no meds here\n", "medications": []}
        for i in range(5)
    ]
    _write_jsonl(synthetic_dir / "documents_abbrev.jsonl", docs)
    runs_dir = tmp_path / "runs"

    seen_ids = []

    def fake_extract_fn(text):
        return []

    monkeypatch.setattr(
        ade_eval, "build_extract_fn", lambda extractor, **kwargs: (fake_extract_fn, None)
    )

    metrics = main(
        [
            "--eval-set",
            "abbreviation",
            "--synthetic-dir",
            str(synthetic_dir),
            "--runs-dir",
            str(runs_dir),
            "--n-abbrev-train",
            "3",
        ]
    )

    seen_ids = [r["id"] for r in metrics["per_sentence"]]
    assert seen_ids == ["synth-abbrev-0003", "synth-abbrev-0004"]


def test_main_invariance_writes_a_report_with_no_run_record(tmp_path, monkeypatch):
    synthetic_dir = tmp_path / "synthetic"
    synthetic_dir.mkdir()
    records = [
        _invariance_record("g0", "g0-a", "a"),
        _invariance_record("g0", "g0-b", "a"),
    ]
    _write_jsonl(synthetic_dir / "invariance.jsonl", records)
    runs_dir = tmp_path / "runs"
    report_path = tmp_path / "invariance_report.json"

    monkeypatch.setattr(
        ade_eval,
        "build_extract_fn",
        lambda extractor, **kwargs: (lambda text: [_med("HCTZ", 0, 4)], None),
    )

    result = main(
        [
            "--eval-set",
            "invariance",
            "--synthetic-dir",
            str(synthetic_dir),
            "--runs-dir",
            str(runs_dir),
            "--report",
            str(report_path),
        ]
    )

    assert result["consistency_rate"] == 1.0
    assert json.loads(report_path.read_text(encoding="utf-8")) == result
    assert not runs_dir.exists()
