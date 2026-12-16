import csv
import json

from lablens import explain_eval, extract_llm, reference_corpus, retrieval


def _write_corpus(reference_dir, records):
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_corpus.write_passages(reference_dir / retrieval.PASSAGES_FILENAME, records)
    reference_corpus.write_index(reference_dir / retrieval.INDEX_FILENAME, records)
    retrieval.clear_retriever_cache()


def _rxclass_passage(drug="metoprolol"):
    return reference_corpus._passage_record(
        f"rx:{drug}#0",
        "rxclass",
        drug,
        f"{drug.capitalize()} belongs to the beta-adrenergic blocker drug class.",
        None,
        "NLM",
        "NLM attribution",
        (drug,),
    )


def _write_documents(path, documents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(document) + "\n" for document in documents)


def _document(doc_id="synth-train-0001"):
    text = "Discharge Medications:\n1. Metoprolol 25 mg by mouth twice a day\n"
    drug_start = text.index("Metoprolol")
    return {
        "doc_id": doc_id,
        "family": "discharge_numbered_list",
        "split": "train",
        "text": text,
        "medications": [
            {
                "drug": "Metoprolol",
                "action": "start",
                "setting": "at_discharge",
                "line_span": [text.index("1."), text.index("\n", drug_start)],
            }
        ],
        "non_prescriptions": [],
    }


def _args(tmp_path, **overrides):
    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(synthetic_dir / "documents_train.jsonl", [_document()])
    _write_corpus(reference_dir, [_rxclass_passage()])
    argv = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--ade-dir",
        str(tmp_path / "ade-does-not-exist"),
        "--reference-dir",
        str(reference_dir),
        "--report",
        str(tmp_path / "report.json"),
        "--no-intro",
    ]
    argv.extend(overrides.get("extra", []))
    return argv, tmp_path / "report.json"


def test_evaluate_runs_end_to_end_and_writes_a_report(tmp_path, monkeypatch):
    """The whole pipeline on an rxclass-only corpus: no model is reachable, and none is
    needed, because an RxClass fact takes the template path."""

    def no_ollama(*args, **kwargs):
        raise AssertionError("the template path must not call a model")

    monkeypatch.setattr(extract_llm, "chat_json", no_ollama)
    argv, report_path = _args(tmp_path)

    report = explain_eval.main(argv)

    assert report["n_documents"] == 1
    assert report["n_explanations"] >= 1
    assert report["descriptions_by_path"]["template"] >= 1
    assert report_path.exists()
    assert json.loads(report_path.read_text(encoding="utf-8"))["n_documents"] == 1
    retrieval.clear_retriever_cache()


def test_the_report_carries_counts_only_and_no_generated_text(tmp_path, monkeypatch):
    """Reports are committed; a drug name in one is patient information
    (docs/architecture.md section 11)."""
    monkeypatch.setattr(extract_llm, "chat_json", lambda *a, **k: {"description": "x"})
    argv, report_path = _args(tmp_path)

    explain_eval.main(argv)
    body = report_path.read_text(encoding="utf-8")

    assert "metoprolol" not in body.lower()
    assert "beta-adrenergic" not in body.lower()
    retrieval.clear_retriever_cache()


def test_latency_budget_is_reported_as_pass_or_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", lambda *a, **k: {"description": "x"})
    argv, _ = _args(tmp_path)
    report = explain_eval.main(argv)
    assert report["latency_budget"] in {"WITHIN BUDGET", "OVER BUDGET"}
    retrieval.clear_retriever_cache()


def test_a_missing_ade_split_degrades_to_an_empty_coverage_count(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", lambda *a, **k: {"description": "x"})
    argv, _ = _args(tmp_path)
    report = explain_eval.main(argv)
    assert report["coverage_ade_dev"]["coverage"] is None
    assert report["coverage_synthetic"]["n_distinct_drugs"] == 1
    retrieval.clear_retriever_cache()


def test_retrieval_coverage_counts_drugs_with_an_eligible_passage(tmp_path):
    reference_dir = tmp_path / "reference"
    _write_corpus(reference_dir, [_rxclass_passage("metoprolol")])
    retriever = retrieval.get_retriever(reference_dir)

    coverage = explain_eval.retrieval_coverage(["Metoprolol", "warfarin", "metoprolol"], retriever)
    assert coverage["n_distinct_drugs"] == 2
    assert coverage["n_with_an_eligible_passage"] == 1
    assert coverage["coverage"] == 0.5
    retrieval.clear_retriever_cache()


def test_audit_write_then_summarize_reports_counts_only(tmp_path, monkeypatch, capsys):
    """The two-step audit contract: text goes to a local CSV, only counts come back."""
    monkeypatch.setattr(
        extract_llm,
        "chat_json",
        lambda *a, **k: {"description": "Metoprolol is a beta blocker."},
    )
    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(synthetic_dir / "documents_train.jsonl", [_document()])
    _write_corpus(
        reference_dir,
        [
            reference_corpus._passage_record(
                "mq:1#0",
                "medquad",
                "What is metoprolol?",
                "Metoprolol is a beta blocker used for high blood pressure.",
                None,
                "CC BY 4.0",
                "attr",
                ("metoprolol",),
            )
        ],
    )
    audit_path = tmp_path / "audit.csv"
    common = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--reference-dir",
        str(reference_dir),
    ]

    written = explain_eval.main([*common, "--out", str(audit_path), "--n", "5", "audit-write"])
    assert written["n_rows"] >= 1

    rows = list(csv.DictReader(audit_path.read_text(encoding="utf-8").splitlines()))
    assert set(rows[0]) == set(explain_eval.AUDIT_COLUMNS)
    assert rows[0]["says_only_what_the_passage_says"] == ""
    assert rows[0]["generated_text"]

    # A reviewer marks the sheet, then the summarize step reports counts only.
    rows[0]["says_only_what_the_passage_says"] = "yes"
    with open(audit_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=explain_eval.AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    capsys.readouterr()
    result = explain_eval.main([*common, "--path", str(audit_path), "audit-summarize"])
    printed = capsys.readouterr().out

    assert result["verdicts"]["yes"] == 1
    assert result["says_only_what_the_passage_says_rate"] == 1.0
    assert "beta blocker" not in printed
    retrieval.clear_retriever_cache()
