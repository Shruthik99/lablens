import csv
import json

from lablens import explain_eval, extract_llm, reference_corpus, retrieval


def _write_corpus(reference_dir, records):
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_corpus.write_passages(reference_dir / retrieval.PASSAGES_FILENAME, records)
    reference_corpus.write_index(reference_dir / retrieval.INDEX_FILENAME, records)
    retrieval.clear_retriever_cache()


def _medquad_passage(drug="metoprolol"):
    return reference_corpus._passage_record(
        f"mq:{drug}#0",
        "medquad",
        f"What is {drug}?",
        f"{drug.capitalize()} is a beta blocker used for high blood pressure.",
        None,
        "CC BY 4.0",
        "MedQuAD attribution",
        (drug,),
    )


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


def _write_ade_split(ade_dir, *, dev_sentences, test_sentences):
    """Write sentences.jsonl and split.json in ade_data's real on-disk shape -- `id`/`drugs`
    per sentence, `dev_ids`/`test_ids` (not `dev`/`test`) in the split file -- so a test
    against this fixture can only pass if explain_eval reads the keys ade_data/ade_eval
    actually write, not a guessed or remembered name.
    """
    ade_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {"id": i, "text": f"sentence {i}", "drugs": drugs, "dosages": []}
        for i, drugs in enumerate(dev_sentences + test_sentences)
    ]
    with open(ade_dir / "sentences.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)

    dev_ids = list(range(len(dev_sentences)))
    test_ids = list(range(len(dev_sentences), len(records)))
    with open(ade_dir / "split.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"seed": 42, "dev_frac": 0.2, "dev_ids": dev_ids, "test_ids": test_ids}, f)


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
        # Never the real data/description_cache default -- every test must stay isolated to
        # tmp_path, the same reason every other dir above is passed explicitly.
        "--cache-dir",
        str(tmp_path / "description_cache"),
        "--no-intro",
    ]
    argv.extend(overrides.get("extra", []))
    return argv, tmp_path / "report.json"


def test_evaluate_runs_end_to_end_and_writes_a_report(tmp_path, monkeypatch):
    """The whole pipeline on an rxclass-only corpus: describing any medication takes the
    template path and calls no model -- the one call this run does make is the eval
    runner's own warm-up ping (extract_llm.warm_up), tolerated here, not a describe call."""

    def no_ollama(system, user, schema, **kwargs):
        if user == extract_llm.WARM_UP_USER_MESSAGE:
            return {"ok": "ok"}
        raise AssertionError("the template path must not call a model to describe a drug")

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


def test_ade_dev_coverage_reads_the_real_split_file_shape(tmp_path, monkeypatch):
    """Regression test: split.json carries `dev_ids`/`test_ids` (ade_data.py,
    ade_eval.select_records), never a bare `dev`/`test` key. This fixture is written in
    ade_data's actual on-disk shape rather than a convenient guess, so a lookup against the
    wrong key reproduces the real `KeyError` rather than silently passing.

    The corpus (from `_args`) only has a passage for "metoprolol", so dev-only filtering and
    "test leaked into dev" are numerically distinguishable, not just non-crashing: dev names
    only "warfarin" (uncovered) gives coverage 0/1; if the test-split "metoprolol" sentence
    leaked in too, coverage would read 1/2 instead.
    """
    monkeypatch.setattr(extract_llm, "chat_json", lambda *a, **k: {"description": "x"})
    argv, _ = _args(tmp_path)

    ade_dir = tmp_path / "ade"
    _write_ade_split(
        ade_dir,
        dev_sentences=[["warfarin"]],
        test_sentences=[["metoprolol"]],  # must NOT be counted -- it's test, not dev
    )
    argv = [a if a != str(tmp_path / "ade-does-not-exist") else str(ade_dir) for a in argv]

    report = explain_eval.main(argv)

    assert report["coverage_ade_dev"] == {
        "n_distinct_drugs": 1,
        "n_with_an_eligible_passage": 0,
        "coverage": 0.0,
    }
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


# --- generated-token counts in the report ----------------------------------------------------


def test_token_block_reports_counts_only_and_none_when_empty():
    assert explain_eval._token_block([]) == {
        "n_calls": 0,
        "total_tokens": 0,
        "avg_tokens": None,
        "median_tokens": None,
        "p95_tokens": None,
    }
    block = explain_eval._token_block([100, 200, 300])
    assert block == {
        "n_calls": 3,
        "total_tokens": 600,
        "avg_tokens": 200,
        "median_tokens": 200,
        "p95_tokens": 300,
    }


def test_generation_tokens_is_all_zero_when_only_the_template_path_runs(tmp_path, monkeypatch):
    """No *describe* call, no tokens -- the rxclass-only corpus used by `_args` never reaches
    chat_json for an actual drug description, so the block must read as genuinely empty.
    (The run's own warm-up ping is tolerated -- see the module docstring note above -- and is
    excluded from this count on its own: it never passes a `stats` object to record into.)"""

    def no_ollama(system, user, schema, **kwargs):
        if user == extract_llm.WARM_UP_USER_MESSAGE:
            return {"ok": "ok"}
        raise AssertionError("the template path must not call a model to describe a drug")

    monkeypatch.setattr(extract_llm, "chat_json", no_ollama)
    argv, _ = _args(tmp_path)

    report = explain_eval.main(argv)

    assert report["generation_tokens"] == {
        "n_calls": 0,
        "total_tokens": 0,
        "avg_tokens": None,
        "median_tokens": None,
        "p95_tokens": None,
    }
    retrieval.clear_retriever_cache()


def test_generated_tokens_are_recorded_through_one_shared_stats_object(tmp_path, monkeypatch):
    """Pins the wiring, not extract_llm's own token-counting (covered in
    tests/test_extract_llm.py): every model call in a run must report into the SAME
    GenerationStats, not a fresh one per call that gets silently discarded."""
    seen_stats = []

    def fake_chat_json(system, user, schema, *, model=None, stats=None, **kwargs):
        if user == extract_llm.WARM_UP_USER_MESSAGE:
            return {"ok": "ok"}  # the run's own warm-up ping, not a describe call
        seen_stats.append(stats)
        if stats is not None:
            stats.record(123)
        return {"description": "Metoprolol is a beta blocker."}

    monkeypatch.setattr(extract_llm, "chat_json", fake_chat_json)

    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(synthetic_dir / "documents_train.jsonl", [_document()])
    _write_corpus(reference_dir, [_medquad_passage()])  # forces the model path
    argv = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--ade-dir",
        str(tmp_path / "ade-does-not-exist"),
        "--reference-dir",
        str(reference_dir),
        "--report",
        str(tmp_path / "report.json"),
        "--cache-dir",
        str(tmp_path / "description_cache"),
        "--no-intro",
    ]

    report = explain_eval.main(argv)

    assert seen_stats, "the model path should have called chat_json at least once"
    assert all(s is seen_stats[0] for s in seen_stats), "every call must share one stats object"
    assert report["generation_tokens"]["n_calls"] == len(seen_stats)
    assert report["generation_tokens"]["total_tokens"] == 123 * len(seen_stats)
    retrieval.clear_retriever_cache()


def test_the_printed_report_mentions_token_counts_without_generated_text(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"description": "Metoprolol is a beta blocker."}
    )
    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(synthetic_dir / "documents_train.jsonl", [_document()])
    _write_corpus(reference_dir, [_medquad_passage()])
    argv = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--ade-dir",
        str(tmp_path / "ade-does-not-exist"),
        "--reference-dir",
        str(reference_dir),
        "--report",
        str(tmp_path / "report.json"),
        "--cache-dir",
        str(tmp_path / "description_cache"),
        "--no-intro",
    ]

    capsys.readouterr()
    explain_eval.main(argv)
    printed = capsys.readouterr().out

    assert "Generated tokens per local-model call" in printed
    assert "beta blocker" not in printed
    retrieval.clear_retriever_cache()


# --- resolve_generation_model: the model-selection decision, read like resolve_medquad_revision -


def test_generation_model_comes_from_params_when_the_flag_is_absent(tmp_path):
    """So `make explain-eval` and a direct library call agree on the recorded decision
    without the Makefile restating it -- mirrors reference_corpus.resolve_medquad_revision."""
    params = tmp_path / "params.yaml"
    params.write_text("explain:\n  generation_model: some-model:7b\n", encoding="utf-8")
    assert explain_eval.resolve_generation_model(None, params) == "some-model:7b"


def test_an_explicit_model_flag_wins_over_params(tmp_path):
    params = tmp_path / "params.yaml"
    params.write_text("explain:\n  generation_model: some-model:7b\n", encoding="utf-8")
    assert explain_eval.resolve_generation_model("other-model:4b", params) == "other-model:4b"


def test_an_unset_or_missing_params_file_falls_back_to_the_library_default(tmp_path):
    empty_params = tmp_path / "params.yaml"
    empty_params.write_text("explain:\n  generation_model: null\n", encoding="utf-8")
    assert (
        explain_eval.resolve_generation_model(None, empty_params)
        == extract_llm.DEFAULT_GENERATION_MODEL
    )
    assert (
        explain_eval.resolve_generation_model(None, tmp_path / "missing.yaml")
        == extract_llm.DEFAULT_GENERATION_MODEL
    )


def test_main_resolves_the_model_from_params_without_an_explicit_flag(tmp_path, monkeypatch):
    """End to end through the CLI: --model omitted still runs with a real, resolved model
    name (params.yaml's recorded decision), not a None that would reach chat_json broken."""
    seen_models = []

    def fake_chat_json(system, user, schema, *, model=None, **kwargs):
        seen_models.append(model)
        if user == extract_llm.WARM_UP_USER_MESSAGE:
            return {"ok": "ok"}
        return {"description": "Metoprolol is a beta blocker."}

    monkeypatch.setattr(extract_llm, "chat_json", fake_chat_json)

    params_path = tmp_path / "params.yaml"
    params_path.write_text("explain:\n  generation_model: resolved-model:1b\n", encoding="utf-8")

    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(synthetic_dir / "documents_train.jsonl", [_document()])
    _write_corpus(reference_dir, [_medquad_passage()])
    argv = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--ade-dir",
        str(tmp_path / "ade-does-not-exist"),
        "--reference-dir",
        str(reference_dir),
        "--report",
        str(tmp_path / "report.json"),
        "--params-path",
        str(params_path),
        "--cache-dir",
        str(tmp_path / "description_cache"),
        "--no-intro",
    ]

    explain_eval.main(argv)

    assert seen_models, "chat_json should have been called at least once"
    assert all(m == "resolved-model:1b" for m in seen_models)
    retrieval.clear_retriever_cache()


# --- the description cache -------------------------------------------------------------------


def test_no_cache_flag_disables_the_cache_and_reports_it(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_llm, "chat_json", lambda *a, **k: {"description": "x"})
    argv, _ = _args(tmp_path, extra=["--no-cache"])

    report = explain_eval.main(argv)

    assert report["description_cache"] == {
        "enabled": False,
        "hits": 0,
        "misses": 0,
        "writes": 0,
        "failures": 0,
    }
    assert not (tmp_path / "description_cache").exists()
    retrieval.clear_retriever_cache()


def test_a_repeated_drug_across_documents_is_served_from_the_cache(tmp_path, monkeypatch):
    """The effect being measured: the same drug explained across two documents should cost one
    real model call, not two, once the cache is warm within a single run."""
    calls = []

    def fake_chat_json(system, user, schema, *, model=None, stats=None, **kwargs):
        if user == extract_llm.WARM_UP_USER_MESSAGE:
            return {"ok": "ok"}
        calls.append(1)
        if stats is not None:
            stats.record(123)
        return {"description": "Metoprolol is a beta blocker."}

    monkeypatch.setattr(extract_llm, "chat_json", fake_chat_json)

    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(
        synthetic_dir / "documents_train.jsonl",
        [_document("synth-train-0001"), _document("synth-train-0002")],
    )
    _write_corpus(reference_dir, [_medquad_passage()])  # forces the model path
    argv = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--ade-dir",
        str(tmp_path / "ade-does-not-exist"),
        "--reference-dir",
        str(reference_dir),
        "--report",
        str(tmp_path / "report.json"),
        "--cache-dir",
        str(tmp_path / "description_cache"),
        "--no-intro",
    ]

    report = explain_eval.main(argv)

    assert report["n_documents"] == 2
    assert len(calls) == 1, "the second document's identical drug should hit the cache"
    assert report["description_cache"]["enabled"] is True
    assert report["description_cache"]["hits"] == 1
    assert report["description_cache"]["misses"] == 1
    assert report["generation_tokens"]["n_calls"] == 1
    retrieval.clear_retriever_cache()


def test_description_cache_block_is_counts_only(tmp_path, monkeypatch):
    """Privacy contract: the same counts-only rule as every other block in this report
    (docs/architecture.md section 11)."""
    monkeypatch.setattr(extract_llm, "chat_json", lambda *a, **k: {"description": "x"})
    argv, _ = _args(tmp_path)

    report = explain_eval.main(argv)
    cache_block = report["description_cache"]

    assert set(cache_block) == {"enabled", "hits", "misses", "writes", "failures"}
    assert all(isinstance(v, (bool, int)) for v in cache_block.values())
    retrieval.clear_retriever_cache()


def test_the_printed_report_mentions_the_cache_without_generated_text(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        extract_llm, "chat_json", lambda *a, **k: {"description": "Metoprolol is a beta blocker."}
    )
    synthetic_dir = tmp_path / "synthetic"
    reference_dir = tmp_path / "reference"
    _write_documents(synthetic_dir / "documents_train.jsonl", [_document()])
    _write_corpus(reference_dir, [_medquad_passage()])
    argv = [
        "--synthetic-dir",
        str(synthetic_dir),
        "--ade-dir",
        str(tmp_path / "ade-does-not-exist"),
        "--reference-dir",
        str(reference_dir),
        "--report",
        str(tmp_path / "report.json"),
        "--cache-dir",
        str(tmp_path / "description_cache"),
        "--no-intro",
    ]

    capsys.readouterr()
    explain_eval.main(argv)
    printed = capsys.readouterr().out

    assert "Description cache" in printed
    assert "beta blocker" not in printed
    retrieval.clear_retriever_cache()
