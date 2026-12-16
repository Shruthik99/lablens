import json

from lablens import reference_corpus


def test_chunk_passage_text_never_splits_a_sentence():
    text = "Metoprolol lowers blood pressure. It is taken by mouth. Do not stop suddenly."
    chunks = reference_corpus.chunk_passage_text(text, max_chars=40)
    assert chunks
    for chunk in chunks:
        assert chunk.strip() == chunk
    assert " ".join(chunks) == text


def test_a_sentence_longer_than_the_budget_is_kept_whole():
    """A truncated clinical sentence can invert its own meaning, so an oversized sentence is
    kept rather than cut."""
    sentence = "Do not take this medicine with alcohol because " + "x" * 200 + "."
    assert reference_corpus.chunk_passage_text(sentence, max_chars=50) == [sentence]


def test_subject_terms_only_tags_names_the_passage_actually_contains():
    """This is the build-time half of retrieval's eligibility rule: a subject tag must be a
    grounded hit, because the retriever trusts it without re-checking."""
    subjects = reference_corpus.subject_terms_for(
        "What is metoprolol?",
        "Metoprolol lowers blood pressure.",
        ["metoprolol", "latanoprost", "iron"],
    )
    assert subjects == ("metoprolol",)


def test_subject_terms_does_not_match_a_name_inside_another_word():
    assert reference_corpus.subject_terms_for("", "The environment is stable.", ["iron"]) == ()


def test_rxclass_passage_text_reads_naturally_for_one_and_several_classes():
    one = reference_corpus.rxclass_passage_text(
        "atorvastatin", [{"class_name": "HMG-CoA reductase inhibitor"}]
    )
    assert one == "Atorvastatin belongs to the HMG-CoA reductase inhibitor drug class."

    several = reference_corpus.rxclass_passage_text(
        "metoprolol",
        [{"class_name": "beta-adrenergic blocker"}, {"class_name": "antihypertensive"}],
    )
    assert "beta-adrenergic blocker and antihypertensive" in several


def test_rxclass_keeps_only_epc_and_pe_classes(monkeypatch):
    """Mechanism-of-action and indication classes describe what a drug does for a patient --
    a clinical claim this project does not make."""
    response = {
        "rxclassDrugInfoList": {
            "rxclassDrugInfo": [
                {
                    "rxclassMinConceptItem": {
                        "classType": "EPC",
                        "className": "Beta Blocker",
                        "classId": "1",
                    }
                },
                {
                    "rxclassMinConceptItem": {
                        "classType": "MOA",
                        "className": "Receptor Antagonist",
                        "classId": "2",
                    }
                },
                {
                    "rxclassMinConceptItem": {
                        "classType": "PE",
                        "className": "Decreased Heart Rate",
                        "classId": "3",
                    }
                },
                {
                    "rxclassMinConceptItem": {
                        "classType": "DISEASE",
                        "className": "Hypertension",
                        "classId": "4",
                    }
                },
            ]
        }
    }
    monkeypatch.setattr(reference_corpus, "_get_json", lambda url, **kw: response)
    classes = reference_corpus.fetch_rxclass_classes("6918", timeout=1, retries=0)
    assert [c["class_name"] for c in classes] == ["Beta Blocker", "Decreased Heart Rate"]


def test_mesh_lookup_always_requests_an_exact_match(monkeypatch):
    """docs/data-inspection.md records prefix matching resolving "catheter" to "Catheter
    Ablation"; a confidently wrong descriptor is worse than no passage at all."""
    seen = {}

    def fake_get_json(url, **kwargs):
        seen["url"] = url
        return [{"resource": "http://id.nlm.nih.gov/mesh/D008790", "label": "Metoprolol"}]

    monkeypatch.setattr(reference_corpus, "_get_json", fake_get_json)
    descriptor = reference_corpus.fetch_mesh_descriptor("metoprolol", timeout=1, retries=0)
    assert "match=exact" in seen["url"]
    assert descriptor["label"] == "Metoprolol"


def test_mesh_lookup_returns_none_when_nothing_matches_exactly(monkeypatch):
    monkeypatch.setattr(reference_corpus, "_get_json", lambda url, **kw: [])
    assert reference_corpus.fetch_mesh_descriptor("catheter", timeout=1, retries=0) is None


def test_medlineplus_stores_only_the_link_never_the_monograph(monkeypatch):
    """MedlinePlus monographs are copyrighted: links only, never ingested or quoted."""
    response = {
        "feed": {
            "entry": [
                {
                    "title": {"_value": "Metoprolol"},
                    "summary": {"_value": "COPYRIGHTED MONOGRAPH TEXT THAT MUST NEVER BE STORED"},
                    "link": [{"href": "https://medlineplus.gov/druginfo/meds/a682864.html"}],
                }
            ]
        }
    }
    monkeypatch.setattr(reference_corpus, "_get_json", lambda url, **kw: response)
    rows = reference_corpus.build_medlineplus_links(
        {"metoprolol": "6918"}, timeout=1, retries=0, sleep=0
    )
    assert rows == [
        {
            "rxcui": "6918",
            "ingredient_name": "metoprolol",
            "url": "https://medlineplus.gov/druginfo/meds/a682864.html",
        }
    ]
    assert "MONOGRAPH" not in json.dumps(rows)
    assert set(rows[0]) == set(reference_corpus.MEDLINEPLUS_LINK_COLUMNS)


def test_write_passages_is_sorted_by_id_and_byte_stable(tmp_path):
    records = [
        reference_corpus._passage_record(
            "b:1#0", "mesh", "b", "B names metoprolol.", None, "L", "A", ("metoprolol",)
        ),
        reference_corpus._passage_record(
            "a:1#0", "medquad", "a", "A names metoprolol.", None, "L", "A", ("metoprolol",)
        ),
    ]
    first, second = tmp_path / "one.jsonl", tmp_path / "two.jsonl"
    reference_corpus.write_passages(first, records)
    reference_corpus.write_passages(second, list(reversed(records)))
    assert first.read_bytes() == second.read_bytes()
    ids = [json.loads(line)["id"] for line in first.read_text(encoding="utf-8").splitlines()]
    assert ids == ["a:1#0", "b:1#0"]


def test_report_counts_coverage_and_carries_no_text():
    records = [
        reference_corpus._passage_record(
            "a:1#0", "medquad", "t", "Metoprolol text.", None, "L", "A", ("metoprolol",)
        ),
        reference_corpus._passage_record(
            "r:1#0", "rxclass", "t", "Metoprolol class.", None, "L", "A", ("metoprolol",)
        ),
    ]
    report = reference_corpus.build_report(records, n_ingredients=4, n_links=1)
    assert report["n_passages"] == 2
    assert report["passages_by_source"] == {"medquad": 1, "rxclass": 1}
    assert report["n_ingredients_with_a_passage"] == 1
    assert report["ingredient_coverage"] == 0.25
    assert "Metoprolol text." not in json.dumps(report)
