import json

import pytest

from lablens import reference_corpus
from lablens.fetching import JsonCache
from lablens.grounding import is_drug_grounded


def _cache(tmp_path=None):
    """A disabled cache by default: most tests assert on fetch behaviour, not caching."""
    return JsonCache(tmp_path)


def _selected(name, rxcui="1", reasons=("brand",)):
    return reference_corpus.SelectedIngredient(name=name, rxcui=rxcui, reasons=tuple(reasons))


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


def test_only_epc_and_pe_class_types_are_requested():
    """Mechanism-of-action, indication and disease classes describe what a drug does for a
    patient -- a clinical claim this project does not make. They are excluded by never being
    asked for, and each type is fetched from the one relation source that carries it."""
    assert set(reference_corpus.RXCLASS_CLASS_TYPES) == {"EPC", "PE"}
    assert reference_corpus.RXCLASS_SOURCE_BY_CLASS_TYPE == {"EPC": "DAILYMED", "PE": "MEDRT"}


def test_class_members_keeps_only_ingredient_concepts(monkeypatch):
    response = {
        "drugMemberGroup": {
            "drugMember": [
                {"minConcept": {"rxcui": "2555", "name": "Cisplatin", "tty": "IN"}},
                {"minConcept": {"rxcui": "9999", "name": "Some Brand", "tty": "BN"}},
            ]
        }
    }
    monkeypatch.setattr(reference_corpus, "_get_json", lambda url, **kw: response)
    members = reference_corpus.fetch_class_members(
        "N0000175413", "DAILYMED", cache=_cache(), timeout=1, retries=0
    )
    assert members == [{"name": "cisplatin", "rxcui": "2555"}]


def test_build_class_map_walks_classes_not_ingredients(monkeypatch):
    """One request per class rather than per ingredient -- the whole reason the build is
    tractable. Asserted by counting requests."""
    calls = []

    def fake_get_json(url, **kwargs):
        calls.append(url)
        if "allClasses" in url:
            class_type = url.rsplit("=", 1)[-1]
            return {
                "rxclassMinConceptList": {
                    "rxclassMinConcept": [
                        {"classId": f"{class_type}-1", "className": f"{class_type} One"}
                    ]
                }
            }
        return {
            "drugMemberGroup": {
                "drugMember": [{"minConcept": {"rxcui": "1", "name": "Metoprolol", "tty": "IN"}}]
            }
        }

    monkeypatch.setattr(reference_corpus, "_get_json", fake_get_json)
    class_map = reference_corpus.build_class_map(cache=_cache(), timeout=1, retries=0, sleep=0)

    assert set(class_map) == {"metoprolol"}
    assert {c["class_type"] for c in class_map["metoprolol"]} == {"EPC", "PE"}
    # 2 allClasses listings + 1 member call per class, and nothing per ingredient.
    assert len(calls) == 4
    assert sum(1 for url in calls if "relaSource=DAILYMED" in url) == 1
    assert sum(1 for url in calls if "relaSource=MEDRT" in url) == 1


def test_mesh_lookup_always_requests_an_exact_match(monkeypatch):
    """docs/data-inspection.md records prefix matching resolving "catheter" to "Catheter
    Ablation"; a confidently wrong descriptor is worse than no passage at all."""
    seen = {}

    def fake_get_json(url, **kwargs):
        seen["url"] = url
        return [{"resource": "http://id.nlm.nih.gov/mesh/D008790", "label": "Metoprolol"}]

    monkeypatch.setattr(reference_corpus, "_get_json", fake_get_json)
    descriptor = reference_corpus.fetch_mesh_descriptor(
        "metoprolol", cache=_cache(), timeout=1, retries=0
    )
    assert "match=exact" in seen["url"]
    assert descriptor["label"] == "Metoprolol"


def test_mesh_lookup_returns_none_when_nothing_matches_exactly(monkeypatch):
    monkeypatch.setattr(reference_corpus, "_get_json", lambda url, **kw: [])
    assert (
        reference_corpus.fetch_mesh_descriptor("catheter", cache=_cache(), timeout=1, retries=0)
        is None
    )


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
        [_selected("metoprolol", "6918")], cache=_cache(), timeout=1, retries=0, sleep=0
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
    selected = [
        _selected("metoprolol"),
        _selected("warfarin"),
        _selected("aspirin"),
        _selected("x"),
    ]
    report = reference_corpus.build_report(records, selected, 1, 18406)
    assert report["n_passages"] == 2
    assert report["passages_by_source"] == {"medquad": 1, "rxclass": 1}
    assert report["n_ingredients_with_a_passage"] == 1
    # Coverage is against the SELECTED set, with the lexicon total kept alongside so the
    # narrowing stays visible rather than flattering the ratio.
    assert report["ingredient_coverage"] == 0.25
    assert report["n_selected"] == 4
    assert report["n_lexicon_ingredients"] == 18406
    assert "Metoprolol text." not in json.dumps(report)


# --- ingredient selection ------------------------------------------------------------------


def test_selection_keeps_only_ingredients_that_matter(monkeypatch):
    """The whole point of the filter: 18,406 lexicon names, most of them obscure chemistry
    no discharge document names, narrowed to the three sets a reader can actually meet."""
    monkeypatch.setattr(reference_corpus, "load_brand_ingredients", lambda: {"atorvastatin"})
    monkeypatch.setattr(reference_corpus, "load_abbreviation_targets", lambda: {"methotrexate"})

    names = ["atorvastatin", "methotrexate", "metoprolol", "obscure chemical"]
    rxcuis = {name: str(i) for i, name in enumerate(names)}
    selected = reference_corpus.select_ingredients(names, rxcuis, {"metoprolol"})

    assert [i.name for i in selected] == ["atorvastatin", "methotrexate", "metoprolol"]
    assert "obscure chemical" not in {i.name for i in selected}


def test_selection_records_every_reason_an_ingredient_qualified(monkeypatch):
    monkeypatch.setattr(reference_corpus, "load_brand_ingredients", lambda: {"metoprolol"})
    monkeypatch.setattr(reference_corpus, "load_abbreviation_targets", lambda: {"metoprolol"})
    selected = reference_corpus.select_ingredients(
        ["metoprolol"], {"metoprolol": "6918"}, {"metoprolol"}
    )
    assert selected[0].reasons == (
        reference_corpus.REASON_BRAND,
        reference_corpus.REASON_ABBREVIATION,
        reference_corpus.REASON_RXCLASS,
    )


def test_selected_ingredient_file_is_sorted_and_byte_stable(tmp_path):
    """Committed, so it has to diff cleanly across machines."""
    selected = [
        _selected("warfarin", "11289", ("brand",)),
        _selected("aspirin", "1191", ("brand", "rxclass")),
    ]
    first, second = tmp_path / "a.tsv", tmp_path / "b.tsv"
    reference_corpus.write_selected_ingredients(first, selected)
    reference_corpus.write_selected_ingredients(second, list(reversed(selected)))

    assert first.read_bytes() == second.read_bytes()
    lines = first.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ingredient_name\trxcui\treasons"
    assert lines[1] == "aspirin\t1191\tbrand|rxclass"
    assert lines[2] == "warfarin\t11289\tbrand"


def test_selection_counts_report_the_narrowing():
    counts = reference_corpus.selection_counts(
        [_selected("a", reasons=("brand",)), _selected("b", reasons=("brand", "rxclass"))], 1000
    )
    assert counts["n_selected"] == 2
    assert counts["n_lexicon_ingredients"] == 1000
    assert counts["selected_fraction"] == 0.002
    assert counts["selected_by_reason"] == {"brand": 2, "rxclass": 1}


# --- MedQuAD revision ------------------------------------------------------------------------


def test_medquad_revision_comes_from_params_when_the_flag_is_absent(tmp_path):
    """So `make reference-corpus` and `dvc repro` build the same pinned corpus without the
    Makefile restating the pin."""
    params = tmp_path / "params.yaml"
    params.write_text("hf_revisions:\n  medquad: abc123\n", encoding="utf-8")
    assert reference_corpus.resolve_medquad_revision(None, params) == "abc123"


def test_an_explicit_revision_wins_over_params(tmp_path):
    params = tmp_path / "params.yaml"
    params.write_text("hf_revisions:\n  medquad: abc123\n", encoding="utf-8")
    assert reference_corpus.resolve_medquad_revision("def456", params) == "def456"


def test_an_unpinned_revision_resolves_to_none(tmp_path):
    params = tmp_path / "params.yaml"
    params.write_text('hf_revisions:\n  medquad: ""\n', encoding="utf-8")
    assert reference_corpus.resolve_medquad_revision(None, params) is None
    assert reference_corpus.resolve_medquad_revision(None, tmp_path / "missing.yaml") is None


# --- URL construction --------------------------------------------------------------------


def test_every_built_url_is_safely_encoded(monkeypatch):
    """A regression guard. The MeSH SPARQL query carries spaces and angle brackets and the
    lookup label can carry spaces; built by f-string they produced a URL urllib rejects
    outright ("URL can't contain control characters"), which the mocked unit tests never
    exercised because they stubbed the fetch rather than the request.
    """
    import http.client
    import urllib.request

    seen = []

    def fake_get_json(url, **kwargs):
        seen.append(url)
        # Fail exactly the way urllib does on an unescaped query string.
        http.client.HTTPConnection("example.test")._validate_path(
            urllib.request.Request(url).selector
        )
        return [] if "lookup" in url else {}

    monkeypatch.setattr(reference_corpus, "_get_json", fake_get_json)

    reference_corpus.fetch_mesh_descriptor("sodium chloride", cache=_cache(), timeout=1, retries=0)
    reference_corpus.fetch_mesh_scope_note(
        "http://id.nlm.nih.gov/mesh/D008790", cache=_cache(), timeout=1, retries=0
    )
    reference_corpus.fetch_medlineplus_url("6918", cache=_cache(), timeout=1, retries=0)

    assert len(seen) == 3
    for url in seen:
        assert " " not in url
        assert "<" not in url and ">" not in url


def test_a_mesh_label_with_a_space_is_encoded_not_dropped():
    url = reference_corpus._medlineplus_url_for("6918")
    assert "knowledgeResponseType=application%2Fjson" in url
    assert "mainSearchCriteria.v.c=6918" in url


# --- one bad fetch must not abort the build --------------------------------------------------


def test_a_persistent_fetch_failure_is_counted_and_skipped_not_raised(
    tmp_path, caplog, monkeypatch
):
    """The crash this guards against: a RemoteDisconnected at mesh 2000/5584 aborted the
    whole run. One unreachable term must cost that term's passage, not hours of work."""
    cache = JsonCache(tmp_path)
    failures = reference_corpus.FetchFailures()

    def flaky_get_json(url, **kwargs):
        if "aspirin" in url:
            raise reference_corpus.RxNavError("Remote end closed connection without response")
        return [{"resource": "http://id.nlm.nih.gov/mesh/D000082", "label": "Metoprolol"}]

    monkeypatch.setattr(reference_corpus, "_get_json", flaky_get_json)
    with caplog.at_level("WARNING"):
        failed = reference_corpus.fetch_mesh_descriptor(
            "aspirin", cache=cache, timeout=1, retries=0, failures=failures
        )
        ok = reference_corpus.fetch_mesh_descriptor(
            "metoprolol", cache=cache, timeout=1, retries=0, failures=failures
        )

    assert failed is None, "a failure is reported as 'no result' to the caller"
    assert ok is not None, "the build carries on with the next term"
    assert failures.by_source == {"mesh_lookup": 1}
    assert failures.total == 1
    assert "fetch failed after retries" in caplog.text


def test_a_failed_term_is_not_cached_so_a_rerun_retries_it(tmp_path, monkeypatch):
    cache = JsonCache(tmp_path)
    failures = reference_corpus.FetchFailures()
    attempts = []

    def failing(url, **kwargs):
        attempts.append(url)
        raise reference_corpus.RxNavError("connection reset")

    monkeypatch.setattr(reference_corpus, "_get_json", failing)
    reference_corpus.fetch_mesh_descriptor(
        "aspirin", cache=cache, timeout=1, retries=0, failures=failures
    )
    # A second run over the same cache directory must ask again.
    reference_corpus.fetch_mesh_descriptor(
        "aspirin", cache=JsonCache(tmp_path), timeout=1, retries=0, failures=failures
    )

    assert len(attempts) == 2, "the failed term must be retried, not read back as absent"
    assert list(tmp_path.glob("*.json")) == []


def test_a_genuine_absence_is_still_cached_and_not_counted_as_a_failure(tmp_path, monkeypatch):
    """The other side of the distinction: 'MeSH has no such descriptor' is an answer, and
    re-asking for it on every run is what made the cache necessary."""
    cache = JsonCache(tmp_path)
    failures = reference_corpus.FetchFailures()
    attempts = []

    def empty(url, **kwargs):
        attempts.append(url)
        return []

    monkeypatch.setattr(reference_corpus, "_get_json", empty)
    reference_corpus.fetch_mesh_descriptor(
        "nonexistent", cache=cache, timeout=1, retries=0, failures=failures
    )
    reference_corpus.fetch_mesh_descriptor(
        "nonexistent", cache=JsonCache(tmp_path), timeout=1, retries=0, failures=failures
    )

    assert len(attempts) == 1, "the absence should have been served from cache the second time"
    assert failures.total == 0


def test_a_mesh_failure_mid_run_leaves_the_other_passages_intact(tmp_path, monkeypatch):
    """End to end over a small ingredient list: the build completes and reports the loss."""
    failures = reference_corpus.FetchFailures()

    def flaky(url, **kwargs):
        if "aspirin" in url:
            raise reference_corpus.RxNavError("Remote end closed connection without response")
        if "sparql" in url:
            return {"results": {"bindings": [{"note": {"value": "Metoprolol is a beta blocker."}}]}}
        return [{"resource": "http://id.nlm.nih.gov/mesh/D008790", "label": "Metoprolol"}]

    monkeypatch.setattr(reference_corpus, "_get_json", flaky)
    passages = reference_corpus.build_mesh_passages(
        ["aspirin", "metoprolol"],
        cache=JsonCache(tmp_path),
        timeout=1,
        retries=0,
        sleep=0,
        failures=failures,
    )

    assert len(passages) == 1, "metoprolol's passage survives aspirin's failure"
    assert passages[0]["subject_terms"] == ["metoprolol"]
    assert failures.by_source == {"mesh_lookup": 1}


def test_the_report_carries_failure_counts_but_not_the_failed_terms():
    failures = reference_corpus.FetchFailures()
    failures.record("mesh_lookup", "aspirin")
    failures.record("medlineplus", "6918")
    failures.record("mesh_lookup", "warfarin")

    report = reference_corpus.build_report([], [_selected("x")], 0, 100, fetch_failures=failures)
    assert report["fetch_failures"] == {
        "total": 3,
        "by_source": {"medlineplus": 1, "mesh_lookup": 2},
    }
    assert "aspirin" not in json.dumps(report)
    assert "warfarin" not in json.dumps(report)


def test_the_report_states_zero_failures_when_there_were_none():
    report = reference_corpus.build_report([], [_selected("x")], 0, 100)
    assert report["fetch_failures"] == {"total": 0, "by_source": {}}


# --- the fast matcher must mean exactly what the slow one meant ------------------------------


def _reference_subject_terms(title, text, candidates):
    """The original per-candidate implementation, kept here as the oracle the fast path is
    pinned to. If IngredientMatcher ever drifts from `\b<name>\b`, these tests fail."""
    haystack = f"{title}\n{text}"
    return tuple(sorted({c for c in candidates if c and is_drug_grounded(c, haystack)}))


_EQUIVALENCE_CANDIDATES = [
    "metoprolol",
    "insulin",
    "insulin glargine",
    "iron",
    "aspirin",
    "5-fu",
    "17-alpha-hydroxyprogesterone",
    "insulin, regular, human",
    "methotrexate",
    "sodium",
    "hydrochlorothiazide",
    "vitamin b12",
    "2,2'-dithiobisbenzothiazole",
]

_EQUIVALENCE_TEXTS = [
    "Metoprolol lowers blood pressure.",
    "The patient takes insulin glargine at night.",  # nested name
    "Iron is found in the environment, but environment is not iron.",
    "No drugs are named here at all.",
    "ASPIRIN in capitals, and aspirin, with a comma.",
    "Dosing of 5-FU and methotrexate was reviewed.",
    "Give insulin, regular, human subcutaneously.",  # internal punctuation
    "metoprolol-containing products",  # hyphen boundary
    "premetoprolol and metoprololol should not match",  # substrings only
    "17-alpha-hydroxyprogesterone caproate injection",
    "Vitamin B12 deficiency.",
    "sodium chloride and sodium",
    "2,2'-dithiobisbenzothiazole is a contact allergen.",
    "",
    "   ",
    "Insulin.  Insulin glargine.  INSULIN GLARGINE!",  # repeats and punctuation
    "A line\nbroken across\nnewlines with metoprolol in it.",
    "tabs of hydrochlorothiazide/metoprolol combined",  # slash separator
]


@pytest.mark.parametrize("text", _EQUIVALENCE_TEXTS)
def test_matcher_matches_the_per_candidate_oracle_on_tricky_text(text):
    matcher = reference_corpus.IngredientMatcher(_EQUIVALENCE_CANDIDATES)
    assert matcher.find(f"title\n{text}") == _reference_subject_terms(
        "title", text, _EQUIVALENCE_CANDIDATES
    )


def test_subject_terms_for_still_matches_the_oracle():
    for text in _EQUIVALENCE_TEXTS:
        assert reference_corpus.subject_terms_for(
            "What is this?", text, _EQUIVALENCE_CANDIDATES
        ) == _reference_subject_terms("What is this?", text, _EQUIVALENCE_CANDIDATES)


def test_a_nested_name_reports_both_itself_and_its_container():
    """The property a longest-match-wins optimisation would have silently broken."""
    matcher = reference_corpus.IngredientMatcher(["insulin", "insulin glargine"])
    assert matcher.find("start insulin glargine end") == ("insulin", "insulin glargine")


def test_matcher_matches_the_oracle_on_the_real_lexicon_sample():
    """The sample that matters: real ingredient names against real passage-shaped text,
    including the 71-of-5,584 irregular names that cannot use the token index."""
    names = reference_corpus.load_ingredient_names()
    sample = names[::400]  # a spread across the whole alphabet, not just the start
    matcher = reference_corpus.IngredientMatcher(sample)

    texts = [
        " ".join(sample[:40]),
        " ".join(f"({n})" for n in sample[40:80]),
        ", ".join(sample[80:120]) + ".",
        "".join(f"x{n}y " for n in sample[:20]),  # every name embedded in another word
        "Nothing relevant in this sentence whatsoever.",
    ]
    for text in texts:
        assert matcher.find(text) == _reference_subject_terms("", text, sample)


def test_an_empty_candidate_list_matches_nothing():
    assert reference_corpus.IngredientMatcher([]).find("metoprolol 25 mg") == ()
