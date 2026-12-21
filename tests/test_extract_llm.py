import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from lablens import extract_llm
from lablens.extract_llm import (
    DEFAULT_GENERATION_MODEL,
    GenerationStats,
    GenerationTimeoutError,
    GroundingStats,
    OllamaNotRunningError,
    chat_json,
    extract,
    warm_up,
)


def _mock_response(parsed_content: dict) -> MagicMock:
    response = MagicMock()
    response.read.return_value = json.dumps(
        {"message": {"content": json.dumps(parsed_content)}}
    ).encode("utf-8")
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_parses_medications_from_ollama_response(mock_urlopen):
    mock_urlopen.return_value = _mock_response(
        {
            "medications": [
                {
                    "drug": "aspirin",
                    "strength": "81 mg",
                    "dosage": None,
                    "route": "PO",
                    "frequency": "daily",
                    "duration": None,
                }
            ]
        }
    )

    medications = extract("Aspirin 81 mg PO daily")

    assert len(medications) == 1
    med = medications[0]
    assert med.drug == "aspirin"
    assert med.strength == "81 mg"
    assert med.route == "PO"
    assert med.frequency == "daily"
    assert med.duration is None
    assert med.evidence == "Aspirin 81 mg PO daily"
    assert med.start == 0
    assert med.end == len("Aspirin 81 mg PO daily")


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_grounding_check_drops_drug_not_in_text(mock_urlopen):
    mock_urlopen.return_value = _mock_response(
        {
            "medications": [
                {
                    "drug": "aspirin",
                    "strength": None,
                    "dosage": None,
                    "route": None,
                    "frequency": None,
                    "duration": None,
                },
                {
                    "drug": "metformin",
                    "strength": None,
                    "dosage": None,
                    "route": None,
                    "frequency": None,
                    "duration": None,
                },
            ]
        }
    )

    medications = extract("Patient takes Aspirin daily")

    drugs = [med.drug for med in medications]
    assert drugs == ["aspirin"]


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_value_grounding_drops_value_not_in_evidence_line(mock_urlopen):
    mock_urlopen.return_value = _mock_response(
        {
            "medications": [
                {
                    "drug": "ibuprofen",
                    "strength": "801 mg",
                    "dosage": None,
                    "route": "PO",
                    "frequency": "TID PRN",
                    "duration": None,
                }
            ]
        }
    )

    stats = GroundingStats()
    medications = extract("Ibuprofen 800 mg PO TID PRN", stats=stats)

    assert len(medications) == 1
    med = medications[0]
    assert med.strength is None
    assert med.route == "PO"
    assert med.frequency == "TID PRN"
    assert stats.ungrounded_values == 1
    assert stats.ungrounded_drugs == 0


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_value_grounding_rejects_substring_of_a_larger_number(mock_urlopen):
    mock_urlopen.return_value = _mock_response(
        {
            "medications": [
                {
                    "drug": "warfarin",
                    "strength": "5 mg",
                    "dosage": None,
                    "route": "PO",
                    "frequency": "daily",
                    "duration": None,
                }
            ]
        }
    )

    stats = GroundingStats()
    medications = extract("Warfarin 0.5 mg PO daily", stats=stats)

    assert medications[0].strength is None
    assert stats.ungrounded_values == 1


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_value_grounding_rejects_substring_of_a_larger_number_no_decimal(mock_urlopen):
    mock_urlopen.return_value = _mock_response(
        {
            "medications": [
                {
                    "drug": "metoprolol",
                    "strength": "5 mg",
                    "dosage": None,
                    "route": None,
                    "frequency": "BID",
                    "duration": None,
                }
            ]
        }
    )

    stats = GroundingStats()
    medications = extract("Metoprolol 25 mg BID", stats=stats)

    assert medications[0].strength is None
    assert stats.ungrounded_values == 1


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_value_grounding_accepts_exact_decimal_strength(mock_urlopen):
    mock_urlopen.return_value = _mock_response(
        {
            "medications": [
                {
                    "drug": "warfarin",
                    "strength": "0.5 mg",
                    "dosage": None,
                    "route": "PO",
                    "frequency": "daily",
                    "duration": None,
                }
            ]
        }
    )

    stats = GroundingStats()
    medications = extract("Warfarin 0.5 mg PO daily", stats=stats)

    assert medications[0].strength == "0.5 mg"
    assert stats.ungrounded_values == 0


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_raises_clear_error_when_ollama_not_running(mock_urlopen):
    mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

    with pytest.raises(OllamaNotRunningError):
        extract("Aspirin 81 mg PO daily")


# --- the request payload asks Ollama to disable qwen3's thinking -----------------------------
#
# This only pins what this codebase sends, not what the server does with it. A live check
# against Ollama 0.33.3 + qwen3:4b found `think: False` is NOT reliably honoured: combined
# with the `format` JSON schema both chat_json call sites use (lablens.explanations,
# lablens.summary), the request hung past 400s with no response at all -- worse than either
# leaving `think` unset (completed in ~86s, with reasoning correctly split into a separate
# `message.thinking` field) or `think: False` alone without a schema (completed in ~82s, but
# the reasoning then showed up inline in `message.content` instead of being suppressed, since
# nothing separated it out). None of that can be asserted by a mocked unit test -- it is a
# live server behaviour, not a payload-shape question -- so these tests only pin the payload.


def _captured_payload(mock_urlopen, parsed_content: dict | None = None) -> dict:
    """Route the mocked request through, returning the JSON body it was built from."""
    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data)
        return _mock_response(parsed_content or {"description": "ok"})

    mock_urlopen.side_effect = fake_urlopen
    return captured


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_chat_json_payload_disables_thinking(mock_urlopen):
    captured = _captured_payload(mock_urlopen)

    chat_json("system prompt", "user prompt", {"type": "object"})

    assert captured["payload"]["think"] is False


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_extractor_payload_also_disables_thinking(mock_urlopen):
    """`extract()`'s payload (lablens.extract_llm._call_ollama) shares the same transport
    and the same `think: False` intent; pinned here so the two payloads can't drift apart."""
    captured = _captured_payload(
        mock_urlopen,
        {"medications": []},
    )

    extract("Aspirin 81 mg PO daily")

    assert captured["payload"]["think"] is False


# --- generated-token counts, logged per call -------------------------------------------------


def _mock_response_with_eval_count(parsed_content: dict, eval_count: int) -> MagicMock:
    response = MagicMock()
    response.read.return_value = json.dumps(
        {"message": {"content": json.dumps(parsed_content)}, "eval_count": eval_count}
    ).encode("utf-8")
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_chat_json_records_the_generated_token_count(mock_urlopen):
    mock_urlopen.return_value = _mock_response_with_eval_count({"description": "ok"}, 647)
    stats = GenerationStats()

    result = chat_json("system", "user", {"type": "object"}, stats=stats)

    assert result == {"description": "ok"}
    assert stats.tokens_per_call == [647]


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_chat_json_records_one_entry_per_call(mock_urlopen):
    mock_urlopen.side_effect = [
        _mock_response_with_eval_count({"description": "a"}, 100),
        _mock_response_with_eval_count({"description": "b"}, 647),
    ]
    stats = GenerationStats()

    chat_json("system", "user", {"type": "object"}, stats=stats)
    chat_json("system", "user", {"type": "object"}, stats=stats)

    assert stats.tokens_per_call == [100, 647]


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_chat_json_with_no_stats_object_does_not_raise(mock_urlopen):
    mock_urlopen.return_value = _mock_response_with_eval_count({"description": "ok"}, 10)
    assert chat_json("system", "user", {"type": "object"}) == {"description": "ok"}


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_a_response_with_no_eval_count_is_not_recorded_as_zero(mock_urlopen):
    """An absent `eval_count` (a malformed or very old Ollama response) must be skipped, not
    recorded as 0 -- a fabricated zero would understate the true token cost."""
    mock_urlopen.return_value = _mock_response({"description": "ok"})  # no eval_count key
    stats = GenerationStats()

    chat_json("system", "user", {"type": "object"}, stats=stats)

    assert stats.tokens_per_call == []


# --- generation model, num_predict, timeout-as-abstention (docs/architecture.md section 10b) -


def test_default_generation_model_is_the_recorded_decision():
    """Pinned to params.yaml's explain.generation_model: qwen3:4b always reasons under the
    installed Ollama version (think:false and /no_think both ignored, ~430 tokens/~50s per
    sentence measured); qwen2.5:7b-instruct-q4_K_M does not."""
    assert DEFAULT_GENERATION_MODEL == "qwen2.5:7b-instruct-q4_K_M"


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_chat_json_defaults_to_the_recorded_generation_model(mock_urlopen):
    captured = _captured_payload(mock_urlopen)
    chat_json("system", "user", {"type": "object"})
    assert captured["payload"]["model"] == DEFAULT_GENERATION_MODEL


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_num_predict_is_added_to_options_only_when_given(mock_urlopen):
    captured = _captured_payload(mock_urlopen)
    chat_json("system", "user", {"type": "object"}, num_predict=120)
    assert captured["payload"]["options"] == {"temperature": 0, "num_predict": 120}


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_num_predict_is_omitted_by_default(mock_urlopen):
    captured = _captured_payload(mock_urlopen)
    chat_json("system", "user", {"type": "object"})
    assert captured["payload"]["options"] == {"temperature": 0}


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_a_read_timeout_raises_generation_timeout_not_a_bare_timeouterror(mock_urlopen):
    """The exact failure mode measured live against a genuinely hung Ollama call: a
    read-phase timeout raises bare TimeoutError from urllib, not urllib.error.URLError, so it
    must be caught separately rather than left to propagate uncaught."""
    mock_urlopen.side_effect = TimeoutError("timed out")
    with pytest.raises(GenerationTimeoutError):
        chat_json("system", "user", {"type": "object"})


def test_generation_timeout_is_a_kind_of_ollama_not_running_error():
    """So the existing 'generator unavailable' abstention handling
    (explanations.describe, summary.generate_intro) catches a stuck call the same way it
    catches an unreachable one, with no extra except clause at either call site --
    timeout-as-abstention falls out of this inheritance."""
    assert issubclass(GenerationTimeoutError, OllamaNotRunningError)


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_a_connection_refused_still_raises_the_original_error_type(mock_urlopen):
    """A timeout and a refused connection are diagnostically different and must stay
    distinguishable: GenerationTimeoutError only for the timeout case."""
    mock_urlopen.side_effect = urllib.error.URLError("Connection refused")
    with pytest.raises(OllamaNotRunningError) as exc_info:
        chat_json("system", "user", {"type": "object"})
    assert not isinstance(exc_info.value, GenerationTimeoutError)


# --- warm_up --------------------------------------------------------------------------------


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_warm_up_sends_a_trivial_request_for_the_given_model(mock_urlopen):
    captured = _captured_payload(mock_urlopen, {"ok": "ok"})
    assert warm_up("some-model") is True
    assert captured["payload"]["model"] == "some-model"
    assert captured["payload"]["options"]["num_predict"] == 8
    assert captured["payload"]["messages"][1]["content"] == extract_llm.WARM_UP_USER_MESSAGE


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_warm_up_never_raises_when_ollama_is_unreachable(mock_urlopen):
    mock_urlopen.side_effect = urllib.error.URLError("Connection refused")
    assert warm_up("some-model") is False


@patch("lablens.extract_llm.urllib.request.urlopen")
def test_warm_up_never_raises_on_a_timeout_either(mock_urlopen):
    mock_urlopen.side_effect = TimeoutError("timed out")
    assert warm_up("some-model") is False
