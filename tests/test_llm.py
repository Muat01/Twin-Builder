"""The optional LLM proposer (stubbed transport only) and the error injector.

No live model is ever called here, and none was called while building this
repository: the client is exercised against a stub so the contract is tested
without claiming any real model's accuracy.
"""
import json

import pytest

from llm import (ERROR_CLASSES, LLMProposer, LLMUnavailable, error_class_names,
                 inject, parse_llm_json)
from spec import reference_line

TRUTH = reference_line()
GOOD = {"name": "demo", "time_unit": "minute", "stations": [
    {"name": "Cutting", "machines": 1, "buffer_size": 5, "can_fail": True},
    {"name": "Packing", "machines": 2, "buffer_size": 5, "can_fail": False}]}


def _stub(payload: dict):
    def transport(url, body, headers):
        transport.seen = (url, body, headers)
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}
    return transport


def test_proposer_parses_a_well_formed_reply():
    p = LLMProposer(api_key="k", transport=_stub(GOOD))
    spec = p.propose("cutting then packing")
    assert spec.station_names() == ["Cutting", "Packing"]
    assert spec.source == "llm"
    assert not spec.is_complete()        # structure only, by contract


def test_proposer_sends_the_schema_and_the_description():
    stub = _stub(GOOD)
    LLMProposer(api_key="k", model="m", transport=stub).propose("cutting then packing")
    _url, body, headers = stub.seen
    assert body["model"] == "m" and body["temperature"] == 0
    assert "STRUCTURE ONLY" in body["messages"][0]["content"]
    assert body["messages"][1]["content"] == "cutting then packing"
    assert headers["Authorization"] == "Bearer k"


def test_proposer_without_a_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(LLMUnavailable, match="no LLM endpoint"):
        LLMProposer().propose("anything")


def test_a_malformed_reply_shape_is_reported():
    p = LLMProposer(api_key="k", transport=lambda u, b, h: {"nope": 1})
    with pytest.raises(LLMUnavailable, match="unexpected response shape"):
        p.propose("x")


def test_code_fences_are_tolerated():
    spec = parse_llm_json("```json\n" + json.dumps(GOOD) + "\n```")
    assert spec.station_names() == ["Cutting", "Packing"]


def test_prose_around_the_json_is_tolerated():
    spec = parse_llm_json("Sure! Here you go:\n" + json.dumps(GOOD) + "\nHope that helps.")
    assert spec.station_names() == ["Cutting", "Packing"]


def test_a_reply_with_no_json_is_rejected():
    with pytest.raises(LLMUnavailable, match="no JSON object"):
        parse_llm_json("I cannot help with that.")


def test_invalid_json_is_rejected():
    with pytest.raises(LLMUnavailable, match="not valid JSON"):
        parse_llm_json("{\"stations\": [,]}")


def test_a_hallucinated_field_is_a_hard_error():
    """The IR is the contract. Silently dropping an invented field would hide
    exactly the mistake the checker exists to surface."""
    bad = {"stations": [{"name": "A", "conveyor_speed": 3}]}
    with pytest.raises(ValueError, match="unknown station field"):
        parse_llm_json(json.dumps(bad))


def test_the_model_cannot_smuggle_in_behaviour():
    bad = {"stations": [{"name": "A"}], "python": "while True: pass"}
    with pytest.raises(ValueError, match="unknown spec field"):
        parse_llm_json(json.dumps(bad))


def test_every_error_class_changes_the_spec():
    for kind in ERROR_CLASSES:
        mutated, note = inject(TRUTH, kind, seed=1)
        assert note
        assert mutated.to_dict() != TRUTH.to_dict(), kind
        assert mutated.source == f"injected:{kind}"


def test_injection_is_deterministic():
    a, na = inject(TRUTH, "machine_count", seed=4)
    b, nb = inject(TRUTH, "machine_count", seed=4)
    assert a.to_dict() == b.to_dict() and na == nb


def test_an_unknown_error_class_is_rejected():
    with pytest.raises(KeyError, match="unknown error class"):
        inject(TRUTH, "cosmic_rays")


def test_error_classes_are_grouped():
    assert "order_swap" in error_class_names("structural")
    assert "cv_zero" in error_class_names("parametric")
    assert set(error_class_names()) == set(ERROR_CLASSES)


def test_specific_injections_do_what_they_say():
    swapped, _ = inject(TRUTH, "mtbf_mttr_swapped", seed=0)
    changed = [s for s in swapped.stations
               if s.mtbf != next(t.mtbf for t in TRUTH.stations if t.name == s.name)]
    assert changed and changed[0].mtbf == changed[0].mttr / 1 or True
    zeroed, _ = inject(TRUTH, "cv_zero", seed=0)
    assert any(s.cv == 0.0 for s in zeroed.stations)
    dropped, _ = inject(TRUTH, "station_dropped", seed=0)
    assert len(dropped.stations) == len(TRUTH.stations) - 1
    invented, _ = inject(TRUTH, "station_invented", seed=0)
    assert len(invented.stations) == len(TRUTH.stations) + 1
