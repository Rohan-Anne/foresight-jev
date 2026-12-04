import pytest

from jevbench.technique import (
    DecisionRequest,
    InvalidDecision,
    Technique,
    act,
    done,
    load_technique,
    normalize_decision,
    validate_request,
)

PAGE = {"url": "u", "title": "t", "text": "x", "actions": [
    {"id": "e1", "kind": "fill", "node": 1, "label": "Search", "value": ""},
    {"id": "e2", "kind": "click", "node": 2, "label": "Go"},
    {"id": "e3", "kind": "select", "node": 3, "label": "Qty → 2", "value": "2"},
    {"id": "scroll_down", "kind": "scroll", "label": "Scroll down", "delta": 560}]}


def test_normalize_fills_agent_fields_and_derives_operation():
    d = normalize_decision(act(PAGE["actions"][0], source="predictor", confidence=0.9), PAGE)
    assert d["operation"] == "TYPE_TEXT" and d["probabilities"]["e1"] == 0.9 and d["source"] == "predictor"
    assert normalize_decision(act(PAGE["actions"][3], source="p"), PAGE)["operation"] == "SCROLL_DOWN"
    assert normalize_decision(done(source="p"), PAGE)["choice"] == "DONE"


def test_normalize_rejects_invented_or_mismatched_actions():
    with pytest.raises(InvalidDecision):
        normalize_decision({"choice": "e99"}, PAGE)
    with pytest.raises(InvalidDecision):
        normalize_decision({"choice": "e2", "operation": "TYPE_TEXT"}, PAGE)
    with pytest.raises(InvalidDecision):
        normalize_decision("e2", PAGE)


def test_group_b_may_remove_but_not_invent_or_retarget():
    request = DecisionRequest(page=PAGE, goal="g", history=[], step=0)
    smaller = request.replace()
    smaller.page["actions"] = smaller.page["actions"][:2]
    smaller.page["actions"][1]["label"] = "Go (submit)"      # relabelling is allowed
    validate_request(smaller, PAGE)
    invented = request.replace()
    invented.page["actions"].append({"id": "e42", "kind": "click", "node": 42, "label": "Fake"})
    with pytest.raises(InvalidDecision):
        validate_request(invented, PAGE)
    retarget = request.replace()
    retarget.page["actions"][1]["node"] = 3
    with pytest.raises(InvalidDecision):
        validate_request(retarget, PAGE)
    assert PAGE["actions"][1]["label"] == "Go"   # replace() never mutates the real page


def test_load_builtin_and_file(tmp_path):
    assert load_technique("baseline").name == "baseline"
    assert load_technique("prune_actions").group == "B"
    path = tmp_path / "mine.py"
    path.write_text("from jevbench.technique import Technique\nclass Mine(Technique):\n    name='mine'\n")
    assert issubclass(load_technique(f"{path}:Mine"), Technique)


def test_laya_backend_routes_jev_calls_to_local_laya_and_fails_fast_when_down(monkeypatch):
    from jevbench import config

    monkeypatch.setenv("JEVBENCH_LAYA_URL", "http://127.0.0.1:9/")
    env = config.backend_env("laya")
    assert env["JEVBENCH_JEV_URL"] == "http://127.0.0.1:9" and env["TYPESAFE_MODEL"] == "laya-browser"
    with pytest.raises(SystemExit, match="Laya is not answering"):
        config.check_backend("laya")
