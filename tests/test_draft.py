import json
import random
from pathlib import Path

from jevbench.metering import Recorder
from jevbench.technique import Context, DecisionRequest, load_technique, normalize_decision, validate_request
from jevbench.techniques.draft import DraftThenJev, draft_lexical, prune, same_endpoint


def page():
    actions = [{"id": f"e{i}", "kind": "click", "label": f"item {i}", "role": "link", "node": i} for i in range(1, 31)]
    actions[6]["label"] = "book a cheap flight"
    actions.append({"id": "e31", "kind": "fill", "label": "From city", "role": "textbox", "node": 31, "value": ""})
    actions += [{"id": f"e32_{k}", "kind": "select", "label": f"class {k}", "node": 32, "value": k} for k in "ab"]
    actions.append({"id": "scroll_down", "kind": "scroll", "label": "Scroll down"})
    return {"url": "https://example.test/", "title": "t", "text": "x" * 3000, "actions": actions}


def request():
    return DecisionRequest(page=page(), goal="book a cheap flight", history=[], step=0, task_goal="book a cheap flight")


def make(cls_or_cfg, tmp_path, cfg=None):
    cls = cls_or_cfg if isinstance(cls_or_cfg, type) else DraftThenJev
    ctx = Context(config=cfg or {}, recorder=Recorder(Path(tmp_path) / "e.jsonl"), llm_impl=None,
                  resources=Path(tmp_path), seed=0)
    return cls(ctx)


def test_prune_keeps_whole_nodes_controls_and_is_valid():
    r = request()
    scores = {a["id"]: random.Random(i).random() for i, a in enumerate(r.page["actions"])}
    scores["e32_b"] = 5.0                                  # a select option lifts its whole node
    smaller, _ = prune(r, scores, keep=5, text_chars=100)
    validate_request(smaller, page())
    ids = {a["id"] for a in smaller.page["actions"]}
    assert {"e32_a", "e32_b", "scroll_down"} <= ids
    assert len({a.get("node") for a in smaller.page["actions"] if a["kind"] != "scroll"}) == 5
    assert len(smaller.page["text"]) == 100 and len(r.page["text"]) == 3000


def test_lexical_ranks_goal_match_first_and_never_proposes():
    scores, proposal = draft_lexical(request())
    assert max(scores, key=scores.get) == "e7" and proposal is None


def fake_draft(proposal):
    def draft(self, req, cfg):
        return {a["id"]: (1.0 if a["id"] == "e7" else 0.0) for a in req.page["actions"]}, proposal
    return draft


def test_confident_draft_skips_jev(tmp_path, monkeypatch):
    t = make(DraftThenJev, tmp_path, {"keep": 5, "accept": 0.9, "rescue": 0.5})
    monkeypatch.setattr(DraftThenJev, "draft", fake_draft(
        {"id": "e7", "operation": "CLICK", "op_conf": 0.99, "target_conf": 0.95}))
    calls = []
    d = normalize_decision(t.decide(request(), lambda req=None: calls.append(req)), page())
    assert d["choice"] == "e7" and d["source"] == "draft" and not calls


def test_unsure_draft_prunes_then_rescues(tmp_path, monkeypatch):
    t = make(DraftThenJev, tmp_path, {"keep": 5, "accept": 0.9, "rescue": 0.5})
    monkeypatch.setattr(DraftThenJev, "draft", fake_draft(
        {"id": "e7", "operation": "CLICK", "op_conf": 0.6, "target_conf": 0.9}))
    seen = []

    def call_jev(req=None):
        seen.append(len(req.page["actions"]))
        return {"choice": "e7", "operation": "CLICK", "confidence": 0.3 if len(seen) == 1 else 0.8}
    d = t.decide(request(), call_jev)
    assert seen == [6, 34] and d["confidence"] == 0.8        # 5 nodes + scroll, then the full page
    log = [json.loads(line) for line in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert log[-1]["rescued"] is True and log[-1]["draft_agrees"] is True


def test_done_is_never_taken_from_the_draft(tmp_path, monkeypatch):
    t = make(DraftThenJev, tmp_path, {"keep": None, "accept": 0.1, "rescue": None})
    monkeypatch.setattr(DraftThenJev, "draft", fake_draft(
        {"id": "DONE", "operation": "DONE", "op_conf": 1.0, "target_conf": 1.0}))
    d = t.decide(request(), lambda req=None: {"choice": "e1", "operation": "CLICK", "confidence": 0.9})
    assert d["choice"] == "e1"


def test_circular_laya_draft_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("JEVBENCH_JEV_URL", "http://127.0.0.1:8791")
    monkeypatch.setenv("TYPESAFE_MODEL", "laya")
    t = make(DraftThenJev, tmp_path, {"drafter": "laya", "draft_url": "http://127.0.0.1:8791"})
    try:
        t.decide(request(), lambda req=None: None)
        raise AssertionError("expected refusal")
    except RuntimeError as error:
        assert "stands in for Jev" in str(error)
    assert same_endpoint("http://127.0.0.1:8791/", "http://127.0.0.1:8791") and not same_endpoint("http://a:1", "")


def test_variants_load():
    for name in ("LayaPrune15", "LayaPrune25", "LayaSkip", "LayaSkipPrune", "LexPrune15", "ChatPrune15",
                 "ChatSkipPrune", "LayaPrune15Text", "LayaSkipPruneText", "LexPrune15Text",
                 "LayaPruneAdaptive", "LayaSkipPruneAdaptive"):
        cls = load_technique(f"jevbench.techniques.draft_variants:{name}")
        assert cls.defaults["drafter"] in {"laya", "chat", "lexical"}
    assert load_technique("draft").name == "draft_then_jev"


def test_adaptive_keep_prunes_only_when_the_draft_is_sure():
    r = request()
    ids = [a["id"] for a in r.page["actions"] if a["kind"] != "scroll"]
    sure = {i: 0.001 for i in ids}
    sure.update(e7=0.9, e8=0.05)
    smaller, info = prune(r, sure, keep=15, text_chars=None, keep_mass=0.95, keep_min=3)
    assert not info["unsure"] and info["pruned_mass"] <= 0.05
    assert len({a.get("node") for a in smaller.page["actions"] if a["kind"] != "scroll"}) == 3   # keep_min
    spread = {i: 1.0 for i in ids}                         # draft has no idea: 32 equal nodes
    smaller, info = prune(r, spread, keep=15, text_chars=None, keep_mass=0.95)
    assert info["unsure"] and len(smaller.page["actions"]) == len(r.page["actions"])
