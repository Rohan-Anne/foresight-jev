import json

from jevbench import metering
from jevbench.prune_eval import gold_survives, jev_body_tokens
from jevbench.technique import Context, DecisionRequest
from jevbench.techniques.prune_llm import PruneLlm

PAGE = {"url": "https://airbnb", "title": "airbnb", "text": "Find a stay", "actions": [
    {"id": "e1", "kind": "fill", "node": 10, "label": "Where", "value": "", "role": "textbox", "backend_node_id": "10"},
    {"id": "e2", "kind": "click", "node": 10, "label": "Open Where", "value": "", "role": "textbox",
     "backend_node_id": "10"},
    {"id": "e3", "kind": "click", "node": 11, "label": "Gift cards", "value": "", "role": "link",
     "backend_node_id": "11"},
    {"id": "e4", "kind": "select", "node": 12, "label": "Guests → 2", "value": "2", "current_value": "1",
     "role": "combobox", "backend_node_id": "12"},
    {"id": "e5", "kind": "select", "node": 12, "label": "Guests → 3", "value": "3", "current_value": "1",
     "role": "combobox", "backend_node_id": "12"}]}


def technique(tmp_path, answer, mode="drop"):
    prompts = []

    def llm_impl(messages, **_):
        prompts.append(messages[-1]["content"])
        return {"choices": [{"message": {"content": answer}}]}

    ctx = Context(config={"mode": mode}, recorder=metering.Recorder(tmp_path / "e.jsonl"), llm_impl=llm_impl,
                  resources=tmp_path, seed=0)
    return PruneLlm(ctx), prompts


def run(t):
    sent = {}
    request = DecisionRequest(page=json.loads(json.dumps(PAGE)), goal="stay in Paris", history=[], step=0)
    t.decide(request, lambda req: sent.setdefault("ids", [a["id"] for a in req.page["actions"]]))
    return sent["ids"]


def test_drop_removes_whole_elements(tmp_path):
    t, prompts = technique(tmp_path, '{"drop": [2]}')
    assert run(t) == ["e1", "e2", "e4", "e5"]
    assert "[1] textbox: Where (text field)" in prompts[0] and "options: 2, 3" in prompts[0]


def test_keep_mode_and_out_of_range_numbers(tmp_path):
    t, _ = technique(tmp_path, 'Sure: {"keep": ["1", 9]}', mode="keep")
    assert run(t) == ["e1", "e2"]


def test_unusable_answer_prunes_nothing_and_is_logged(tmp_path):
    t, _ = technique(tmp_path, "no idea")
    assert run(t) == ["e1", "e2", "e3", "e4", "e5"]
    assert any(e.get("name") == "pruner_failed" for e in t.ctx.recorder.events())


def test_gold_survival_needs_matching_kind_and_select_value():
    assert gold_survives(PAGE, {"op": "TYPE", "backend_node_ids": ["10"], "value": "Paris"})
    assert gold_survives(PAGE, {"op": "SELECT", "backend_node_ids": ["12"], "value": "3"})
    assert not gold_survives(PAGE, {"op": "SELECT", "backend_node_ids": ["12"], "value": "4"})
    assert not gold_survives(PAGE, {"op": "TYPE", "backend_node_ids": ["11"], "value": "x"})


def test_jev_body_shrinks_with_actions():
    smaller = {**PAGE, "actions": PAGE["actions"][:2]}
    assert 0 < jev_body_tokens(smaller, "stay in Paris", []) < jev_body_tokens(PAGE, "stay in Paris", [])


def test_prompt_that_may_not_fit_the_context_is_refused_not_sent(tmp_path):
    t, prompts = technique(tmp_path, '{"drop": [2]}')
    t.ctx.config["context_tokens"] = 1100
    assert run(t) == ["e1", "e2", "e3", "e4", "e5"] and prompts == []
    assert any("exceeds context_tokens" in e.get("error", "") for e in t.ctx.recorder.events())


def test_gold_select_value_uses_mind2web_normalization():
    page = {"actions": [{"id": "e1", "kind": "select", "node": 1, "value": "11:00 AM", "backend_node_id": "1"}]}
    assert gold_survives(page, {"op": "SELECT", "backend_node_ids": ["1"], "value": "11 00 AM"})


def test_rule_stage_keeps_the_best_matching_dropdown_options_without_a_model(tmp_path):
    t, prompts = technique(tmp_path, "unused", mode="none")
    t.ctx.config["options_kept"] = 1
    request = DecisionRequest(page=json.loads(json.dumps(PAGE)), goal="stay for 3 guests", history=[], step=0)
    sent = {}
    t.decide(request, lambda req: sent.setdefault("ids", [a["id"] for a in req.page["actions"]]))
    assert sent["ids"] == ["e1", "e2", "e3", "e5"] and prompts == []


def test_guided_prompt_adds_navigation_guidance(tmp_path):
    seen = []
    ctx = Context(config={"prompt": "guided"}, recorder=metering.Recorder(tmp_path / "e.jsonl"),
                  llm_impl=lambda messages, **_: seen.append(messages[0]["content"]) or {
                      "choices": [{"message": {"content": '{"drop": []}'}}]}, resources=tmp_path, seed=0)
    run(PruneLlm(ctx))
    assert "share no words with the goal" in seen[0]
