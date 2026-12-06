from jevbench import metering
from jevbench.technique import Context, DecisionRequest
from jevbench.techniques.unstick import Unstick

PAGE = {"url": "https://www.amtrak.com/home", "title": "Amtrak", "text": "", "actions": [
    {"id": "e16", "kind": "click", "node": 16, "label": "Need Help?", "role": "tab", "value": ""},
    {"id": "e22", "kind": "fill", "node": 22, "label": "From", "role": "combobox", "value": ""},
    {"id": "e23", "kind": "click", "node": 22, "label": "Open From", "role": "combobox", "value": ""},
    {"id": "e39", "kind": "click", "node": 39, "label": "close button", "role": "button", "value": ""},
    {"id": "scroll_down", "kind": "scroll", "label": "Scroll down"}]}


def run(tmp_path, steps):
    ctx = Context(config={}, recorder=metering.Recorder(tmp_path / "e.jsonl"), llm_impl=None, resources=tmp_path,
                  seed=0)
    technique, offered = Unstick(ctx), []
    for history, choice in steps:
        def jev(request, choice=choice):
            offered.append([a["id"] for a in request.page["actions"]])
            return {"choice": choice}
        technique.decide(DecisionRequest(page=PAGE, goal="g", history=history, step=0), jev)
    return offered


def test_hides_an_element_whose_chosen_action_did_not_execute(tmp_path):
    offered = run(tmp_path, [([], "e16"), ([], "e16"), ([], "e39")])
    assert "e16" not in offered[1] and "e16" not in offered[2]
    assert "scroll_down" in offered[2]


def test_hides_a_field_filled_repeatedly_with_the_same_text(tmp_path):
    fill = {"action": "From", "kind": "fill", "text": "New York"}
    offered = run(tmp_path, [([], "e22"), ([fill], "e22"), ([fill, fill], "e39")])
    assert "e22" in offered[1]
    assert "e22" not in offered[2] and "e23" not in offered[2]
